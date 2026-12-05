import os
import time
import socket
import threading
from enum import Enum
from pathlib import Path
from http.server import ThreadingHTTPServer

import psutil
import pytest

from JobQueue import common
from JobQueue.client import QueueClient
from JobQueue.manager import Manager, RequestError, make_api_handler, make_dashboard_handler
from Proc2P.Analysis.GEVIReg.Register import RegConfig


class Color(Enum):
    RED = 1


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def job(user, n=1, job_type='TEST'):
    return {'user': user, 'token': user + '-token', 'client_id': user + '-client', 'job_type': job_type,
            'label': f'{user}{n}', 'lib_root': '/lib', 'payload': [f'{user}{n}']}


def sync(manager, user, **kwargs):
    return manager.sync({'runner_id': user + '-runner', 'user': user, 'token': user + '-token', 'lib_root': '/lib',
                         **kwargs})


def test_codec_round_trip():
    data = (Path('a') / 'b', 'prefix', RegConfig(ref_size=10), {'k': (1, Color.RED)})
    out = common.decode(common.encode(data))
    assert out == [str(Path('a') / 'b'), 'prefix', RegConfig(ref_size=10), {'k': [1, Color.RED]}]


def test_codec_rejects_unknown_types():
    with pytest.raises(TypeError):
        common.encode(object())


def test_token_is_bound_to_first_use(tmp_path):
    m = Manager(tmp_path / 'jobs.sqlite')
    m.submit(job('ann'))
    with pytest.raises(RequestError):
        m.submit({**job('ann'), 'token': 'other'})


def test_free_slot_goes_to_user_with_fewer_running_jobs(tmp_path):
    m = Manager(tmp_path / 'jobs.sqlite')
    max_n = common.JOB_TYPES['TEST'].max_n
    for i in range(max_n + 2):
        m.submit(job('ann', i))
    assigned = sync(m, 'ann')['assign']
    assert len(assigned) == max_n
    m.submit(job('bob'))
    assert sync(m, 'bob')['assign'] == []  # no free slot
    # ann finishes one job: the slot goes to bob, although ann's jobs are older
    first = assigned[0]['job_id']
    resp = sync(m, 'ann', started=[a['job_id'] for a in assigned],
                finished=[{'job_id': first, 'ok': True, 'result': 'x', 'worker': 'TEST-0'}])
    assert resp['assign'] == []  # no new job for ann
    assert [a['payload'] for a in sync(m, 'bob')['assign']] == [['bob1']]
    results = m.results({'user': 'ann', 'token': 'ann-token', 'client_id': 'ann-client'})['results']
    assert [r['result'] for r in results] == ['x']
    assert m.results({'user': 'ann', 'token': 'ann-token', 'client_id': 'ann-client'})['results'] == []


def test_second_runner_of_same_user_and_checkout_exits(tmp_path):
    m = Manager(tmp_path / 'jobs.sqlite')
    sync(m, 'ann')
    resp = m.sync({'runner_id': 'another', 'user': 'ann', 'token': 'ann-token', 'lib_root': '/lib'})
    assert resp.get('exit')


def test_jobs_of_lost_runner_fail(tmp_path, monkeypatch):
    m = Manager(tmp_path / 'jobs.sqlite')
    m.submit(job('ann'))
    assigned = sync(m, 'ann')['assign']
    sync(m, 'ann', started=[assigned[0]['job_id']])
    later = time.time() + 2 * common.RUNNER_LOST_S
    monkeypatch.setattr(time, 'time', lambda: later)
    m.housekeeping()
    status = m.jobs({'user': 'ann', 'token': 'ann-token', 'job_ids': [assigned[0]['job_id']]})['jobs'][0]
    assert status['status'] == 'failed'


def test_dashboard_shows_only_recent_errors(tmp_path, monkeypatch):
    m = Manager(tmp_path / 'jobs.sqlite')
    m.submit(job('ann'))
    job_id = sync(m, 'ann')['assign'][0]['job_id']
    sync(m, 'ann', started=[job_id], finished=[{'job_id': job_id, 'ok': False, 'error': 'boom', 'worker': 'w'}])
    assert [j['job_id'] for j in m.status()['failed']] == [job_id]
    later = time.time() + 25 * 3600
    monkeypatch.setattr(time, 'time', lambda: later)
    assert m.status()['failed'] == []
    assert [j['job_id'] for j in m.failed({})] == [job_id]
    assert m.failed({'days': '1'}) == []
    assert m.failed({'job_type': 'MotionCorrect'}) == []


def test_end_to_end_with_runner_process(tmp_path, monkeypatch):
    '''Manager in this process, a real runner started by the client, TEST jobs that succeed and fail.'''
    api, dash = free_port(), free_port()
    monkeypatch.setenv('LNCM_JOBQUEUE_API_PORT', str(api))
    monkeypatch.setenv('LNCM_JOBQUEUE_DASHBOARD_PORT', str(dash))
    monkeypatch.setenv('LNCM_JOBQUEUE_STATE_DIR', str(tmp_path / 'state'))
    m = Manager(tmp_path / 'jobs.sqlite')
    servers = [ThreadingHTTPServer(('127.0.0.1', api), make_api_handler(m)),
               ThreadingHTTPServer(('127.0.0.1', dash), make_dashboard_handler(m))]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        client = QueueClient()
        assert client.is_up()
        ok_id = client.submit('TEST', ('hello',), label='ok job')
        client.submit('TEST', ('boom', 0, 'fail'), label='bad job')
        results = []
        deadline = time.time() + 60
        while len(results) < 2 and time.time() < deadline:
            results += client.results()
            time.sleep(0.5)
        by_label = {r['label']: r for r in results}
        assert by_label['ok job']['status'] == 'done' and by_label['ok job']['result'] == 'hello'
        assert by_label['bad job']['status'] == 'failed' and 'TEST job failed on request' in by_label['bad job']['error']
        assert client.job_status([ok_id])[0]['status'] == 'done'
        status = common.call('/api/status', port=dash)
        assert [j['label'] for j in common.call('/api/failed?label=bad', port=dash)] == ['bad job']
        assert {w['job_type'] for w in status['workers']} == {'TEST'}
    finally:
        for r in list(m.runners.values()):
            parent = psutil.Process(r['pid'])
            for p in parent.children(recursive=True) + [parent]:
                p.kill()
        for s in servers:
            s.shutdown()
    assert os.path.exists(tmp_path / 'state' / 'token')


def test_job_with_same_type_and_key_is_not_queued_again(tmp_path):
    m = Manager(tmp_path / 'jobs.sqlite')
    first = m.submit({**job('ann'), 'key': 'out.npy'})
    again = m.submit({**job('bob'), 'key': 'out.npy'})
    assert again == {'job_id': first['job_id'], 'duplicate': True}
    assert not m.submit({**job('ann'), 'key': 'other.npy'})['duplicate']
    assert not m.submit({**job('ann', job_type='Ripples'), 'key': 'out.npy'})['duplicate']
    # once finished, the same key can be queued again
    assigned = sync(m, 'ann')['assign']
    sync(m, 'ann', started=[a['job_id'] for a in assigned],
         finished=[{'job_id': a['job_id'], 'ok': True, 'result': '', 'worker': 'w'} for a in assigned])
    assert not m.submit({**job('bob'), 'key': 'out.npy'})['duplicate']


def test_video_job_handlers_write_error_file(tmp_path, monkeypatch):
    from LFP.Setup import Setup
    from Video import MotionEnergy, RecoveryMotion
    prefix = 'mouse_2026-10-14_test_001'
    (tmp_path / prefix).mkdir()
    assert MotionEnergy.run_job([Setup.LNCM, tmp_path, prefix, None]) == f'{prefix}: no video'  # no camera file
    assert MotionEnergy.error_fn(Setup.LNCM, tmp_path, prefix).read_text() == 'No video matches this recording.'
    video = tmp_path / '_RawData' / 'MonitorCam' / 'missing.mkv'
    RecoveryMotion.lock_fn(video).parent.mkdir(parents=True)
    RecoveryMotion.lock_fn(video).touch()

    def fail(video):
        raise RuntimeError('cannot read')
    monkeypatch.setattr(RecoveryMotion, 'compute_motion', fail)
    with pytest.raises(RuntimeError):
        RecoveryMotion.run_job(str(video))
    assert 'cannot read' in RecoveryMotion.error_fn(video).read_text()
    assert not RecoveryMotion.lock_fn(video).exists()



def test_on_done_hook_adds_its_message_to_the_result(tmp_path, monkeypatch):
    from JobQueue import manager as manager_module
    calls = []
    monkeypatch.setitem(manager_module.JOB_TYPES, 'TEST',
                        common.JobTypeSpec('JobQueue.common:echo_job', 3, on_done='JobQueue.hooks:motion_corrected'))
    monkeypatch.setattr('JobQueue.hooks.motion_corrected', lambda data: calls.append(data) or 'Task set')
    m = Manager(tmp_path / 'jobs.sqlite')
    ids = [m.submit(job('ann', i))['job_id'] for i in (1, 2)]
    sync(m, 'ann')  # assigns both
    sync(m, 'ann', started=ids, finished=[{'job_id': ids[0], 'ok': True, 'result': 'ann1', 'worker': 'w'},
                                          {'job_id': ids[1], 'ok': False, 'error': 'tb', 'worker': 'w'}])
    for t in m.hook_threads:
        t.join()
    assert calls == [['ann1']]  # only for the job that finished without error
    jobs = {j['job_id']: j for j in m.jobs({'user': 'ann', 'token': 'ann-token', 'job_ids': ids})['jobs']}
    assert jobs[ids[0]]['result'] == 'ann1. Task set'


def test_failing_hook_leaves_the_job_done(tmp_path, monkeypatch):
    from JobQueue import manager as manager_module
    monkeypatch.setitem(manager_module.JOB_TYPES, 'TEST',
                        common.JobTypeSpec('JobQueue.common:echo_job', 3, on_done='JobQueue.hooks:motion_corrected'))

    def unreachable(data):
        raise ConnectionError('Baserow not reachable')
    monkeypatch.setattr('JobQueue.hooks.motion_corrected', unreachable)
    m = Manager(tmp_path / 'jobs.sqlite')
    job_id = m.submit(job('ann'))['job_id']
    sync(m, 'ann')
    sync(m, 'ann', started=[job_id], finished=[{'job_id': job_id, 'ok': True, 'result': 'ann1', 'worker': 'w'}])
    for t in m.hook_threads:
        t.join()
    out = m.jobs({'user': 'ann', 'token': 'ann-token', 'job_ids': [job_id]})['jobs'][0]
    assert out['status'] == 'done' and out['result'].startswith('ann1. motion_corrected failed: ConnectionError')


def test_hooks_do_nothing_without_baserow(monkeypatch):
    import dataclasses
    from JobQueue import hooks
    from BaserowAPI import BaserowRequests

    def no_baserow(*args, **kwargs):
        raise AssertionError('Baserow is used')
    monkeypatch.setattr(hooks, 'CONFIG', dataclasses.replace(hooks.CONFIG, use_baserow=False))
    monkeypatch.setattr(BaserowRequests, 'SetTask', no_baserow)
    monkeypatch.setattr(BaserowRequests, 'GetSessions', no_baserow)
    assert hooks.motion_corrected([{}, {'id': 1}, False]) is None
    assert hooks.signals_pulled(['path', 'm_001', 'Auto']) is None
    assert hooks.rois_processed(['path', 'm_001', '1', {}]) is None


def test_local_manager_is_idle_without_requests_and_jobs(tmp_path, monkeypatch):
    m = Manager(tmp_path / 'jobs.sqlite')
    assert not m.idle()
    job_id = m.submit(job('ann'))['job_id']
    m.last_request -= common.MANAGER_IDLE_S + 1
    assert not m.idle()  # a job is waiting
    sync(m, 'ann')
    sync(m, 'ann', started=[job_id], finished=[{'job_id': job_id, 'ok': True, 'result': 'ann1', 'worker': 'w'}])
    m.last_request -= common.MANAGER_IDLE_S + 1
    assert m.idle()


def test_client_starts_a_local_manager_except_on_the_server(tmp_path, monkeypatch):
    from JobQueue import client as client_module
    monkeypatch.setenv('LNCM_JOBQUEUE_API_PORT', str(free_port()))
    monkeypatch.setenv('LNCM_JOBQUEUE_DASHBOARD_PORT', str(free_port()))
    monkeypatch.setenv('LNCM_JOBQUEUE_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr(client_module, 'is_server', lambda: True)
    with pytest.raises(common.ManagerUnavailable):
        QueueClient().job_status([])
    monkeypatch.setattr(client_module, 'is_server', lambda: False)
    before = {p.pid for p in psutil.Process().children()}
    try:
        client = QueueClient()
        assert client.is_up()
        assert client.job_status([]) == []
        assert (tmp_path / 'state' / 'manager' / 'jobs.sqlite').exists()
    finally:
        for p in psutil.Process().children():
            if p.pid not in before:
                p.kill()


def test_set_task_changes_only_a_task_in_the_expected_state(monkeypatch):
    from types import SimpleNamespace
    from BaserowAPI import BaserowRequests
    monkeypatch.setitem(BaserowRequests.config, 'task_token', 'write')
    patched = []
    row = {'Image.ID': 'm_001-000', 'Task': {'value': 'MotionCorr'}}
    fake = SimpleNamespace(
        get=lambda url, **kw: SimpleNamespace(json=lambda: row, raise_for_status=lambda: None),
        patch=lambda url, **kw: patched.append((url, kw['json'], kw['headers']['Authorization']))
        or SimpleNamespace(raise_for_status=lambda: None))
    monkeypatch.setattr(BaserowRequests, 'requests', fake)
    assert BaserowRequests.SetTask().advance(7, 'MotionCorr', 'Segment') == 'Baserow Task of m_001-000 set to Segment'
    assert patched == [(patched[0][0], {'Task': 'Segment'}, 'Token write')] and '/490/7/?' in patched[0][0]
    row['Task'] = {'value': 'Done'}
    assert 'not changed' in BaserowRequests.SetTask().advance(7, 'MotionCorr', 'Segment')
    assert len(patched) == 1
    row['Task'] = {'value': 'Pull'}
    BaserowRequests.SetTask().advance(7, ('Segment', 'Pull'), 'Process')
    assert patched[-1][1] == {'Task': 'Process'}


def test_batchgui_hooks_find_the_session_by_prefix(monkeypatch):
    import pandas
    from JobQueue import hooks
    from BaserowAPI import BaserowRequests
    advanced = []
    rows = pandas.DataFrame([{'id': 5, 'Image.ID': 'm_001-000'}, {'id': 6, 'Image.ID': 'm_0012-000'}])
    monkeypatch.setattr(BaserowRequests, 'GetSessions', lambda **kw: type('G', (), {'get_session': lambda s, p: rows})())
    monkeypatch.setattr(BaserowRequests, 'SetTask',
                        lambda: type('S', (), {'advance': lambda s, *a: advanced.append(a) or 'ok'})())
    assert hooks.signals_pulled(['path', 'm_001', 'Auto', 'All', False, False, {}]) == 'ok'
    assert hooks.rois_processed(['path', 'm_001', '1', {}]) == 'ok'
    assert advanced == [(5, ('Segment', 'Pull'), 'Process'), (5, 'Process', 'Done')]  # not m_0012, which contains m_001
    assert 'not changed: 0 sessions' in hooks.signals_pulled(['path', 'm_002', 'Auto'])
