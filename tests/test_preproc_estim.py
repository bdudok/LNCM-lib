import json

import numpy
import pandas

from Proc2P.Bruker.PreProc import PreProc, is_estim

FS = 5000


def entry(**config):
    return {'Stim.Config': json.dumps(config)}


def test_is_estim_from_the_gating_setting():
    assert is_estim(entry(v='g', l='5', p='1.0', g='False'))
    assert is_estim(entry(g=False))
    assert not is_estim(entry(v='g', l='5', p='1.0', g='True'))
    assert not is_estim(entry(v='g', l='5', p='1.0'))  # older configs have no gating setting


def test_is_estim_without_config():
    assert not is_estim(None)
    for value in (None, '', numpy.nan):
        assert not is_estim({'Stim.Config': value})


def run_preproc(tmp_path, db_entry):
    '''TTL parsing and ephys conversion of a 2 s recording with two 5 ms TTLs, the second without trigger output'''
    s = PreProc(tmp_path, tmp_path, 'S', debug=True, db_entry=db_entry)
    s.dpath.mkdir()
    (s.dpath / 'v.xml').write_text(f'<V><Experiment><Rate>{FS}</Rate></Experiment></V>')
    volt = numpy.zeros((2 * FS, 5))
    for onset in (0.5, 1.5):
        volt[int(onset * FS):int((onset + 0.005) * FS), 1] = 4.8
    volt[int(0.5 * FS) + 1, 4] = 4.8
    df = pandas.DataFrame(volt, columns=[f' Input {i}' for i in range(5)])
    df.insert(0, 'Time(ms)', numpy.arange(len(df)) / FS * 1000)
    df.to_csv(s.dpath / 'v.csv', index=False)
    s.voltage_config, s.voltage_data = 'v.xml', 'v.csv'
    s.frametimes = numpy.arange(40) * 0.05
    s.n_frames, s.capture_time, s.has_opto, s.found_output = 40, 0.0323, False, []
    s.parse_TTLs()
    s.convert_ephys()
    return s, numpy.load(s.procpath / 'S_bad_frames.npy'), pandas.read_excel(s.procpath / 'S_StimFrames.xlsx')


def test_estim_keeps_events_and_masks_no_frames(tmp_path):
    s, bad_frames, stims = run_preproc(tmp_path, entry(g='False'))
    assert s.has_opto and s.opto_name == 'ElectricalStim'
    assert len(stims) == 2
    assert bad_frames.dtype.kind == 'i' and len(bad_frames) == 0  # int, so that it can be used as index
    assert s.lfp_channels == ['2', '3']
    assert len(s.ephys) == 3
    assert 'WARNING E-stim: stimulator trigger output found for 1 of 2 TTLs' in s.logstring


def test_opto_is_unchanged(tmp_path):
    s, bad_frames, stims = run_preproc(tmp_path, entry(g='True'))
    assert s.opto_name == 'ExternalDevice'
    assert len(stims) == 2
    assert len(bad_frames) == 2
    assert s.lfp_channels == ['2', '3', '4']
