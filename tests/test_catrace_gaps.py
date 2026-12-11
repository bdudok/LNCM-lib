'''Bad (opto) and outlier frames are NaN in the processed traces, and don't affect the frames around them.'''
from queue import Queue

import numpy

from Proc2P.Analysis.CaTrace import CaTrace, Worker
from Proc2P.utils import fill_gaps

FPS = 20
FRAMES = 2000
BAD = [400, 800, 1200, 1201, 1202, 1600]  # single frames and a run


def process(artifact, ol_index):
    '''processed traces of a noise trace with the value artifact added in the bad frames'''
    data = 100 + numpy.random.default_rng(0).normal(0, 2, FRAMES)
    data[BAD] += artifact
    return process_data(data, ol_index)


def process_data(data, ol_index):
    in_q, out_q = Queue(), Queue()
    in_q.put((0, data, FPS, 'poly', None, (0, 0), False, ol_index, False, False))
    in_q.put(None)
    worker = Worker.__new__(Worker)
    worker.queue, worker.res_queue, worker.verbose = in_q, out_q, False
    worker.run()
    return out_q.get()[1]


def test_bad_frames_are_nan_and_the_artifact_has_no_effect():
    res = process(1000, BAD + BAD[:1])  # a frame can be both opto and outlier
    for key in ('trace', 'rel', 'ntr', 'smtr'):
        nans = numpy.where(numpy.isnan(res[key][100:]))[0] + 100
        assert list(nans) == BAD, key
    other = process(-50, BAD)
    for key in res:
        numpy.testing.assert_array_equal(res[key], other[key])


def test_smtr_after_a_gap_is_not_pulled_to_zero():
    # a slow signal, high during a 100 frame gap: smtr continues from the level before the gap
    x = numpy.arange(FRAMES)
    signal = 100 + 50 * numpy.exp(-(x - 1000) ** 2 / (2 * 100 ** 2)) + numpy.random.default_rng(0).normal(0, 1, FRAMES)
    res = process_data(signal, list(range(950, 1050)))
    assert res['smtr'][1050] > 0.8 * res['smtr'][949]


def test_fill_gaps_keeps_the_masked_start():
    y = fill_gaps([numpy.nan, 1, numpy.nan, numpy.nan, 4, numpy.nan])
    numpy.testing.assert_array_equal(y, [numpy.nan, 1, 2, 3, 4, 4])
    assert numpy.isnan(fill_gaps([numpy.nan, numpy.nan])).all()


def test_deconvolve_has_no_event_after_a_gap():
    rel = numpy.random.default_rng(0).normal(0, 0.05, (2, FRAMES))
    rel[:, :40] = numpy.nan
    gaps = numpy.arange(100, FRAMES, 50)
    rel[:, gaps] = numpy.nan
    ca = CaTrace.__new__(CaTrace)
    ca.rel = rel
    ca.deconvolve(fs=FPS)
    assert numpy.isnan(ca.nnd[:, gaps]).all()
    assert numpy.isnan(ca.nnd).sum() == 2 * len(gaps)
    after = ca.nnd[:, gaps + 1].mean()
    assert after < 1.5 * numpy.nanmean(ca.nnd[:, 60:])
