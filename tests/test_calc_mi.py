from types import SimpleNamespace

import numpy
import pytest

from Proc2P.Analysis.ImagingSession import ImagingSession

FRAMES = 4000


def make_session():
    '''cell 0 is active at one position, cell 1 has no valid frames. The start and some single frames are NaN'''
    s = ImagingSession.__new__(ImagingSession)
    relpos = (numpy.arange(FRAMES) / 400) % 1
    ntr = numpy.random.default_rng(0).normal(0, 0.1, (2, FRAMES))
    ntr[0] += 3 * numpy.exp(-(relpos - 0.5) ** 2 / 0.01)
    ntr[0, :40] = numpy.nan
    ntr[0, 100::50] = numpy.nan
    ntr[1] = numpy.nan
    s.prefix = 'S'
    s.ca = SimpleNamespace(cells=2, frames=FRAMES, ntr=ntr)
    s.pos = SimpleNamespace(relpos=relpos, movement=numpy.ones(FRAMES, dtype='bool'))
    return s


@pytest.mark.parametrize('selection', ['movement', 'all', numpy.arange(FRAMES), numpy.ones(FRAMES, dtype='bool')],
                         ids=['movement', 'all', 'indices', 'mask'])
def test_calc_mi_with_nan_frames(selection):
    numpy.random.seed(0)
    s = make_session()
    s.calc_MI(selection=selection)
    assert s.statistical_is_placecell[0] and s.mi[0] > 2
    assert not s.statistical_is_placecell[1] and numpy.isnan(s.mi[1])
