'''Tests of the ROI detectors in Proc2P.Analysis.Segmentation on synthetic stacks of dark nuclei in bright cells.'''
import numpy
import pytest

from Proc2P.Analysis.Segmentation.ca1pc import plane_ca1pc
from Proc2P.Analysis.Segmentation.dark_nuclei import dark_nuclei
from Proc2P.Analysis.Segmentation.rois import first_polygon_coords, poly2mask
from Proc2P.Analysis.Segmentation.stica import merge_overlapping


def make_cells(shape=(100, 100), spacing=20, cell_r=8, nuc_r=4, n_frames=60, seed=0):
    '''Stack of cells on a grid in the left half: bright cytoplasm with activity, dark nucleus; noise elsewhere.'''
    rng = numpy.random.default_rng(seed)
    yy, xx = numpy.mgrid[:shape[0], :shape[1]]
    stack = 20 + rng.normal(0, 1, (n_frames,) + shape)
    centers = []
    for cy in range(spacing // 2, shape[0], spacing):
        for cx in range(spacing // 2, shape[1] // 2, spacing):
            d = numpy.hypot(yy - cy, xx - cx)
            cyto = (d <= cell_r) & (d > nuc_r)
            activity = 60 + 30 * rng.random(n_frames)
            stack[:, cyto] += activity[:, None]
            stack[:, d <= nuc_r] += 5
            centers.append((cy, cx))
    return stack, centers


def found(polys, centers, shape):
    '''Number of centers inside a detected ROI.'''
    masks = [set(poly2mask([p], shape)) for p in polys if len(p) > 2]
    pixels = set().union(*masks) if masks else set()
    return sum(numpy.ravel_multi_index(c, shape) in pixels for c in centers)


def test_mask_polygon_round_trip():
    shape = (30, 30)
    yy, xx = numpy.mgrid[:30, :30]
    disc = numpy.flatnonzero(numpy.hypot(yy - 15, xx - 12) <= 5)
    coords = first_polygon_coords(disc, shape)
    assert numpy.array_equal(poly2mask([coords], shape), disc)


def test_merge_overlapping():
    square = numpy.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], dtype=float)
    shape = (40, 40)
    out = merge_overlapping([[square], [square + 2], [square + 25]], shape)
    assert len(out) == 2


def test_dark_nuclei_finds_cells_not_noise():
    stack, centers = make_cells()
    polys = dark_nuclei(stack, diameter=16)
    assert found(polys, centers, stack.shape[1:]) >= 0.8 * len(centers)
    # nothing in the noise-only right half
    assert all(p[:, 0].min() < 55 for p in polys)


@pytest.mark.parametrize('n_workers', [2])
def test_ca1pc_parallel_same_as_serial(n_workers):
    stack, centers = make_cells()
    params = dict(cut_min_size=40, cut_max_size=200, x_diameter=16, y_diameter=16)
    serial = plane_ca1pc(stack, **params)
    parallel = plane_ca1pc(stack, n_workers=n_workers, **params)
    assert len(serial) == len(parallel)
    assert all(numpy.array_equal(a, b) for a, b in zip(serial, parallel))
    assert found(serial, centers, stack.shape[1:]) >= 0.5 * len(centers)
