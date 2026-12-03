'''Tests of the ROI detectors in Proc2P.Analysis.Segmentation on synthetic stacks of dark nuclei in bright cells.'''
import numpy
import pytest

from Proc2P.Analysis.Segmentation.ca1pc import plane_ca1pc
from Proc2P.Analysis.Segmentation.rois import first_polygon_coords, poly2mask, ring_contrast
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


def test_ring_contrast():
    '''A ROI in a bright ring has ring contrast 2; one on a flat image 1; one with no pixels NaN.'''
    yy, xx = numpy.mgrid[:60, :60]
    image = numpy.ones((60, 60))
    d = numpy.hypot(yy - 20, xx - 20)
    image[(d > 4) & (d <= 7.2)] = 2
    image[:2] = numpy.nan  # trimmed edge
    disc = numpy.flatnonzero(d <= 4)
    cell = first_polygon_coords(disc, image.shape)
    flat = cell + [25, 25]
    empty = numpy.array([[50.2, 50.2], [50.4, 50.2], [50.4, 50.4]])
    ratios = ring_contrast([cell, flat, empty], image)
    assert ratios[0] == pytest.approx(2)
    assert ratios[1] == pytest.approx(1)
    assert numpy.isnan(ratios[2])


@pytest.mark.parametrize('n_workers', [2])
def test_ca1pc_parallel_same_as_serial(n_workers):
    stack, centers = make_cells()
    params = dict(cut_min_size=40, cut_max_size=200, x_diameter=16, y_diameter=16)
    serial = plane_ca1pc(stack, **params)
    parallel = plane_ca1pc(stack, n_workers=n_workers, **params)
    assert len(serial) == len(parallel)
    assert all(numpy.array_equal(a, b) for a, b in zip(serial, parallel))
    assert found(serial, centers, stack.shape[1:]) >= 0.5 * len(centers)
