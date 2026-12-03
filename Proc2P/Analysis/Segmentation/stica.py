'''
STICA segmentation as RoiEditor ran it with SIMA: sima.segment.STICA followed by SparseROIsFromMasks,
SmoothROIBoundaries and MergeOverlapping(0.5) (sima/segment/stica.py and segment.py), ported to run in the current env.

Differences from SIMA, which don't change the algorithm:
- FastICA gets a fixed random_state, so results are reproducible (SIMA's was random), and whiten='arbitrary-variance',
  which was the default of the scikit-learn versions SIMA ran with.
- Merging overlapping ROIs compares pixel index sets and skips pairs whose bounding boxes don't overlap.
'''
import numpy
from scipy import ndimage
from shapely.geometry import Polygon
from skimage.measure import approximate_polygon
from sklearn.decomposition import FastICA

from Proc2P.Analysis.Segmentation.opca import stack_opca
from Proc2P.Analysis.Segmentation.rois import first_polygon_coords, mask2poly, poly2mask


def _stica(space_pcs, time_pcs, mu, n_components, random_state):
    '''
    Spatio-temporal ICA of the PCs (SIMA's _stica). Modifies the inputs.
    :param space_pcs: (rows, cols, n)
    :param time_pcs: (frames, n)
    :return: (rows, cols, n_components)
    '''
    space_factor = mu / numpy.max(space_pcs)
    time_factor = (1 - mu) / numpy.max(time_pcs)
    for i in range(space_pcs.shape[-1]):
        space_pcs[..., i] = space_factor * (space_pcs[..., i] - numpy.nanmean(space_pcs[..., i]))
    for i in range(time_pcs.shape[1]):
        time_pcs[:, i] = time_factor * (time_pcs[:, i] - numpy.nanmean(time_pcs[:, i]))
    n_pixels = int(numpy.prod(space_pcs.shape[:-1]))
    y = numpy.concatenate((space_pcs.reshape(n_pixels, space_pcs.shape[-1]), time_pcs))
    ica = FastICA(n_components=n_components, max_iter=1500, whiten='arbitrary-variance',
                  random_state=random_state)
    st_components = numpy.real(numpy.array(ica.fit_transform(y)))
    return st_components[:n_pixels].reshape(space_pcs.shape[:-1] + (st_components.shape[-1],))


def _filter_component(roi, threshold=0.5, x_smoothing=4):
    '''
    SIMA's _FilterParallel for one sign of one component (2D). Returns the thresholded component if accepted, else
    None. Kept as in SIMA, including that only the first pass modifies the returned array, and the row index
    frame[2, 1:-1] in the neighbor sum.
    '''
    roi_cpy = numpy.array(roi)
    frame = roi_cpy
    frame[frame < 2 * numpy.std(frame)] = 0
    for _ in range(x_smoothing):
        check = frame[1:-1, :-2] + frame[1:-1, 2:] + frame[:-2, 1:-1] + frame[2, 1:-1]
        z = numpy.zeros(frame.shape)
        z[1:-1, 1:-1] = check
        frame[numpy.logical_not(z)] = 0
        blurred = ndimage.gaussian_filter(frame, sigma=1)
        frame = blurred + frame
        frame = frame / numpy.max(frame)
        frame[frame < 2 * numpy.std(frame)] = 0
    static = (numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[:-2, 1:-1])) +
              numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[2:, 1:-1])) +
              numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[1:-1, :-2])) +
              numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[1:-1, 2:])) +
              numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[2:, 2:])) +
              numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[:-2, 2:])) +
              numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[2:, :-2])) +
              numpy.sum(numpy.abs(frame[1:-1, 1:-1] - frame[:-2, :-2])))
    static = numpy.sum(static) * 2.0 / (frame.shape[0] * frame.shape[1])
    if numpy.mean(static) < threshold:
        return roi_cpy
    return None


def sparse_rois_from_masks(components, min_size=50, static_threshold=0.5, smooth_size=4):
    '''SIMA's SparseROIsFromMasks (sign_split=True). Returns a list of flat index arrays.'''
    accepted = []
    for comp in components:
        for part in (numpy.maximum(comp, 0), numpy.maximum(-comp, 0)):
            res = _filter_component(part, static_threshold, smooth_size)
            if res is not None:
                accepted.append(res)
    rois = []
    for img in accepted:
        img = numpy.array(img)
        img[numpy.where(img > 0)] = 1
        labeled, seg_count = ndimage.label(img)
        for i in range(seg_count):
            segment = numpy.flatnonzero(labeled == i + 1)
            if segment.size >= min_size:
                rois.append(segment)
    return rois


def smooth_boundaries(indices, shape, tolerance=0.5, min_verts=8):
    '''SIMA's SmoothROIBoundaries for one ROI. Returns its polygons as coordinate arrays.'''
    out = []
    for poly in mask2poly(indices, shape):
        polygon = numpy.array(poly.exterior.coords)[:, :2]
        if polygon.shape[0] > min_verts:
            smoothed = approximate_polygon(polygon, tolerance)
            if smoothed.shape[0] < min_verts:
                smoothed = polygon
        else:
            smoothed = polygon
        out.append(numpy.array(Polygon(smoothed).simplify(tolerance=0).exterior.coords)[:, :2])
    return out


def merge_overlapping(polygon_sets, shape, threshold=0.5):
    '''
    SIMA's MergeOverlapping: ROI j is merged into ROI i if their overlap is more than threshold of the smaller one,
    going through the pairs in SIMA's order.
    :param polygon_sets: list of lists of polygon coordinate arrays (one list per ROI)
    :return: list of x, y coordinate arrays (the first contour of each ROI's mask, as RoiEditor saved it)
    '''
    # SIMA first converts every ROI to a mask, so all saved polygons are contours of the masks
    masks = [poly2mask(polys, shape) for polys in polygon_sets]
    W = shape[1]

    def bbox(m):
        if not len(m):
            return None
        r, c = numpy.divmod(m, W)
        return r.min(), r.max(), c.min(), c.max()

    boxes = [bbox(m) for m in masks]
    n = len(masks)
    for i in range(n):
        for j in range(n):
            if j == i or masks[i] is None or masks[j] is None:
                continue
            bi, bj = boxes[i], boxes[j]
            if bi is None or bj is None or bi[0] > bj[1] or bj[0] > bi[1] or bi[2] > bj[3] or bj[2] > bi[3]:
                continue  # no overlap; SIMA's test (0 > threshold * smaller area) is False too
            overlap = len(numpy.intersect1d(masks[i], masks[j], assume_unique=True))
            if overlap > threshold * min(len(masks[i]), len(masks[j])):
                masks[i] = numpy.union1d(masks[i], masks[j])
                boxes[i] = bbox(masks[i])
                masks[j] = None
    return [first_polygon_coords(m, shape) for m in masks if m is not None]


def stica(stack, mu=0.01, components=75, opca=None, random_state=0):
    '''
    STICA with SIMA's post-processing as run by RoiEditor.
    :param stack: (frames, rows, cols) of one channel
    :param components: number of PCs (and ICA components)
    :param opca: result of stack_opca(stack, components), if already computed
    :return: list of (n, 2) arrays of x, y polygon coordinates
    '''
    stack = numpy.asarray(stack, dtype='float64')
    shape = stack.shape[1:]
    if opca is None:
        opca = stack_opca(stack, components)
    _, space_pcs, time_pcs = opca
    space_pcs = numpy.real(space_pcs).copy()
    time_pcs = numpy.array(time_pcs, dtype='float64')
    st_components = _stica(space_pcs, time_pcs, mu, space_pcs.shape[-1], random_state)
    rois = sparse_rois_from_masks([st_components[..., i] for i in range(st_components.shape[-1])])
    polygon_sets = [smooth_boundaries(r, shape) for r in rois]
    return merge_overlapping(polygon_sets, shape)
