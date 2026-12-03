'''
CA1PC segmentation (SIMA's PlaneCA1PC; sima/segment/ca1pc.py and normcut.py), ported to run in the current env.

Same algorithm and parameters as SIMA:
1. Affinity between pixels within 2 px, from the offset-PCA correlation of their time series, their distance, and the
   brightest pixel of the processed mean image (CLAHE + unsharp mask) on the line between them.
2. Iterative normalized cuts (Shi & Malik 2000) until regions are smaller than cut_min_size, or the cut cost is above
   cut_max_pen and the region is smaller than cut_max_size.
3. In each region of at least min_cut_size pixels: pixels below the Otsu threshold of the processed image, binary
   opening and closing, each blob an ROI. ROIs smaller than min_roi_size or with circularity < 0.5 are dropped.
So it finds dark patches surrounded by brighter pixels (nuclei in the averaged frames for iPC; in PC, the stack is
inverted first).

Differences from SIMA, which don't change the algorithm:
- The affinity matrix is computed with numpy instead of Python loops over pixel pairs.
- Each cut works in the bounding box of its region instead of the full image (watershed, labeling, morphology).
- The shift-invert eigen solve uses a symmetric fill-reducing ordering (MMD_AT_PLUS_A), and more Lanczos vectors
  for large regions: the eigenvectors are the same to machine precision, with about half the time.
- The ARPACK start vector is seeded, so results are reproducible (SIMA's was random).
- With n_workers > 1, regions are cut in parallel processes. The ROIs and their order are the same as serial.
'''
import multiprocessing
import queue
import sys
from contextlib import contextmanager

import cv2
import numpy
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from skimage.filters import threshold_otsu

from Proc2P.Analysis.Segmentation.opca import stack_opca
from Proc2P.Analysis.Segmentation.rois import _crop, circularity_ok, first_polygon_coords

MAX_DIST = (2, 2)
SPATIAL_DECAY = (2, 2)
SUBTREE_SIZE = 5000  # parallel mode: regions up to this many pixels are cut to the end in one task
LARGE_REGION = 10000  # regions of at least this many pixels use more Lanczos vectors (same result, fewer solves)
LARGE_NCV = 160


def _to8bit(array):
    return (255. * array / numpy.nanmax(array)).astype('uint8')


def processed_image(mean_img, x_diameter, y_diameter):
    '''CLAHE then unsharp mask of the mean image (SIMA's _processed_image_ca1pc). Returns uint8.'''
    clahe = cv2.createCLAHE(clipLimit=20, tileGridSize=(int(mean_img.shape[1] // float(x_diameter)),
                                                       int(mean_img.shape[0] // float(y_diameter))))
    im = _to8bit(clahe.apply(_to8bit(mean_img)))
    mask_weight = 0.5
    return cv2.addWeighted(im, 1 + mask_weight, cv2.GaussianBlur(im, (0, 0), x_diameter, y_diameter),
                           -mask_weight, 0)


def _offsets():
    '''Neighbor offsets (dy, dx) of the affinity matrix, as in SIMA's BasicAffinityMatrix.'''
    out = []
    for dx in range(MAX_DIST[1] + 1):
        yrange = range(1, MAX_DIST[0] + 1) if dx == 0 else range(-MAX_DIST[0], MAX_DIST[0] + 1)
        for dy in yrange:
            out.append((dy, dx))
    return out


def _line_samples(dy, dx):
    '''
    Pixels (relative to the first pixel) whose maximum AffinityMatrixCA1PC._weight takes on the line between two
    pixels. SIMA's loop, run at y0 = 10; the result is the same at any y0 (the sampled rows are y0 + constant).
    '''
    y0 = 10
    samples = set()
    for xt in range(dx + 1):
        if dx != 0:
            ya = y0 + 0.5 + max(0., xt - 0.5) * float(dy) / float(dx)
            yb = y0 + 0.5 + min(xt + 0.5, dx) * float(dy) / float(dx)
        else:
            ya = y0
            yb = y0 + dy
        for yt in range(int(min(ya, yb)), int(max(ya, yb)) + 1):
            samples.add((yt - y0, xt))
    return sorted(samples)


def affinity_matrix(oPC_vars, oPCs, proc_im):
    '''
    SIMA's AffinityMatrixCA1PC.calculate, vectorized.
    :param oPCs: (rows, cols, n) spatial offset PCs
    :param proc_im: processed mean image (processed_image)
    :return: symmetric csr matrix (pixels x pixels)
    '''
    shape = proc_im.shape
    H, W = shape
    weights = numpy.sqrt(numpy.maximum(0, oPC_vars))
    vects = oPCs * weights
    with numpy.errstate(divide='ignore', invalid='ignore'):
        D = vects / numpy.sqrt((vects ** 2).sum(axis=-1))[..., None]
    std = numpy.std(proc_im)
    time_avg = numpy.minimum(proc_im, 2 * std)
    dm = time_avg.max() - time_avg.min()
    time_avg = numpy.maximum(time_avg, -2 * std)
    idx = numpy.arange(H * W).reshape(shape)
    rows, cols, vals = [], [], []
    for dy, dx in _offsets():
        # first pixels (y, x) of the valid pairs: x + dx < W, 0 <= y + dy < H
        y0, y1 = max(0, -dy), H - max(0, dy)
        x1 = W - dx
        corr = numpy.sum(D[y0:y1, :x1] * D[y0 + dy:y1 + dy, dx:x1 + dx], axis=-1)
        m = numpy.full((y1 - y0, x1), -numpy.inf)
        for ry, rx in _line_samples(dy, dx):
            m = numpy.maximum(m, time_avg[y0 + ry:y1 + ry, rx:x1 + rx])
        w = (numpy.exp(9. * corr) * numpy.exp(-0.5 * ((float(dx) / SPATIAL_DECAY[1]) ** 2 +
                                                      (float(dy) / SPATIAL_DECAY[0]) ** 2))
             * numpy.exp(-3. * m / dm))
        assert numpy.all(numpy.isfinite(w))
        a = idx[y0:y1, :x1].ravel()
        b = idx[y0 + dy:y1 + dy, dx:x1 + dx].ravel()
        rows += [a, b]
        cols += [b, a]
        vals += [w.ravel(), w.ravel()]
    return sparse.csr_matrix((numpy.concatenate(vals), (numpy.concatenate(rows), numpy.concatenate(cols))),
                             shape=(H * W, H * W), dtype=float)


def _region(sub, indices):
    '''Drop nodes with degree 0, as SIMA's CutRegion. Returns (affinity, indices).'''
    degrees = numpy.asarray(sub.sum(axis=0)).ravel()
    ix = numpy.nonzero(degrees)[0]
    if len(ix) < len(indices):
        sub = sub[ix][:, ix]
        indices = indices[ix]
    return sub, indices


def _child(sub, indices, x):
    return _region(sub[x][:, x], indices[x])


def _cut_cost(sub, cut):
    '''Normalized cut cost of a cut (bool per node).'''
    degrees = numpy.asarray(sub.sum(axis=0)).ravel()
    with numpy.errstate(divide='ignore', invalid='ignore'):
        k = degrees[cut].sum() / degrees.sum()
        b = k / (1 - k)
        y = cut - b * numpy.logical_not(cut)
        Dy = degrees * y
        yDy = numpy.dot(y, Dy)
        return (yDy - numpy.dot(y, sub.dot(y))) / yDy


def _normcut_vector(sub, indices):
    '''Second normalized cut eigenvector (SIMA's normcut_vectors(A, 1)[:, -2]).'''
    degrees = numpy.asarray(sub.sum(axis=0)).ravel()
    T = sparse.diags(numpy.sqrt(1. / degrees), 0)
    N = (T @ sub @ T).tocsc()
    n = N.shape[0]
    sigma = 1.001
    lu = splu((N - sigma * sparse.identity(n, format='csc')).tocsc(), permc_spec='MMD_AT_PLUS_A',
              options=dict(SymmetricMode=True))
    op_inv = LinearOperator((n, n), matvec=lu.solve, dtype=float)
    v0 = numpy.random.default_rng([n, int(indices[0])]).random(n)
    ncv = LARGE_NCV if n >= LARGE_REGION else None
    _, vects = eigsh(N, 2, sigma=sigma, which='LM', OPinv=op_inv, v0=v0, ncv=ncv)
    return (T @ vects)[:, -2]


def _split(sub, indices, shape):
    '''
    SIMA's CutRegion.split: split into connected components if there are several, else by normalized cut.
    :return: list of (affinity, indices) of the parts, cut cost
    '''
    rows, cols = numpy.divmod(indices, shape[1])
    # watershed, labeling and dilation give the same result in the region's bounding box with a 2 px margin
    r0, r1, c0, c1 = _crop(rows, cols, shape, 2)
    lr, lc = rows - r0, cols - c0
    crop_shape = (r1 - r0, c1 - c0)
    tmp = numpy.zeros(crop_shape)
    tmp[lr, lc] = 1
    labeled, num_features = ndimage.label(tmp)
    if num_features > 1:
        labels = labeled[lr, lc]
        return [_child(sub, indices, numpy.nonzero(labels == i)[0]) for i in range(1, num_features + 1)], 0.0

    im = _normcut_vector(sub, indices)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        im -= im.min()
        im /= im.max()
    # pixels outside the region are seeds of their own label (SIMA used uint16(-1) = 65535)
    markers = numpy.full(crop_shape, 65535, dtype='int32')
    markers[lr, lc] = 0
    low, high = im < 0.02, im > 0.98
    markers[lr[low], lc[low]] = 1
    markers[lr[high], lc[high]] = 2
    vis2 = numpy.full(crop_shape, 0.5)
    vis2[lr, lc] = im
    vis2 *= (2 ** 8 - 1)
    vis2 = cv2.cvtColor(numpy.uint8(vis2), cv2.COLOR_GRAY2BGR)
    cv2.watershed(vis2, markers)
    cut = ndimage.binary_dilation(markers == 2)[lr, lc]
    cut[high] = True
    cost = _cut_cost(sub, cut)
    for thresh in numpy.linspace(0, 1, 20)[1:-1]:
        tmp_cut = im > thresh
        tmp_cost = _cut_cost(sub, tmp_cut)
        if tmp_cost < cost:
            cost = tmp_cost
            cut = tmp_cut
    a = cut.nonzero()[0]
    b = numpy.logical_not(cut).nonzero()[0]
    return [_child(sub, indices, x) for x in (a, b) if len(x)], _cut_cost(sub, cut)


def _itercut_serial(sub, indices, shape, max_pen, min_size, max_size):
    '''SIMA's itercut, from one region. Returns the index arrays of the final regions.'''
    queue = [(sub, indices)]
    regions = []
    while len(queue):
        sub, indices = queue.pop()
        if len(indices) < min_size:
            regions.append(indices)
        else:
            cuts, penalty = _split(sub, indices, shape)
            if penalty < max_pen or len(indices) > max_size:
                queue.extend(cuts)
            else:
                regions.append(indices)
    return regions


_worker = {}


def _init_worker(A, shape, max_pen, min_size, max_size):
    _worker.update(A=A, shape=shape, args=(max_pen, min_size, max_size))


def _split_task(indices):
    A = _worker['A']
    cuts, penalty = _split(A[indices][:, indices], indices, _worker['shape'])
    return [c[1] for c in cuts], penalty


def _subtree_task(indices):
    A = _worker['A']
    return _itercut_serial(A[indices][:, indices], indices, _worker['shape'], *_worker['args'])


@contextmanager
def _workers_skip_main():
    '''
    Spawned processes import the caller's main script unless it has neither __file__ nor __spec__. The workers only
    need this module, and a script without an `if __name__ == '__main__':` guard would rerun in each worker (which
    then fails and leaves the pool waiting). So the main module's __file__ and __spec__ are hidden while the workers
    start.
    '''
    main = sys.modules['__main__']
    saved = {key: getattr(main, key) for key in ('__file__', '__spec__') if hasattr(main, key)}
    try:
        if '__file__' in saved:
            del main.__file__
        main.__spec__ = None
        yield
    finally:
        for key, value in saved.items():
            setattr(main, key, value)


def itercut(A, shape, max_pen=0.01, min_size=40, max_size=200, n_workers=1):
    '''
    Iterative normalized cuts of the image (SIMA's itercut).
    With n_workers > 1, regions are cut in parallel. The regions are returned in the order of the serial version.
    '''
    sub, indices = _region(A, numpy.arange(A.shape[0]))
    if n_workers <= 1:
        return _itercut_serial(sub, indices, shape, max_pen, min_size, max_size)
    results = queue.Queue()
    pending = [0]

    def submit(pool, node):
        if len(node['indices']) < min_size:
            node['leaves'] = [node['indices']]
            return
        task = _subtree_task if len(node['indices']) <= SUBTREE_SIZE else _split_task
        pending[0] += 1
        pool.apply_async(task, (node['indices'],), callback=lambda res: results.put((node, res, None)),
                         error_callback=lambda err: results.put((node, None, err)))

    with _workers_skip_main():
        pool = multiprocessing.get_context('spawn').Pool(n_workers, initializer=_init_worker,
                                                         initargs=(A, shape, max_pen, min_size, max_size))
    try:
        root = {'indices': indices}
        submit(pool, root)
        while pending[0]:
            node, result, error = results.get()
            pending[0] -= 1
            if error is not None:
                raise error
            if isinstance(result, list):
                node['leaves'] = result
                continue
            children, penalty = result
            if penalty < max_pen or len(node['indices']) > max_size:
                node['children'] = [{'indices': c} for c in children]
                for child in node['children']:
                    submit(pool, child)
            else:
                node['leaves'] = [node['indices']]
    finally:
        pool.terminate()
        pool.join()
    # depth-first, last child first, as the serial queue
    regions = []
    stack = [root]
    while stack:
        node = stack.pop()
        if 'leaves' in node:
            regions.extend(node['leaves'])
        else:
            stack.extend(node['children'])
    return regions


def _nucleus_blobs(indices, proc_im):
    '''
    SIMA's CA1PCNucleus for one region: pixels below the Otsu threshold, opening and closing, connected blobs.
    :return: list of flat index arrays
    '''
    shape = proc_im.shape
    vals = proc_im.flat[indices]
    try:
        indices = indices[vals < threshold_otsu(vals)]
    except ValueError:
        return []
    if not len(indices):
        return []
    rows, cols = numpy.unravel_index(indices, shape)
    # SIMA pads the image by 1 px; opening and closing are computed in a crop of the padded image (3 px margin)
    padded_shape = (shape[0] + 2, shape[1] + 2)
    r0, r1, c0, c1 = _crop(rows + 1, cols + 1, padded_shape, 3)
    mask = numpy.zeros((r1 - r0, c1 - c0))
    mask[rows + 1 - r0, cols + 1 - c0] = 1
    mask = ndimage.binary_closing(ndimage.binary_opening(mask))
    # back to image coordinates, dropping the padding rows and columns
    ir0, ic0 = max(r0, 1), max(c0, 1)
    ir1, ic1 = min(r1, shape[0] + 1), min(c1, shape[1] + 1)
    mask = mask[ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0]
    labeled, num_features = ndimage.label(mask)
    blobs = []
    for feat in range(num_features):
        br, bc = numpy.nonzero(labeled == feat + 1)
        blobs.append(numpy.ravel_multi_index((br + ir0 - 1, bc + ic0 - 1), shape))
    return blobs


def plane_ca1pc(stack, num_pcs=75, cut_max_pen=0.01, cut_min_size=40, cut_max_size=200, x_diameter=10,
                y_diameter=10, circularity_threshold=.5, min_roi_size=20, min_cut_size=30, n_workers=1, opca=None):
    '''
    SIMA's PlaneCA1PC (same parameters and defaults).
    :param stack: (frames, rows, cols) of one channel
    :param n_workers: processes for the normalized cuts
    :param opca: result of stack_opca(stack, num_pcs), if already computed
    :return: list of (n, 2) arrays of x, y polygon coordinates
    '''
    stack = numpy.asarray(stack, dtype='float64')
    shape = stack.shape[1:]
    proc_im = processed_image(stack.mean(axis=0), x_diameter, y_diameter)
    if opca is None:
        opca = stack_opca(stack, num_pcs)
    oPC_vars, oPCs, _ = opca
    A = affinity_matrix(oPC_vars, oPCs, proc_im)
    regions = itercut(A, shape, cut_max_pen, cut_min_size, cut_max_size, n_workers)
    polys = []
    for indices in regions:
        if len(indices) < max(min_cut_size, 1):
            continue
        for blob in _nucleus_blobs(indices, proc_im):
            if len(blob) >= min_roi_size and circularity_ok(blob, shape, circularity_threshold):
                polys.append(first_polygon_coords(blob, shape))
    return polys

