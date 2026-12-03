'''
Conversions between ROI masks and polygons, as in SIMA (sima/ROI.py: mask2poly, poly2mask).
Masks are handled as flat pixel indices (sorted) into an image of a given shape.
'''
import numpy
import shapely
from scipy import ndimage
from shapely.geometry import Polygon
from skimage.measure import find_contours


def _crop(rows, cols, shape, margin):
    '''Bounding box of the pixels with a margin, clipped to the image. Returns (r0, r1, c0, c1).'''
    return (max(0, rows.min() - margin), min(shape[0], rows.max() + margin + 1),
            max(0, cols.min() - margin), min(shape[1], cols.max() + margin + 1))


def mask2poly(indices, shape):
    '''
    Polygons of the contours of a mask, as SIMA's mask2poly: contours at 0.5 of the mask padded by 1 pixel,
    shifted by -0.5, collinear points removed. The first polygon is the one SIMA uses for the ROI.
    :param indices: flat indices of the mask pixels
    :param shape: image shape (rows, cols)
    :return: list of shapely Polygons with x, y coordinates
    '''
    if not len(indices):
        return []
    rows, cols = numpy.unravel_index(indices, shape)
    # the contours of a mask don't depend on its position, so it is traced in a crop with a 1 pixel margin.
    r0, r1, c0, c1 = _crop(rows, cols, shape, 1)
    expanded = numpy.zeros((r1 - r0 + 2, c1 - c0 + 2))
    expanded[rows - r0 + 1, cols - c0 + 1] = 1
    verts = find_contours(expanded.T, 0.5)
    offset = numpy.array([c0 - 0.5, r0 - 0.5])
    return [Polygon(v + offset).simplify(tolerance=0) for v in verts]


def first_polygon_coords(indices, shape):
    '''x, y coordinates of the exterior of the first polygon (what RoiEditor saves for a SIMA ROI).'''
    polys = mask2poly(indices, shape)
    if not polys:
        return numpy.zeros((0, 2))
    return numpy.array(polys[0].exterior.coords)[:, :2]


def poly2mask(polygons, shape):
    '''
    Flat indices of the pixels inside any of the polygons, as SIMA's poly2mask: a pixel is included if its
    corner-shifted center point is strictly inside the polygon.
    :param polygons: list of (n, 2) arrays of x, y coordinates
    '''
    mask = numpy.zeros(shape, dtype=bool)
    for coords in polygons:
        coords = numpy.asarray(coords)[:, :2]
        poly = Polygon(coords)
        x_min, y_min, x_max, y_max = poly.bounds
        shifted = Polygon(coords - 0.5)
        xs = numpy.arange(int(x_min), numpy.ceil(x_max))
        ys = numpy.arange(int(y_min), numpy.ceil(y_max))
        if not len(xs) or not len(ys):
            continue
        xx, yy = numpy.meshgrid(xs, ys, indexing='ij')
        inside = shapely.contains_xy(shifted, xx, yy)
        x = xx[inside].astype(int)
        y = yy[inside].astype(int)
        keep = (y >= 0) & (y < shape[0]) & (x >= 0) & (x < shape[1])
        mask[y[keep], x[keep]] = True
    return numpy.flatnonzero(mask)


def circularity_ok(indices, shape, threshold=0.5):
    '''SIMA's CircularityFilter: pixel count / area of the circle with the perimeter of the first polygon.'''
    coords = first_polygon_coords(indices, shape)
    perimeter = numpy.sum(numpy.linalg.norm(numpy.diff(coords, axis=0), axis=1))
    circle_area = perimeter ** 2 / (4 * numpy.pi)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        return len(indices) / circle_area > threshold


def ring_contrast(polys, image, ring=(1, 3), surround=(5, 9)):
    '''
    Mean of the image in a ring around each ROI over its mean in a surround further out, e.g. with the SD of the
    averaged frames (RoiEditor.sd_images), > 1 for a dark nucleus in a bright cell body.
    The ring and surround are between two 4-connected dilations of the ROI mask, given as (inner, outer) pixels.
    NaN pixels (the trimmed edge of the SD image) are left out.
    :param polys: list of (n, 2) arrays of x, y coordinates
    :return: array with one ratio per ROI (NaN if the ring or the surround has no pixels)
    '''
    shape = image.shape
    struct = ndimage.generate_binary_structure(2, 1)
    out = numpy.full(len(polys), numpy.nan)
    for i, poly in enumerate(polys):
        indices = poly2mask([poly], shape)
        if not len(indices):
            continue
        rows, cols = numpy.unravel_index(indices, shape)
        r0, r1, c0, c1 = _crop(rows, cols, shape, surround[1] + 1)
        mask = numpy.zeros((r1 - r0, c1 - c0), dtype=bool)
        mask[rows - r0, cols - c0] = True
        grown = {k: ndimage.binary_dilation(mask, struct, k) if k else mask for k in (*ring, *surround)}
        crop = image[r0:r1, c0:c1]
        means = []
        for inner, outer in (ring, surround):
            values = crop[grown[outer] & ~grown[inner]]
            values = values[~numpy.isnan(values)]
            means.append(values.mean() if len(values) else numpy.nan)
        out[i] = means[0] / means[1]
    return out
