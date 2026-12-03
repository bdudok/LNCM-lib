'''
Dark nuclei: ROIs of cells whose nucleus is darker than the cytoplasm around it (e.g. GECOs and GCaMPs excluded from
the nucleus), from the mean of the averaged frames. An alternative to iPC (CA1PC on the non-inverted stack).

1. The mean image is normalized to the local mean and SD (Gaussian, sigma = cell diameter), so dim and bright areas
   are treated the same.
2. Candidate nuclei are minima of the normalized image smoothed at the nucleus scale (nucleus diameter = diameter / 2).
3. A watershed from the candidates along the brightness splits the image at the cytoplasm between nuclei.
   In each basin, the nucleus is the connected part around the minimum that is darker than halfway between the
   minimum and the brightest ring around it.
4. Kept: nucleus area 0.25-2.5x of a disc of the nucleus diameter, circularity > 0.5 (as CA1PC), and a bright ring: in the
   mean image, (ring - nucleus) / (ring - dark level) >= min_contrast, with the ring 2-3 px around the nucleus and the
   dark level the 1st percentile of the image. The ring must be even (CV of its pixels above the dark level
   <= max_ring_cv; gaps between bright puncta in the neuropil have uneven rings) and not too dim (above the dark level
   by min_brightness of the 99th percentile of the image above the dark level).
'''
import numpy
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from Proc2P.Analysis.Segmentation.rois import circularity_ok, first_polygon_coords


def normalized_mean(m, diameter):
    '''Mean image minus the local mean, divided by the local SD (Gaussian with sigma = diameter).'''
    hp = m - ndimage.gaussian_filter(m, diameter)
    sd = numpy.sqrt(ndimage.gaussian_filter(hp ** 2, diameter))
    return hp / (sd + 1e-9 * sd.max())


def dark_nuclei(stack, diameter=20, min_contrast=0.25, max_ring_cv=0.35, min_brightness=0.12, return_details=False):
    '''
    :param stack: (frames, rows, cols) of one channel, or one image (rows, cols)
    :param diameter: cell diameter in pixels; the nucleus diameter is taken as half of this
    :param min_contrast: required (ring - nucleus) / (ring - dark level) in the mean image
    :param max_ring_cv: largest coefficient of variation of the ring pixels (above the dark level)
    :param min_brightness: smallest (ring - dark level) / (99th percentile - dark level)
    :return: list of (n, 2) arrays of x, y polygon coordinates
    '''
    stack = numpy.asarray(stack, dtype='float64')
    if stack.ndim == 2:
        stack = stack[None]
    shape = stack.shape[1:]
    mean_img = stack.mean(axis=0)
    dark, bright = numpy.percentile(mean_img, [1, 99])
    z = normalized_mean(mean_img, diameter)
    r = diameter / 4  # nucleus radius
    nuc_area = numpy.pi * r ** 2
    smooth = ndimage.gaussian_filter(z, 1)
    # candidates: minima of the image smoothed at the nucleus scale
    blob = ndimage.gaussian_filter(z, r / 2)
    peaks = peak_local_max(-blob, min_distance=max(2, int(round(r))), threshold_abs=None, exclude_border=int(r))
    markers = numpy.zeros(shape, dtype='int32')
    markers[peaks[:, 0], peaks[:, 1]] = numpy.arange(1, len(peaks) + 1)
    basins = watershed(smooth, markers)
    yy, xx = numpy.mgrid[-int(3 * r):int(3 * r) + 1, -int(3 * r):int(3 * r) + 1]
    dist = numpy.hypot(yy, xx)
    ring_sel = (dist > 1.5 * r) & (dist <= 2.5 * r)
    struct = ndimage.generate_binary_structure(2, 1)
    polys = []
    details = []
    for label, (py, px) in enumerate(peaks, start=1):
        # local window around the candidate
        y0, y1 = max(0, py - int(3 * r)), min(shape[0], py + int(3 * r) + 1)
        x0, x1 = max(0, px - int(3 * r)), min(shape[1], px + int(3 * r) + 1)
        win = smooth[y0:y1, x0:x1]
        basin = basins[y0:y1, x0:x1] == label
        wd = dist[y0 - py + int(3 * r):y1 - py + int(3 * r), x0 - px + int(3 * r):x1 - px + int(3 * r)]
        wring = ring_sel[y0 - py + int(3 * r):y1 - py + int(3 * r), x0 - px + int(3 * r):x1 - px + int(3 * r)]
        center = win[wd <= 1].min()
        ring_level = numpy.percentile(win[wring], 75)
        thr = (center + ring_level) / 2
        mask = basin & (win < thr) & (wd <= 2 * r)
        mask = ndimage.binary_opening(mask, struct)
        lab, n = ndimage.label(mask)
        cy, cx = py - y0, px - x0
        if not n or lab[cy, cx] == 0:
            continue
        mask = ndimage.binary_fill_holes(lab == lab[cy, cx])
        area = mask.sum()
        if not 0.25 * nuc_area <= area <= 2.5 * nuc_area:
            continue
        ring = ndimage.binary_dilation(mask, struct, iterations=3) & ~ndimage.binary_dilation(mask, struct)
        raw = mean_img[y0:y1, x0:x1]
        ring_vals = raw[ring] - dark
        ring_mean = ring_vals.mean()
        contrast = (ring_mean - (raw[mask].mean() - dark)) / ring_mean
        if not (contrast >= min_contrast and ring_vals.std() / ring_mean <= max_ring_cv
                and ring_mean >= min_brightness * (bright - dark)):
            continue
        my, mx = numpy.nonzero(mask)
        indices = numpy.ravel_multi_index((my + y0, mx + x0), shape)
        if not circularity_ok(indices, shape, 0.5):
            continue
        polys.append(first_polygon_coords(indices, shape))
        details.append((py, px, area, contrast, ring_vals.std() / ring_mean, ring_mean / (bright - dark)))
    if return_details:
        return polys, details
    return polys
