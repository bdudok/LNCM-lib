
from Proc2P.Analysis.LoadPolys import FrameDisplay
from Proc2P.Bruker.LoadRegistered import check_compatible_ops
from Proc2P.utils import lprint, logger
import os
from dataclasses import dataclass
from pathlib import Path
import scipy
import cv2
import numpy
from shapely.geometry import Polygon
from multiprocessing import Process


@dataclass
class SIMAConfig:
    # fields to be configurable from GUI
    iPC_G: bool = True
    PC_G: bool = True
    STICA_G: bool = True
    iPC_R: bool = True
    PC_R: bool = True
    STICA_R: bool = True
    Start: int = 0  # first frame to include.
    Stop: str | int = 'end'  # last frame to include (or anything that doesn't convert to an int to use all frames)
    Diameter: float = 20  # cell diameter (px) for PC and iPC
    MinSize: float = 100  # PC and iPC: regions smaller than this (px) are not cut further
    MaxSize: float = 200  # PC and iPC: regions larger than this (px) are always cut


def roi_detector(path, prefix, apps, config):
    '''Run autodetect on one session (in this process; it used to call the Python 3.6 SIMA env).'''
    check_compatible_ops(path, prefix)
    log = logger()
    log.set_handle(path, prefix)
    lprint(None, 'Calling autodetect with:', (path, prefix, apps, config), logger=log)
    RoiEditor(path, prefix).autodetect(approach=apps, config=config, log=log)
    return prefix


'''
The RoiEditor class in here is used by the Qt BatchGUI and ROI editor.
'''

class Worker(Process):
    __name__ = 'RoiWorker'

    def __init__(self, queue, res_queue=None, n=0):
        super(Worker, self).__init__()
        self.queue = queue
        self.res_queue = res_queue
        self.n = n

    def run(self):
        for din in iter(self.queue.get, None):
            # the whole thing goes in a try so worker is not dead on error. remove this for debugging.
            try:
                path, prefix, apps, config = din
                lprint(self, roi_detector(path, prefix, apps, config))
                if self.res_queue is not None:
                    self.res_queue.put((self.__name__ + str(self.n), prefix))
            except Exception as e:
                lprint(self, 'Autodetect failed with error:', e, )


class RoiEditor(object):
    __name__ = 'RoiEditor'

    def __init__(self, procpath, prefix):
        self.procpath = Path(procpath)
        self.img = FrameDisplay(self.procpath, prefix, tag='skip')
        self.prefix = prefix
        self.opPath = self.procpath / prefix

    def find_rois(self):
        exs = []
        for f in os.listdir(self.opPath):
            if self.prefix in f and '_saved_roi_' in f:
                if os.path.getsize(self.opPath / f) > 128:
                    exs.append(f)
        exs.sort()
        return exs

    @staticmethod
    def save_roi(roi_list, fn, image_shape, translate=(0, 0)):
        rois_chunk = 10000
        rois = numpy.zeros((rois_chunk, 3), dtype='int32')
        roi_counter = 0
        junk_roi = numpy.ones((3, 3))
        translate = numpy.array(translate)
        # convert list of polygons into arrays with each line having and index for polygon ID
        for i, poly in enumerate(roi_list):
            new_array = numpy.empty((len(poly), 3))
            new_array[:, 0] = i
            if len(poly) < 3:
                new_array = junk_roi * [i, 0, 0]
            else:
                for j, p in enumerate(poly):
                    new_array[j, 1:] = p + translate
                # check if new array is outside image region:
                assert not numpy.any(numpy.isnan(new_array))
                if image_shape is not None:
                    coords = RoiEditor.trim_coords(numpy.copy(new_array[:, 1:]), image_shape)
                    new_array[:, 1:] = coords
                # stored as integers: round, so that fractional (e.g. dilated) coordinates are not shifted up and left
                new_array[:, 1:] = numpy.round(new_array[:, 1:])
            # append the new array to container
            new_length = roi_counter + len(new_array)
            if new_length > len(rois):
                rois = numpy.append(rois, numpy.zeros((rois_chunk, rois.shape[1]), dtype='int32'), axis=0)
            rois[roi_counter:new_length, :] = new_array
            roi_counter += len(new_array)
        fn = Path(fn)
        if fn.suffix != '.npy':
            fn = fn.with_name(fn.name + '.npy')
        numpy.save(fn, rois[:roi_counter])

    @staticmethod
    def dilate_polygon(poly, buffer=1):
        big_poly = Polygon(poly).buffer(buffer)
        if big_poly.type == 'MultiPolygon':
            # weird shaped poly causes output to have holes. use chull instead
            big_poly = Polygon(poly).convex_hull.exterior.buffer(buffer)
        return big_poly.exterior.coords

    @staticmethod
    def load_roi(fn):
        polys = []
        data = numpy.load(fn)
        n = 0
        poly = []
        for j, x, y in data:
            if n == j:
                poly.append([x, y])
            else:
                polys.append(poly)
                n += 1
                poly = [[x, y]]
        polys.append(poly)
        return polys

    def get_pic(self):
        return self.img.image.show_field()

    @staticmethod
    def trim_coords(old_coords, image_shape):
        coords = numpy.maximum(1, old_coords)
        coords[:, 0] = numpy.minimum(coords[:, 0], image_shape[1] - 1)
        coords[:, 1] = numpy.minimum(coords[:, 1], image_shape[0] - 1)
        return coords

    def make_stack(self, chunk_n=100, chunk_size=50, config=None, exclude_opto=True, log=None, save_preview=True):
        '''
        Averages of chunk_size consecutive frames at chunk_n random positions (in increasing order), for ROI detection.
        Saves the SD of the averages of each channel as _avgsd_<channel>.npy (full image size, NaN at the trimmed edge),
        and, with save_preview, a preview of the max of the averages (and their kurtosis with 1 channel) as _avgmax.tif.
        :param config: optional 'Start' and 'Stop' frame
        :return: (chunk_n, rows - 2, cols - 2, n_channels) array with the dtype of the movie (1 px edge trimmed)
        '''
        config = config or {}
        prefix = self.prefix
        im = self.img.image
        n_channels = len(im.channels)
        maxint = im.imdat.bitdepth - 1
        opto_name = self.opPath / f'{prefix}_bad_frames.npy'
        if exclude_opto and os.path.exists(opto_name):
            have_opto = True
            bad_frames = numpy.load(opto_name)
            lprint(self, f'opto excluding {len(bad_frames)} frames', logger=log)
        else:
            have_opto = False
        x0, x1, y0, y1 = self.TRIM
        if 'Start' in config:
            try:
                s1 = int(config['Start'])
            except Exception:
                s1 = 0
                print(prefix, 'Start defaulting to 0, got', config['Start'])
            try:
                s2 = int(config['Stop'])
            except Exception:
                s2 = im.nframes
            span = s1, s2
        else:
            span = 0, im.nframes
        imlen = span[1] - span[0]
        chunk_n = min(chunk_n, int(imlen / chunk_size) - 2)
        lprint(self, 'Detecting', prefix, span, ', ', chunk_n, 'chunks')
        imshape = (*im.imdat.data.shape, n_channels)
        d = numpy.empty((chunk_n, imshape[1] - y1 - y0, imshape[2] - x1 - x0, n_channels),
                        dtype=im.imdat.data.dtype)
        chlist = numpy.sort(numpy.random.choice(int(imlen / chunk_size) - 2, chunk_n, replace=False))
        for chunk, frame in enumerate(chlist):
            chunkslice = slice(span[0] + frame * chunk_size, span[0] + (frame + 1) * chunk_size)
            # select frames. exclude opto frames if any.
            if have_opto:
                chunkslice = [i for i in range(chunkslice.start, chunkslice.stop) if i not in bad_frames]
            for chi, chn in enumerate(im.channels):
                d[chunk, ..., chi] = im.imdat.get_channel(chn)[chunkslice, y0:-y1, x0:-x1].mean(axis=0)

        for chi, chn in enumerate(im.channels):
            sd = numpy.full(imshape[1:3], numpy.nan, dtype='float32')
            sd[y0:-y1, x0:-x1] = d[..., chi].std(axis=0)
            numpy.save(self.sd_file(chn), sd)
        # put noise on saturated pixels to prevent CA1PC from crashing
        saturated = numpy.where(d == maxint)
        d[saturated] = maxint - numpy.random.random(saturated[0].size) * 16
        if not save_preview:
            return d
        # save a picture of the averaged stuff in mIP
        nicepic = numpy.zeros((imshape[1], imshape[2], 3), dtype='uint8')
        lut = [2, 1, 0]
        for ch in range(n_channels):
            id = numpy.amax(d[..., ch], axis=0).astype('float')
            id -= id.min()
            id /= numpy.percentile(id, 99)
            nicepic[y0:-y1, x0:-x1, lut[ch]] = numpy.minimum(id, 1) * 255
        # add kurtosis image to blue channel
        if n_channels == 1:
            id = scipy.stats.kurtosis(d[..., 0], axis=0)
            id -= id.min()
            id /= numpy.percentile(id, 99)
            nicepic[y0:-y1, x0:-x1, lut[2]] = numpy.minimum(id, 1) * 255
        cv2.imwrite(str(self.opPath / f'{prefix}_avgmax.tif'), nicepic)
        lprint(self, prefix, 'avgmax.tif saved', logger=log)
        return d

    def sd_file(self, channel):
        return self.opPath / f'{self.prefix}_avgsd_{channel}.npy'

    def sd_images(self, log=None):
        '''SD of the averaged frames per channel name, as saved by make_stack (made now if missing).'''
        channels = self.img.image.channels
        if not all(self.sd_file(ch).exists() for ch in channels):
            self.make_stack(log=log, save_preview=False)
        return {ch: numpy.load(self.sd_file(ch)) for ch in channels}

    @staticmethod
    def ring_file(op_path, prefix, tag, color):
        '''Ring contrast of the ROIs of a set (in the order load_input_polys gives them), in channel R or G.'''
        return Path(op_path) / f'{prefix}_ringcontrast_{tag}_{color}.npy'

    @staticmethod
    def load_input_polys(fn):
        '''The ROIs of a saved set with at least 3 vertices, as (n, 2) float arrays (as the editor uses them).'''
        return [numpy.array(p, dtype=float) for p in RoiEditor.load_roi(fn) if len(p) >= 3]

    @staticmethod
    def channel_index(channels, item):
        '''Index of the channel an approach (e.g. 'iPC-R') runs on: -R is Ch1, -G is Ch2, otherwise the first.'''
        ch = 0
        if item.endswith('-R'):
            if 'Ch1' in channels:
                ch = channels.index('Ch1')
            else:
                ch = 1
        if item.endswith('-G') and 'Ch2' in channels:
            ch = channels.index('Ch2')
        return ch

    TRIM = (1, 1, 1, 1)  # x0, x1, y0, y1: edge pixels left out of the detection

    def autodetect(self, chunk_n=100, chunk_size=50, approach=('iPC', 'PC', 'IN'), config=None, exclude_opto=True,
                   log=None, stack=None):
        '''
        Detect ROIs and save each approach's set as <prefix>_saved_roi_<tag>.npy.
        :param approach: list of 'PC', 'iPC', 'STICA' (or 'IN'), each optionally with -G or -R for the channel
            PC: CA1PC on the inverted stack; iPC: CA1PC on the stack (dark nuclei); STICA: on the inverted stack.
        :param config: Diameter, MinSize, MaxSize (PC, iPC), comps, mu (STICA), Start, Stop (frames),
            Workers (processes for the normalized cuts of PC and iPC, default 8)
        :param stack: the output of make_stack, if already made
        '''
        from Proc2P.Analysis.Segmentation.ca1pc import plane_ca1pc
        from Proc2P.Analysis.Segmentation.opca import stack_opca
        from Proc2P.Analysis.Segmentation.rois import ring_contrast
        from Proc2P.Analysis.Segmentation.stica import stica

        config = config or {}
        approach = list(approach)
        im = self.img.image
        maxint = im.imdat.bitdepth - 1
        x0, x1, y0, y1 = self.TRIM
        if stack is None:
            stack = self.make_stack(chunk_n, chunk_size, config, exclude_opto, log)
        n_workers = int(config.get('Workers', 8))
        opca_cache = {}

        def get_stack(ch, inverted):
            d = stack[..., ch].astype('float64')
            return maxint - d if inverted else d

        def get_opca(ch, inverted, num_pcs):
            key = (ch, inverted, num_pcs)
            if key not in opca_cache:
                opca_cache[key] = stack_opca(get_stack(ch, inverted), num_pcs)
            return opca_cache[key]

        for item in approach:
            ch = self.channel_index(im.channels, item)
            kind = item.split('-')[0]
            # default params if not specified
            pnames = ('Diameter', 'MinSize', 'MaxSize')
            pdefs = (10, 40, 200)
            itemtag = item
            all_def = True
            for pname, pval in zip(pnames, pdefs):
                if pname not in config:
                    config[pname] = pval
                if not config[pname] == pval:
                    all_def = False
            if kind in ('PC', 'iPC'):
                if not all_def:
                    itemtag = item + '-'.join([str(config[pname]) for pname in pnames])
                lprint(self, item, 'Size setting: diam', config['Diameter'], 'min:', config['MinSize'], 'max:',
                       config['MaxSize'], logger=log)
                inverted = kind == 'PC'
                try:
                    polys = plane_ca1pc(get_stack(ch, inverted), cut_min_size=int(config['MinSize']),
                                        cut_max_size=int(config['MaxSize']), x_diameter=int(config['Diameter']),
                                        y_diameter=int(config['Diameter']), n_workers=n_workers,
                                        opca=get_opca(ch, inverted, 75))
                except AssertionError:
                    lprint(self, 'CA1PC crashed for', self.prefix, logger=log)
                    continue
                lprint(self, self.saveauto(polys, itemtag, x0, y0), logger=log)
                color = {'Ch1': 'R', 'Ch2': 'G'}.get(im.channels[ch])
                if kind == 'iPC' and color is not None:
                    # for the Ring filter of the editor
                    rois = self.load_input_polys(self.opPath / f'{self.prefix}_saved_roi_{itemtag}.npy')
                    ratios = ring_contrast(rois, numpy.load(self.sd_file(im.channels[ch])))
                    numpy.save(self.ring_file(self.opPath, self.prefix, itemtag, color), ratios)
                    lprint(self, item, 'ring contrast saved', logger=log)
            elif kind in ('IN', 'STICA'):
                # default params if not specified
                if 'comps' not in config:
                    config['comps'] = 75
                if 'mu' not in config:
                    config['mu'] = 0.1
                comps = int(config['comps'])
                polys = stica(get_stack(ch, True), mu=float(config['mu']), components=comps,
                              opca=get_opca(ch, True, comps))
                lprint(self, self.saveauto(polys, item, x0, y0, filter=50 * 50), logger=log)
            else:
                lprint(self, 'Unknown approach', item, logger=log)

    def saveauto(self, input_rois, tag, x0, y0, filter=None):
        '''Save polygons ((n, 2) x, y arrays in stack coordinates) as an ROI set, optionally only those with area < filter.'''
        fn = self.opPath / f'{self.prefix}_saved_roi_{tag}'
        nrs = []
        for poly in input_rois:
            roi = [[p[0] + x0, p[1] + y0] for p in poly]
            if filter is None:
                nrs.append(roi)
            elif len(roi) > 2 and Polygon(roi).area < filter:
                nrs.append(roi)
        RoiEditor.save_roi(nrs, fn, self.img.image.info['sz'])
        return f'{len(nrs)} ROIs saved in {fn}'


    def create_previews(self):
        return self.img.polys.create_previews()


    # preview_rgb = r.get_pic()

    # pic = cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR)
