from pathlib import Path
import numpy
from multiprocessing import Process
import os
import json
import pandas
import shutil
from scipy.ndimage import minimum_filter1d
from Proc2P.Bruker.SyncTools import Sync
from Proc2P.utils import lprint, gapless, outlier_indices, logger, fill_gaps
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from Proc2P.Bruker.PreProc import SessionInfo
from dataclasses import dataclass

# start of the recording masked (nan) in rel and ntr (smtr: 1 s more), and excluded from the baseline. Fast small-FOV sessions
# start up to ~10% dim and settle within ~2 s (acquisition start transient, in the whole frame and both channels).
STARTUP_S = 2

@dataclass
class ProcessConfig:
    # fields to be configurable from GUI
    polynom_baseline: bool = True
    exclude_from_frame: int = 0
    exclude_until_frame: int = 0 #if 0, will include all
    last_ROI_is_background: bool=False
    seizure_mode: bool = False
    invert_first_channel_G: bool = False
    invert_second_channel_R: bool = False


class CaTrace(object):
    __name__ = 'CaTrace'

    def __init__(self, path, prefix, verbose=False, bsltype='poly', exclude=(0, 0), peakdet=False, ch=0, invert=False,
                 tag=None, last_bg=None, ignore_saturation=False, find_immobile_baseline=False):
        '''
        :param bsltype: 'poly' for a 3-order polynom fit. 'original': sliding window minimum,
         'MonotonicMin': past minimum. Sz_mode switches to MonotonicMin. Don't use for inverted sensor (GEVI)
        :param exclude: start and stop of a frame range which will be excluded from baseline fitting
        :param peakdet: not used
        :param ch: index of channel
        :param invert: used for flipping sign for GEVI imaging. replaces the input F with Fmax-F
        :param tag: roi tag
        :param last_bg: if True, the last ROI's trace is subtracted from other ROIs' traces.
        :param ignore_saturation: sz_mode. does not exclude outlier frames.
        :param find_immobile_baseline: if true, unmixes frames to use for fitting the baseline in polynom mode
        '''
        if verbose:
            print(f'Firing called with ch={ch}, tag={tag}')
        self.peakdet = peakdet  # removed peakdet from old Firing class, this doesn't do anything.
        self.path = Path(path)
        self.prefix = prefix
        self.opPath = self.path / self.prefix
        self.is_dual = False
        self.log = logger()
        self.log.set_handle(path, prefix)
        self.last_bg = last_bg  # if True, will use the last ROI to correct for background before baseline fitting
        # parse channel
        if ch in (0, 'Ch2', 'First', 'Green'):
            ch = 0
        elif ch in (1, 'Ch1', 'Second', 'Red'):
            ch = 1
        elif ch in ('Both', 'All', 'Dual'):
            ch = 0
            self.is_dual = True
        else:
            lprint(self, 'Channel not parsed: ' + ch)
            raise ValueError('Channel not parsed: ' + ch)
        self.ch = ch
        self.tag = tag
        self.pf = self.opPath / f'{prefix}_trace_{tag}-ch{ch}'  # folder name
        self.sync = Sync(path, prefix)
        self.keys = ['bsl', 'rel', 'ntr', 'trace', 'smtr', ]
        self.verbose = verbose
        if ignore_saturation:
            bsltype = 'MonotonicMin'
        self.bsltype = bsltype
        self.exclude = exclude
        self.invert = invert
        self.ignore_saturation = ignore_saturation
        self.find_immobile_baseline = find_immobile_baseline
        if verbose:
            print(prefix, 'firing init')
        self.version_info = {}  # should contain only single strings as values
        self.pull_info = {}  # saved by pull_signals with the raw trace

    # def open_trace(self):
    #     self.open_raw(trace=numpy.load(self.pf))

    def deconvolve(self, batch=1000, tau=0.75, fs=None):
        from _Dependencies.S2P.dcnv import oasis
        X = self.rel
        if fs is None:
            fs = float(self.version_info['fps'])
        if len(X.shape) == 2:
            self.nnd = self._deconvolve_channel(X, oasis, batch_size=batch, tau=tau, fs=fs)
        elif len(X.shape) == 3:
            self.nnd = numpy.zeros(X.shape)
            for ch in range(X.shape[2]):
                self.nnd[..., ch] = self._deconvolve_channel(X[..., ch], oasis, batch_size=batch, tau=tau, fs=fs)

    @staticmethod
    def _deconvolve_channel(X, oasis, **kwargs):
        '''X: cells x frames. Masked frames (e.g. opto) are interpolated for the deconvolution, and NaN in the output'''
        # each cell's own minimum is subtracted, so a cell's nnd does not depend on the other cells
        X0 = X - numpy.nanmin(X, axis=1, keepdims=True)
        filled = numpy.array([fill_gaps(x) for x in X0])
        nnd = oasis(numpy.nan_to_num(filled), **kwargs)
        nnd[numpy.isnan(X0) & ~numpy.isnan(filled)] = numpy.nan
        return nnd

    def open_raw(self, trace=None, trunc=None):
        # init containers and pool
        if trace is not None:
            self.trace = trace
        else:
            file_name = self.opPath / f'{self.prefix}_trace_{self.tag}.npy'
            if os.path.exists(file_name):
                self.trace = numpy.load(file_name)
            else:
                lprint(self, f'Missing file: {file_name}')
                return -1
            info_name = file_name.with_suffix('.json')
            if os.path.exists(info_name):
                with open(info_name) as f:
                    self.pull_info = json.load(f)
        if len(self.trace.shape) == 3:
            # print(self.ch, self.trace.shape)
            if not self.ch < self.trace.shape[2]:
                return -1
            self.trace = self.trace[..., self.ch]
        elif self.ch > 0:
            return -1
        if trunc is not None:
            self.trace = self.trace[:, :trunc]
        self.cells, self.frames = self.trace.shape
        if not self.cells:
            lprint(self, f'Zero cells in roi: {file_name}')
            return -1
        if self.verbose:
            print(self.prefix, 'Traces loaded', str(self.cells))
        self.bsl = numpy.empty(self.trace.shape)
        self.ntr = numpy.empty(self.trace.shape)
        self.smtr = numpy.empty(self.trace.shape)
        self.rel = numpy.empty(self.trace.shape)
        self.computed_cells = 0
        try:
            self.movement = gapless(self.sync.load('speed'))
        except Exception:
            lprint(self, 'movement not found', logger=self.log)
            self.movement = numpy.zeros(self.frames, dtype=numpy.bool)
        # save outlier data points to exclude from analysis:
        # mask with bad frames
        self.ol_index = []
        bad_frames = self.sync.load('opto', suppress=True)
        if bad_frames is not None:
            lprint(self, f'{len(bad_frames)} opto frames excluded from baseline fit', logger=self.log)
            self.ol_index.extend([x for x in bad_frames if x < self.frames])
        if not self.ignore_saturation:
            # remove outliers
            self.ol_index.extend(outlier_indices(numpy.nanmean(self.trace, axis=0), thresh=12))
        self.session_info = SessionInfo(self.opPath, self.prefix)
        self.fps = self.session_info.load(must_exist=True)['framerate']

    def pack_data(self, c):
        if self.last_bg is not None:
            if self.last_bg is False:
                tr = self.trace[c]
            elif self.last_bg is True:
                tr = self.trace[c] - self.trace[-1]
            else:
                raise ValueError(f'{self.last_bg} not implemented for bg correction')
        else:
            tr = self.trace[c]
        return (c, tr, self.fps, self.bsltype, self.movement, self.exclude, self.peakdet, self.ol_index,
                self.ignore_saturation, self.find_immobile_baseline)

    def unpack_data(self, data):
        c, data = data
        if self.verbose:
            print('Saving cell ' + str(c))
        for att in self.keys:
            tr = data[att]
            if self.invert:
                # inverted sensor (GEVI): trace becomes Fmax-F, dF/F is computed from the real baseline and sign flipped
                if att == 'trace':
                    tr = numpy.nanmax(tr) - tr
                elif att in ('rel', 'ntr', 'smtr'):
                    tr = -tr
            self.__getattribute__(att)[c] = tr

        self.computed_cells += 1
        if self.computed_cells == self.cells:
            if self.verbose:
                print('All cells received')
            self.save()
            return True

    def save(self):
        if os.path.exists(self.pf):
            shutil.rmtree(self.pf)
        os.mkdir(self.pf)
        for key in self.keys:
            numpy.save(self.pf / f'{key}.npy', self.__getattribute__(key))
        self.version_info = {'v': '15', 'startup_masked_s': str(STARTUP_S),
                             'bsltype': self.bsltype, 'sz_mode': str(self.ignore_saturation),
                             'channel': str(self.ch),
                             'fps': f'{round(self.fps, 1)}',
                             'bg_corr': str(self.last_bg),
                             'invert': str(self.invert)}  # should contain only single strings as values
        # movie that the raw trace was pulled from. Missing if the trace was pulled before this was recorded.
        for key in ('movie', 'GEVIReg_version'):
            if key in self.pull_info:
                self.version_info[key] = str(self.pull_info[key])
        numpy.save(self.pf / 'info.npy', self.version_info)
        message = f'Tag: {self.tag}, Ch: {self.ch}, sz_mode: {self.ignore_saturation}, baseline: {self.bsltype}'
        lprint(self, self.prefix, self.cells, 'cells saved.', message, logger=self.log)

    # these functions are used to save additional time series shaped (c, f) in the traces folder.
    def save_custom(self, key, value):
        numpy.save(self.pf / f'{key}.npy', value)

    def get_custom(self, key):
        if not hasattr(self, key):
            fn = self.pf / f'{key}.npy'
            if os.path.exists(fn):
                self.__setattr__(key, numpy.load(fn))
            else:
                raise FileNotFoundError(f'{key} not available at {self.pf}')
        return self.__getattribute__(key)

    def load(self):
        if not os.path.exists(self.pf):
            self.pf = self.opPath / f'{self.prefix}_trace_{self.tag}'
        if not os.path.exists(self.pf):
            if self.tag is None:
                self.tag = ''
            pf_try = [self.tag + '.np', self.tag + '-ch0.np', '1' + '.np', '1' + '-ch0.np', self.tag + 'dual.np',
                      '1-dual.np']
            for x in pf_try:
                pf = self.opPath / f'{self.prefix}-{x}'
                if os.path.exists(pf):
                    self.pf = pf
                    lprint(self, 'Loading traces from', pf)
                    break
        if not os.path.exists(self.pf):
            if self.tag in ('skip', 'off', 'dummy'):
                lprint(self, 'skipped loading ca')
                return -1
            else:
                raise FileNotFoundError(f'Make sure the .np folder exists: {self.pf}\nPath is: {os.getcwd()}')
        for key in self.keys:
            fn = self.pf / f'{key}.npy'
            if os.path.exists(fn):
                self.__setattr__(key, numpy.load(fn))
            else:
                lprint(self, key, 'not available')
        self.cells, self.frames = self.trace.shape[:2]
        if len(self.trace.shape) == 3:
            self.channels = self.trace.shape[-1]
            self.is_dual = self.channels > 1
        elif len(self.trace.shape) == 2:
            self.channels = 1
        # keeping the version above for backwards compatibility with 'dual' np folders.
        # if the existing data is dual, we're good. if not, read second single and append.
        if self.channels == 1 and self.is_dual:
            second_folder = self.opPath / f'{self.prefix}_trace_{self.tag}-ch{1}'  # folder name
            found_second = False
            for key in self.keys:
                fn = second_folder / f'{key}.npy'
                if os.path.exists(fn):
                    found_second = True
                    tr1 = self.__getattribute__(key)
                    tr2 = numpy.load(fn)
                    self.__setattr__(key, numpy.dstack((tr1, tr2)))
            if not found_second:
                self.is_dual = False
        vfn = self.pf / 'info.npy'
        # load version info text into dict
        if os.path.exists(vfn):
            vtx = str(numpy.load(vfn, allow_pickle=True))
            for pair in vtx[1:-1].split(','):
                key, value = [x.strip()[1:-1] for x in pair.strip().split(':')]
                self.version_info[key] = value
            if 'bg_corr' in self.version_info:
                self.last_bg = bool(self.version_info['bg_corr'] == 'True')
        else:
            self.version_info = {'v': '<4', 'bsltype': 'original'}
        return True

    def dummy_load(self, n_frames):
        dummy_trace = numpy.zeros((1, n_frames))
        for key in self.keys:
            self.__setattr__(key, dummy_trace)
        self.cells, self.frames = 1, n_frames
        self.channels = 1
        self.is_dual = False

    def get_npc(self, components=1):
        cells = []
        for c in range(self.cells):
            if numpy.nanpercentile(self.ntr[c], 99) > 3:
                cells.append(c)
        fval = numpy.nan_to_num(self.rel[cells].transpose())
        fval = StandardScaler().fit_transform(fval)
        pca = PCA(n_components=components)
        return pca.fit_transform(fval)


class Worker(Process):
    __name__ = 'CaTrace-Worker'

    def __init__(self, queue, res_queue, verbose=False):
        super(Worker, self).__init__()
        self.queue = queue
        self.res_queue = res_queue
        self.verbose = verbose

    def run(self):
        for data in iter(self.queue.get, None):
            c, data, fps, bsltype, movement, exclude, peakdet, ol_index, ignore_saturation, find_immobile_baseline = data
            if self.verbose:
                lprint(self, 'Starting cell ' + str(c))
            t1, t2, frames = int(2.5 * fps), int(25 * fps), len(data)
            if movement is None:
                movement = numpy.zeros(frames, dtype='bool')
            bsl = numpy.empty(frames)
            rel = numpy.empty(frames)
            ntr = numpy.empty(frames)
            smtr = numpy.empty(frames)
            trim = min(20, int(frames / 50))
            data[0] = data[1:3].mean()  # modify first sample to make cells with zero value in first frame look OK.
            # mask the bad (opto) and outlier frames. Until v14, single frames got the mean of their neighbors instead
            this_is_nancell = False
            nan_samples = numpy.unique(numpy.array(ol_index, dtype='int'))
            data[nan_samples] = numpy.nan
            # smw: nanmean of data in a window of t1 frames around each frame, from cumulative sums (all nan: nan)
            ts = numpy.arange(frames)
            ti0 = numpy.maximum(0, (ts - t1 * 0.5).astype(int))
            ti1 = numpy.minimum(frames, (ts + t1 * 0.5).astype(int) + 1)
            valid = ~numpy.isnan(data)
            csum = numpy.concatenate(([0], numpy.cumsum(numpy.where(valid, data, 0))))
            ccount = numpy.concatenate(([0], numpy.cumsum(valid)))
            with numpy.errstate(invalid='ignore', divide='ignore'):
                smw = (csum[ti1] - csum[ti0]) / (ccount[ti1] - ccount[ti0])
            # skip cells that are translated to the edge and have zero trace
            if numpy.count_nonzero(numpy.isnan(smw)) > len(nan_samples):
                this_is_nancell = True
            if numpy.nanmax(smw) == 0:
                this_is_nancell = True
            if this_is_nancell and not ignore_saturation:
                ntr[:] = numpy.nan
            else:
                startup = min(int(STARTUP_S * fps), frames // 10)
                if bsltype == 'poly':
                    # instead of original sliding window minimum, use a polynom fit for baseline
                    # fit polynom (for periods outside movement
                    x = []
                    for t in numpy.arange(max(trim, startup), frames - trim):
                        if not movement[t]:
                            # exclude excluded part
                            if not exclude[0] < t <= exclude[1]:
                                x.append(t)
                    x = numpy.array(x)
                    x = x[~numpy.isnan(smw[x])]
                    y = smw[x]
                    if find_immobile_baseline:
                        #check if we have a mix of 2 values, if yes use the one that's more common in immobility
                        gX = y.reshape(-1, 1)
                        gmm2 = GaussianMixture(n_components=2, covariance_type="full", random_state=0)
                        gmm2.fit(gX)
                        gmm1 = GaussianMixture(n_components=1, covariance_type="full", random_state=0)
                        gmm1.fit(gX)
                        if gmm2.bic(gX) < gmm1.bic(gX):
                            lprint(self, f'Unmixing baseline is necessary in cell {c}', )
                            labels = gmm2.predict(gX).astype('bool')
                            immo_counts = []
                            for mi in (0, 1):
                                immo_counts.append(numpy.count_nonzero(~movement[x[labels==mi]]))
                            better_label = labels == (immo_counts[1] > immo_counts[0])
                            x = x[better_label]
                            y = y[better_label]

                    poly = numpy.polyfit(x, y, 3)
                    bsl = numpy.polyval(poly, numpy.arange(frames))
                    if numpy.any(bsl < 0):
                        lprint(self, f'Baseline flips 0 in cell {c}, running sliding minimum baseline', )
                        bsltype = 'original'
                if bsltype in ['original', 'both']:  # both not implemented
                    # the F0 method described in Jia Nat Prot 2011 paper
                    # bsl[t]: minimum of smw over the t2 frames before t (from the end of the masked start)
                    after_startup = numpy.where(numpy.isnan(smw[startup:]), numpy.inf, smw[startup:])
                    trailing_min = minimum_filter1d(after_startup, t2, mode='constant', cval=numpy.inf,
                                                    origin=(t2 - 1) // 2)  # window ends at the current frame
                    bsl[startup + 1:] = trailing_min[:-1]
                    bsl[:startup + 1] = bsl[startup + 1]
                    bsl[numpy.isinf(bsl)] = numpy.nan  # windows with only nan
                elif bsltype == 'MonotonicMin':
                    # baseline is the minimum past value of the smoothed raw trace
                    minv = numpy.nan
                    t = max(1, startup)
                    while not minv > 0:
                        if not exclude[0] < t <= exclude[1]:
                            if smw[t] > 0:
                                minv = smw[t]
                                bsl[:t + 1] = minv
                        t += 1
                    while t < frames:
                        if not exclude[0] < t <= exclude[1]:
                            if not numpy.isnan(smw[t]):
                                minv = min(minv, smw[t])
                            bsl[t] = minv
                        t += 1
                rel = (data - bsl) / bsl
                rel[nan_samples] = numpy.nan
                rel[:startup] = numpy.nan
                ntr = rel / numpy.nanstd(rel)
                # additional iteration for more accurate noise levels
                ntr = numpy.nan_to_num(rel / numpy.nanstd(rel[numpy.where(ntr < 2)]))
                ntr[:startup] = numpy.nan
                ntr[nan_samples] = numpy.nan
                # ewma. starts 1 s after the masked start, so its first values are not unsmoothed noise. Skips the nan frames
                smtr = numpy.array(pandas.DataFrame(ntr).ewm(int(fps), min_periods=int(fps)).mean()[0])
                smtr[nan_samples] = numpy.nan

            result = {'trace': data, 'bsl': bsl, 'rel': rel, 'ntr': ntr, 'smtr': smtr}
            self.res_queue.put((c, result))


if __name__ == '__main__':
    # test dual - load processed
    wdir = 'D:/Shares/Data/_Processed/2P/testing/'
    prefix = 'SncgTot4_2023-10-23_movie_000'
    tag = '1'
    a = CaTrace(wdir, prefix, verbose=True, ch='Dual', tag=tag)
    self = a
    a.load()
