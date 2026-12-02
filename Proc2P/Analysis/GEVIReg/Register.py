import os
from matplotlib import pyplot as plt
import numpy
import json
from dataclasses import dataclass, asdict
from Proc2P.Analysis.ImagingSession import ImagingSession
from Proc2P.utils import lprint, gapless, touch_path
from PlotTools import strip_ax
from Proc2P.Bruker.LoadMovie import get_raw_movies
from Proc2P.Bruker import Bidiphase
from skimage.registration import phase_cross_correlation
from skimage import transform
from scipy import fft
from scipy.signal import bessel, sosfiltfilt
from tifffile import imwrite
from numpy.lib.format import open_memmap
from multiprocessing import Process

'''
Rigid motion correction for high frame rate (GEVI) movies
Each frame is rigid, and consecutive frames are not independent - displacements are smoothed 
Displacements are (row, col), as returned by phase_cross_correlation. skimage transforms take (x, y) = (col, row).
'''

# saved in the regconfig json. Missing in runs before the axis order fix (2026-10-09).
VERSION = 1


@dataclass
class RegConfig:
    ref_size: int = 1000  # frames
    min_ref_size: int = 500  # frames
    rolling_avg_size: float = 10  # ms
    ref_displacement_limit: float = 1  # pixel
    subpixel_precision: float = 10  # fraction of pixel
    ref_margin: float = 5  # sec
    displacement_lowpass: float = 60  # Hz
    ref_channel: str = 'Ch2' #name of reference channel. displacements estimated on it are applied to all channels
    disps_suffix: str = '_disps.npy'
    filt_disps_suffix: str = '_disps_filt.npy'
    setting_suffix: str = '_regconfig.json'
    registered_suffix: str = '_registered.npy'
    overwrite: bool = False # if False, skips the job if the registered output file exists
    verbose: bool = False # if True, prints additional info
    # no longer necessary since tiff reader speed issue is resolved
    scratch_path: str | None = None #'E:\MCC\BD' if a path is specified, saves the raw data in a npy to avoid loading the TIFF


#
# proc_path = r'D:\Shares\Data\_Processed/2P\JEDI-IPSP/'
# prefix = 'JEDI-Sncg124_2025-04-24_burst_613'
config = RegConfig()

class Worker(Process):
    __name__ = 'GeviReg-Worker'

    def __init__(self, queue, res_queue, n=0):
        super(Worker, self).__init__()
        self.queue = queue
        self.res_queue = res_queue
        self.n = n

    def run(self):
        for data in iter(self.queue.get, None):
            processed_path, prefix, config = data
            register(*data)
            self.res_queue.put((self.__name__+str(self.n), prefix))

def register(proc_path, prefix, config=None, bidiphase=None):
    '''
    :param bidiphase: offset of the odd lines (int px, Bidiphase.shift convention), corrected in the raw movie before
     registration. None: use the offset that MotionCorrect corrected (db['bidiphase_corrected'] in suite2p/plane0/db.npy),
     so the movie matches the suite2p mean image used as reference. 0 if there is no db.npy.
    '''
    debug = False
    if config is None:
        config = RegConfig()
    verbose = config.verbose
    if verbose:
        lprint(None, 'Opening input')
    # load raw movie
    use_reference = 'S2P' #if previous reg exists, we'll align the new reference to it so ROI sets can be used on both

    ref_channel = config.ref_channel
    oPath = touch_path(proc_path, prefix, 'GEVIReg')
    config.registered_suffix = f'_registered_{ref_channel}.npy'
    registered_output_handle = os.path.join(oPath, prefix + config.registered_suffix)
    if (not config.overwrite) and os.path.exists(registered_output_handle):
        lprint(None, 'Registered output found, skipping')
        return 0

    session = ImagingSession(proc_path, prefix, tag='skip')
    info = session.si

    fps = session.fps
    if fps < (config.displacement_lowpass * 2):
        lprint(None, f'FPS is {fps}, too low for filter setting {config.displacement_lowpass} Hz')
        return 0

    # the settings are saved now without a version, and again with the version when the run is complete, so an
    # interrupted run doesn't look complete but keeps its settings for the next run
    regconfig_fn = os.path.join(oPath, prefix + config.setting_suffix)
    with open(regconfig_fn, "w") as f:
        json.dump(asdict(config), f, indent=2)

    if config.scratch_path is not None:
        memmap_fns = {ch: os.path.join(config.scratch_path, f'{prefix}_raw_{ch}.npy') for ch in info['channelnames']}
        if not all(os.path.exists(fn) for fn in memmap_fns.values()):
            if verbose:
                lprint(None, 'Reading and cacheing raw movie')
            movies = get_raw_movies(info)
            for ch, fn in memmap_fns.items():
                numpy.save(fn, movies[ch])
        movies = {ch: numpy.load(fn, mmap_mode='r') for ch, fn in memmap_fns.items()}
    else:
        movies = get_raw_movies(info)

    if bidiphase is None:
        db_path = os.path.join(proc_path, prefix, 'suite2p/plane0/db.npy')
        bidiphase = numpy.load(db_path, allow_pickle=True).item().get('bidiphase_corrected', 0) if os.path.exists(db_path) else 0
    bidiphase = int(bidiphase)
    if bidiphase:
        lprint(None, f'Correcting bidiphase offset: {bidiphase}')
        for ch in movies:
            if not movies[ch].flags.writeable:
                movies[ch] = numpy.array(movies[ch])  # the cached raw movie is opened read-only
            for i in range(len(movies[ch])):
                movies[ch][i] = Bidiphase.shift(movies[ch][i], bidiphase)
    data = movies[ref_channel]
    disps_fn = os.path.join(oPath, prefix + config.disps_suffix)

    n_frames = info["n_frames"]
    height, width = data.shape[1:]

    # compute first reference.
    if verbose:
        lprint(None, 'Computing reference')
    # take frames when mouse is stationary (complete with random frames if less than min number)
    exclude_move = gapless(session.pos.speed, int(fps), threshold=1, expand=int(fps))
    if exclude_move is None:
        exclude_move = numpy.zeros(n_frames, dtype='bool')
    exclude_move = exclude_move.astype('bool')  # gapless returns floats if the speed is all zero
    bad_frames = session.ca.sync.load('opto', suppress=True)
    if bad_frames is None:
        bad_frames = []
    exclude_move[bad_frames] = True
    ref_margin = int(min(n_frames / 3, config.ref_margin * fps))
    ref_frames = numpy.where(~exclude_move[ref_margin:-ref_margin])[0] + ref_margin
    if debug:
        print(f'After exclude move and bad frames, {len(ref_frames)} ref frames of {n_frames}')
    if len(ref_frames) > config.ref_size:
        ref_frames = numpy.random.choice(ref_frames, config.ref_size, replace=False)
    elif len(ref_frames) < config.min_ref_size:
        more_frames = [x for x in numpy.arange(ref_margin, n_frames - ref_margin) if
                       ((x not in ref_frames) and (x not in bad_frames))]
        add_frames = numpy.random.choice(more_frames, min(config.ref_size - len(ref_frames), len(more_frames)),
                                         replace=False)
        ref_frames = numpy.concatenate((ref_frames, add_frames))
    if debug:
        print(f'After checking for size, {len(ref_frames)} ref frames')
    first_ref = numpy.average(data[ref_frames], axis=0).squeeze()
    norm_min = numpy.percentile(data[ref_frames], 1)
    norm_range = numpy.percentile(data[ref_frames], 99) - norm_min

    def norm_img(img, imin, irange):
        return numpy.clip((img - imin) / irange, 0, 1)

    def norm_frames(i0, i1):
        # normalized frames i0:i1, float32. The movie is normalized in windows instead of as a whole, because a
        # normalized copy of the whole movie can take more memory than the machine has.
        d = (data[i0:i1] - numpy.float32(norm_min)) / numpy.float32(norm_range)
        return numpy.clip(d, 0, 1, out=d)

    def window_avg(i0, i1):
        # snr-weighted average of the normalized frames i0:i1
        return numpy.sum(norm_frames(i0, i1) * weights[i0:i1, None, None], axis=0) / numpy.sum(weights[i0:i1])

    def displacement(avg_sample, r_fft, upsample_factor):
        # phase_cross_correlation(avg_sample, r) (fit ref to target), with the FFT of the reference computed once
        return phase_cross_correlation(fft.fftn(avg_sample), r_fft, space='fourier',
                                       upsample_factor=upsample_factor)[0]

    r = norm_img(first_ref, norm_min, norm_range)
    # expected displacement of stable frames: the offset of the reference from the raw frames
    ref_offset = numpy.zeros(2)
    lp = os.path.join(proc_path, prefix, 'suite2p/plane0/ops.npy')
    if use_reference == 'S2P' and os.path.exists(lp):
        # use previous registration result as reference, so segmentations can be reused
        ops = numpy.load(lp, allow_pickle=True).item()
        s2pr = ops['meanImg']
        norm_s2pr = norm_img(s2pr, s2pr.min(), s2pr.max() - s2pr.min())
        ref_offset = phase_cross_correlation(r, norm_s2pr, upsample_factor=10)[0]
        lprint(None, f'Offset from S2P reference: {ref_offset}')
        r = norm_s2pr  # this updates the reference for upcoming steps

    # refine reference
    snr = numpy.empty(n_frames)
    for i0 in range(0, n_frames, 1000):
        chunk = norm_frames(i0, i0 + 1000)
        snr[i0:i0 + len(chunk)] = numpy.average(chunk, axis=(1, 2)) / numpy.std(chunk, axis=(1, 2))
    snr = numpy.nan_to_num(snr)
    # frames are weighted by snr in the rolling averages. Bad (opto) frames and blank frames are left out: the PMT is
    # off during opto bursts, and the opto frames from sync can miss the edge frames of a burst.
    weights = snr.copy()
    weights[bad_frames] = 0
    weights[snr < 0.1 * numpy.median(snr)] = 0
    snr_lim = min(1, numpy.nanpercentile(snr[ref_frames], 25))
    ref_frames = [x for x in ref_frames if snr[x] > snr_lim]
    if debug:
        print(f'After exclude low snr, {len(ref_frames)} ref frames')
    avgs = numpy.zeros([len(ref_frames), *first_ref.shape])
    n_roll = round(config.rolling_avg_size / 1000 * fps)
    disps = numpy.zeros((len(ref_frames), 2))
    stable_refs = []
    r_fft = fft.fftn(r)
    for i, f in enumerate(ref_frames):
        disps[i] = displacement(window_avg(max(0, f - n_roll), min(f + n_roll, n_frames)), r_fft, 10)
        if numpy.abs(disps[i] - ref_offset).max() < config.ref_displacement_limit:
            stable_refs.append(i)
    sr_size = int(config.min_ref_size / 2)
    if debug:
        print(f'{len(stable_refs)} stable ref frames, min is {sr_size}')
    if len(stable_refs) < sr_size:
        add_sr = [x for x in range(len(ref_frames)) if x not in stable_refs]
        if debug:
            print(len(add_sr))
        stable_refs.extend(numpy.random.choice(add_sr, sr_size - len(stable_refs), replace=False))
        if debug:
            print(f'After adding, {len(stable_refs)} "stable" ref frames')
    for i in stable_refs:
        f = ref_frames[i]
        tforms = transform.SimilarityTransform(translation=disps[i][::-1])
        avgs[i] = transform.warp(data[f], tforms, order=1, preserve_range=True).astype('float')

    # update reference one last time for using with the final registration
    refined_reference = numpy.average(avgs[stable_refs], axis=0).squeeze()
    avgmax = numpy.nanpercentile(avgs[stable_refs], 95, axis=0).squeeze()  # this will be saved as a preview
    r = norm_img(refined_reference, norm_min, norm_range)

    # init the reg timeseries
    disps = numpy.empty((n_frames, 2))
    f_disp = numpy.empty(disps.shape)

    # estimate raw displacement (single frames)
    if config.overwrite or not os.path.exists(disps_fn):
        if verbose:
            lprint(None, 'Estimating displacements')
        r_fft = fft.fftn(r)
        for i in range(n_frames):
            i0 = max(0, i - n_roll)
            i1 = min(i + n_roll, n_frames)
            if not weights[i0:i1].sum():
                # no usable frame in the window (e.g. during a long burst): interpolated below
                disps[i] = numpy.nan
                continue
            disps[i] = displacement(window_avg(i0, i1), r_fft, config.subpixel_precision)
        numpy.save(disps_fn, disps)

    else:
        disps = numpy.load(disps_fn)

    # fill skipped frames from their neighbors so they can be filtered and applied
    skipped = numpy.isnan(disps[:, 0])
    if skipped.any():
        lprint(None, f'{skipped.sum()} frames without usable data, displacements interpolated')
        for j in range(2):
            disps[skipped, j] = numpy.interp(numpy.where(skipped)[0], numpy.where(~skipped)[0], disps[~skipped, j])

    # Low pass filter displacement
    nyq = 0.5 * fps
    cutoff = config.displacement_lowpass / nyq
    filter = bessel(3, cutoff, btype='lowpass', output='sos')
    for i in range(2):
        f_disp[:, i] = sosfiltfilt(filter, disps[:, i])


    # apply displacements and save output
    if verbose:
        lprint(None, 'Applying displacements')
    numpy.save(disps_fn.replace(config.disps_suffix, config.filt_disps_suffix), f_disp)

    # the reference channel is written last, so its output only exists if the other channels are complete
    for ch in sorted(movies, key=lambda x: x == ref_channel):
        reg_movie = open_memmap(os.path.join(oPath, f'{prefix}_registered_{ch}.npy'), mode='w+',
                                shape=data.shape, dtype=numpy.uint16, )
        for i, frame in enumerate(movies[ch]):
            tforms = transform.SimilarityTransform(translation=f_disp[i][::-1])
            reg_movie[i] = numpy.rint(transform.warp(frame, tforms, order=1, mode='symmetric', preserve_range=True))
        reg_movie.flush()

    if verbose:
        lprint(None, 'Saving previews')

    fig, ax = plt.subplots(2, 2, sharex=True, sharey=True)
    ca = ax[0, 0]
    strip_ax(ca)
    ca.imshow(first_ref)
    ca.set_title('First reference')

    ca = ax[0, 1]
    strip_ax(ca)
    ca.imshow(refined_reference)
    ca.set_title('Refined reference')

    ca = ax[1, 0]
    strip_ax(ca)
    ca.imshow(reg_movie[ref_frames].mean(axis=0).squeeze())
    ca.set_title('Output (ref frames)')

    # add a sample to have a general preview of registration quality

    spaced_frames = numpy.linspace(ref_margin, n_frames - ref_margin, config.ref_size).astype('int64')
    # exp_indices = sort_disp[spaced_frames]
    ca = ax[1, 1]
    strip_ax(ca)
    ca.imshow(reg_movie[spaced_frames].mean(axis=0).squeeze())
    ca.set_title('Output (sampled)')

    fig.savefig(os.path.join(oPath, prefix + '_registration_preview.png'), dpi=300)

    # save preview tif RGB
    preview_channels = {'R': None, 'G': None, 'B': None}
    sum_disp = numpy.abs(f_disp[:, 0] - f_disp[:, 0].mean())
    sum_disp += numpy.abs(f_disp[:, 1] - f_disp[:, 1].mean())
    sort_disp = numpy.argsort(sum_disp)
    pw_indices = sort_disp[int((n_frames - config.ref_size) * 0.5):int((n_frames + config.ref_size) * 0.5)]
    mean1 = reg_movie[pw_indices].mean(axis=0).squeeze()
    for pw_img, suffix in zip((mean1, avgmax), ('_GEVIRegPreview.tif', '_GEVIRegAvgMax.tif')):
        previewname = os.path.join(session.path, prefix + suffix)
        preview = numpy.zeros([*pw_img.shape, 3], dtype='uint8')
        preview_channels['G'] = pw_img / pw_img.max() * 255
        for chi, chn in enumerate('RGB'):
            x = preview_channels[chn]
            if x is not None:
                preview[..., chi] = x
        imwrite(previewname, preview)
    plt.close()

    with open(regconfig_fn, "w") as f:
        json.dump({**asdict(config), 'S2P_offset': ref_offset.tolist(), 'bidiphase': bidiphase, 'version': VERSION},
                  f, indent=2)
