import os
import re

class AssetFinder:
    def __init__(self, path=None):
        self.suffix_list = ''
        # add separate locator for rois or handle outside
        self.contain_list = ['roi']
        self.sufdir = {}
        self.prefixes = []
        self.flist = []
        self.path = path
        if path is not None:
            self.update()

    def update(self, path=None, reverse=True):
        if path is not None:
            self.path = path
        self.prefixes = []
        self.flist = os.listdir(self.path)
        for f in self.flist:
            if os.path.isdir(f):
                if os.path.exists(os.path.join(f, f + '_SessionInfo.json')):
                    self.prefixes.append(f)
        self.prefixes.sort(reverse=reverse)

    def get_prefixes(self):
        return self.prefixes

def get_processed_tags(procpath, prefix, which_level='processed'):
    '''
    :param procpath: Parent Processed folder item['Processed.Path']
    :param prefix:
    :param which_level: 'processed' for trace, 'roi' for just roi
    :return: list of tuples (roi tag, channel) that exist
    Note: this doesn't work if ROI name includes - hyphen or _ underscore
    '''
    spath = os.path.join(procpath, prefix + '/')
    if not os.path.exists(spath):
        return -1
    flist = os.listdir(spath)
    #pattern is f'{prefix}_trace_{tag}-ch{ch}'
    if which_level == 'processed':
        dirlist = [d for d in flist if os.path.isdir(spath + d)]
        pattern = prefix + r'_trace_(\w+)-ch(.)'
        hits = []
        for d in dirlist:
            match = re.match(pattern, d)
            if match is not None:
                hits.append((match.group(1), int(match.group(2))))
        if not len(hits):
            hyphen_roi_list = ('STICA', 'PC', 'iPC', 'DN')
            ch_list = ('G', 'R')
            for roi in hyphen_roi_list:
                for ch in ch_list:
                    pattern = prefix + f'_trace_{roi}-{ch}-ch(.)'
                    for d in dirlist:
                        match = re.match(pattern, d)
                        if match is not None:
                            hits.append((f'{roi}-{ch}', int(match.group(1))))
    elif which_level == 'roi':
        hits = []
        for d in flist:
            ext = '.npy'
            pattern = '_saved_roi_'
            if d.endswith(ext) and pattern in d:
                hits.append((d.split(pattern)[1][:-len(ext)], 0))
    return hits



