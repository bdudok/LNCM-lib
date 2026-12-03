'''
ROI detection on a stack of averaged frames (made by RoiEditor.autodetect).

ca1pc and stica are ports of the SIMA segmentation methods (Kaifosh et al. 2014, Front Neuroinform 8:80;
https://github.com/losonczylab/sima, GPLv2 or later), so they run in the current env without the Python 3.6 SIMA env.
The algorithms and parameters are SIMA's; the code is vectorized and the normalized cut runs in parallel.
dark_nuclei is an alternative detector for dark nuclei (the iPC use of CA1PC).

Each detector takes a stack (frames, rows, cols) of one channel and returns a list of polygons:
(n, 2) arrays of x, y coordinates in pixels of the stack.
'''
