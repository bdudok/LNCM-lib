'''
Offset principal component analysis, ported from SIMA (sima/segment/oPCA.py), with the stack held in memory.
'''
import warnings

import numpy
from scipy.linalg import eig, eigh
from scipy.sparse.linalg import eigs, eigsh


def _method_1(data, num_pcs=None):
    '''OPCA when num_observations > num_dimensions.'''
    data = numpy.nan_to_num(data - numpy.nanmean(data, axis=0))
    T = data.shape[0]
    corr_offset = numpy.dot(data[1:].T, data[:-1])
    corr_offset += corr_offset.T
    if num_pcs is None:
        eivals, eivects = eigh(corr_offset)
    else:
        eivals, eivects = eigsh(corr_offset, num_pcs, which='LA')
    eivals = numpy.real(eivals)
    eivects = numpy.real(eivects)
    idx = numpy.argsort(-eivals)
    eivals = eivals[idx] / (2. * (T - 1))
    eivects = eivects[:, idx]
    return eivals, eivects, numpy.dot(data, eivects)


def _method_2(data, num_pcs=None):
    '''OPCA when num_observations <= num_dimensions.'''
    data = numpy.nan_to_num(data - numpy.nanmean(data, axis=0))
    T = data.shape[0]
    tmp = numpy.dot(data, data.T)
    corr_offset = numpy.zeros(tmp.shape)
    corr_offset[1:] = tmp[:-1]
    corr_offset[:-1] += tmp[1:]
    if num_pcs is None:
        eivals, eivects = eig(corr_offset)
    else:
        eivals, eivects = eigs(corr_offset, num_pcs, which='LR')
    eivals = numpy.real(eivals)
    eivects = numpy.real(eivects)
    idx = numpy.argsort(-eivals)
    eivals = eivals[idx] / (2. * (T - 1))
    eivects = eivects[:, idx]
    transformed_eivects = numpy.dot(data.T, eivects)
    transformed_eivects /= numpy.linalg.norm(transformed_eivects, axis=0)
    return eivals, transformed_eivects, numpy.dot(data, transformed_eivects)


def offset_pca(data, num_pcs=None):
    '''
    :param data: (num_observations, num_dimensions)
    :return: offset variances, OPCs (num_dimensions, num_pcs), signals (num_observations, num_pcs)
    '''
    if data.shape[0] > data.shape[1]:
        return _method_1(data, num_pcs)
    return _method_2(data, num_pcs)


def _z_update(U, data):
    '''One step of EM OPCA (SIMA's Cython _Z_update): 0.5 * sum_t (U x_t x_t+1' + U x_t+1 x_t').'''
    UX = numpy.dot(data, U.T)
    return 0.5 * (numpy.dot(UX[:-1].T, data[1:]) + numpy.dot(UX[1:].T, data[:-1]))


def em_offset_pca(data, num_pcs, tolerance=0.01, max_iter=1000):
    '''Leading OPCs with the EM algorithm (Roweis 1998), as SIMA's EM_oPCA.'''
    # SIMA initializes with the first 2 * num_pcs frames; with fewer frames, it uses all but the last one.
    n_init = 2 * num_pcs if len(data) > 2 * num_pcs else len(data) - 1
    U = offset_pca(data[:n_init])[1].T[:num_pcs]
    U = numpy.linalg.qr(U.T)[0].T
    iter_count = 0
    eivals_old = numpy.zeros(num_pcs)
    while True:
        iter_count += 1
        if iter_count > max_iter:
            warnings.warn('max_iter reached by em_offset_pca')
            break
        Z = _z_update(U, data)
        eivals = numpy.diag(numpy.dot(Z, U.T))
        order = numpy.argsort(abs(eivals))[::-1]
        error = numpy.sum(abs(eivals - eivals_old)) / numpy.sum(abs(eivals))
        eivals_old = eivals[order]
        U = numpy.linalg.qr(Z[order].T)[0].T
        if error < tolerance:
            break
    eivals, eivects, coeffs = offset_pca(numpy.dot(data, U.T))
    eivects = numpy.dot(U.T, eivects)
    return eivals, eivects, coeffs


def stack_opca(stack, num_pcs=75):
    '''
    OPCA of a stack, as SIMA's dataset_opca.
    :param stack: (frames, rows, cols)
    :return: oPC_vars (num_pcs), oPCs (rows, cols, num_pcs), oPC_signals (frames, num_pcs)
    '''
    n_frames = stack.shape[0]
    shape = stack.shape[1:]
    num_pcs = min(num_pcs, n_frames - 1, int(numpy.prod(shape)))
    data = stack.reshape(n_frames, -1).astype('float64')
    data = numpy.nan_to_num(data - data.mean(axis=0))
    oPC_vars, oPCs, oPC_signals = em_offset_pca(data, num_pcs)
    return oPC_vars, oPCs.reshape(shape + (-1,)), oPC_signals
