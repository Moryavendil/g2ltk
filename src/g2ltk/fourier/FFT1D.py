from typing import Optional, Literal, Union, Tuple
import numbers
import numpy as np
from scipy import signal
from scipy.signal.windows import get_window  # FFT windowing
from scipy import fft

from g2ltk import customlog
from g2ltk.arrtools import step, span, interp_roots, find_global_max
from . import floatarray1D, complexarray1D, attenuate_power, alias_argument, DEFAULT_WINDOW
from .FFTHelp import sanitize_nfft_1d, dtype_nfft, sanitize_zpf_1d, recommended_welch_overlap

# The names g2ltk.fourier imports from this module: add new public functions here and to that import
__all__ = ['detrend_dtype', 'dual1d', 'rdual1d', 'prepare_signal_for_ft1d', 'rft1d', 'ft1d',
           'ift1d', 'window_factor1d', 'psd1d', 'rpsd1d', 'welch1d', 'rwelch1d',
           'estimate_signal_frequency', 'peak_contour1d', 'peak_vicinity1d', 'power_near_peak1d',
           'estimate_phase', 'hilbert', 'monogenic1d', 'local_frequency1d',
           'synchronous_envelope_detection']

detrend_dtype = Literal['constant', False]





# Dual: changing from real space to frequency space
@alias_argument('zpf', 'zero_pad_factor')
def dual1d(arr: floatarray1D,
           nfft: dtype_nfft = None, zpf: Optional[int] = None) -> floatarray1D:
    """
    Returns the dual, i.e. change from real space to frequency space (or vice versa).

    The unit is the inverse, e.g. time (s)-> frequency (Hz).

    Parameters
    ----------
    arr : np.ndarray
        An ordered, regularly spaced array of real values
    nfft : int or 'auto', optional
        The size of the FFT, in samples of the signal: smaller than the signal, only its first nfft samples are
        transformed; larger, the signal is zero-padded to nfft. The default (None) is the length of the signal, and
        'auto' the next length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor. An alias is ``zero_pad_factor``

    Returns
    -------
    np.ndarray
        The frequencies of the Fourier transform given by ft1d, in increasing order.
    """
    fname = 'dual1d'
    customlog.log_trace(f'{fname}: Called with {arr.shape} array, nfft = {nfft}, zpf = {zpf}')

    nfft = sanitize_nfft_1d(nfft, len(arr))
    zpf = sanitize_zpf_1d(zpf)
    nfft_final = nfft * zpf

    customlog.log_debug(f'{fname}: {arr.shape[0]} -> {nfft_final} ({nfft} x {zpf})')

    return np.fft.fftshift(np.fft.fftfreq(nfft_final, step(arr)))


@alias_argument('zpf', 'zero_pad_factor')
def rdual1d(arr: floatarray1D,
            nfft: dtype_nfft = None, zpf: Optional[int] = None) -> floatarray1D:
    """
    Returns the dual, i.e. the frequencies, in a numpy.fft.rfft-compatible style.

    The unit is the inverse, e.g. time (s)-> frequency (Hz).

    Parameters
    ----------
    arr : np.ndarray
        An ordered, regularly spaced array of real values
    nfft : int or 'auto', optional
        The size of the FFT, in samples of the signal: smaller than the signal, only its first nfft samples are
        transformed; larger, the signal is zero-padded to nfft. The default (None) is the length of the signal, and
        'auto' the next length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor. An alias is ``zero_pad_factor``

    Returns
    -------
    np.ndarray
        The non-negative frequencies of the Fourier transform given by rft1d.
    """
    fname = 'rdual1d'
    customlog.log_trace(f'{fname}: Called with {arr.shape} array, nfft = {nfft}, zpf = {zpf}')

    nfft = sanitize_nfft_1d(nfft, len(arr))
    zpf = sanitize_zpf_1d(zpf)

    nfft_final = nfft * zpf
    customlog.log_debug(f'{fname}: {arr.shape[0]} -> {nfft_final} ({nfft} x {zpf})')

    return np.fft.rfftfreq(nfft_final, step(arr))


# FT: computing the Fourier Transform

def _samples_used(nfft: int, n: int) -> int:
    """
    The number of samples of a signal of n samples that a transform of size nfft uses: the first nfft ones if nfft is
    smaller than n, else all of them (zero-padded to nfft).
    """
    return min(nfft, n)


@alias_argument('zpf', 'zero_pad_factor')
def prepare_signal_for_ft1d(sig: complexarray1D,
                            window: str = DEFAULT_WINDOW, remove_mean: bool = True,
                            nfft: dtype_nfft = None, zpf: Optional[int] = None,
                            shift: Optional[int] = None,
                            axis=-1) -> complexarray1D:
    """
    Applies mean removal, windowing, padding and phase shift.

    Parameters
    ----------
    sig : np.ndarray
        The signal, along axis.
    window : str, optional
        The window applied to the signal, as named by scipy.signal.get_window ('boxcar', 'hann'...). The default is
        'boxcar' (no windowing).
    remove_mean : bool, optional
        Default is True
    nfft : int or 'auto', optional
        The size of the FFT, in samples of the signal: smaller than the signal, only its first nfft samples are
        transformed; larger, the signal is zero-padded to nfft. The default (None) is the length of the signal, and
        'auto' the next length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor: the FFT is computed over nfft * zpf points. The default is 1 (no padding). An alias is
        ``zero_pad_factor``.
    shift : int, optional
        The index of the sample taken as the origin of the phase (the signal is rolled by -shift before the transform).
        The default is 0.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The first nfft samples of the signal (all of them if nfft is larger), without their mean and windowed,
        zero-padded to nfft * zpf points along axis, and rolled.
    """
    fname = 'prepare_signal_for_ft1d'
    customlog.log_trace(f'{fname}: Called with {sig.shape} array, nfft = {nfft}, zpf = {zpf}')

    N = sig.shape[axis]
    nfft = sanitize_nfft_1d(nfft, N)
    zpf = sanitize_zpf_1d(zpf)
    nfft_final = nfft * zpf

    # The samples transformed: the first nfft ones if nfft is smaller than the signal. The mean is removed, and the
    # window applied, over them (a window over the whole signal, then cut, would not be a window)
    n_used = _samples_used(nfft, N)
    customlog.log_debug(f'{fname}: {N} -> {n_used} samples, padded to {nfft_final} ({nfft} x {zpf})')
    used = [slice(None)] * sig.ndim
    used[axis] = slice(0, n_used)
    sig_used = sig[tuple(used)]

    # Removing mean
    customlog.log_trace(f'{fname}: Mean removal: {remove_mean}')
    sig_nozero = sig_used - np.mean(sig_used, axis=axis, keepdims=True) * remove_mean

    # windowing
    target_shape = [1] * sig_nozero.ndim
    target_shape[axis] = n_used
    sig_windowed = sig_nozero * get_window(window, n_used).reshape(target_shape)

    # zero padding (at the end) to nfft * zpf
    pad_width = [(0, 0)] * sig_windowed.ndim
    pad_width[axis] = (0, nfft_final - n_used)
    sig_padded = np.pad(sig_windowed, pad_width=pad_width, mode='constant', constant_values=0)

    # second mean removal. It is unorthodox. Is it necessary? most often, not, it is useless
    # sig_padded = sig_padded - np.mean(sig_padded, keepdims=True) * remove_mean

    if shift is None: shift = 0
    customlog.log_subtrace(f'{fname}: Rolling (restoring phase) by pre_pad={pad_width[axis][0]} + shift={shift}')
    sig_rolled = np.roll(sig_padded, -pad_width[axis][0] - shift, axis=axis)

    return sig_rolled


@alias_argument('zpf', 'zero_pad_factor')
def rft1d(sig: floatarray1D, x: Optional[floatarray1D] = None,
          window: str = DEFAULT_WINDOW, remove_mean: bool = True,
          nfft: dtype_nfft = None, zpf: Optional[int] = None,
          shift: Optional[int] = None, axis: int=-1) -> complexarray1D:
    """
    Returns the 1-D Fourier transform of the input array using the given windowing.

    The unit is in amplitude/(inverse period), e.g. V -> V/Hz

    Parameters
    ----------
    sig : np.ndarray
        Real signal.
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is a spacing of 1.
    window : str, optional
        The window applied to the signal, as named by scipy.signal.get_window ('boxcar', 'hann'...). The default is
        'boxcar' (no windowing).
    remove_mean : bool, optional
        Default is True
    nfft : int or 'auto', optional
        The size of the FFT, in samples of the signal: smaller than the signal, only its first nfft samples are
        transformed; larger, the signal is zero-padded to nfft. The default (None) is the length of the signal, and
        'auto' the next length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor: the FFT is computed over nfft * zpf points. The default is 1 (no padding). An alias is
        ``zero_pad_factor``.
    shift : int, optional
        The index of the sample taken as the origin of the phase (the signal is rolled by -shift before the transform).
        The default is 0.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The Fourier transform (complex), for the frequencies given by rdual1d.
    """
    customlog.log_trace(f'rft1d: Computing 1-D FFT of array of shape {sig.shape}')

    sig_prepared = prepare_signal_for_ft1d(sig, window=window, remove_mean=remove_mean,
                                           nfft=nfft, zpf=zpf,
                                           shift=shift, axis=axis)

    sig_hat = fft.rfft(sig_prepared, norm='backward', n=sig_prepared.shape[axis], axis=axis)

    return sig_hat * step(x)


@alias_argument('zpf', 'zero_pad_factor')
def ft1d(sig: complexarray1D, x: Optional[floatarray1D] = None,
         window: str = DEFAULT_WINDOW, remove_mean: bool = True,
         nfft: dtype_nfft = None, zpf: Optional[int] = None,
         shift: Optional[int] = None, axis: int = -1) -> complexarray1D:
    """
    Returns the 1-D Fourier transform of the input array using the given windowing.

    The unit is in amplitude/(inverse period), e.g. V -> V/Hz

    Parameters
    ----------
    sig : np.ndarray
        The signal, along axis.
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is a spacing of 1.
    window : str, optional
        The window applied to the signal, as named by scipy.signal.get_window ('boxcar', 'hann'...). The default is
        'boxcar' (no windowing).
    remove_mean : bool, optional
        Default is True
    nfft : int or 'auto', optional
        The size of the FFT, in samples of the signal: smaller than the signal, only its first nfft samples are
        transformed; larger, the signal is zero-padded to nfft. The default (None) is the length of the signal, and
        'auto' the next length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor: the FFT is computed over nfft * zpf points. The default is 1 (no padding). An alias is
        ``zero_pad_factor``.
    shift : int, optional
        The index of the sample taken as the origin of the phase (the signal is rolled by -shift before the transform).
        The default is 0.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The Fourier transform (complex), for the frequencies given by dual1d.
    """
    customlog.log_trace(f'ft1d: Computing 1-D FFT of array of shape {sig.shape}')

    sig_prepared = prepare_signal_for_ft1d(sig, window=window, remove_mean=remove_mean,
                                           nfft=nfft, zpf=zpf,
                                           shift=shift, axis=axis)

    sig_hat = fft.fft(sig_prepared, norm='backward', n=sig_prepared.shape[axis], axis=axis)

    return fft.fftshift(sig_hat, axes=axis) * step(x)


def _duration(n: int, x: Optional[np.ndarray]) -> float:
    """The span of n samples of coordinates x: n * step(x), and n for x=None (a spacing of 1)."""
    return n * step(x)


def _dual_span(xdual: Optional[np.ndarray]) -> float:
    """The span of the frequencies xdual (1 / step of the coordinates), and 1 for xdual=None (a spacing of 1)."""
    return 1. if xdual is None else span(xdual)


def ift1d(sig_hat: complexarray1D, xdual: Optional[np.ndarray] = None, axis: int = -1):
    """
    Inverse Fourier transform of a 1-D signal (the inverse of ft1d).

    Parameters
    ----------
    sig_hat : np.ndarray
        The Fourier transform, as given by ft1d.
    xdual : np.ndarray, optional
        The frequencies of sig_hat (see dual1d). The default (None) is the frequencies of coordinates with a spacing
        of 1, as ft1d with x=None.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The signal (complex).
    """
    return fft.ifft(np.fft.ifftshift(sig_hat, axes=axis), norm='backward', axis=axis) * _dual_span(xdual)


# Power:

def window_factor1d(window: str, nwin: int = 16384):
    """
    Returns the factor by which the energy is multiplied when the signal is windowed.

    Parameters
    ----------
    window : str
        The window, as named by scipy.signal.get_window ('boxcar', 'hann'...). None is no window.
    nwin : int, optional
        The size over which to evaluate the window corrected factor.

    Returns
    -------
    float
    """
    if window is None:
        return 1.
    elif window == 'boxcar':
        return 1.
    elif window == 'hann':
        return 8 / 3
    else:
        return 1 / ((get_window(window, nwin) ** 2).sum() / nwin)


@alias_argument('zpf', 'zero_pad_factor')
def psd1d(sig: np.ndarray, x: Optional[np.ndarray] = None,
          window: str = DEFAULT_WINDOW, remove_mean: bool = True,
          nfft: dtype_nfft = None, zpf: Optional[int] = None,
          axis: int = -1) -> floatarray1D:
    """
    Returns the power spectral density of a 1-D signal.

    Parameters
    ----------
    sig : np.ndarray
        The signal, along axis.
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is a spacing of 1.
    window : str, optional
        The window applied to the signal, as named by scipy.signal.get_window ('boxcar', 'hann'...). The default is
        'boxcar' (no windowing).
    remove_mean : bool, optional
        Default is True
    nfft : int or 'auto', optional
        The size of the FFT, in samples of the signal: smaller than the signal, only its first nfft samples are
        transformed; larger, the signal is zero-padded to nfft. The default (None) is the length of the signal, and
        'auto' the next length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor: the FFT is computed over nfft * zpf points. The default is 1 (no padding). An alias is
        ``zero_pad_factor``.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The power spectral density, for the frequencies given by dual1d.
    """
    ### Step 1: do the dimensional Fourier transform
    # if the unit of z(t) is [V(s)], then the unit of $\hat{z}$ is [V/Hz(Hz)]
    sig_hat = ft1d(sig, x=x, window=window, remove_mean=remove_mean,
                   nfft=nfft, zpf=zpf, axis=axis)
    ### Step 2: compute the ESD (Energy Spectral Density)
    # Rigorously, this is the only thing we can really measure with discretized inputs and FFT
    # It is the total energy (i.e., during all the sampling time) of the signal at this frequency
    # It is useful in itself for time-limited signals (impulsions)
    # if the unit of z(t) is [V(s)], then the unit of $ESD(z)$ is [V^2/Hz^2(Hz)]
    # (the window and the duration are those of the samples transformed: the first nfft ones, if nfft is smaller)
    n_used = _samples_used(sanitize_nfft_1d(nfft, sig.shape[axis]), sig.shape[axis])
    esd = np.abs(sig_hat) ** 2 * window_factor1d(window, nwin=n_used)
    ### Step 3: compute the PSD (Power Spectral Density)
    # Assuming that the signal is periodic, then PSD = ESD / duration
    # Thus if the unit of z(t) is [V(s)], then the unit of PSD(z)$ is [V^2/Hz(Hz)]
    return esd / _duration(n_used, x)


@alias_argument('zpf', 'zero_pad_factor')
def rpsd1d(sig: floatarray1D, x: Optional[np.ndarray] = None,
           window: str = DEFAULT_WINDOW, remove_mean: bool = True,
           nfft: dtype_nfft = None, zpf: Optional[int] = None,
           axis: int = -1) -> floatarray1D:
    """
    Returns the power spectral density of a 1-D real signal.

    Parameters
    ----------
    sig : np.ndarray
        Real signal.
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is a spacing of 1.
    window : str, optional
        The window applied to the signal, as named by scipy.signal.get_window ('boxcar', 'hann'...). The default is
        'boxcar' (no windowing).
    remove_mean : bool, optional
        Default is True
    nfft : int or 'auto', optional
        The size of the FFT, in samples of the signal: smaller than the signal, only its first nfft samples are
        transformed; larger, the signal is zero-padded to nfft. The default (None) is the length of the signal, and
        'auto' the next length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor: the FFT is computed over nfft * zpf points. The default is 1 (no padding). An alias is
        ``zero_pad_factor``.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The power spectral density, for the frequencies given by rdual1d.
    """
    ### Step 1: do the dimensional Fourier transform
    # if the unit of z(t) is [V(s)], then the unit of $\hat{z}$ is [V/Hz(Hz)]
    sig_hat = rft1d(sig, x=x, window=window, remove_mean=remove_mean,
                    nfft=nfft, zpf=zpf, axis=axis)
    ### Step 2: compute the ESD (Energy Spectral Density)
    # Rigorously, this is the only thing we can really measure with discretized inputs and FFT
    # It is the total energy (i.e., during all the sampling time) of the signal at this frequency
    # It is useful in itself for time-limited signals (impulsions)
    # if the unit of z(t) is [V(s)], then the unit of $ESD(z)$ is [V^2/Hz^2(Hz)]
    # (the window and the duration are those of the samples transformed: the first nfft ones, if nfft is smaller)
    nfft = sanitize_nfft_1d(nfft, sig.shape[axis])
    n_used = _samples_used(nfft, sig.shape[axis])
    esd = np.abs(sig_hat) ** 2 * window_factor1d(window, nwin=n_used)
    # x 2 because of rfft which truncates the spectrum, except the 0 harmonic, and the last one (the Nyquist
    # frequency) if the length of the FFT is even. Along axis, since the signal can have several dimensions.
    zpf = sanitize_zpf_1d(zpf)
    n_doubled_end = esd.shape[axis] - (1 if (nfft * zpf) % 2 == 0 else 0)
    doubled = [slice(None)] * esd.ndim
    doubled[axis] = slice(1, n_doubled_end)
    esd[tuple(doubled)] *= 2
    ### Step 3: compute the PSD (Power Spectral Density)
    # Assuming that the signal is periodic, then PSD = ESD / duration
    # Thus if the unit of z(t) is [V(s)], then the unit of PSD(z)$ is [V^2/Hz(Hz)]
    return esd / _duration(n_used, x)


def _welch_segment_length(nfft: int, welch_factor: Union[float, int]) -> int:
    """
    The length of the segments of Welch's method (welch1d, rwelch1d): nfft / welch_factor, rounded to the nearest
    integer.

    Raises
    ------
    TypeError
        If welch_factor is not a number.
    ValueError
        If welch_factor is below 1 (the segments would be longer than nfft), or so large that the segments would have
        no sample.
    """
    if isinstance(welch_factor, bool) or not isinstance(welch_factor, numbers.Real):
        raise TypeError(f'welch_factor must be a number, not {welch_factor!r}')
    if not welch_factor >= 1:  # (also NaN)
        raise ValueError(f'welch_factor must be at least 1, not {welch_factor}: the segments that are averaged are '
                         f'nfft / welch_factor samples long, and cannot be longer than nfft ({nfft})')
    nperseg = int(np.rint(nfft / welch_factor))
    if nperseg < 1:
        raise ValueError(f'welch_factor ({welch_factor}) is too large for nfft = {nfft}: the segments that are averaged '
                         f'(nfft / welch_factor samples long) would have no sample')
    return nperseg


@alias_argument('zpf', 'zero_pad_factor')
def welch1d(sig: floatarray1D, x: Optional[np.ndarray] = None,
            welch_factor: Union[float, int] = 1,
            window: str = DEFAULT_WINDOW, remove_mean: bool = True,
            nfft: dtype_nfft = None, zpf: Optional[int] = None,
            axis: int = -1):
    """
    Computes the PSD spectrum using Welch's technique.

    welch_factor should be integer (e.g. power of 2, since sig is often a power of 2)

    Parameters
    ----------
    sig : np.ndarray
        The signal, along axis.
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is a spacing of 1.
    welch_factor : float, optional
        The ratio between nfft and the length of the segments that are averaged, at least 1: the spectrum is
        welch_factor times less resolved in frequency, and less noisy. The segments are nfft / welch_factor samples
        long, rounded to the nearest integer. The default is 1 (a single segment).
    window : str, optional
        The window applied to the signal, as named by scipy.signal.get_window ('boxcar', 'hann'...). The default is
        'boxcar' (no windowing).
    remove_mean : bool, optional
        Default is True
    nfft : int or 'auto', optional
        The size of the FFT of the segments, in samples, without zero padding: the segments are nfft / welch_factor
        samples long, and cover the whole signal. The default (None) is the length of the signal, and 'auto' the next
        length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor: the FFT is computed over nfft * zpf points. The default is 1 (no padding). An alias is
        ``zero_pad_factor``.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The power spectral density, averaged over overlapping segments of the signal.
    """
    # The same nfft as dual1d, so that dual1d(x, nfft=nfft, zpf=zpf) gives the frequencies of the PSD
    nfft = sanitize_nfft_1d(nfft, sig.shape[axis])
    zpf = sanitize_zpf_1d(zpf)
    detrend: detrend_dtype = 'constant' if remove_mean else False

    fs = 1 / step(x)
    nperseg = _welch_segment_length(nfft, welch_factor)
    noverlap: int = recommended_welch_overlap(nperseg, window)
    if nperseg <= sig.shape[axis]:
        sig_for_welch = sig
    else:
        pad_width = [(0, 0)] * sig.ndim
        pad_width[axis] = (0, nperseg - sig.shape[axis])
        sig_for_welch = np.pad(sig, pad_width=pad_width, mode='constant', constant_values=0)
    f_welch, psd_welch = signal.welch(sig_for_welch, fs=fs, window=window,
                                      nperseg=nperseg, nfft=nfft * zpf, noverlap=noverlap,
                                      return_onesided=False, scaling='density', detrend=detrend,
                                      axis=axis)
    f_welch, psd_welch = fft.fftshift(f_welch), fft.fftshift(psd_welch, axes=axis)
    return psd_welch


@alias_argument('zpf', 'zero_pad_factor')
def rwelch1d(sig: floatarray1D, x: Optional[np.ndarray] = None,
             welch_factor: float = 1.,
             window: str = DEFAULT_WINDOW, remove_mean: bool = True,
             nfft: dtype_nfft = None, zpf: Optional[int] = None,
             axis: int = -1):
    """
    Computes the PSD spectrum using Welch's technique.

    welch_factor should be integer (e.g. power of 2, since sig is often a power of 2)

    Parameters
    ----------
    sig : np.ndarray
        Real signal.
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is a spacing of 1.
    welch_factor : float, optional
        The ratio between nfft and the length of the segments that are averaged, at least 1: the spectrum is
        welch_factor times less resolved in frequency, and less noisy. The segments are nfft / welch_factor samples
        long, rounded to the nearest integer. The default is 1 (a single segment).
    window : str, optional
        The window applied to each segment, as named by scipy.signal.get_window ('boxcar', 'hann'...). The default is
        'boxcar' (no windowing).
    remove_mean : bool, optional
        Default is True
    nfft : int or 'auto', optional
        The size of the FFT of the segments, in samples, without zero padding: the segments are nfft / welch_factor
        samples long, and cover the whole signal. The default (None) is the length of the signal, and 'auto' the next
        length for which the FFT is fast.
    zpf : int, optional
        The zero padding factor: the FFT is computed over nfft * zpf points. The default is 1 (no padding). An alias is
        ``zero_pad_factor``.
    axis : int, optional
        The axis along which the transform is computed. The default is -1 (the last one).

    Returns
    -------
    np.ndarray
        The power spectral density, averaged over overlapping segments of the signal.
    """
    nfft = sanitize_nfft_1d(nfft, sig.shape[axis])
    zpf = sanitize_zpf_1d(zpf)
    detrend: detrend_dtype = 'constant' if remove_mean else False

    fs = 1 / step(x)
    nperseg = _welch_segment_length(nfft, welch_factor)
    noverlap: int = recommended_welch_overlap(nperseg, window)
    if nperseg <= sig.shape[axis]:
        sig_for_welch = sig
    else:
        pad_width = [(0, 0)] * sig.ndim
        pad_width[axis] = (0, nperseg - sig.shape[axis])
        sig_for_welch = np.pad(sig, pad_width=pad_width, mode='constant', constant_values=0)
    f_welch, psd_welch = signal.welch(sig_for_welch, fs=fs, window=window,
                                      nperseg=nperseg, noverlap=noverlap, nfft=nfft * zpf,
                                      return_onesided=True, scaling='density', detrend=detrend, axis=axis)
    return psd_welch


### QOL functions

@alias_argument('zpf', 'zero_pad_factor')
def estimate_signal_frequency(sig: floatarray1D, x: Optional[floatarray1D] = None,
                              window: str = DEFAULT_WINDOW, zpf: Optional[int] = 4,
                              bounds=None) -> float:
    """
    Estimates the frequency of a signal

    Parameters
    ----------
    sig : np.ndarray
        The real signal (1-D).
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is the indices of sig.
    window : str, optional
        The window applied to the signal, as named by scipy.signal.get_window. The default is 'boxcar' (no windowing),
        the most precise for finding a single frequency, but the most sensitive to noise.
    zpf : int, optional
        The zero padding factor. By default we use zero-padding (a factor of 4) to have a 'more precise' frequency
        measurement. An alias is ``zero_pad_factor``.
    bounds : (float, float), optional
        If given, only the frequencies strictly between bounds[0] and bounds[1] are considered.

    Returns
    -------
    float
        The frequency of the highest peak of the power spectral density, in the inverse unit of x.
    """
    if x is None:
        x = np.arange(len(sig))
    fx: floatarray1D = rdual1d(x, zpf=zpf)
    pw: floatarray1D = rpsd1d(sig, x, window=window, zpf=zpf)
    if bounds is not None:
        pw = pw[(fx > bounds[0]) & (fx < bounds[1])]
        fx = fx[(fx > bounds[0]) & (fx < bounds[1])]
    return find_global_max(pw, x=fx)


# find the edges of the peak (1D, everything is easy)
def peak_contour1d(peak_x, sig_psd: floatarray1D, peak_depth_dB: Optional[int] = 20, x: Optional[floatarray1D] = None,
                   peak_max_length: Optional[float] = None):
    """
    Returns the bounds of a peak of a PSD: where the PSD is peak_depth_dB decibels below its value at the peak.

    Parameters
    ----------
    peak_x : float
        The position of the peak, in the units of x.
    sig_psd : np.ndarray
        The power spectral density, for the frequencies x.
    peak_depth_dB : float, optional
        The depth below the top of the peak, in decibels of the PSD, which is a power: the bounds are where the PSD is
        10**(-peak_depth_dB / 10) times its value at the peak (10 dB: a tenth, 20 dB: a hundredth, 40 dB: 1e-4, see
        attenuate_power). If the peak is longer than peak_max_length there, the depth is decreased by 10 dB, down to
        10 dB. Default is 20.
    x : np.ndarray, optional
        The frequencies of sig_psd. The default (None) is the indices of sig_psd.
    peak_max_length : float, optional
        The maximum length of the peak, in the units of x. The default (None) is no maximum.

    Returns
    -------
    (float, float)
        The bounds (x_before, x_after) of the peak, each peak_x if the PSD does not go that deep on its side.
    """
    if x is None: x = np.arange(sig_psd.shape[0])

    peak_index = np.argmin((x - peak_x) ** 2)

    x1_before = peak_x
    x1_after = peak_x

    if peak_depth_dB is None or peak_depth_dB <= 0:
        raise ValueError(f'peak_contour1d: peak_depth_dB must be positive, not {peak_depth_dB}')

    min_peak_depth_dB = 10
    while True:  # the return is in the loop: peak_depth_dB decreases down to min_peak_depth_dB
        zintercept = attenuate_power(sig_psd[peak_index], peak_depth_dB)  # a PSD is a power
        x1_intercept = interp_roots(sig_psd - zintercept, x=x)
        x1_before = peak_x
        x1_after = peak_x
        if len(x1_intercept[x1_intercept < peak_x]) > 0:
            x1_before = x1_intercept[x1_intercept < peak_x].max()
        if len(x1_intercept[x1_intercept > peak_x]) > 0:
            x1_after = x1_intercept[x1_intercept > peak_x].min()

        length = x1_after - x1_before
        isnottoobig = True if (peak_max_length is None) else length < peak_max_length

        contour_is_valid = isnottoobig

        if peak_max_length is not None:
            customlog.log_trace(f'contour length: {length} | Not too big (< {peak_max_length}): {isnottoobig}')
        customlog.log_trace(f'Valid contour: {contour_is_valid}')

        # find the contour that contains the point
        if contour_is_valid or peak_depth_dB == min_peak_depth_dB:
            return x1_before, x1_after
        else:
            peak_depth_dB -= 10
            if peak_depth_dB < min_peak_depth_dB: peak_depth_dB = min_peak_depth_dB
            customlog.log_debug(f"Couldn't find any valid contour: Trying peak_depth={peak_depth_dB} dB")


def peak_vicinity1d(peak_x, sig_psd: floatarray1D, peak_depth_dB: Optional[int] = 20, x: Optional[floatarray1D] = None,
                    peak_contour: Optional[list] = None):
    """
    Returns the mask of the points of x around a peak of a PSD, between its bounds (see peak_contour1d: peak_depth_dB
    is in decibels of the PSD, 10 dB being a tenth of its value at the peak).
    """
    if x is None: x = np.arange(sig_psd.shape[0])

    if peak_contour is None:
        peak_contour = peak_contour1d(peak_x=peak_x, sig_psd=sig_psd, peak_depth_dB=peak_depth_dB, x=x)
    x1_before, x1_after = peak_contour

    customlog.log_trace(f'peak_vicinity1d: Vicinity of {(x1_before, x1_after)} (around {peak_x})')

    vicinity = (x >= x1_before) & (x <= x1_after)

    customlog.log_debug(
        f'peak_vicinity1d: Found {np.sum(vicinity)} points in zone {(x1_before, x1_after)} (around {peak_x})')

    return vicinity


def power_near_peak1d(peak_x, sig_psd: floatarray1D, peak_depth_dB: Optional[int] = 20,
                      x: Optional[floatarray1D] = None,
                      peak_vicinity: Optional[np.ndarray] = None,
                      peak_contour: Optional[list] = None):
    """
    Integrates the PSD around a given peak.

    Choose your window with care

    Parameters
    ----------
    peak_x : float
        The position of the peak, in the units of x.
    sig_psd : np.ndarray
        The power spectral density, for the frequencies x.
    peak_depth_dB : float, optional
        The depth below the top of the peak at which its bounds are taken, in decibels of the PSD: 10 dB is a tenth of
        its value at the peak, 20 dB a hundredth (see peak_contour1d). Default is 20.
    x : np.ndarray, optional
        The frequencies of sig_psd. The default (None) is the indices of sig_psd.
    peak_vicinity : np.ndarray of bool, optional
        The mask of the points of the peak (see peak_vicinity1d). Computed if not given.
    peak_contour : (float, float), optional
        The bounds (x_before, x_after) of the peak (see peak_contour1d). Computed if not given.

    Returns
    -------
    float
        The power of the peak: the integral of sig_psd over the vicinity of the peak.
    """
    customlog.log_debug(f'Measuring the power around     ({round(peak_x, 3)})')
    if peak_vicinity is None:
        peak_vicinity = peak_vicinity1d(peak_x=peak_x, sig_psd=sig_psd, peak_depth_dB=peak_depth_dB, x=x,
                                        peak_contour=peak_contour)
    # rectangular integration (the peak is narrow, and the PSD is usually looked at in log scale)
    pw = np.sum(sig_psd[peak_vicinity]) * step(x)
    customlog.log_debug(f'Power: {pw} (amplitude: {np.sqrt(pw * 2)})')
    return pw


# find the phase and amplitude of the signal

def estimate_phase(sig, x: Optional[floatarray1D] = None, frequency: Optional[float] = None) -> float:
    """
    Estimates the phase of the signal at a given frequency.

    If the frequency is unspecified, try to estimate it automatically.

    Parameters
    ----------
    sig : np.ndarray
        The real signal (1-D).
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times). The default (None) is the indices of sig.
    frequency : float, optional
        If not given, it is estimated with estimate_signal_frequency.

    Returns
    -------
    float
        The phase of the signal at this frequency, in radians, in (-pi, pi].
    """
    if x is None: x = np.arange(sig.shape[0])
    if frequency is None: frequency = estimate_signal_frequency(sig, x=x)
    return np.angle(np.sum(sig * np.exp(-1j * 2 * np.pi * frequency * x)))


def hilbert(sig: floatarray1D, symmetrize=False, remove_mean=True) -> complexarray1D:
    """
    Performs a Hilbert transform of the signal.

    This is mainly a wrapper for scipy.signal.hilbert, with optional mean removal and symmetrization.

    Parameters
    ----------
    sig : np.ndarray
        The real signal (1-D).
    symmetrize : bool, optional
        If True, the signal is mirrored (giving a 2 times longer signal) before the transform,
        to remove the discontinuity at the boundaries. This forces the phase to 0 or pi near the edges.
        Default is False.
    remove_mean : bool, optional
        Default is True

    Returns
    -------
    np.ndarray
        The analytic signal sig + i H(sig), complex.
    """
    sig = np.asarray(sig, dtype=float)  # as float, so that the mean of integer signals can be removed
    sig_prepared = np.concatenate((sig, sig[::-1])) if symmetrize else sig.copy()
    if remove_mean: sig_prepared -= sig_prepared.mean()
    return signal.hilbert(sig_prepared)[:len(sig)]


def monogenic1d(sig: floatarray1D, symmetrize: bool = False,
                remove_mean: bool = True) -> Tuple[floatarray1D, floatarray1D]:
    """
    Returns the local amplitude and local phase of a real signal, from its analytic signal (see hilbert).

    In 1-D, the monogenic signal is the analytic signal: sig = amplitude * cos(phase).
    This is the 1-D counterpart of FFT2D.monogenic2d: for an array that only varies along x,
    monogenic2d gives the same amplitude and phase, with an orientation of 0.

    Parameters
    ----------
    sig : np.ndarray
        The real signal (1-D).
    symmetrize : bool, optional
        See hilbert. Default is False.
    remove_mean : bool, optional
        Default is True

    Returns
    -------
    amplitude : np.ndarray
        ``|sig + i H(sig)|``, >= 0
    phase : np.ndarray
        ``arg(sig + i H(sig))``, in (-pi, pi]
    """
    analytic = hilbert(sig, symmetrize=symmetrize, remove_mean=remove_mean)
    return np.abs(analytic), np.angle(analytic)


def local_frequency1d(sig: floatarray1D, x: Optional[floatarray1D] = None, symmetrize: bool = False,
                      remove_mean: bool = True) -> floatarray1D:
    """
    Returns the local frequency d(phase)/dx / (2 pi) of a real signal, with phase the local phase given by monogenic1d.

    The unit is the inverse of the unit of x (cycles per unit of x, as dual1d):
    for a wave cos(2 pi f0 x + phi0), the local frequency is ``|f0|``.

    The phase is unwrapped, then differentiated with np.gradient (central differences inside,
    one-sided ones at the edges). This is exact for a wave on a regular grid, as long as the phase changes by less
    than pi between neighbours (i.e. below the Nyquist frequency).

    Where the amplitude is small, the local frequency is not meaningful (it can even be negative).

    Parameters
    ----------
    sig : np.ndarray
        The real signal (1-D).
    x : np.ndarray, optional
        Coordinates of the signal (can be irregularly spaced). If not given, the spacing is 1.
    symmetrize : bool, optional
        See hilbert. Default is False.
    remove_mean : bool, optional
        Default is True

    Returns
    -------
    np.ndarray
        The local frequency, shaped like sig
    """
    _, phase = monogenic1d(sig, symmetrize=symmetrize, remove_mean=remove_mean)
    dphase = np.gradient(np.unwrap(phase)) if x is None else np.gradient(np.unwrap(phase), x)
    return dphase / (2 * np.pi)


def synchronous_envelope_detection(sig, x: Optional[floatarray1D] = None, frequency: Optional[float] = None,
                                    phase: Optional[float] = None) -> floatarray1D:
    """
    Performs synchronous detection / coherent demodulation.

    Parameters
    ----------
    sig : np.ndarray
        The real signal (1-D).
    x : np.ndarray, optional
        The coordinates of the samples (e.g. the times), regularly spaced. The default (None) is the indices of sig.
    frequency : float, optional
        If not given, it is estimated with estimate_signal_frequency.
    phase : float, optional
        If not given, it is estimated with estimate_phase.

    Returns
    -------
    np.ndarray
        The enveloppe of the signal: the signal demodulated at this frequency and phase, then low-pass filtered.
    """
    if x is None: x = np.arange(sig.shape[0])
    if frequency is None: frequency = estimate_signal_frequency(sig, x=x)
    if phase is None: phase = estimate_phase(sig, x=x, frequency=frequency)
    fs = 1 / step(x)
    b, a = signal.butter(4, frequency * 2 / 3, btype='lowpass', analog=False, fs=fs)
    return signal.filtfilt(b, a, 2 * sig * np.cos(2 * np.pi * frequency * x + phase))
