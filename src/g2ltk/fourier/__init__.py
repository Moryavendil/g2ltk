from typing import Optional, Union
import numpy as np

from g2ltk import customlog
from g2ltk.arrtools import argval
# Re-exported so that fourier.step, fourier.span, fourier.attenuate_power and fourier.attenuate_amplitude work (they are
# in arrtools, so that g2ltk.plotting can use them without importing g2ltk.fourier)
from g2ltk.arrtools import step, span, attenuate_power, attenuate_amplitude

# The verbosity of g2ltk can also be set from here (fourier.set_verbose('debug')): it applies to all of g2ltk
from g2ltk.customlog import set_verbose, verbosity

# The public names of g2ltk.fourier
__all__ = ['DEFAULT_WINDOW', 'dual', 'ft', 'ift', 'psd', 'rdual', 'rft', 'rpsd', 'log_amplitude_range',
           'log_amplitude_cbticks', 'alias_argument',
           # also available here: from g2ltk.arrtools and g2ltk.customlog
           'step', 'span', 'attenuate_power', 'attenuate_amplitude', 'set_verbose', 'verbosity',
           # from g2ltk.fourier.FFT1D
           'detrend_dtype', 'dual1d', 'rdual1d', 'prepare_signal_for_ft1d', 'rft1d', 'ft1d', 'ift1d', 'window_factor1d',
           'psd1d', 'rpsd1d', 'welch1d', 'rwelch1d', 'estimate_signal_frequency', 'peak_contour1d', 'peak_vicinity1d',
           'power_near_peak1d', 'estimate_phase', 'hilbert', 'monogenic1d', 'local_frequency1d',
           'synchronous_envelope_detection',
           # from g2ltk.fourier.FFT2D
           'dual2d', 'rdual2d', 'prepare_signal_for_ft2d', 'ft2d', 'rft2d', 'ift2d', 'riesz2d', 'monogenic2d',
           'local_frequency2d', 'window_factor2d', 'psd2d', 'rpsd2d', 'find_shapely_contours', 'contour_contains_point',
           'contour_contains_points', 'contours_contain_any_point', 'contours_areas', 'contours_perimeters',
           'draw_multipolygon_edge', 'DEFAULT_PEAK_MAX_AREA', 'DEFAULT_PEAK_MIN_CIRCULARITY', 'peak_contour2d',
           'grid_points_in_contour', 'peak_vicinity2d', 'power_near_peak2d']

### ARRAYS QOL routines
# These are the real deal, with the dimensions encoded.
# floatarray1D = np.ndarray[tuple[int], np.dtype[np.floating]]
# floatarray2D = np.ndarray[tuple[int, int], np.dtype[np.floating]]
# complexarray1D = np.ndarray[tuple[int], np.dtype[np.inexact]]
# complexarray2D = np.ndarray[tuple[int, int], np.dtype[np.inexact]]
# now using them is a pain in the ass, so we relax the dimension
floatarray1D = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
floatarray2D = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
complexarray1D = np.ndarray[tuple[int, ...], np.dtype[np.inexact]]
complexarray2D = np.ndarray[tuple[int, ...], np.dtype[np.inexact]]

### Defaults
# The window used by default by every fourier function, in 1D and in 2D
DEFAULT_WINDOW: str = 'boxcar'


### log
def log_amplitude_range(maximum_amplitude: float, range_db: Union[float, int]):
    """
    Returns the range (maximum, maximum - range_db decibels) of an amplitude in log scale, in decibels of amplitude
    (20 dB is a factor 10, see attenuate_amplitude).
    """
    return maximum_amplitude, attenuate_amplitude(maximum_amplitude, range_db)


def log_amplitude_cbticks(maximum_amplitude: float, range_db: Union[int, float]):
    """
    Returns the colorbar ticks and their labels (0 dB, -10 dB...) of an amplitude in log scale, in decibels of
    amplitude (20 dB is a factor 10, see attenuate_amplitude).
    """
    step_major = 20
    step_minor = 5
    if range_db < 60:
        step_major = 10
        step_minor = 2
    if range_db < 30:
        step_major = 5
        step_minor = 1
    # it seems unreasonable to have range_db > 100 or < 10
    att_db_major = np.arange(0, range_db + 1, step_major)
    att_db_minor = np.arange(0, range_db + 1, step_minor)
    cbticks_major = [attenuate_amplitude(maximum_amplitude, att_db) for att_db in att_db_major]
    cbticks_minor = [attenuate_amplitude(maximum_amplitude, att_db) for att_db in att_db_minor]
    cbticklabels = ['0 dB' if att_db == 0 else f'-{att_db} dB' for att_db in att_db_major]
    return cbticks_major, cbticklabels


### FFT AND PSD COMPUTATIONS

from functools import wraps

def alias_argument(official_name, alias):
    """Decorator letting a function receive its argument official_name under the name alias too."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if alias in kwargs:
                if official_name in kwargs:
                    raise TypeError(f"Received both '{official_name}' and '{alias}'")
                kwargs[official_name] = kwargs.pop(alias)
            return func(*args, **kwargs)
        return wrapper
    return decorator

from .FFTHelp import dtype_nfft

from .FFT1D import (detrend_dtype, dual1d, rdual1d, prepare_signal_for_ft1d, rft1d, ft1d, ift1d, window_factor1d, psd1d,
                    rpsd1d, welch1d, rwelch1d, estimate_signal_frequency, peak_contour1d, peak_vicinity1d,
                    power_near_peak1d, estimate_phase, hilbert, monogenic1d, local_frequency1d,
                    synchronous_envelope_detection)

from .FFT2D import (dual2d, rdual2d, prepare_signal_for_ft2d, ft2d, rft2d, ift2d, riesz2d, monogenic2d,
                    local_frequency2d, window_factor2d, psd2d, rpsd2d, find_shapely_contours, contour_contains_point,
                    contour_contains_points, contours_contain_any_point, contours_areas, contours_perimeters,
                    draw_multipolygon_edge, DEFAULT_PEAK_MAX_AREA, DEFAULT_PEAK_MIN_CIRCULARITY, peak_contour2d,
                    grid_points_in_contour, peak_vicinity2d, power_near_peak2d)


@alias_argument('zpf', 'zero_pad_factor')
def dual(x: floatarray1D, y: floatarray1D = None, zpf: int = None):
    """
    The dual field in the Fourier sense (e.g. time -> frequency): dual1d of x, or dual2d of (x, y) if y is given.

    Parameters
    ----------
    x : np.ndarray
        Coordinates of the samples (e.g. the times), regularly spaced (along axis 1 if y is given).
    y : np.ndarray, optional
        Coordinates along axis 0, for a 2-D transform.
    zpf : int or (int, int), optional
        The zero padding factor (see dual1d and dual2d). The default is 1 (no padding). An alias is
        ``zero_pad_factor``.

    Returns
    -------
    np.ndarray or (np.ndarray, np.ndarray)
        The frequencies of ft (x_dual), or of the 2-D ft (x_dual, y_dual), in increasing order.
    """
    if y is None:
        return dual1d(x, zpf=zpf)
    return dual2d(x, y=y, zero_pad_factor=zpf)

@alias_argument('windows', 'window')
@alias_argument('nffts', 'nfft')
@alias_argument('zpfs', 'zero_pad_factor')
@alias_argument('zpfs', 'zpf')
@alias_argument('axes', 'axis')
def ft(sig, x: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None,
       windows: str = DEFAULT_WINDOW, winstyle: Optional[str] = None, remove_mean: bool = True,
       nffts: Optional[Union[dtype_nfft, tuple[dtype_nfft]]] = None, zpfs: Optional[Union[int, tuple[int]]] = None, axes: Optional[Union[int, tuple[int]]] = None):
    """
    Complex-valued Fourier transform, along one axis (ft1d) or two axes (ft2d).

    Parameters
    ----------
    sig : np.ndarray
        The signal. A 2-D transform is computed along the two axes of a 2-D array, shaped (len(y), len(x)).
    x : np.ndarray, optional
        Coordinates of the samples along the axis of a 1-D transform, or along axis 1 of a 2-D one. The default (None)
        is a spacing of 1.
    y : np.ndarray, optional
        Coordinates along axis 0, for a 2-D transform.
    windows : str or tuple of str, optional
        The window (see ft1d), the same along every axis. An alias is ``window``. The default is 'boxcar'.
    winstyle : str, optional
        The 2-D windowing style, 'outer' (default) or 'circular' (see ft2d). Only for 2-D transforms.
    remove_mean : bool, optional
        Default is True
    nffts : int, 'auto' or tuple, optional
        The size of the FFT (see ft1d). Only for 1-D transforms. An alias is ``nfft``.
    zpfs : int or tuple of int, optional
        The zero padding factor, for every axis or for each one. Aliases are ``zpf`` and ``zero_pad_factor``.
    axes : int or tuple of int, optional
        The axes of the transform: one axis (1-D transform) or the two axes of a 2-D array. The default (None) is all
        the axes of sig. An alias is ``axis``.

    Returns
    -------
    np.ndarray
        The Fourier transform (complex), for the frequencies given by dual.

    Raises
    ------
    ValueError
        If the arguments do not fit the number of axes (e.g. y for a 1-D transform).
    NotImplementedError
        For transforms along 3 axes or more, different windows along the axes, or nffts in 2-D.
    """
    if axes is None:
        axes = tuple(range(sig.ndim))
    if isinstance(axes, int):
        axes = (axes,)
    if isinstance(windows, str):
        windows = (windows,) * len(axes)
    if zpfs is None or isinstance(zpfs, int):
        zpfs = (zpfs,) * len(axes)
    if nffts is None or isinstance(nffts, int) or nffts=='auto':
        nffts = (nffts,) * len(axes)

    if len(axes) == 1:
        # wrong arguments
        if y is not None:
            raise ValueError('y given but 1-D transform required?')
        if winstyle is not None:
            raise ValueError(f'winstyle given ({winstyle}) but 1-D transform required?')
        # wrong size of arguments
        if len(windows) != 1:
            raise ValueError(f'several windows given ({windows}) but 1-D transform required?')
        if len(nffts) != 1:
            raise ValueError(f'several nffts given ({nffts}) but 1-D transform required?')
        if len(zpfs) != 1:
            raise ValueError(f'several zpfs given ({zpfs}) but 1-D transform required?')
        return ft1d(sig, x=x, window=windows[-1], remove_mean=remove_mean,
                     nfft=nffts[-1], zpf=zpfs[-1], axis=axes[-1])
    elif len(axes) == 2:
        # wrong size of arguments
        if len(windows) != 2:
            raise ValueError(f'{len(windows)} windows given ({windows}) but 2-D transform required?')
        if len(nffts) != 2:
            raise ValueError(f'{len(nffts)} nffts given ({nffts}) but 2-D transform required?')
        if len(zpfs) != 2:
            raise ValueError(f'{len(zpfs)} zpfs given ({zpfs}) but 2-D transform required?')
        # wrong king of arguments
        if windows[0] != windows[1]:
            raise NotImplementedError(f'different windows given ({windows}) but not implemented yet')
        if nffts[0] is not None or nffts[1] is not None:
            raise NotImplementedError(f'nffts given ({nffts}) but not implemented yet')
        if sig.ndim != 2 or tuple(axis % sig.ndim for axis in axes) != (0, 1):
            raise NotImplementedError(f'2-D transforms are computed along the two axes (0, 1) of a 2-D array, not '
                                      f'along the axes {axes} of an array shaped {sig.shape}')
        return ft2d(sig, x=x, y=y, window=windows[-1], winstyle=winstyle, remove_mean=remove_mean,
                     zero_pad_factor=zpfs)
    else:
        raise NotImplementedError('FT 3D+ not implemented yet')


def ift(sig_hat: complexarray1D, xdual: Optional[np.ndarray] = None, ydual: Optional[np.ndarray] = None,
        axes: Optional[Union[int, tuple[int]]] = None):
    """
    Inverse Fourier transform, along one axis (ift1d) or two axes (ift2d).

    Parameters
    ----------
    sig_hat : np.ndarray
        The Fourier transform, as given by ft.
    xdual : np.ndarray, optional
        The frequencies along the axis of a 1-D transform, or along axis 1 of a 2-D one (see dual).
    ydual : np.ndarray, optional
        The frequencies along axis 0, for a 2-D transform.
    axes : int or tuple of int, optional
        The axes of the transform: one axis, or two axes. The default (None) is all the axes of sig_hat.

    Returns
    -------
    np.ndarray
        The signal (complex).

    Raises
    ------
    ValueError
        If ydual is given for a 1-D transform.
    NotImplementedError
        For transforms along 3 axes or more.
    """
    if axes is None:
        axes = tuple(range(sig_hat.ndim))
    if isinstance(axes, int):
        axes = (axes,)
    if len(axes) == 1:
        if ydual is not None:
            raise ValueError('ydual given but sig is 1-D?')
        return ift1d(sig_hat, xdual=xdual, axis=axes[0])
    elif len(axes) == 2:
        return ift2d(sig_hat, xdual=xdual, ydual=ydual)
    else:
        raise NotImplementedError('iFT 3D+ not implemented yet')


@alias_argument('windows', 'window')
@alias_argument('nffts', 'nfft')
@alias_argument('zpfs', 'zero_pad_factor')
@alias_argument('zpfs', 'zpf')
@alias_argument('axes', 'axis')
def psd(sig, x: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None, welch_factor: Optional[int] = None,
        windows: str = DEFAULT_WINDOW, winstyle: Optional[str] = None, remove_mean: bool = True,
        nffts: Optional[Union[dtype_nfft, tuple[dtype_nfft]]] = None, zpfs: Optional[Union[int, tuple[int]]] = None, axes: Optional[Union[int, tuple[int]]] = None):
    """
    Power spectral density (roughly, the square of the Fourier transform), along one axis (psd1d, or welch1d with
    welch_factor) or two axes (psd2d).

    Parameters
    ----------
    sig : np.ndarray
        The signal. A 2-D transform is computed along the two axes of a 2-D array, shaped (len(y), len(x)).
    x : np.ndarray, optional
        Coordinates of the samples along the axis of a 1-D transform, or along axis 1 of a 2-D one. The default (None)
        is a spacing of 1.
    y : np.ndarray, optional
        Coordinates along axis 0, for a 2-D transform.
    welch_factor : int, optional
        If given, the PSD is computed with Welch's method (see welch1d). Only for 1-D transforms.
    windows : str or tuple of str, optional
        The window (see psd1d), the same along every axis. An alias is ``window``. The default is 'boxcar'.
    winstyle : str, optional
        The 2-D windowing style, 'outer' (default) or 'circular' (see psd2d). Only for 2-D transforms.
    remove_mean : bool, optional
        Default is True
    nffts : int, 'auto' or tuple, optional
        The size of the FFT (see psd1d). Only for 1-D transforms. An alias is ``nfft``.
    zpfs : int or tuple of int, optional
        The zero padding factor, for every axis or for each one. Aliases are ``zpf`` and ``zero_pad_factor``.
    axes : int or tuple of int, optional
        The axes of the transform: one axis (1-D transform) or the two axes of a 2-D array. The default (None) is all
        the axes of sig. An alias is ``axis``.

    Returns
    -------
    np.ndarray
        The power spectral density, for the frequencies given by dual.

    Raises
    ------
    ValueError
        If the arguments do not fit the number of axes (e.g. y for a 1-D transform).
    NotImplementedError
        For transforms along 3 axes or more, Welch's method in 2-D, different windows along the axes, or nffts in 2-D.
    """
    if axes is None:
        axes = tuple(range(sig.ndim))
    if isinstance(axes, int):
        axes = (axes,)
    if isinstance(windows, str):
        windows = (windows,) * len(axes)
    if zpfs is None or isinstance(zpfs, int):
        zpfs = (zpfs,) * len(axes)
    if nffts is None or isinstance(nffts, int) or nffts=='auto':
        nffts = (nffts,) * len(axes)
    # 1D
    if len(axes) == 1:
        # wrong arguments
        if y is not None:
            raise ValueError('y given but 1-D transform required?')
        if winstyle is not None:
            raise ValueError(f'winstyle given ({winstyle}) but 1-D transform required?')
        # wrong size of arguments
        if len(windows) != 1:
            raise ValueError(f'several windows given ({windows}) but 1-D transform required?')
        if len(nffts) != 1:
            raise ValueError(f'several nffts given ({nffts}) but 1-D transform required?')
        if len(zpfs) != 1:
            raise ValueError(f'several zpfs given ({zpfs}) but 1-D transform required?')
        if welch_factor is not None:
            return welch1d(sig, x=x, window=windows[-1], remove_mean=remove_mean, welch_factor=welch_factor,
                           nfft=nffts[-1], zpf=zpfs[-1], axis=axes[-1])
        return psd1d(sig, x=x, window=windows[-1], remove_mean=remove_mean,
                     nfft=nffts[-1], zpf=zpfs[-1], axis=axes[-1])
    # 2D
    elif len(axes) == 2:
        if welch_factor is not None:
            raise NotImplementedError('welch 2D not implemented yet')
        # wrong size of arguments
        if len(windows) != 2:
            raise ValueError(f'{len(windows)} windows given ({windows}) but 2-D transform required?')
        if len(nffts) != 2:
            raise ValueError(f'{len(nffts)} nffts given ({nffts}) but 2-D transform required?')
        if len(zpfs) != 2:
            raise ValueError(f'{len(zpfs)} zpfs given ({zpfs}) but 2-D transform required?')
        # wrong king of arguments
        if windows[0] != windows[1]:
            raise NotImplementedError(f'different windows given ({windows}) but not implemented yet')
        if nffts[0] is not None or nffts[1] is not None:
            raise NotImplementedError(f'nffts given ({nffts}) but not implemented yet')
        if sig.ndim != 2 or tuple(axis % sig.ndim for axis in axes) != (0, 1):
            raise NotImplementedError(f'2-D transforms are computed along the two axes (0, 1) of a 2-D array, not '
                                      f'along the axes {axes} of an array shaped {sig.shape}')
        return psd2d(sig, x=x, y=y, window=windows[-1], winstyle=winstyle, remove_mean=remove_mean,
                     zero_pad_factor=zpfs)
    else:
        raise NotImplementedError('PSD 3D+ not implemented yet')

### R - transforms

@alias_argument('zpf', 'zero_pad_factor')
def rdual(x: floatarray1D, nfft: dtype_nfft = None, zpf: int = None):
    """Returns the frequencies of the Fourier transform of a 1-D real signal (see rdual1d)."""
    return rdual1d(x, nfft=nfft, zpf=zpf)

@alias_argument('zpf', 'zero_pad_factor')
def rft(sig, x: Optional[np.ndarray] = None,
        window: str = DEFAULT_WINDOW, remove_mean: bool = True,
        nfft: dtype_nfft = None, zpf=None, shift=None, axis: int = -1):
    """Fourier transform of a 1-D real signal (see rft1d)."""
    return rft1d(sig, x=x, window=window, remove_mean=remove_mean,
                 nfft=nfft, zpf=zpf, shift=shift, axis=axis)

@alias_argument('zpf', 'zero_pad_factor')
def rpsd(sig, x: Optional[np.ndarray] = None, welch_factor=None,
         window: str = DEFAULT_WINDOW, remove_mean: bool = True,
         nfft: dtype_nfft = None, zpf=None, axis: int = -1):
    """Power spectral density of a 1-D real signal (see rpsd1d), with Welch's method if welch_factor is given."""
    if welch_factor is not None:
        return rwelch1d(sig, x=x, window=window, remove_mean=remove_mean,
                        nfft=nfft, zpf=zpf, welch_factor=welch_factor, axis=axis)
    return rpsd1d(sig, x=x, window=window, remove_mean=remove_mean,
                  nfft=nfft, zpf=zpf, axis=axis)
