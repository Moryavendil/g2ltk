from typing import Optional, Any, Tuple, Union
import math

import numpy as np

from g2ltk import customlog, throw_warning

# The public names of this module
__all__ = ['is_regularly_spaced', 'step', 'span', 'argval', 'interp_implicit_roots',
           'interp_roots', 'der', 'find_extrema', 'find_global_peak', 'find_global_max',
           'correct_limits', 'correct_extent', 'attenuate_power', 'attenuate_amplitude', 'gaussian', 'gaussian_unnormalized']

# QOL for manipulating arrays

def is_regularly_spaced(arr: np.ndarray, rtol=1e-5) -> bool:
    """Returns True if the array is increasing and regularly spaced.

    Parameters
    ----------
    arr : np.ndarray
        The array (e.g. coordinates).
    rtol : float, optional
        The relative tolerance. The default is 1e-5.

    Returns
    -------
    bool
        False if the array has less than 2 points, since its spacing is not defined.
    """
    if np.size(arr) < 2:
        return False
    darr = np.diff(arr)
    return np.allclose(darr, darr[0], atol=0, rtol=rtol) and darr[0] > 0


# find the step value
def step(arr: Optional[np.ndarray]) -> float:
    """
    Returns the spacing between points in a (hopefully) sorted and regularly spaced array

    Parameters
    ----------
    arr : np.ndarray or None
        The array, sorted and regularly spaced (e.g. coordinates).

    Returns
    -------
    float
        The spacing, 1. if arr is None, and the mean spacing if the array is not regularly spaced.

    Raises
    ------
    ValueError
        If the array has less than 2 points, or a mean spacing of 0: its spacing is then not defined.
    """
    if arr is None:
        return 1.
    if np.size(arr) < 2:
        raise ValueError(f'Cannot compute the step of an array of {np.size(arr)} point(s): it needs at least 2.')
    if is_regularly_spaced(arr):
        return float(arr[1] - arr[0])
    darr = np.diff(arr)
    maxspan = darr.max()-darr.min()
    mean = darr.mean()
    if mean == 0:
        raise ValueError('The array has a mean spacing of 0 (constant array?): it has no step.')
    # relative to |mean|, so that decreasing arrays are handled like increasing ones
    relative_maxspan = maxspan / abs(mean)
    if relative_maxspan < 1e-3:
        customlog.log_subinfo(f'The array is not exactly regularly spaced (a={maxspan} | r = {relative_maxspan:.6f})')
    else:
        throw_warning(f'The array is not regularly spaced (a={maxspan} | r = {relative_maxspan:.6f})')
    return float(mean)


# finds the span of the array, as used by Fourier transforms
def span(arr: Optional[np.ndarray]) -> float:
    """
    Returns the span of a (hopefully) sorted and regularly spaced array, defined as len(arr) * step(arr).

    This is the span appropriate for Fourier transforms (the duration of a signal sampled at the times arr),
    which is one step more than arr.max() - arr.min(): span([0, 1, 2, 3, 4]) is 5, not 4.

    Parameters
    ----------
    arr : np.ndarray
        The array, sorted and regularly spaced (e.g. coordinates).

    Returns
    -------
    float

    Raises
    ------
    TypeError
        If arr is None: the span of coordinates that are not given is not defined (it depends on the number of
        points, unlike step(None), which is 1).
    ValueError
        If the array has less than 2 points (see step).
    """
    if arr is None:
        raise TypeError('span: the array is None: the span of coordinates that are not given is not defined.')
    return len(arr) * step(arr)


# find index of value
def argval(arr: np.ndarray, val: Union[int, float]) -> np.intp:
    """Returns the index of the element of arr closest to val."""
    # Returns the index of the element of arr closest to val
    return np.argmin(np.abs(arr - val))


# root finding
def interp_implicit_roots(y: np.ndarray, x: Optional[np.ndarray] = None) -> np.ndarray:
    """Finds the roots of y(x) between its samples, where it changes sign, by linear interpolation."""
    # Roots of y(x) strictly between two points (sign changes), by linear interpolation
    if x is None:
        x = np.arange(len(y))
    s = np.abs(np.diff(np.sign(y))).astype(bool) * (y[:-1] != 0)

    return x[:-1][s] + np.diff(x)[s] / (np.abs(y[1:][s] / y[:-1][s]) + 1)


def interp_roots(y: np.ndarray, x: Optional[np.ndarray] = None) -> np.ndarray:
    """Finds the roots of y(x) using linear interpolation

    Parameters
    ----------
    y : np.ndarray
        y(x)
    x : np.ndarray, optional
        x array. The default is the indices of y.

    Returns
    -------
    np.ndarray
        The sorted x for which y(x) should be zero: the points where y is exactly 0,
        and the sign changes of y, interpolated linearly

    """
    if x is None:
        x = np.arange(len(y))

    return np.unique(np.concatenate((x[y == 0], interp_implicit_roots(y, x=x))))


# Finite difference

def der(y: np.ndarray, x: Optional[Union[np.ndarray, float]] = None, order: int = 1, acc: Optional[int] = None,
        axis: int = 0, periodic: bool = False):
    """
    Computes the order-th derivative of y(x).
    This is essentially a wrapper for findiff / np.gradient, adapted for quick and dirty data treatment

    Parameters
    ----------
    y : np.ndarray
        The values of the function, along axis.
    x : np.ndarray or float, optional
        Can be dx (grid spacing) or the grid directly. The default is a grid spacing of 1.
    order : int, optional
        The order of the derivative. The default is 1 (simple derivative).
    acc : int, optional
        The required accuracy, in powers of dx. Must be a positive even integer. The default is 2 (second order accurate schemes).
    axis : int, optional
        The axis over which to compute the derivative. The default is 0.
    periodic : bool, optional
         Whether the axis is to be treated as periodic. The default is False.

    Returns
    -------
    np.ndarray
        The derivative, shaped like y.
    """
    if x is None:
        x = 1.
    if acc is None and not periodic and order == 1:
        return np.gradient(y, x, axis=axis)
    if np.ndim(x) == 1 and is_regularly_spaced(x):
        x = x[1] - x[0]
    if acc is None:
        acc = 2
    # Imported here, where it is used: importing findiff takes 0.2 s, for every module that imports arrtools
    from findiff import Diff
    diffoperator = Diff(axis=axis, grid=x, acc=acc, periodic=periodic)
    if order > 1:
        diffoperator = diffoperator**order
    return diffoperator(y)


def find_extrema(y: np.ndarray, x: Optional[np.ndarray] = None, peak_category: str = 'all'):
    """
    Finds the extrema of y(x), with subpixel resolution: the roots of its first derivative, interpolated linearly.
    The sign of the second derivative at each root tells minimums from maximums.

    Parameters
    ----------
    y : np.ndarray
        y(x)
    x : np.ndarray, optional
        x array. The default is the indices of y.
    peak_category : str, optional
        Which extrema to return (see Returns). The default is 'all'.

    Returns
    -------
    np.ndarray or tuple of np.ndarray
        The x positions of the extrema, depending on peak_category:

        - 'raw': all the extrema, without telling minimums from maximums;
        - 'min': the minimums;
        - 'max': the maximums;
        - 'minmax': (minimums, maximums);
        - any other value ('all', the default): (all the extrema, minimums, maximums).
    """
    if x is None:
        x = np.arange(len(y))

    ### FIRST DERIVATIVE
    dy = np.gradient(y, x)

    ### ROOTS OF THE FIRST DERIVATIVE
    roots = interp_roots(dy, x=x)
    if peak_category == 'raw':
        return roots

    ### SECOND DERIVATIVE for sign
    ddy = der(y, x, order=2)

    ### INTERPOLATE TO KNOW THE SIGN
    is_max = np.interp(roots, x, ddy) < 0
    is_min = np.bitwise_not(is_max)

    if peak_category == 'min':
        return roots[is_min]
    if peak_category == 'max':
        return roots[is_max]
    if peak_category == 'minmax':
        return roots[is_min], roots[is_max]
    return roots, roots[is_min], roots[is_max]


def find_global_peak(y: np.ndarray, x: Optional[np.ndarray] = None, peak_category: str = 'raw') -> float:
    """
    Finds the position of the global peak of y(x), with subpixel resolution.

    It first takes the point of y with the largest value (of abs(y), y or -y depending on peak_category), then refines its
    position with the extremum found by find_extrema (where the derivative vanishes) between the neighbours of this
    point. If there is none (e.g. the peak is at an edge of the array), the position of the point itself is returned:
    an extremum further away is another, smaller peak.

    Parameters
    ----------
    y : np.ndarray
        y(x)
    x : np.ndarray, optional
        x array. The default is the indices of y.
    peak_category : str, optional
        'max' : the global maximum of y.
        'min' : the global minimum of y.
        'raw' : the global maximum of abs(y), refined with any extremum (minimum or maximum). The default.
        'all' and 'minmax' are treated as 'raw'.

    Returns
    -------
    float
        The x position of the peak.

    Raises
    ------
    ValueError
        If peak_category is not one of the values above.
    """
    if x is None:
        x = np.arange(len(y))
    if peak_category == 'raw' or peak_category == 'all' or peak_category == 'minmax':
        peak_category = 'raw'
        i_peak = int(np.abs(y).argmax())
    elif peak_category == 'max':
        i_peak = int(np.argmax(y))
    elif peak_category == 'min':
        i_peak = int(np.argmin(y))
    else:
        raise ValueError(f"find_global_peak: unsupported peak category {peak_category!r}: "
                         f"use 'max', 'min' or 'raw'.")
    gross_peak_position = x[i_peak]

    try:
        peaks_positions = find_extrema(y, x=x, peak_category=peak_category)
    except (ValueError, IndexError):
        # too few points to find an extremum
        return gross_peak_position
    # The extremum of this peak is between the neighbours of its point: the others are other peaks
    neighbours = x[max(i_peak - 1, 0)], x[min(i_peak + 1, len(x) - 1)]
    near = (peaks_positions >= min(neighbours)) & (peaks_positions <= max(neighbours))
    peaks_positions = peaks_positions[near]
    if len(peaks_positions) == 0:
        return gross_peak_position
    return peaks_positions[argval(peaks_positions, gross_peak_position)]


def find_global_max(y: np.ndarray, x: Optional[np.ndarray] = None) -> float:
    """
    Finds the global maximum of a function y(x).
    It first takes the maximum and then gets a subpixel resolution by taking the point when the derivative vanishes.

    Parameters
    ----------
    y : np.ndarray
        y(x)
    x : np.ndarray, optional
        x array. The default is the indices of y.

    Returns
    -------
    float
        The x position of the maximum.
    """
    return find_global_peak(y, x, 'max')


def correct_limits(arr: np.ndarray) -> Tuple[float, float]:
    """Returns the limits of arr widened by half a step, for image pixels centered on its values."""
    return arr.min() - step(arr) / 2, arr.max() + step(arr) / 2


def correct_extent(arr_x: np.ndarray, arr_y: np.ndarray, origin='upper') -> Tuple[float, float, float, float]:
    """Returns the extent for plt.imshow, for pixels centered on the values of arr_x and arr_y (origin 'upper' or 'lower')."""
    xlim = correct_limits(arr_x)
    ylim = correct_limits(arr_y)
    if origin == 'upper':
        return xlim[0], xlim[1], ylim[1], ylim[0]
    elif origin == 'lower':
        return xlim[0], xlim[1], ylim[0], ylim[1]
    raise ValueError(f"correct_extent: unsupported origin {origin!r}: use 'upper' or 'lower'.")


# Decibels
def attenuate_power(value, attenuation_factor_dB):
    """
    Returns a power attenuated by attenuation_factor_dB decibels (also g2ltk.fourier.attenuate_power).

    The convention of powers: a power spectral density, an energy, the square of an amplitude. 10 dB divide them by
    10 (and 20 dB by 100). For an amplitude, see attenuate_amplitude.

    Parameters
    ----------
    value : float or np.ndarray
        The power.
    attenuation_factor_dB : float
        The attenuation, in dB: 10 dB divide the power by 10.

    Returns
    -------
    float or np.ndarray
        value / 10**(attenuation_factor_dB / 10)
    """
    return value / math.pow(10, attenuation_factor_dB / 10)


def attenuate_amplitude(value, attenuation_factor_dB):
    """
    Returns an amplitude attenuated by attenuation_factor_dB decibels (also g2ltk.fourier.attenuate_amplitude).

    The convention of amplitudes: a signal, the modulus of a Fourier transform, the square root of a power. 20 dB divide
    them by 10, so that an amplitude and its power attenuated by the same number of decibels stay the square root of
    one another. For a power, see attenuate_power.

    Parameters
    ----------
    value : float or np.ndarray
        The amplitude.
    attenuation_factor_dB : float
        The attenuation, in dB: 20 dB divide the amplitude by 10.

    Returns
    -------
    float or np.ndarray
        value / 10**(attenuation_factor_dB / 20)
    """
    return value / math.pow(10, attenuation_factor_dB / 20)


# gaussian stuff
def gaussian(x: Any, mu: float = 0.0, sigma: float = 1.0) -> Any:
    """Returns the normalized gaussian of mean mu and standard deviation sigma at x."""
    # 1 D gaussian
    return 1/(sigma*np.sqrt(2*np.pi))*np.exp(-1/2*((x - mu)/sigma)**2)

def gaussian_unnormalized(x: Any, mu: float = 0.0, sigma: float = 1.0) -> Any:
    """Returns the gaussian of mean mu and standard deviation sigma at x, equal to 1 at its top."""
    # 1 D gaussian
    return np.exp(-1/2*((x - mu)/sigma)**2)
