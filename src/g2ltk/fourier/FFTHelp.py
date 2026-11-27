from typing import Optional, Literal, Any, Tuple, Union
import numbers

from g2ltk import customlog

## Multidim stuff

def split_2d_argument(value: Any, fname: str = 'split_2d_argument') -> Tuple[Any, Any]:
    """
    Splits a 2D argument into its (axis0, axis1) components.

    A single value (None, int, 'auto') is used for both axes, a pair is unpacked.

    Parameters
    ----------
    value : None, int, str or (value_axis0, value_axis1)
        The argument, for both axes or for each one.
    fname : str, optional
        The name of the calling function, for logging.

    Returns
    -------
    value_axis0
    value_axis1
    """
    if value is None or isinstance(value, str):
        return value, value
    if isinstance(value, numbers.Integral):
        return int(value), int(value)
    try:
        v0, v1 = value
    except TypeError:
        raise TypeError(f'{fname}: expected a single value or a pair (value_axis0, value_axis1), not {value!r}') from None
    except ValueError:
        raise ValueError(f'{fname}: expected a pair (value_axis0, value_axis1), not {value!r}') from None
    v0 = int(v0) if isinstance(v0, numbers.Integral) else v0
    v1 = int(v1) if isinstance(v1, numbers.Integral) else v1
    return v0, v1


### NFFT
from scipy.fft import next_fast_len

dtype_nfft = Optional[Union[int, Literal['auto']]]
dtype_nfft_2d = Union[dtype_nfft, Tuple[dtype_nfft, dtype_nfft]]

def sanitize_nfft_1d(nfft: dtype_nfft, N: int):
    """
    Checks that nfft is suitable (an integer, or 'auto') or resets to default (array length N).

    Parameters
    ----------
    nfft : int or 'auto', optional
        None (the array length), an integer, or 'auto' (the next length for which the FFT is fast).
    N : int
        The array length

    Returns
    -------
    int
        The nfft to use.
    """
    if nfft is None:
        return N
    if isinstance(nfft, numbers.Integral) and not isinstance(nfft, bool):
        if nfft < 1:
            raise ValueError(f'nfft must be at least 1, not {nfft}')
        return int(nfft)
    if isinstance(nfft, str):
        if nfft == 'auto':
            return next_fast_len(N)
        raise ValueError(f"nfft must be None, an integer or 'auto', not {nfft!r}")
    raise TypeError(f"nfft must be None, an integer or 'auto', not {nfft!r} ({type(nfft).__name__})")

def sanitize_nfft_2d(nfft: dtype_nfft_2d, shape: Tuple[int, int]) -> Tuple[int, int]:
    """
    Checks that nfft is suitable (an integer, 'auto', or a pair of those) or resets to default (array shape).

    Parameters
    ----------
    nfft : int, 'auto' or (axis0, axis1), optional
        An nfft for both axes (see sanitize_nfft_1d), or a pair (nfft_axis0, nfft_axis1).
    shape : (int, int)
        The array shape

    Returns
    -------
    nfft_axis0 : int
    nfft_axis1 : int
    """
    nfft0, nfft1 = split_2d_argument(nfft, 'sanitize_nfft_2d')
    return sanitize_nfft_1d(nfft0, shape[0]), sanitize_nfft_1d(nfft1, shape[1])

### ZPF

dtype_zpf = Optional[Union[int]]
dtype_zpf_2d = Union[dtype_zpf, Tuple[dtype_zpf, dtype_zpf]]

def sanitize_zpf_1d(zpf):
    """
    Checks that zpf is suitable (an integer) or resets to default (1).

    Parameters
    ----------
    zpf : int, optional
        None (no padding: 1), or a positive integer.

    Returns
    -------
    int
        The zero padding factor to use.
    """
    default_zpf = 1
    if zpf is None:
        return default_zpf
    if isinstance(zpf, numbers.Integral) and not isinstance(zpf, bool):
        if zpf < 1:
            raise ValueError(f'zpf must be at least 1, not {zpf}')
        return int(zpf)
    raise TypeError(f'zpf must be None or an integer, not {zpf!r} ({type(zpf).__name__})')

def sanitize_zpf_2d(zpf: dtype_zpf_2d) -> Tuple[int, int]:
    """
    Checks that zpf is suitable (an integer, or a pair of integers) or resets to default (1, 1).

    Parameters
    ----------
    zpf : int or (int, int), optional
        A zpf for both axes (see sanitize_zpf_1d), or a pair (zpf_axis0, zpf_axis1).

    Returns
    -------
    zpf_axis0 : int
    zpf_axis1 : int
    """
    zpf0, zpf1 = split_2d_argument(zpf, 'sanitize_zpf_2d')
    return sanitize_zpf_1d(zpf0), sanitize_zpf_1d(zpf1)

### SHIFT

dtype_shift = Optional[Union[int]]
dtype_shift_2d = Union[dtype_shift, Tuple[dtype_shift, dtype_shift]]

### WELCH

def recommended_welch_overlap(n: int, window: str):
    """Returns the overlap recommended for Welch's method with the given window."""
    if window == 'boxcar':
        return 0
    elif window in ['hann', 'hamming', 'bartlett']:
        return n//2
    customlog.log_debug(f'recommended_welch_overlap: no recommended overlap for the window {window!r}: using 50%')
    return n//2
