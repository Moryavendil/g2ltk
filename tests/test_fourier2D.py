import g2ltk.fourier as ft
from g2ltk.fourier.FFTHelp import split_2d_argument, sanitize_nfft_2d, sanitize_zpf_2d
import numpy as np
import pytest
from scipy import fft
from scipy import signal
from scipy.signal.windows import get_window
from skimage import filters

np.random.seed(19970510)

# Convention: arrays are shaped (len(y), len(x)), i.e. axis 0 <-> y and axis 1 <-> x.
# x and y deliberately have different steps and lengths, so that any x/y swap is detected.

def generate_sig2D(shape):
    N0, N1 = shape
    y = np.linspace(0., 15.75234, N0, endpoint=False)  # axis 0
    x = np.linspace(0., 7.31, N1, endpoint=False)  # axis 1
    Y, X = np.meshgrid(y, x, indexing='ij')
    fx1, fy1, phi1 = 0.8, 0.3, 0.4
    fx2, fy2, phi2 = 1.7, 0.9, 0.7

    a1 = 1.
    a2 = 0.6

    anoise = 0.1

    sig = a1*np.cos(2*np.pi*(fx1*X + fy1*Y) + phi1) \
          + a2*np.cos(2*np.pi*fx2*X + phi2)*np.cos(2*np.pi*fy2*Y) \
          + anoise*np.random.rand(N0, N1)

    return x, y, sig


def as_pair(value):
    if value is None or isinstance(value, (int, str)):
        return value, value
    return tuple(value)


def final_shape(shape, nfft=None, zpf=None):
    """The expected shape of the transform, computed independently of g2ltk."""
    out = []
    for N, nf, zp in zip(shape, as_pair(nfft), as_pair(zpf)):
        if nf is None:
            nf = N
        elif nf == 'auto':
            nf = fft.next_fast_len(N)
        out.append(nf * (1 if zp is None else zp))
    return tuple(out)


def outer_window(window, shape):
    return np.outer(get_window(window, shape[0]), get_window(window, shape[1]))


def circular_window(window, shape):
    return filters.window(window, shape, warp_kwargs={'order': 3})


def periodogram2d(sig, x, y, window, zpf=None, onesided=False):
    """Reference 2-D periodogram (outer window, global mean removal), built on scipy.signal.periodogram."""
    n0, n1 = final_shape(sig.shape, zpf=zpf)
    w0 = get_window(window, sig.shape[0])
    sig_d = sig - sig.mean()
    # transform along y (axis 0) by hand, with the periodogram normalization
    sig_y = fft.fft(sig_d * w0[:, None], n=n0, axis=0)
    # then let scipy do the periodogram along x (axis 1)
    _, p = signal.periodogram(sig_y, fs=1/ft.step(x), window=window, nfft=n1, axis=1,
                              return_onesided=False, scaling='density', detrend=False)
    p = p * ft.step(y) / np.sum(w0**2)
    if onesided:
        # fold the negative x-frequencies: double everything except kx = 0 and the Nyquist bin (if n1 is even)
        p = p[:, :n1//2 + 1].copy()
        p[:, 1:(n1 + 1)//2] *= 2
        return fft.fftshift(p, axes=0)
    return fft.fftshift(p)


shapes_to_test = [(20, 32), (63, 31), (64, 63), (17, 256), (256, 17)]  # even/odd, square-ish, very elongated both ways
window_to_test = ['boxcar', 'hann', 'hamming', 'tukey', 'blackman', 'flattop']
winstyle_to_test = ['outer', 'circular']
zpf2d_to_test = [1, 2, 3, (1, 2), (3, 1), (2, 4)]  # same on both axes, and different on each axis
zpf_psd_to_test = [1, 3, (1, 2)]
nfft2d_to_test = [None, 'auto', 64, (64, 'auto'), ('auto', 50), (30, 100)]  # includes truncation (30 < 63)
shifts_to_test = [0, 3, (0, 5), (2, 0), (-1, 4)]
modes_to_test = [(1, 3), (4, 0), (0, 2), (5, 7)]  # (kx, ky): integer number of periods along x, y

transform_functions = ['ft2d', 'rft2d', 'psd2d', 'rpsd2d']
dual_functions = ['dual2d', 'rdual2d']


def call_2d(fname, x, y, sig, **kwargs):
    func = getattr(ft, fname)
    if fname in dual_functions:
        return func(x, y, **kwargs)
    return func(sig, x=x, y=y, **kwargs)


def assert_same_result(res1, res2):
    if isinstance(res1, tuple):
        assert len(res1) == len(res2)
        for r1, r2 in zip(res1, res2):
            assert r1.shape == r2.shape
            assert np.isclose(r1, r2).all()
    else:
        assert res1.shape == res2.shape
        assert np.isclose(res1, res2).all()


### ARGUMENT HANDLING

@pytest.mark.parametrize("value, expected", [
    (None, (None, None)),
    ('auto', ('auto', 'auto')),
    (3, (3, 3)),
    (np.int64(3), (3, 3)),
    ((2, 3), (2, 3)),
    ([2, 3], (2, 3)),
    (np.array([2, 3]), (2, 3)),
    (('auto', 4), ('auto', 4)),
    ((None, 2), (None, 2)),
    ((np.int32(5), 'auto'), (5, 'auto')),
])
def test_split_2d_argument(value, expected):
    result = split_2d_argument(value)
    assert result == expected
    for v in result:
        # numpy integers must be converted to python ints (sanitize_*_1d only accept int)
        if v is not None and not isinstance(v, str):
            assert type(v) is int


@pytest.mark.parametrize("value, error", [
    ((1, 2, 3), ValueError),
    (2.5, TypeError),
])
def test_split_2d_argument_invalid(value, error):
    with pytest.raises(error):
        split_2d_argument(value)


@pytest.mark.parametrize("nfft, expected", [
    (None, (63, 31)),
    ('auto', (fft.next_fast_len(63), fft.next_fast_len(31))),
    (50, (50, 50)),
    ((None, 'auto'), (63, fft.next_fast_len(31))),
    ((100, None), (100, 31)),
    (np.int64(40), (40, 40)),
])
def test_sanitize_nfft_2d(nfft, expected):
    assert sanitize_nfft_2d(nfft, (63, 31)) == expected


@pytest.mark.parametrize("nfft, error", [
    ('banana', ValueError),
    ((1, 2, 3), ValueError),
    (0, ValueError),
    (40.5, TypeError),
])
def test_sanitize_nfft_2d_invalid(nfft, error):
    with pytest.raises(error):
        sanitize_nfft_2d(nfft, (63, 31))


@pytest.mark.parametrize("zpf, expected", [
    (None, (1, 1)),
    (2, (2, 2)),
    ((3, None), (3, 1)),
    (np.int64(4), (4, 4)),
    ((2, 3), (2, 3)),
])
def test_sanitize_zpf_2d(zpf, expected):
    assert sanitize_zpf_2d(zpf) == expected


@pytest.mark.parametrize("zpf, error", [
    (2.0, TypeError),
    ((2, 'two'), TypeError),
    (0, ValueError),
])
def test_sanitize_zpf_2d_invalid(zpf, error):
    with pytest.raises(error):
        sanitize_zpf_2d(zpf)


@pytest.mark.parametrize("fname", dual_functions + transform_functions)
@pytest.mark.parametrize("zpf", [2, (1, 3)])
def test_zero_pad_factor_alias(fname, zpf):
    x, y, sig = generate_sig2D((20, 31))
    res_zpf = call_2d(fname, x, y, sig, zpf=zpf)
    res_alias = call_2d(fname, x, y, sig, zero_pad_factor=zpf)
    assert_same_result(res_zpf, res_alias)


@pytest.mark.parametrize("fname", dual_functions + transform_functions)
def test_zpf_and_alias_together_raise(fname):
    x, y, sig = generate_sig2D((20, 31))
    with pytest.raises(TypeError):
        call_2d(fname, x, y, sig, zpf=2, zero_pad_factor=2)


@pytest.mark.parametrize("fname", dual_functions + transform_functions)
def test_zero_pad_argument_removed(fname):
    # zero_pad (number of points added) was replaced by nfft (total length): it must fail loudly
    x, y, sig = generate_sig2D((20, 31))
    with pytest.raises(TypeError):
        call_2d(fname, x, y, sig, zero_pad=(2, 2))


### DUALS

@pytest.mark.parametrize("shape", shapes_to_test)
def test_dual2d(shape):
    x, y, sig = generate_sig2D(shape)
    fx, fy = ft.dual2d(x, y)

    assert np.isclose(fx, fft.fftshift(fft.fftfreq(len(x), x[1]-x[0]))).all()
    assert np.isclose(fy, fft.fftshift(fft.fftfreq(len(y), y[1]-y[0]))).all()


@pytest.mark.parametrize("shape", shapes_to_test)
def test_rdual2d(shape):
    x, y, sig = generate_sig2D(shape)
    fx, fy = ft.rdual2d(x, y)

    assert np.isclose(fx, fft.rfftfreq(len(x), x[1]-x[0])).all()
    assert np.isclose(fy, fft.fftshift(fft.fftfreq(len(y), y[1]-y[0]))).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", zpf2d_to_test)
def test_dual2d_zpf(shape, zpf):
    x, y, sig = generate_sig2D(shape)
    n0, n1 = final_shape(shape, zpf=zpf)

    fx, fy = ft.dual2d(x, y, zpf=zpf)
    assert np.isclose(fx, fft.fftshift(fft.fftfreq(n1, x[1]-x[0]))).all()
    assert np.isclose(fy, fft.fftshift(fft.fftfreq(n0, y[1]-y[0]))).all()

    rfx, rfy = ft.rdual2d(x, y, zpf=zpf)
    assert np.isclose(rfx, fft.rfftfreq(n1, x[1]-x[0])).all()
    assert np.isclose(rfy, fft.fftshift(fft.fftfreq(n0, y[1]-y[0]))).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("nfft", nfft2d_to_test)
def test_dual2d_nfft(shape, nfft):
    x, y, sig = generate_sig2D(shape)
    n0, n1 = final_shape(shape, nfft=nfft)

    fx, fy = ft.dual2d(x, y, nfft=nfft)
    assert np.isclose(fx, fft.fftshift(fft.fftfreq(n1, x[1]-x[0]))).all()
    assert np.isclose(fy, fft.fftshift(fft.fftfreq(n0, y[1]-y[0]))).all()

    rfx, rfy = ft.rdual2d(x, y, nfft=nfft)
    assert np.isclose(rfx, fft.rfftfreq(n1, x[1]-x[0])).all()
    assert np.isclose(rfy, fft.fftshift(fft.fftfreq(n0, y[1]-y[0]))).all()


### FT

@pytest.mark.parametrize("shape", shapes_to_test)
def test_ft2d(shape):
    x, y, sig = generate_sig2D(shape)
    sig_ft_scipy = fft.fft2(sig)
    sig_ft_g2l = ft.ft2d(sig, x=x, y=y, remove_mean=False)

    assert np.isclose(fft.fftshift(sig_ft_scipy) * ft.step(x) * ft.step(y), sig_ft_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
def test_ft2d_complex(shape):
    x, y, sig = generate_sig2D(shape)
    _, _, sig2 = generate_sig2D(shape)
    sig_c = sig + 1j * sig2
    sig_ft_scipy = fft.fft2(sig_c)
    sig_ft_g2l = ft.ft2d(sig_c, x=x, y=y, remove_mean=False)

    assert np.isclose(fft.fftshift(sig_ft_scipy) * ft.step(x) * ft.step(y), sig_ft_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
def test_rft2d(shape):
    x, y, sig = generate_sig2D(shape)
    sig_ft_scipy = fft.rfft2(sig)
    sig_ft_g2l = ft.rft2d(sig, x=x, y=y, remove_mean=False)

    assert np.isclose(fft.fftshift(sig_ft_scipy, axes=0) * ft.step(x) * ft.step(y), sig_ft_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", zpf2d_to_test)
def test_ft2d_zpf(shape, zpf):
    x, y, sig = generate_sig2D(shape)
    s = final_shape(shape, zpf=zpf)

    ft_g2l = ft.ft2d(sig, x=x, y=y, remove_mean=False, zpf=zpf)
    assert np.isclose(fft.fftshift(fft.fft2(sig, s=s)) * ft.step(x) * ft.step(y), ft_g2l).all()

    rft_g2l = ft.rft2d(sig, x=x, y=y, remove_mean=False, zpf=zpf)
    assert np.isclose(fft.fftshift(fft.rfft2(sig, s=s), axes=0) * ft.step(x) * ft.step(y), rft_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("nfft", nfft2d_to_test)
def test_ft2d_nfft(shape, nfft):
    # scipy's s= pads at the end, or truncates, exactly like g2ltk should
    x, y, sig = generate_sig2D(shape)
    s = final_shape(shape, nfft=nfft)

    ft_g2l = ft.ft2d(sig, x=x, y=y, remove_mean=False, nfft=nfft)
    assert np.isclose(fft.fftshift(fft.fft2(sig, s=s)) * ft.step(x) * ft.step(y), ft_g2l).all()

    rft_g2l = ft.rft2d(sig, x=x, y=y, remove_mean=False, nfft=nfft)
    assert np.isclose(fft.fftshift(fft.rfft2(sig, s=s), axes=0) * ft.step(x) * ft.step(y), rft_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("nfft", [None, 'auto', (30, 100)])
@pytest.mark.parametrize("zpf", [1, (2, 3)])
def test_ft2d_shapes_match_duals(shape, nfft, zpf):
    x, y, sig = generate_sig2D(shape)
    fx, fy = ft.dual2d(x, y, nfft=nfft, zpf=zpf)
    rfx, rfy = ft.rdual2d(x, y, nfft=nfft, zpf=zpf)

    assert ft.ft2d(sig, x=x, y=y, nfft=nfft, zpf=zpf).shape == (len(fy), len(fx))
    assert ft.psd2d(sig, x=x, y=y, nfft=nfft, zpf=zpf).shape == (len(fy), len(fx))
    assert ft.rft2d(sig, x=x, y=y, nfft=nfft, zpf=zpf).shape == (len(rfy), len(rfx))
    assert ft.rpsd2d(sig, x=x, y=y, nfft=nfft, zpf=zpf).shape == (len(rfy), len(rfx))


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", [1, 2, (1, 3)])
def test_ift2d(shape, zpf):
    x, y, sig = generate_sig2D(shape)
    fx, fy = ft.dual2d(x, y, zpf=zpf)
    sig_ft_g2l = ft.ft2d(sig, x=x, y=y, remove_mean=False, zpf=zpf)
    sig_back = ft.ift2d(sig_ft_g2l, fx, fy)

    N0, N1 = shape
    assert np.isclose(sig, sig_back[:N0, :N1]).all()
    # the zero-padding comes back as zeros
    padding = np.ones(sig_back.shape, dtype=bool)
    padding[:N0, :N1] = False
    assert np.isclose(sig_back[padding], 0).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("shift", shifts_to_test)
def test_ft2d_shift(shape, shift):
    x, y, sig = generate_sig2D(shape)
    s0, s1 = as_pair(shift)

    # without padding, shifting is rolling the signal
    ft_shifted = ft.ft2d(sig, x=x, y=y, remove_mean=False, shift=shift)
    ft_rolled = ft.ft2d(np.roll(sig, (-s0, -s1), axis=(0, 1)), x=x, y=y, remove_mean=False)
    assert np.isclose(ft_shifted, ft_rolled).all()

    # with or without padding, shifting is a phase ramp in Fourier space
    for zpf in [1, 2]:
        fx, fy = ft.dual2d(x, y, zpf=zpf)
        ft_ref = ft.ft2d(sig, x=x, y=y, remove_mean=False, zpf=zpf)
        ft_shifted = ft.ft2d(sig, x=x, y=y, remove_mean=False, zpf=zpf, shift=shift)
        ramp = np.exp(2j*np.pi*(fy[:, None] * s0 * ft.step(y) + fx[None, :] * s1 * ft.step(x)))
        assert np.isclose(ft_shifted, ft_ref * ramp).all()


@pytest.mark.parametrize("shape", shapes_to_test)
def test_ft2d_remove_mean(shape):
    x, y, sig = generate_sig2D(shape)
    ft_g2l = ft.ft2d(sig, x=x, y=y, remove_mean=True)

    assert np.isclose(ft_g2l, ft.ft2d(sig - sig.mean(), x=x, y=y, remove_mean=False)).all()
    # the (0, 0) frequency is at the center after fftshift
    assert np.abs(ft_g2l[shape[0]//2, shape[1]//2]) < 1e-10 * np.abs(ft_g2l).max()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("window", window_to_test)
def test_ft2d_separable(shape, window):
    # the transform of a(y) b(x) is the outer product of the 1D transforms (also with outer windowing)
    x, y, _ = generate_sig2D(shape)
    a = np.cos(2*np.pi*0.37*y + 0.2) + 0.1*np.random.rand(len(y))
    b = np.sin(2*np.pi*1.13*x + 0.5) + 0.1*np.random.rand(len(x))
    sig = np.outer(a, b)

    ft_g2l = ft.ft2d(sig, x=x, y=y, window=window, remove_mean=False)
    ft_1d = np.outer(ft.ft1d(a, x=y, window=window, remove_mean=False),
                     ft.ft1d(b, x=x, window=window, remove_mean=False))

    assert np.isclose(ft_g2l, ft_1d).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("mode", modes_to_test)
def test_plane_wave(shape, mode):
    # an on-grid plane wave must give exactly two peaks, at the right place (x <-> axis 1), with the right amplitude
    N0, N1 = shape
    x = np.arange(N1) * 0.13
    y = np.arange(N0) * 0.41
    Y, X = np.meshgrid(y, x, indexing='ij')
    kx, ky = mode
    fx0, fy0 = kx / ft.span(x), ky / ft.span(y)
    amplitude = 1.7
    sig = amplitude * np.cos(2*np.pi*(fx0*X + fy0*Y) + 0.3)

    # full transform
    fx, fy = ft.dual2d(x, y)
    ft_g2l = ft.ft2d(sig, x=x, y=y)
    peaks = {tuple(p) for p in np.argwhere(np.abs(ft_g2l) > 0.5 * np.abs(ft_g2l).max())}
    expected = {(np.argmin(np.abs(fy - fy0)), np.argmin(np.abs(fx - fx0))),
                (np.argmin(np.abs(fy + fy0)), np.argmin(np.abs(fx + fx0)))}
    assert peaks == expected
    assert np.isclose(np.abs(ft_g2l).max(), amplitude / 2 * ft.span(x) * ft.span(y))

    # truncated transform: only the peak with fx >= 0 is kept (both if fx = 0)
    rfx, rfy = ft.rdual2d(x, y)
    rft_g2l = ft.rft2d(sig, x=x, y=y)
    rpeaks = {tuple(p) for p in np.argwhere(np.abs(rft_g2l) > 0.5 * np.abs(rft_g2l).max())}
    rexpected = {(np.argmin(np.abs(rfy - fy0)), np.argmin(np.abs(rfx - fx0)))}
    if kx == 0:
        rexpected.add((np.argmin(np.abs(rfy + fy0)), 0))
    assert rpeaks == rexpected

    # power: the PSD integrates to the mean square amplitude A^2 / 2
    psd = ft.psd2d(sig, x=x, y=y)
    assert np.isclose(psd.sum() * ft.step(fx) * ft.step(fy), amplitude**2 / 2, rtol=1e-9, atol=0)
    rpsd = ft.rpsd2d(sig, x=x, y=y)
    assert np.isclose(rpsd.sum() * ft.step(rfx) * ft.step(rfy), amplitude**2 / 2, rtol=1e-9, atol=0)


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("window", ['boxcar', 'hann'])
def test_transpose(shape, window):
    # exchanging the roles of x and y must transpose the result
    x, y, sig = generate_sig2D(shape)

    assert np.isclose(ft.ft2d(sig.T, x=y, y=x, window=window, zpf=(2, 1)),
                      ft.ft2d(sig, x=x, y=y, window=window, zpf=(1, 2)).T).all()
    assert np.isclose(ft.psd2d(sig.T, x=y, y=x, window=window, zpf=(2, 1)),
                      ft.psd2d(sig, x=x, y=y, window=window, zpf=(1, 2)).T).all()
    fx, fy = ft.dual2d(x, y, zpf=(1, 2))
    fy_t, fx_t = ft.dual2d(y, x, zpf=(2, 1))
    assert np.isclose(fx, fx_t).all() and np.isclose(fy, fy_t).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", [1, (2, 3)])
def test_psd2d_real_signal_symmetry(shape, zpf):
    # for a real signal, PSD(f) = PSD(-f)
    x, y, sig = generate_sig2D(shape)
    psd = fft.ifftshift(ft.psd2d(sig, x=x, y=y, window='hann', zpf=zpf))
    psd_opposite = np.roll(psd[::-1, ::-1], 1, axis=(0, 1))

    assert np.isclose(psd, psd_opposite).all()


### WINDOWS

@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("window", window_to_test)
def test_window_factor2d(shape, window):
    wf_expected = 1 / np.mean(outer_window(window, shape)**2)

    assert np.isclose(ft.window_factor2d(window, winstyle='outer', shape=shape), wf_expected)
    assert np.isclose(ft.window_factor2d(window, shape=shape), wf_expected)  # outer is the default
    assert np.isclose(ft.window_factor2d(window, shape=shape),
                      ft.window_factor1d(window, shape[0]) * ft.window_factor1d(window, shape[1]))


def test_window_factor2d_unknown_winstyle():
    with pytest.raises(ValueError, match='banana'):
        ft.window_factor2d('hann', winstyle='banana', shape=(20, 31))


def test_ft2d_unknown_winstyle():
    x, y, sig = generate_sig2D((20, 31))
    with pytest.raises(ValueError, match='banana'):
        ft.ft2d(sig, x=x, y=y, window='hann', winstyle='banana')


def test_ft2d_coordinates_not_matching_the_array():
    # x and y swapped: the array is shaped (len(y), len(x))
    x, y, sig = generate_sig2D((20, 31))
    with pytest.raises(ValueError, match='shaped'):
        ft.ft2d(sig, x=y, y=x)


### PSD

@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("winstyle", winstyle_to_test)
def test_psd2d_definition(shape, window, winstyle):
    x, y, sig = generate_sig2D(shape)

    ft_g2l = ft.ft2d(sig, x=x, y=y, remove_mean=False, window=window, winstyle=winstyle)
    psd_g2l_alter = np.abs(ft_g2l)**2 * ft.window_factor2d(window, winstyle=winstyle, shape=shape) \
                    / (len(x)*ft.step(x) * len(y)*ft.step(y))

    psd_g2l = ft.psd2d(sig, x=x, y=y, remove_mean=False, window=window, winstyle=winstyle)

    assert np.isclose(psd_g2l_alter, psd_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("zpf", zpf_psd_to_test)
def test_psd2d_periodogram(shape, window, zpf):
    x, y, sig = generate_sig2D(shape)
    psd_g2l = ft.psd2d(sig, x=x, y=y, remove_mean=True, window=window, zpf=zpf)
    psd_ref = periodogram2d(sig, x, y, window=window, zpf=zpf)

    assert psd_ref.shape == psd_g2l.shape
    assert np.isclose(psd_ref, psd_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("zpf", zpf_psd_to_test)
def test_rpsd2d_periodogram(shape, window, zpf):
    x, y, sig = generate_sig2D(shape)
    rpsd_g2l = ft.rpsd2d(sig, x=x, y=y, remove_mean=True, window=window, zpf=zpf)
    rpsd_ref = periodogram2d(sig, x, y, window=window, zpf=zpf, onesided=True)

    n0, n1 = final_shape(shape, zpf=zpf)
    rfx, rfy = ft.rdual2d(x, y, zpf=zpf)
    assert rpsd_ref.shape == rpsd_g2l.shape
    assert np.isclose(rfx, fft.rfftfreq(n1, ft.step(x))).all()
    assert np.isclose(rfy, fft.fftshift(fft.fftfreq(n0, ft.step(y)))).all()
    assert np.isclose(rpsd_ref, rpsd_g2l).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("winstyle", winstyle_to_test)
def test_psd2d_parseval(shape, window, winstyle):
    # integrating the PSD gives back the (window-corrected) mean square of the signal, whatever the padding
    # (exact identity, hence the tight tolerance)
    x, y, sig = generate_sig2D(shape)
    W = outer_window(window, shape) if winstyle == 'outer' else circular_window(window, shape)
    expected = np.mean(((sig - sig.mean()) * W)**2) / np.mean(W**2)

    for zpf in [1, (2, 3)]:
        fx, fy = ft.dual2d(x, y, zpf=zpf)
        psd = ft.psd2d(sig, x=x, y=y, window=window, winstyle=winstyle, zpf=zpf)
        assert np.isclose(psd.sum() * ft.step(fx) * ft.step(fy), expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", zpf2d_to_test)
def test_rpsd2d_parseval(shape, zpf):
    # the truncated PSD must hold the same total power as the full one (even and odd lengths)
    # (exact identity: the tight tolerance matters, the Nyquist column holds little power for long signals)
    x, y, sig = generate_sig2D(shape)
    rfx, rfy = ft.rdual2d(x, y, zpf=zpf)
    rpsd = ft.rpsd2d(sig, x=x, y=y, zpf=zpf)

    assert np.isclose(rpsd.sum() * ft.step(rfx) * ft.step(rfy), np.mean((sig - sig.mean())**2), rtol=1e-9, atol=0)


@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("winstyle", winstyle_to_test)
def test_psd2d_white_noise_level(window, winstyle):
    # statistical test: on white noise, the windowed PSD must be an unbiased estimator of the variance
    # (this catches a wrong window correction factor, e.g. squared)
    rng = np.random.default_rng(19970510)
    shape = (128, 96)
    x = np.arange(shape[1]) * 0.02
    y = np.arange(shape[0]) * 0.1
    sigma = 3.
    fx, fy = ft.dual2d(x, y)
    powers = []
    for _ in range(20):
        sig = sigma * rng.standard_normal(shape)
        psd = ft.psd2d(sig, x=x, y=y, window=window, winstyle=winstyle)
        powers.append(psd.sum() * ft.step(fx) * ft.step(fy))

    assert np.isclose(np.mean(powers), sigma**2, rtol=0.05)


### GENERIC DISPATCHERS (ft, psd, dual)

@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", [None, 2, (1, 3)])
def test_ft_dispatch_2d(shape, zpf):
    x, y, sig = generate_sig2D(shape)
    assert np.isclose(ft.ft(sig, x=x, y=y, zpf=zpf), ft.ft2d(sig, x=x, y=y, zpf=zpf)).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", [None, 2, (1, 3)])
def test_psd_dispatch_2d(shape, zpf):
    x, y, sig = generate_sig2D(shape)
    assert np.isclose(ft.psd(sig, x=x, y=y, zpf=zpf, window='hann'),
                      ft.psd2d(sig, x=x, y=y, zpf=zpf, window='hann')).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("zpf", [None, 2, (1, 3)])
def test_dual_dispatch_2d(shape, zpf):
    x, y, sig = generate_sig2D(shape)
    assert_same_result(ft.dual(x, y, zpf=zpf), ft.dual2d(x, y, zpf=zpf))


### RIESZ TRANSFORM

def plane_wave_riesz(x, y, fx0, fy0, amplitude=1.3, phi=0.7):
    # a plane wave and its exact Riesz transform
    Y, X = np.meshgrid(y, x, indexing='ij')
    phase = 2*np.pi*(fx0*X + fy0*Y) + phi
    fnorm = np.hypot(fx0, fy0)
    sin = amplitude * np.sin(phase)
    return amplitude * np.cos(phase), sin * fx0 / fnorm, sin * fy0 / fnorm


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("mode", modes_to_test)
def test_riesz2d_plane_wave(shape, mode):
    # on-grid plane wave, with dx != dy
    N0, N1 = shape
    x = np.arange(N1) * 0.13
    y = np.arange(N0) * 0.41
    kx, ky = mode
    sig, rx_expected, ry_expected = plane_wave_riesz(x, y, kx / ft.span(x), ky / ft.span(y))

    rx, ry = ft.riesz2d(sig, x=x, y=y)
    assert rx.shape == sig.shape and ry.shape == sig.shape
    assert np.allclose(rx, rx_expected, atol=1e-10)
    assert np.allclose(ry, ry_expected, atol=1e-10)


# (N0, N1, dy, dx, kx, ky): grids with dx != dy and Ny * dy = Nx * dx = 5, so that
# the wave with kx = ky (periods along each axis) propagates along the physical diagonal
diagonal_grids_to_test = [(20, 50, 0.25, 0.1, 3, 3),
                          (21, 51, 5 / 21, 5 / 51, 4, 4),
                          (100, 25, 0.05, 0.2, 2, 2),
                          (20, 50, 0.25, 0.1, 3, 6),  # not diagonal: fy = 2 fx
                          (21, 51, 5 / 21, 5 / 51, 5, -2)]


@pytest.mark.parametrize("N0, N1, dy, dx, kx, ky", diagonal_grids_to_test)
def test_riesz2d_diagonal_wave_anisotropic_grid(N0, N1, dy, dx, kx, ky):
    # a wave propagating diagonally on a grid where dx != dy:
    # the orientation must be the physical one, not the one in index space
    x = np.arange(N1) * dx
    y = np.arange(N0) * dy
    fx0, fy0 = kx / ft.span(x), ky / ft.span(y)
    sig, rx_expected, ry_expected = plane_wave_riesz(x, y, fx0, fy0)

    rx, ry = ft.riesz2d(sig, x=x, y=y)
    assert np.allclose(rx, rx_expected, atol=1e-10)
    assert np.allclose(ry, ry_expected, atol=1e-10)
    if kx == ky:
        # physical diagonal: R_x = R_y = A sin(phase) / sqrt(2)
        assert np.allclose(rx, ry, atol=1e-10)
    # local orientation from the monogenic signal
    np.testing.assert_allclose(np.arctan2(ry, rx)[np.abs(rx) > 0.1] % np.pi, np.arctan2(fy0, fx0) % np.pi)

    # in index space, the wave is not diagonal: ignoring the steps gives a wrong result
    rx_idx, ry_idx = ft.riesz2d(sig)
    assert not np.allclose(rx_idx, rx_expected, atol=1e-3)
    assert not np.allclose(ry_idx, ry_expected, atol=1e-3)


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("symmetrize", [False, True])
def test_riesz2d_matches_hilbert(shape, symmetrize):
    # an array varying along only one axis: the Riesz transform reduces to the Hilbert transform
    N0, N1 = shape
    x = np.arange(N1) * 0.13
    y = np.arange(N0) * 0.41
    sig_x = np.random.rand(N1)
    sig_y = np.random.rand(N0)

    rx, ry = ft.riesz2d(np.tile(sig_x, (N0, 1)), x=x, y=y, symmetrize=symmetrize)
    hil_x = np.imag(ft.hilbert(sig_x, symmetrize=symmetrize))
    assert np.allclose(rx, hil_x[np.newaxis, :])
    assert np.allclose(ry, 0)

    rx, ry = ft.riesz2d(np.tile(sig_y[:, np.newaxis], (1, N1)), x=x, y=y, symmetrize=symmetrize)
    hil_y = np.imag(ft.hilbert(sig_y, symmetrize=symmetrize))
    assert np.allclose(rx, 0)
    assert np.allclose(ry, hil_y[:, np.newaxis])


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("symmetrize", [False, True])
def test_riesz2d_transpose(shape, symmetrize):
    # exchanging the roles of x and y exchanges R_x and R_y
    x, y, sig = generate_sig2D(shape)
    rx, ry = ft.riesz2d(sig, x=x, y=y, symmetrize=symmetrize)
    rx_t, ry_t = ft.riesz2d(sig.T, x=y, y=x, symmetrize=symmetrize)
    assert np.allclose(rx_t, ry.T) and np.allclose(ry_t, rx.T)


@pytest.mark.parametrize("shape", shapes_to_test)
def test_riesz2d_reversed_coordinates(shape):
    # reversing an axis and its coordinates describes the same field
    x, y, sig = generate_sig2D(shape)
    rx, ry = ft.riesz2d(sig, x=x, y=y)
    rx_r, ry_r = ft.riesz2d(sig[::-1, ::-1], x=x[::-1], y=y[::-1])
    assert np.allclose(rx_r, rx[::-1, ::-1]) and np.allclose(ry_r, ry[::-1, ::-1])


# odd shapes: no Nyquist component, so the identities below are exact
@pytest.mark.parametrize("shape", [(63, 31), (17, 255), (21, 21)])
def test_riesz2d_energy_and_square(shape):
    x, y, sig = generate_sig2D(shape)
    sig = sig - sig.mean()
    rx, ry = ft.riesz2d(sig, x=x, y=y)
    # |k_x/k|^2 + |k_y/k|^2 = 1: the energy is conserved
    assert np.isclose(np.sum(rx**2 + ry**2), np.sum(sig**2))
    # R_x^2 + R_y^2 = -Id
    rxx, _ = ft.riesz2d(rx, x=x, y=y)
    _, ryy = ft.riesz2d(ry, x=x, y=y)
    assert np.allclose(rxx + ryy, -sig)


@pytest.mark.parametrize("shape", shapes_to_test)
def test_riesz2d_remove_mean(shape):
    x, y, sig = generate_sig2D(shape)
    rx, ry = ft.riesz2d(sig + 3., x=x, y=y, remove_mean=False)
    rx0, ry0 = ft.riesz2d(sig, x=x, y=y)
    # the k = 0 component is discarded anyway
    assert np.allclose(rx, rx0) and np.allclose(ry, ry0)


@pytest.mark.parametrize("shape", shapes_to_test)
def test_riesz2d_symmetrize_output(shape):
    x, y, sig = generate_sig2D(shape)
    rx, ry = ft.riesz2d(sig, x=x, y=y, symmetrize=True)
    assert rx.shape == sig.shape and ry.shape == sig.shape
    assert np.isrealobj(rx) and np.isrealobj(ry)


def test_riesz2d_invalid_input():
    with pytest.raises(ValueError):
        ft.riesz2d(np.ones((8, 8), dtype=complex))
    with pytest.raises(ValueError):
        ft.riesz2d(np.ones(8))
    with pytest.raises(ValueError):
        ft.riesz2d(np.ones((4, 4, 4)))


### MONOGENIC SIGNAL

def wrapped(phase):
    return np.angle(np.exp(1j*phase))


# (N0, N1, dy, dx, kx, ky) as in diagonal_grids_to_test, adding wave vectors that are not in the (-pi/2, pi/2] half plane
monogenic_waves_to_test = diagonal_grids_to_test + [(21, 51, 5 / 21, 5 / 51, -4, 3),
                                                    (20, 50, 0.25, 0.1, -3, -3),
                                                    (20, 50, 0.25, 0.1, 0, 3),
                                                    (20, 50, 0.25, 0.1, 0, -3),
                                                    (20, 50, 0.25, 0.1, 4, 0)]


orientation_references_to_test = [0., np.pi/2, -np.pi/3, 2.]


def plane_wave_monogenic(N0, N1, dy, dx, kx, ky, orientation_reference):
    # a plane wave with kx, ky periods along x, y, and the expected orientation and sign of the phase
    # (the wave is described with the wave vector +-k whose orientation is within pi/2 of orientation_reference)
    x = np.arange(N1) * dx
    y = np.arange(N0) * dy
    fx0, fy0 = kx / ft.span(x), ky / ft.span(y)
    Y, X = np.meshgrid(y, x, indexing='ij')
    phase_wave = 2*np.pi*(fx0*X + fy0*Y) + 0.7
    theta = np.arctan2(fy0, fx0)
    # True if k is (up to rounding) at pi/2 of the reference: the sign is then not well-defined
    ambiguous = np.isclose(np.cos(theta - orientation_reference), 0, atol=1e-9)
    sign = 1 if np.cos(theta - orientation_reference) > 0 else -1
    if sign == -1:
        theta += np.pi
    theta = orientation_reference + wrapped(theta - orientation_reference)
    return x, y, fx0, fy0, 1.3 * np.cos(phase_wave), phase_wave, theta, sign, ambiguous


@pytest.mark.parametrize("N0, N1, dy, dx, kx, ky", monogenic_waves_to_test)
@pytest.mark.parametrize("orientation_reference", orientation_references_to_test)
def test_monogenic2d_plane_wave(N0, N1, dy, dx, kx, ky, orientation_reference):
    x, y, fx0, fy0, sig, phase_wave, theta, sign, ambiguous = \
        plane_wave_monogenic(N0, N1, dy, dx, kx, ky, orientation_reference)
    amplitude, phase, orientation = ft.monogenic2d(sig, x=x, y=y, orientation_reference=orientation_reference)

    assert np.allclose(amplitude, 1.3)
    defined = np.abs(np.sin(phase)) > 0.1  # where the orientation is defined
    if ambiguous:
        # k at pi/2 of the reference: the sign of the phase is set by rounding errors,
        # but the phase vector phi * (cos(theta), sin(theta)) is phase_wave * k/|k|
        assert np.allclose(np.cos(orientation[defined] - orientation_reference), 0)
        k_direction = np.array([fx0, fy0]) / np.hypot(fx0, fy0)
        phase_along_k = phase * (np.cos(orientation) * k_direction[0] + np.sin(orientation) * k_direction[1])
        assert np.allclose(wrapped(phase_along_k - phase_wave), 0, atol=1e-10)
        return

    assert np.allclose(wrapped(phase - sign*phase_wave), 0, atol=1e-10)
    assert np.allclose(orientation[defined], theta)


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("symmetrize", [False, True])
@pytest.mark.parametrize("orientation_reference", orientation_references_to_test)
def test_monogenic2d_conventions(shape, symmetrize, orientation_reference):
    # f = A cos(phi), R_x f = A sin(phi) cos(theta), R_y f = A sin(phi) sin(theta), with the documented ranges
    x, y, sig = generate_sig2D(shape)
    amplitude, phase, orientation = ft.monogenic2d(sig, x=x, y=y, symmetrize=symmetrize,
                                                   orientation_reference=orientation_reference)
    rx, ry = ft.riesz2d(sig, x=x, y=y, symmetrize=symmetrize)

    assert amplitude.shape == phase.shape == orientation.shape == sig.shape
    assert np.allclose(amplitude * np.cos(phase), sig - sig.mean())
    assert np.allclose(amplitude * np.sin(phase) * np.cos(orientation), rx)
    assert np.allclose(amplitude * np.sin(phase) * np.sin(orientation), ry)
    assert (amplitude >= 0).all()
    assert ((-np.pi < phase) & (phase <= np.pi)).all()
    assert ((orientation_reference - np.pi/2 < orientation) & (orientation <= orientation_reference + np.pi/2)).all()


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("symmetrize", [False, True])
def test_monogenic2d_matches_monogenic1d(shape, symmetrize):
    N0, N1 = shape
    x = np.arange(N1) * 0.13
    y = np.arange(N0) * 0.41
    sig_x = np.random.rand(N1)
    sig_y = np.random.rand(N0)

    # varying along x: theta = 0, same amplitude and phase as in 1-D
    amplitude, phase, orientation = ft.monogenic2d(np.tile(sig_x, (N0, 1)), x=x, y=y, symmetrize=symmetrize)
    amplitude_1d, phase_1d = ft.monogenic1d(sig_x, symmetrize=symmetrize)
    assert np.allclose(amplitude, amplitude_1d[np.newaxis, :])
    assert np.allclose(wrapped(phase - phase_1d[np.newaxis, :]), 0)
    assert np.allclose(orientation, 0)

    # varying along y: theta = +-pi/2 is at the edge of the default convention, so the sign of the phase is not
    # well-defined, but the phase vector phi * (cos(theta), sin(theta)) is (0, phase_1d)
    amplitude, phase, orientation = ft.monogenic2d(np.tile(sig_y[:, np.newaxis], (1, N1)), x=x, y=y,
                                                   symmetrize=symmetrize)
    amplitude_1d, phase_1d = ft.monogenic1d(sig_y, symmetrize=symmetrize)
    assert np.allclose(amplitude, amplitude_1d[:, np.newaxis])
    assert np.allclose(np.abs(np.cos(orientation)), 0)
    assert np.allclose(phase * np.cos(orientation), 0)
    assert np.allclose(wrapped(phase * np.sin(orientation) - phase_1d[:, np.newaxis]), 0)
    # with orientation_reference = pi/2, there is no ambiguity: theta = pi/2 and the phase is the 1-D one
    amplitude, phase, orientation = ft.monogenic2d(np.tile(sig_y[:, np.newaxis], (1, N1)), x=x, y=y,
                                                   symmetrize=symmetrize, orientation_reference=np.pi/2)
    assert np.allclose(orientation, np.pi/2)
    assert np.allclose(wrapped(phase - phase_1d[:, np.newaxis]), 0)


### LOCAL FREQUENCY

@pytest.mark.parametrize("N0, N1, dy, dx, kx, ky", monogenic_waves_to_test)
@pytest.mark.parametrize("orientation_reference", orientation_references_to_test)
def test_local_frequency2d_plane_wave(N0, N1, dy, dx, kx, ky, orientation_reference):
    x, y, fx0, fy0, sig, phase_wave, theta, sign, ambiguous = \
        plane_wave_monogenic(N0, N1, dy, dx, kx, ky, orientation_reference)
    fx, fy = ft.local_frequency2d(sig, x=x, y=y, orientation_reference=orientation_reference)
    error_plus = np.hypot(fx - fx0, fy - fy0)
    error_minus = np.hypot(fx + fx0, fy + fy0)
    if ambiguous:
        # the sign of the wave vector is set by rounding errors
        assert np.allclose(np.minimum(error_plus, error_minus), 0, atol=1e-10)
    else:
        assert np.allclose(error_plus if sign == 1 else error_minus, 0, atol=1e-10)


def smooth_sig1D(N):
    # a smooth periodic signal (a few low modes)
    n = np.arange(N)
    return np.cos(2*np.pi*3*n/N + 0.4) + 0.6*np.cos(2*np.pi*5*n/N + 0.7) + 0.2*np.sin(2*np.pi*2*n/N)


@pytest.mark.parametrize("shape", shapes_to_test)
@pytest.mark.parametrize("symmetrize", [False, True])
def test_local_frequency2d_matches_local_frequency1d(shape, symmetrize):
    N0, N1 = shape
    x = np.arange(N1) * 0.13
    y = np.arange(N0) * 0.41

    # varying along x
    sig_x = smooth_sig1D(N1)
    fx, fy = ft.local_frequency2d(np.tile(sig_x, (N0, 1)), x=x, y=y, symmetrize=symmetrize)
    assert np.allclose(fx, ft.local_frequency1d(sig_x, x=x, symmetrize=symmetrize)[np.newaxis, :])
    assert np.allclose(fy, 0)

    # varying along y (with orientation_reference = pi/2, so that the sign is well-defined)
    sig_y = smooth_sig1D(N0)
    fx, fy = ft.local_frequency2d(np.tile(sig_y[:, np.newaxis], (1, N1)), x=x, y=y, symmetrize=symmetrize,
                                  orientation_reference=np.pi/2)
    assert np.allclose(fx, 0)
    assert np.allclose(fy, ft.local_frequency1d(sig_y, x=y, symmetrize=symmetrize)[:, np.newaxis])


@pytest.mark.parametrize("symmetrize", [False, True])
def test_local_frequency2d_curved_fringes(symmetrize):
    # curved fringes cos(2 pi (a x^2 + b y)), on a grid with dx != dy: the local wave vector is (2 a x, b).
    # x is centered on 0, so that the wave vector is along y at x = 0, where it crosses the edge of the default
    # convention (orientation_reference = 0): its sign then flips.
    N0, N1 = 160, 200
    x = (np.arange(N1) - N1 // 2) * 0.05
    y = np.arange(N0) * 0.08
    Y, X = np.meshgrid(y, x, indexing='ij')
    a, b = 0.15, 1.1
    sig = np.cos(2*np.pi*(a*X**2 + b*Y) + 0.3)
    fx_expected, fy_expected = 2*a*X, b * np.ones_like(X)
    inside = (slice(N0//8, -N0//8), slice(N1//8, -N1//8))  # away from the boundary effects of the transform
    # (the mirroring of symmetrize=True forces the phase to 0 or pi at the edges, which reaches further inside)

    # orientation_reference = pi/2, along the wave vector: no flip
    fx, fy = ft.local_frequency2d(sig, x=x, y=y, symmetrize=symmetrize, orientation_reference=np.pi/2)
    assert np.abs(fx - fx_expected)[inside].max() < 0.02
    assert np.abs(fy - fy_expected)[inside].max() < 0.04

    # orientation_reference = 0: the wave vector is the one with fx >= 0
    fx, fy = ft.local_frequency2d(sig, x=x, y=y, symmetrize=symmetrize)
    sign = np.where(X >= 0, 1, -1)
    away_from_flip = np.abs(X) > 0.2
    assert np.abs(fx - sign*fx_expected)[inside][away_from_flip[inside]].max() < 0.02
    assert np.abs(fy - sign*fy_expected)[inside][away_from_flip[inside]].max() < 0.04


@pytest.mark.parametrize("shape", shapes_to_test)
def test_local_frequency2d_transpose(shape):
    # exchanging the roles of x and y exchanges f_x and f_y (and theta -> pi/2 - theta)
    x, y, sig = generate_sig2D(shape)
    fx, fy = ft.local_frequency2d(sig, x=x, y=y, orientation_reference=0.3)
    fx_t, fy_t = ft.local_frequency2d(sig.T, x=y, y=x, orientation_reference=np.pi/2 - 0.3)
    assert np.allclose(fx_t, fy.T) and np.allclose(fy_t, fx.T)


@pytest.mark.parametrize("peak_depth_dB", [0, -10, None])
def test_peak_contour2d_needs_a_positive_depth(peak_depth_dB):
    with pytest.raises(ValueError, match='peak_depth_dB'):
        ft.peak_contour2d(0., 0., np.ones((8, 10)), peak_depth_dB)


def test_peak_contour2d_needs_a_2d_array():
    with pytest.raises(ValueError, match='2D'):
        ft.peak_contour2d(0., 0., np.ones((2, 8, 10)), 20)


### PEAKS: their depth is in decibels of the PSD, a power (10 dB: a tenth)

@pytest.mark.parametrize('depth_dB', [10, 20])
def test_peak_contour2d_depth_is_in_decibels_of_the_psd(depth_dB):
    # a gaussian peak exp(-r**2 / 2) is depth_dB below its top on the circle r**2 = 2 ln(10) depth_dB / 10
    x = np.linspace(-5, 5, 201)
    y = np.linspace(-5, 5, 161)
    psd = np.exp(-(x[np.newaxis, :] ** 2 + y[:, np.newaxis] ** 2) / 2)
    radius2 = 2 * np.log(10) * depth_dB / 10
    contours = ft.peak_contour2d(0., 0., psd, depth_dB, x=x, y=y, peak_max_area=np.inf)
    assert len(contours) == 1
    assert contours[0].area == pytest.approx(np.pi * radius2, rel=1e-2)


### NFFT SMALLER THAN THE ARRAY: its first nfft samples along each axis are transformed

@pytest.mark.parametrize('function', [ft.ft2d, ft.rft2d, ft.psd2d, ft.rpsd2d])
@pytest.mark.parametrize('window', ['boxcar', 'hann'])
@pytest.mark.parametrize('zpf', [1, 2])
def test_nfft_smaller_than_the_array_transforms_its_first_samples(function, window, zpf):
    z = 2. + np.random.default_rng(1).normal(size=(64, 80))
    np.testing.assert_allclose(function(z, window=window, nfft=(32, 40), zpf=zpf),
                               function(z[:32, :40], window=window, zpf=zpf))
    # along one axis only
    np.testing.assert_allclose(function(z, window=window, nfft=(64, 50), zpf=zpf),
                               function(z[:, :50], window=window, zpf=zpf))


def test_psd2d_has_the_power_of_the_array_whatever_nfft():
    # white noise of variance 1: the PSD with nfft = (32, 40) was 4 times too small
    z = np.random.default_rng(1).normal(size=(64, 80))
    for nfft in [None, (32, 40), (64, 40), (128, 160)]:
        psd = ft.psd2d(z, nfft=nfft)
        assert np.mean(psd) == pytest.approx(1., rel=0.05)
