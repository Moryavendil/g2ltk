import g2ltk.fourier as ft
import numpy as np
import pytest
from scipy import fft
from scipy import signal

np.random.seed(19970510)

def generate_sig1D(npts):
    t = np.linspace(0., 15.75234, npts, endpoint=False)
    freq1 = 1.
    phi1 = 0.4
    freq2 = 2.5
    phi2 = 0.7

    a1 = 1.
    a2 = 0.6

    anoise = 0.1

    sig = a1*np.cos(2*np.pi*freq1*t+phi1) + a2*np.cos(2*np.pi*freq2*t+phi2) + anoise*np.random.rand(len(t))

    return t, sig

N_to_test = [20, 63, 1024, 16384] # small to big, even and odd
window_to_test = ['boxcar', 'hann', 'hamming', 'tukey', 'blackman', 'flattop']
zpf_to_test = [1, 2, 3, 4, 16] # small to big, even and odd

@pytest.mark.parametrize("N", N_to_test)
def test_dual1d(N):
    t, sig = generate_sig1D(N)

    assert np.isclose(ft.dual1d(t), fft.fftshift(fft.fftfreq(len(t), t[1]-t[0]))).all()


@pytest.mark.parametrize("N", N_to_test)
def test_rdual1d(N):
    t, sig = generate_sig1D(N)

    assert np.isclose(ft.rdual1d(t), fft.rfftfreq(len(t), t[1]-t[0])).all()

@pytest.mark.parametrize("N", N_to_test)
def test_ft1d(N):
    t, sig = generate_sig1D(N)
    sig_ft_scipy = fft.fft(sig)
    sig_ft_g2l = ft.ft1d(sig, x=t, remove_mean=False)

    assert np.isclose(fft.fftshift(sig_ft_scipy) * ft.step(t), sig_ft_g2l).all()

@pytest.mark.parametrize("N", N_to_test)
def test_ft1d_axis0(N):
    t, sig = generate_sig1D(N)

    axis = 0
    shapes = [(N, 1), (N, 1, 1), (N, 1, 1, 1)]
    for shape in shapes:
        sig = sig.reshape(shape)
        sig_ft_scipy = fft.fft(sig, axis=axis)
        sig_ft_g2l = ft.ft1d(sig, x=t, remove_mean=False, axis=axis)

        assert np.isclose(fft.fftshift(sig_ft_scipy) * ft.step(t), sig_ft_g2l).all()

@pytest.mark.parametrize("N", N_to_test)
def test_ft1d_axis1(N):
    t, sig = generate_sig1D(N)

    axis = 1
    shapes = [(1, N), (1, N, 1), (1, N, 1, 1)]
    for shape in shapes:
        sig = sig.reshape(shape)
        sig_ft_scipy = fft.fft(sig, axis=axis)
        sig_ft_g2l = ft.ft1d(sig, x=t, remove_mean=False, axis=axis)

        assert np.isclose(fft.fftshift(sig_ft_scipy) * ft.step(t), sig_ft_g2l).all()

@pytest.mark.parametrize("N", N_to_test)
def test_ift1d(N):
    t, sig = generate_sig1D(N)
    f = ft.dual1d(t)
    sig_ft_g2l = ft.ft1d(sig, x=t, remove_mean=False)

    assert np.isclose(sig, ft.ift1d(sig_ft_g2l, f)).all()

@pytest.mark.parametrize("N", N_to_test)
def test_rft1d(N):
    t, sig = generate_sig1D(N)

    ft_scipy = np.fft.rfft(sig)
    ft_g2l = ft.rft1d(sig, x=t, remove_mean=False)

    assert np.isclose(ft_g2l, ft_scipy*ft.step(t)).all()

@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("window", window_to_test)
def test_psd1d_definition(N, window):
    t, sig = generate_sig1D(N)

    ft_g2l = ft.ft1d(sig, x=t, remove_mean=False, window=window)
    psd_g2l_alter = np.abs(ft_g2l)**2 * ft.window_factor1d(window, N) / (len(t)*ft.step(t))

    psd_g2l = ft.psd1d(sig, x=t, remove_mean=False, window=window)

    assert np.isclose(psd_g2l_alter, psd_g2l).all()



@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("zero_pad_factor", zpf_to_test)
def test_psd1d_periodogram(N, window, zero_pad_factor):
    t, sig = generate_sig1D(N)
    psd_g2l = ft.psd1d(sig, x=t, remove_mean=True, window=window, zero_pad_factor=zero_pad_factor)

    fs = 1/(t[1]-t[0])
    f_scipy, psd_scipy =  signal.periodogram(sig, fs=fs, window=window,
                                             nfft=len(sig)*zero_pad_factor,
                                             return_onesided=False, scaling='density', detrend='constant')
    f_scipy, psd_scipy = fft.fftshift(f_scipy), fft.fftshift(psd_scipy)

    assert np.isclose(psd_scipy, psd_g2l).all()


@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("zero_pad_factor", zpf_to_test)
def test_rpsd1d_periodogram(N, window, zero_pad_factor):
    t, sig = generate_sig1D(N)
    rpsd_g2l = ft.rpsd1d(sig, x=t, remove_mean=True, window=window, zero_pad_factor=zero_pad_factor)

    fs = 1/(t[1]-t[0])
    f_scipy, rpsd_scipy =  signal.periodogram(sig, fs=fs, window=window,
                                             nfft=len(sig)*zero_pad_factor,
                                             return_onesided=True, scaling='density', detrend='constant')

    assert len(rpsd_scipy) == len(rpsd_g2l)
    assert np.isclose(f_scipy, ft.rdual1d(t, zero_pad_factor=zero_pad_factor)).all()
    assert np.isclose(rpsd_scipy, rpsd_g2l).all()


@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("zpf", zpf_to_test)
def test_welch1d_compat(N, window, zpf):
    t, sig = generate_sig1D(N)
    psd_g2l = ft.psd1d(sig, x=t, remove_mean=True, window=window, zpf=zpf)
    welch_g2l = ft.welch1d(sig, x=t, remove_mean=True, window=window, zpf=zpf, welch_factor=1)
    assert np.allclose(psd_g2l, welch_g2l)


@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("window", window_to_test)
@pytest.mark.parametrize("zpf", zpf_to_test)
def test_rwelch1d_compat(N, window, zpf):
    t, sig = generate_sig1D(N)
    rpsd_g2l = ft.rpsd1d(sig, x=t, remove_mean=True, window=window, zpf=zpf)
    welch_g2l = ft.rwelch1d(sig, x=t, remove_mean=True, window=window, zpf=zpf, welch_factor=1)
    assert np.allclose(rpsd_g2l, welch_g2l)


def test_estimatesignalfrequency():
    # we test if we are able to find the frequency on a sinusoid drowned in a gaussian uncorrelated noise
    # with signal / noise ratio snr
    snr = 0.25
    x = np.linspace(0, 10, 2048, endpoint=False)
    f_true = 0.812
    z = np.sin(2*np.pi*f_true*x) + np.random.randn(len(x)) / snr
    f_est = ft.estimate_signal_frequency(z, x=x,
    window='boxcar', zero_pad_factor=8, bounds=None)

    max_acceptable_error = 1/ft.span(x)
    assert np.abs(f_true - f_est) < max_acceptable_error


### MONOGENIC SIGNAL (analytic signal)

@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("symmetrize", [False, True])
def test_monogenic1d_wraps_hilbert(N, symmetrize):
    t, sig = generate_sig1D(N)
    amplitude, phase = ft.monogenic1d(sig, symmetrize=symmetrize)
    analytic = ft.hilbert(sig, symmetrize=symmetrize)
    assert np.allclose(amplitude, np.abs(analytic)) and np.allclose(phase, np.angle(analytic))
    # sig = amplitude * cos(phase)
    assert np.allclose(amplitude * np.cos(phase), sig - sig.mean())
    assert (amplitude >= 0).all() and (np.abs(phase) <= np.pi).all()


@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("k", [1, 3, -5])
def test_monogenic1d_wave(N, k):
    # on-grid wave: constant amplitude, linear phase
    # (for k < 0, the wave is written with a positive frequency: cos(-2 pi |k| n/N + 0.7) = cos(2 pi |k| n/N - 0.7))
    n = np.arange(N)
    phase_wave = 2*np.pi*k*n/N + 0.7
    phase_expected = np.sign(k) * phase_wave
    amplitude, phase = ft.monogenic1d(1.3 * np.cos(phase_wave))
    assert np.allclose(amplitude, 1.3)
    assert np.allclose(np.angle(np.exp(1j*(phase - phase_expected))), 0, atol=1e-10)


@pytest.mark.parametrize("N", N_to_test)
@pytest.mark.parametrize("k", [1, 3, -5])
def test_local_frequency1d_wave(N, k):
    x = np.arange(N) * 0.13
    sig = np.cos(2*np.pi*k*np.arange(N)/N + 0.7)
    assert np.allclose(ft.local_frequency1d(sig, x=x), abs(k) / ft.span(x))
    assert np.allclose(ft.local_frequency1d(sig), abs(k) / N)


@pytest.mark.parametrize("symmetrize", [False, True])
def test_local_frequency1d_chirp(symmetrize):
    # linear chirp: the local frequency is f0 + alpha x
    N = 512
    x = np.arange(N) * 0.02
    f0, alpha = 2., 0.8
    sig = np.cos(2*np.pi*(f0*x + alpha*x**2/2))
    local_frequency = ft.local_frequency1d(sig, x=x, symmetrize=symmetrize)
    inside = slice(N//8, -N//8)  # away from the boundary effects of the transform
    assert np.allclose(local_frequency[inside], (f0 + alpha*x)[inside], rtol=0.01)


def test_local_frequency1d_irregular_x():
    # the derivative is taken with respect to x, even if it is irregularly spaced
    N = 256
    sig = np.cos(2*np.pi*4*np.arange(N)/N)
    x = np.arange(N) * 0.1
    x_irregular = x + 0.02*np.sin(2*np.pi*np.arange(N)/N)
    assert np.allclose(ft.local_frequency1d(sig, x=x_irregular),
                       np.gradient(2*np.pi*4*np.arange(N)/N, x_irregular) / (2*np.pi))


@pytest.mark.parametrize("peak_depth_dB", [0, -10, None])
def test_peak_contour1d_needs_a_positive_depth(peak_depth_dB):
    t, sig = generate_sig1D(1024)
    with pytest.raises(ValueError, match='peak_depth_dB'):
        ft.peak_contour1d(1., ft.rpsd1d(sig, t), peak_depth_dB=peak_depth_dB, x=ft.rdual1d(t))


### PEAKS: their depth is in decibels of the PSD, a power (10 dB: a tenth)

@pytest.mark.parametrize('depth_dB', [10, 20, 40])
def test_peak_depth_is_in_decibels_of_the_psd(depth_dB):
    # a gaussian peak exp(-f**2 / 2) is depth_dB below its top (10**(-depth_dB / 10) times) at f**2 = 2 ln(10) depth_dB / 10
    f = np.linspace(-10, 10, 20001)
    psd = np.exp(-f ** 2 / 2)
    expected = np.sqrt(2 * np.log(10) * depth_dB / 10)
    before, after = ft.peak_contour1d(0., psd, peak_depth_dB=depth_dB, x=f)
    assert before == pytest.approx(-expected, abs=1e-3)
    assert after == pytest.approx(expected, abs=1e-3)
    vicinity = ft.peak_vicinity1d(0., psd, peak_depth_dB=depth_dB, x=f)
    assert f[vicinity].min() == pytest.approx(-expected, abs=1e-3) and f[vicinity].max() == pytest.approx(expected, abs=1e-3)


### NFFT SMALLER THAN THE SIGNAL: its first nfft samples are transformed

def signal_with_a_mean(n=1000):
    t = np.arange(n) * 0.01
    return t, 2. + np.sin(2 * np.pi * 7.3 * t) + 0.3 * np.random.default_rng(0).normal(size=n)


@pytest.mark.parametrize('function', [ft.ft1d, ft.rft1d, ft.psd1d, ft.rpsd1d])
@pytest.mark.parametrize('window', ['boxcar', 'hann'])
@pytest.mark.parametrize('zpf', [1, 4])
def test_nfft_smaller_than_the_signal_transforms_its_first_samples(function, window, zpf):
    # the window, the mean removed and the normalization are those of these samples (whatever the zero padding)
    t, sig = signal_with_a_mean()
    np.testing.assert_allclose(function(sig, t, window=window, nfft=500, zpf=zpf),
                               function(sig[:500], t[:500], window=window, zpf=zpf))


@pytest.mark.parametrize('nfft, zpf, window', [(None, 1, 'boxcar'), (500, 1, 'boxcar'), (500, 4, 'boxcar'),
                                               (500, 1, 'hann'), (2000, 1, 'boxcar')])
def test_psd_has_the_power_of_the_signal_whatever_nfft(nfft, zpf, window):
    # a sine of amplitude 1 has a mean power of 1/2 (Parseval): the PSD with nfft = 500 was half of it
    t = np.arange(1000) * 0.01
    sig = np.sin(2 * np.pi * 7.3 * t)
    f = ft.rdual1d(t, nfft=nfft, zpf=zpf)
    assert np.sum(ft.rpsd1d(sig, t, window=window, nfft=nfft, zpf=zpf)) * ft.step(f) == pytest.approx(0.5, rel=1e-2)


### WELCH: segments of nfft / welch_factor samples, rounded to the nearest integer, welch_factor >= 1

def test_welch1d_and_rwelch1d_use_the_same_segments():
    # nfft / welch_factor = 666.7: welch1d took segments of 666 samples, rwelch1d of 667
    sig = np.random.default_rng(0).normal(size=1000)
    two_sided = ft.welch1d(sig, welch_factor=1.5)
    one_sided = ft.rwelch1d(sig, welch_factor=1.5)
    f = ft.dual1d(np.arange(1000))
    # a real signal: the one-sided PSD is twice the two-sided one, between 0 and the Nyquist frequency
    np.testing.assert_allclose(one_sided[1:-1], 2 * two_sided[f > 0])


@pytest.mark.parametrize('function', [ft.welch1d, ft.rwelch1d, ft.psd, ft.rpsd])
@pytest.mark.parametrize('welch_factor', [0.5, 0, -2, float('nan')])
def test_welch_factor_below_1_raises(function, welch_factor):
    # scipy failed with "nfft must be greater than or equal to nperseg", which does not name welch_factor
    with pytest.raises(ValueError, match='welch_factor must be at least 1'):
        function(np.random.default_rng(0).normal(size=100), welch_factor=welch_factor)


def test_welch_factor_that_leaves_no_sample_or_is_not_a_number_raises():
    sig = np.random.default_rng(0).normal(size=100)
    with pytest.raises(ValueError, match='no sample'):
        ft.welch1d(sig, welch_factor=1000)
    with pytest.raises(TypeError, match='welch_factor must be a number'):
        ft.rwelch1d(sig, welch_factor='2')
