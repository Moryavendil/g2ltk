import warnings

import numpy as np

from g2ltk import arrtools, G2LWarning

def test_step():
    dx = 1.234
    arr = np.arange(0, 2, dx)
    assert np.isclose(arrtools.step(arr),  dx)

def test_span():
    valmin, targetspan = -3467.34, 238.239
    arr = np.linspace(valmin, valmin + targetspan, 199, endpoint=False)
    assert np.isclose(arrtools.span(arr),  targetspan)


import pytest

from g2ltk import customlog


@pytest.fixture(autouse=True)
def info_logs():
    # The tests below check the logged warnings and errors
    with customlog.verbosity('info'):
        yield


### REGULAR SPACING, STEP AND SPAN

@pytest.mark.parametrize('arr, expected', [
    (np.arange(5.), True),
    (np.array([3., 2., 1.]), False),  # decreasing
    (np.array([0., 1., 3.]), False),
    (np.array([1.]), False),  # spacing not defined
    (np.array([]), False),
])
def test_is_regularly_spaced(arr, expected):
    assert arrtools.is_regularly_spaced(arr) == expected


def test_step_none():
    assert arrtools.step(None) == 1.


@pytest.mark.parametrize('arr', [np.array([2.]), np.array([])])
def test_step_of_less_than_two_points(arr):
    with pytest.raises(ValueError, match='at least 2'):
        arrtools.step(arr)


def test_step_of_constant_array():
    with np.errstate(all='raise'):  # no division by zero
        with pytest.raises(ValueError, match='mean spacing of 0'):
            arrtools.step(np.ones(4))


def test_step_of_decreasing_array():
    with warnings.catch_warnings():
        warnings.simplefilter('error', G2LWarning)  # regularly spaced, only decreasing: no warning
        assert arrtools.step(np.array([3., 2., 1., 0.])) == pytest.approx(-1.)


def test_step_of_irregular_array():
    with pytest.warns(G2LWarning, match='not regularly spaced'):
        assert arrtools.step(np.array([0., 1., 3.])) == pytest.approx(1.5)


def test_span_is_one_step_more_than_max_minus_min():
    assert arrtools.span(np.arange(5.)) == pytest.approx(5.)


def test_span_none_raises():
    # It returned 1 with a warning: the span of coordinates that are not given depends on their number
    with pytest.raises(TypeError, match='None'):
        arrtools.span(None)


def test_argval():
    arr = np.array([0., 0.5, 2., 3.])
    assert arrtools.argval(arr, 1.9) == 2
    assert arrtools.argval(arr, -10) == 0


### ROOTS

def test_interp_roots():
    x = np.array([0., 1., 2., 3., 4.])
    y = np.array([-1., 1., 0., -3., 1.])  # sign change in [0, 1], exact zero at 2, sign change in [3, 4]
    np.testing.assert_allclose(arrtools.interp_roots(y, x), [0.5, 2., 3.75])


def test_interp_roots_default_x():
    np.testing.assert_allclose(arrtools.interp_roots(np.array([-1., 3.])), [0.25])


def test_interp_unexplicit_roots_default_x():
    np.testing.assert_allclose(arrtools.interp_implicit_roots(np.array([-1., 3.])), [0.25])


### DERIVATIVES

def test_der_default_x():
    y = np.arange(6.) ** 2
    np.testing.assert_allclose(arrtools.der(y), np.gradient(y))
    np.testing.assert_allclose(arrtools.der(y, order=2), 2.)
    np.testing.assert_allclose(arrtools.der(y, acc=2), arrtools.der(y, x=np.arange(6.), acc=2))


def test_der_with_grid():
    x = np.linspace(0, 1, 11)
    np.testing.assert_allclose(arrtools.der(x ** 2, x), np.gradient(x ** 2, x))
    np.testing.assert_allclose(arrtools.der(x ** 2, x)[1:-1], 2 * x[1:-1])  # exact inside, 1st order at the edges
    np.testing.assert_allclose(arrtools.der(x ** 2, x, order=2), 2.)
    np.testing.assert_allclose(arrtools.der(x ** 2, x[1] - x[0], order=2), 2.)  # grid spacing instead of grid


### EXTREMA AND PEAKS

def test_find_extrema():
    x = np.linspace(0, 2 * np.pi, 1001)
    y = np.sin(x)
    minimums, maximums = arrtools.find_extrema(y, x, peak_category='minmax')
    np.testing.assert_allclose(maximums, [np.pi / 2], atol=1e-3)
    np.testing.assert_allclose(minimums, [3 * np.pi / 2], atol=1e-3)


def test_find_global_max_subpixel():
    x = np.arange(20.)
    y = arrtools.gaussian(x, mu=7.3, sigma=2.)
    assert arrtools.find_global_max(y, x) == pytest.approx(7.3, abs=0.05)


def test_find_global_peak_categories():
    x = np.arange(20.)
    y = arrtools.gaussian_unnormalized(x, mu=5.2, sigma=2.) - 2 * arrtools.gaussian_unnormalized(x, mu=13.6, sigma=2.)
    assert arrtools.find_global_peak(y, x, peak_category='max') == pytest.approx(5.2, abs=0.05)
    assert arrtools.find_global_peak(y, x, peak_category='min') == pytest.approx(13.6, abs=0.05)
    assert arrtools.find_global_peak(y, x, peak_category='raw') == pytest.approx(13.6, abs=0.05)  # largest |y|


def test_find_global_peak_unsupported_category():
    with pytest.raises(ValueError, match='foo'):
        arrtools.find_global_peak(np.arange(5.), peak_category='foo')


### EXTENT

def test_correct_extent():
    x, y = np.arange(4.), np.arange(3.)
    assert arrtools.correct_extent(x, y, origin='upper') == (-0.5, 3.5, 2.5, -0.5)
    assert arrtools.correct_extent(x, y, origin='lower') == (-0.5, 3.5, -0.5, 2.5)


def test_correct_extent_unsupported_origin():
    with pytest.raises(ValueError, match='Upper'):
        arrtools.correct_extent(np.arange(4.), np.arange(3.), origin='Upper')



### DECIBELS

def test_attenuate_power():
    # a power: 10 dB divide it by 10
    assert arrtools.attenuate_power(1., 10) == pytest.approx(0.1)
    assert arrtools.attenuate_power(1., 20) == pytest.approx(0.01)
    assert arrtools.attenuate_power(3., 0) == pytest.approx(3.)
    assert arrtools.attenuate_power(1., -40) == pytest.approx(1e4)
    np.testing.assert_allclose(arrtools.attenuate_power(np.array([1., 2.]), 3), np.array([1., 2.]) / 10**0.3)


def test_attenuate_amplitude():
    # an amplitude: 20 dB divide it by 10
    assert arrtools.attenuate_amplitude(1., 20) == pytest.approx(0.1)
    assert arrtools.attenuate_amplitude(3., 0) == pytest.approx(3.)
    assert arrtools.attenuate_amplitude(1., -40) == pytest.approx(100.)
    np.testing.assert_allclose(arrtools.attenuate_amplitude(np.array([1., 2.]), 6), np.array([1., 2.]) / 10**0.3)


@pytest.mark.parametrize('attenuation_dB', [3., 10., 37.5])
def test_attenuated_power_is_the_square_of_the_attenuated_amplitude(attenuation_dB):
    amplitude = 2.5
    assert arrtools.attenuate_power(amplitude ** 2, attenuation_dB) == \
        pytest.approx(arrtools.attenuate_amplitude(amplitude, attenuation_dB) ** 2)


def test_attenuate_power_is_also_in_fourier():
    from g2ltk import fourier
    assert fourier.attenuate_power is arrtools.attenuate_power
    assert fourier.attenuate_amplitude is arrtools.attenuate_amplitude


def test_findiff_is_imported_only_by_der():
    # importing findiff took 0.2 s, for every module importing arrtools (fourier, plotting...)
    import subprocess
    import sys
    code = ("import sys, numpy as np; from g2ltk import arrtools; assert 'findiff' not in sys.modules; "
            "arrtools.der(np.arange(5.)); assert 'findiff' not in sys.modules; "  # np.gradient
            "arrtools.der(np.arange(20.), acc=4); assert 'findiff' in sys.modules")
    subprocess.run([sys.executable, '-c', code], check=True)
