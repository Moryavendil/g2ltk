# g2ltk

Python functions for the analysis of experimental data:

* Fourier transforms and power spectral densities with physical units, in 1-D and 2-D (`g2ltk.fourier`)
* Peak finding with subpixel resolution, on sampled data (`g2ltk.arrtools`)
* Reading and writing videos: gcv, tiff folders, mkv, mp4, mov, avi (`g2ltk.videoreading`)
* Matplotlib setup for figures sized for articles and presentations (`g2ltk.plotting`)
* A cache of computed data (`g2ltk.datasaving`)

The documentation (tutorials and API reference) is in [`docs/`](docs/source), built with Sphinx.

## Installation

`pip install g2ltk` installs what `g2ltk.arrtools` and `g2ltk.fourier` need. The other subpackages need optional dependencies:

| Subpackage | Install with |
|---|---|
| `g2ltk.plotting` | `pip install "g2ltk[plot]"` |
| `g2ltk.videoreading` | `pip install "g2ltk[video]"` |

## Fourier transforms

The transforms take the coordinates of the samples (`x`), and give results in physical units: the power spectral density of a signal in V sampled in s is in V²/Hz, and integrating it gives the power of the signal. The functions whose name starts with `r` are for real signals, and keep only the non-negative frequencies.

```python
import numpy as np
from g2ltk import fourier

t = np.arange(2000) / 100                  # 20 s, sampled at 100 Hz
sig = 1.0 * np.cos(2 * np.pi * 3.2 * t) + 0.3 * np.cos(2 * np.pi * 11 * t)

f = fourier.rdual1d(t, zpf=4)                        # the frequencies, in Hz (zero padding x4)
psd = fourier.rpsd1d(sig, t, window='hann', zpf=4)   # the power spectral density, in V²/Hz
f[np.argmax(psd)]                                    # 3.2

# The frequency, more precisely than the resolution of the transform
fourier.estimate_signal_frequency(sig, t)                   # 3.2001
fourier.estimate_signal_frequency(sig, t, bounds=(8, 15))   # 11.0006

# The power of a peak (the PSD integrated around it, down to 30 dB below its top), hence its amplitude
power = fourier.power_near_peak1d(11, psd, peak_depth_dB=30, x=f)
np.sqrt(2 * power)                                   # 0.298 (the amplitude is 0.3)

# Welch's method: a less noisy PSD, 4 times less resolved in frequency, for the frequencies of rdual1d(t)
psd_welch = fourier.rwelch1d(sig, t, window='hann', welch_factor=4)
```

In 2-D, the arrays are shaped `(len(y), len(x))`, like images: axis 0 is `y`, axis 1 is `x`.

```python
x = np.arange(200) * 0.02                  # 4 m
y = np.arange(100) * 0.02                  # 2 m
X, Y = np.meshgrid(x, y)
z = 0.5 * np.cos(2 * np.pi * (1.5 * X + 2 * Y))     # shaped (100, 200)

kx, ky = fourier.dual2d(x, y)              # the wavenumbers, in 1/m
psd = fourier.psd2d(z, x, y)               # shaped (len(ky), len(kx))
iy, ix = np.unravel_index(np.argmax(psd), psd.shape)
kx[ix], ky[iy]                             # (-1.5, -2.0): the peaks are at ±(1.5, 2)

# The power around the peak (and around its symmetric, the signal being real), hence the amplitude
power = fourier.power_near_peak2d(kx[ix], ky[iy], psd, peak_depth_dB=30, x=kx, y=ky)
np.sqrt(2 * power)                         # 0.5
```

`fourier.ft`, `fourier.psd` and `fourier.dual` do the same in 1-D and in 2-D: `fourier.psd(z, x, y)` is `fourier.psd2d(z, x, y)`.

## Peak finding

`g2ltk.arrtools` finds the peaks, extrema and roots of sampled data between the samples, by interpolation.

```python
import numpy as np
from g2ltk import arrtools

x = np.linspace(0, 10, 50)                 # a spacing of 0.2
y = np.exp(-(x - 6.3)**2)

x[np.argmax(y)]                            # 6.327: the best sample
arrtools.find_global_max(y, x)             # 6.299: where the derivative vanishes

y = np.sin(x)
minimums, maximums = arrtools.find_extrema(y, x, peak_category='minmax')
# minimums: [4.712], maximums: [1.571, 7.854]
arrtools.interp_roots(y, x)                # [0, 3.1417, 6.2830, 9.4249]
```

`find_global_peak(y, x, peak_category='min')` finds the global minimum, and `peak_category='raw'` the largest value of `|y|`.

## Links

* Package on [PyPI](https://pypi.org/project/g2ltk/)
* Source code on [GitHub](https://github.com/Moryavendil/g2ltk)
* Changes in [CHANGELOG.md](CHANGELOG.md)

## License

BSD 3-Clause (see [LICENSE](LICENSE)).
