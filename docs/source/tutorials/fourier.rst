Fourier transforms
==================

``g2ltk.fourier`` computes Fourier transforms and power spectral densities (PSD) of signals sampled on regular
grids, and gives the frequencies that go with them.

.. code-block:: python

    import numpy as np
    from g2ltk import fourier

One-dimensional signals
-----------------------

A signal ``sig`` sampled at the times ``t``:

.. code-block:: python

    t = np.linspace(0, 10, 1000, endpoint=False)  # 10 s, sampled at 100 Hz
    sig = np.sin(2 * np.pi * 3.2 * t)

The functions whose name starts with ``r`` are for real signals: they only keep the positive frequencies.

.. code-block:: python

    f = fourier.rdual1d(t)             # the frequencies, in Hz: 0, 0.1, ..., 50
    sig_hat = fourier.rft1d(sig, t)    # the Fourier transform
    psd = fourier.rpsd1d(sig, t)       # the power spectral density

    f[np.argmax(psd)]                  # 3.2

``dual1d``, ``ft1d`` and ``psd1d`` do the same for complex signals, with the negative frequencies.

Windowing and zero padding
~~~~~~~~~~~~~~~~~~~~~~~~~~

The window and the zero-padding factor ``zpf`` are given to the transform, and ``zpf`` to the frequencies too:

.. code-block:: python

    f = fourier.rdual1d(t, zpf=4)
    psd = fourier.rpsd1d(sig, t, window='hann', zpf=4)

To estimate the frequency of a signal more precisely than the resolution of its transform:

.. code-block:: python

    fourier.estimate_signal_frequency(sig, t)  # 3.1995

Two-dimensional fields
----------------------

A field ``z`` sampled at the points ``x`` (along the second axis) and ``y`` (along the first axis):

.. code-block:: python

    x = np.linspace(0, 4, 200, endpoint=False)
    y = np.linspace(0, 2, 100, endpoint=False)
    X, Y = np.meshgrid(x, y)
    z = np.cos(2 * np.pi * (1.5 * X + 2 * Y))   # shape (100, 200)

    fx, fy = fourier.rdual2d(x, y)
    z_hat = fourier.rft2d(z, x, y)              # shape (100, 101)
    psd = fourier.rpsd2d(z, x, y)

The functions ``dual``, ``ft``, ``ift`` and ``psd`` work in 1-D and in 2-D: ``fourier.ft(sig, t)`` is
``fourier.ft1d(sig, t)``, and ``fourier.ft(z, x, y)`` is ``fourier.ft2d(z, x, y)``.

See the :doc:`API reference <../api/fourier>` for all the functions.
