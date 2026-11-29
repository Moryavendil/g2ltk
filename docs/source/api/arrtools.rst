Practical functions (``g2ltk.arrtools``)
========================================

.. currentmodule:: g2ltk.arrtools

The functions of ``g2ltk.arrtools``, used as ``from g2ltk import arrtools`` (see the :doc:`tutorial
<../tutorials/arrtools>`).

Coordinates
-----------

Spacing, span and indices of the coordinates on which signals are sampled.

.. autofunction:: is_regularly_spaced
.. autofunction:: step
.. autofunction:: span
.. autofunction:: argval

Roots and extrema
-----------------

Roots and extrema of sampled functions, more precise than the sampling.

.. autofunction:: interp_roots
.. autofunction:: interp_implicit_roots
.. autofunction:: find_extrema
.. autofunction:: find_global_peak
.. autofunction:: find_global_max

Derivatives
-----------

.. autofunction:: der

Images
------

Limits and extent for showing arrays as images (``plt.imshow``).

.. autofunction:: correct_limits
.. autofunction:: correct_extent

Decibels
--------

A power (e.g. a power spectral density) and an amplitude (e.g. a signal, or the modulus of its Fourier transform) are
attenuated differently by the same number of decibels: 10 dB divide a power by 10, and an amplitude by
:math:`\sqrt{10}`, so that the power stays the square of the amplitude.

.. autofunction:: attenuate_power
.. autofunction:: attenuate_amplitude

Gaussians
---------

.. autofunction:: gaussian
.. autofunction:: gaussian_unnormalized
