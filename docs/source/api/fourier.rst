Fourier transforms (``g2ltk.fourier``)
======================================

.. currentmodule:: g2ltk.fourier

The functions of ``g2ltk.fourier``, used as ``from g2ltk import fourier`` (see the :doc:`tutorial
<../tutorials/fourier>`).

Any dimension
-------------

These functions work on 1-D signals and on 2-D fields (``rdual``, ``rft`` and ``rpsd`` only on 1-D signals).

.. autofunction:: dual
.. autofunction:: rdual
.. autofunction:: ft
.. autofunction:: rft
.. autofunction:: ift
.. autofunction:: psd
.. autofunction:: rpsd

One-dimensional transforms
--------------------------

Transforms of 1-D signals, and the frequencies that go with them.

.. autofunction:: dual1d
.. autofunction:: rdual1d
.. autofunction:: ft1d
.. autofunction:: rft1d
.. autofunction:: ift1d
.. autofunction:: psd1d
.. autofunction:: rpsd1d
.. autofunction:: welch1d
.. autofunction:: rwelch1d
.. autofunction:: prepare_signal_for_ft1d
.. autofunction:: window_factor1d

One-dimensional analysis
------------------------

Frequency, phase, amplitude and peaks of 1-D signals.

.. autofunction:: estimate_signal_frequency
.. autofunction:: estimate_phase
.. autofunction:: peak_contour1d
.. autofunction:: peak_vicinity1d
.. autofunction:: power_near_peak1d
.. autofunction:: hilbert
.. autofunction:: monogenic1d
.. autofunction:: local_frequency1d
.. autofunction:: synchronous_envelope_detection

Two-dimensional transforms
--------------------------

Transforms of 2-D fields, and the wave vectors that go with them.

.. autofunction:: dual2d
.. autofunction:: rdual2d
.. autofunction:: ft2d
.. autofunction:: rft2d
.. autofunction:: ift2d
.. autofunction:: psd2d
.. autofunction:: rpsd2d
.. autofunction:: prepare_signal_for_ft2d
.. autofunction:: window_factor2d

Two-dimensional analysis
------------------------

Local amplitude, phase and wave vector of 2-D fields, and peaks of their spectra.

.. autofunction:: riesz2d
.. autofunction:: monogenic2d
.. autofunction:: local_frequency2d
.. autofunction:: peak_contour2d
.. autofunction:: peak_vicinity2d
.. autofunction:: power_near_peak2d
.. autofunction:: grid_points_in_contour

Contours
--------

Contours of the peaks of 2-D spectra, as shapely geometries.

.. autofunction:: find_shapely_contours
.. autofunction:: contour_contains_point
.. autofunction:: contour_contains_points
.. autofunction:: contours_contain_any_point
.. autofunction:: contours_areas
.. autofunction:: contours_perimeters
.. autofunction:: draw_multipolygon_edge

Logarithmic scales
------------------

Ranges and colorbar ticks of amplitudes plotted in decibels (with :func:`g2ltk.arrtools.attenuate_amplitude`, also
available as ``fourier.attenuate_amplitude``; :func:`g2ltk.arrtools.attenuate_power`, for powers, is also available as
``fourier.attenuate_power``).

.. autofunction:: log_amplitude_range
.. autofunction:: log_amplitude_cbticks

Helpers
-------

.. autofunction:: alias_argument
