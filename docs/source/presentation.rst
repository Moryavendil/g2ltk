Presentation
============

g2ltk gathers tools for the analysis of experimental data. It is made of independent parts: each one works without the
others, so you can use only the one you need.

.. list-table::
   :header-rows: 1
   :widths: 30 50 20

   * - Part
     - What it does
     - Installation
   * - :doc:`Fourier transforms <tutorials/fourier>` (``g2ltk.fourier``)
     - Fourier transforms and power spectra of signals and fields, with their frequencies.
     - ``g2ltk``
   * - :doc:`Practical functions <tutorials/arrtools>` (``g2ltk.arrtools``)
     - Small functions on arrays: spacing of a coordinate, roots, extrema, derivatives.
     - ``g2ltk``
   * - :doc:`Video reading <tutorials/videoreading>` (``g2ltk.videoreading``)
     - The frames, times and sizes of videos of several formats, read with the same functions.
     - ``g2ltk[video]``
   * - :doc:`Plotting <tutorials/plotting>` (``g2ltk.plotting``)
     - Matplotlib settings and helpers for figures in articles, theses and presentations.
     - ``g2ltk[plot]``
   * - :doc:`Saving data <tutorials/datasaving>` (``g2ltk.datasaving``)
     - Keeps the results of long computations on disk, to reuse them instead of computing them again.
     - ``g2ltk``

Each part has a tutorial, and its functions are all described in the API reference.

Fourier transforms
------------------

``g2ltk.fourier`` computes the Fourier transform, the power spectral density and related quantities of 1-D signals and
2-D fields sampled on regular grids, and gives the frequencies that go with them.

Practical functions
-------------------

``g2ltk.arrtools`` has the small functions on arrays that the other parts use, and that are useful on their own.

Video reading
-------------

``g2ltk.videoreading`` reads the frames of videos (gcv, mp4, mkv, mov, avi, and folders of tiff images) with the
same functions, whatever their format, and helps organise them into datasets.

Plotting
--------

``g2ltk.plotting`` sets up matplotlib for figures that fit the page of a journal or a presentation (or a style of
your own), and saves them.

Saving data between computations
--------------------------------

``g2ltk.datasaving`` saves the result of a computation with the parameters that produced it, and gives it back the
next time the same computation is asked for.

Common to all parts
-------------------

All the parts log their messages through the same logger, whose verbosity is set by ``set_verbose``, available from
g2ltk and from each part (see :doc:`api/logging`). Their warnings are Python warnings (``g2ltk.G2LWarning``), which
point to the line of the code calling g2ltk: they are hidden with
``warnings.filterwarnings('ignore', category=g2ltk.G2LWarning)``, not with ``set_verbose``.

The folders that g2ltk uses by default (of the datasets, of the saved data, of the figures) and the resolution of the
screen are the settings ``g2ltk.settings``, also given by environment variables (see :doc:`api/settings`).
