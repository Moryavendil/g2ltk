Settings and constants (``g2ltk.settings``)
===========================================

.. currentmodule:: g2ltk

Settings
--------

The settings of g2ltk are the attributes of one object, ``g2ltk.settings``: the folders that g2ltk reads and writes
by default, and the resolution of the screen.

.. code-block:: python

    import g2ltk

    g2ltk.settings.root_path = '~/experiments'           # for the rest of the session, in every thread
    g2ltk.settings                                       # Settings(root_path='/home/me/experiments', ...)

    with g2ltk.using(cache_directory='/tmp/cache'):      # only in this block, in this thread
        ...

.. list-table::
   :header-rows: 1

   * - Setting
     - Used by
     - Environment variable
     - Default
   * - ``root_path``
     - ``videoreading``: the folder containing the datasets
     - ``G2LTK_ROOT_PATH``
     - the current folder
   * - ``cache_directory``
     - ``datasaving``: the folder of the saved data
     - ``G2LTK_CACHE_DIR``
     - ``.datacache`` in the current folder
   * - ``figures_directory``
     - ``plotting.save_figure``: the folder of the figures
     - ``G2LTK_FIGURES_DIR``
     - ``figures`` in the current folder
   * - ``screen_dpi``
     - ``plotting.configure_mpl``: the resolution of the screen, to display the figures at their real size
     - ``G2LTK_SCREEN_DPI``
     - None (the resolution of matplotlib, 100 dpi)

The value of a setting is, by priority: the one given to ``g2ltk.using``, in its block (in the current thread or
asyncio task only); the one assigned, for the whole session (in every thread); the one of its environment variable,
read when g2ltk is imported; its default. Assigning None goes back to the environment variable or the default.

The paths are made absolute (and ``~`` is expanded) when they are set, so that changing the current folder afterwards
does not change them. The default folders are in the current folder at the time they are used.

The environment variables keep the paths of a machine out of the scripts, e.g. in ``~/.bashrc``:

.. code-block:: console

    export G2LTK_ROOT_PATH=/data/experiments
    export G2LTK_SCREEN_DPI=92.6

.. autoclass:: Settings
   :members: root_path, cache_directory, figures_directory, screen_dpi, reset

.. autofunction:: using

Constants
---------

The values that never change are constants, in capitals, used as the default values of the arguments: to use another
value, give it to the function.

.. list-table::
   :header-rows: 1

   * - Constant
     - Value
   * - ``g2ltk.DISPLAY_WIDTH``
     - The width of the text printed by ``force_print`` (80 characters).
   * - ``g2ltk.customlog.DEFAULT_VERBOSITY``
     - The verbosity set by ``set_verbose()`` without argument (``'info'``).
   * - ``fourier.DEFAULT_WINDOW``
     - The window of the Fourier transforms (``'boxcar'``).
   * - ``fourier.DEFAULT_PEAK_MAX_AREA``, ``fourier.DEFAULT_PEAK_MIN_CIRCULARITY``
     - The largest area (100 resolution cells) and the smallest circularity (0.3) of the contours of the peaks of 2-D
       spectra.
   * - ``videoreading.VIDEOTYPES``, ``videoreading.VIDEO_EXTENSIONS``
     - The types of videos, and the extensions of their files.
   * - ``videoreading.TIME_UNITS``
     - The units of time (``'ns'``, ``'us'``, ``'ms'``, ``'s'``, ``'min'``), and their number per second.
   * - ``videoreading.DATAWORKBOOK_NAME``, ``METASHEET_NAME``, ``ACQUISITION_COLUMN_NAME``,
       ``OTHER_ACQUISITION_COLUMN_NAMES``
     - The names looked for in the workbook of a dataset.
   * - ``plotting.IN_PER_MM``, ``plotting.IN_PER_PT``, ``plotting.IN_PER_PC``
     - Inches per millimeter, per point and per pica.
