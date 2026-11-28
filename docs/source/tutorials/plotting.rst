Plotting
========

``g2ltk.plotting`` sets up matplotlib for figures that fit the page of an article or a presentation, and saves them.

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from g2ltk import plotting

Styles
------

``activate_saveplot`` renders the text with LaTeX, with the fonts and sizes of a style: ``'aps'``, ``'jfm'`` or
``'presentation'`` (LaTeX must be installed). ``deactivate_saveplot`` goes back to the faster rendering of
matplotlib, for working.

.. code-block:: python

    plotting.activate_saveplot(style='jfm')

``register_style`` adds a style of your own, e.g. for a thesis, with its font sizes, figure widths and LaTeX preamble
(packages, macros):

.. code-block:: python

    plotting.register_style('thesis', {'fontsize': 10, 'fontsize_inset': 9,
                                       'figw': {'simple': 70 * plotting.IN_PER_MM, 'double': 155 * plotting.IN_PER_MM},
                                       'latex_preamble': r'\usepackage{erewhon}'})
    plotting.activate_saveplot(style='thesis')

``g2ltk.settings.screen_dpi = 92.6`` sets the resolution of your screen, so that the figures are displayed at their
real size (see :doc:`../api/settings`).

Figure sizes
------------

``figsize`` gives the size of a figure in inches, from a width of the style (``'simple'``, ``'wide'``, ``'double'``,
``'inset'``) or a width in mm, and the golden ratio by default:

.. code-block:: python

    fig, ax = plt.subplots(figsize=plotting.figsize('simple'))
    plotting.figsize(80, 60)               # 80 mm x 60 mm
    plotting.figsize('double', ratio=2)    # width / height = 2

Saving figures
--------------

``save_figure`` saves the current figure in the ``figures`` folder (the setting ``g2ltk.settings.figures_directory``,
or its argument ``directory``), as png, pdf and svg. ``saveif`` only saves it
when ``activate_saveplot`` is active, so that the same script displays the figures quickly while working, and saves
them when they are final.

.. code-block:: python

    x = np.linspace(0, 2 * np.pi, 100)
    fig, ax = plt.subplots(figsize=plotting.figsize('simple'))
    ax.plot(x, np.sin(x), color=plotting.blue)
    plotting.saveif('sine')   # figures/sine.png, figures/sine.pdf, figures/sine.svg

See the :doc:`API reference <../api/plotting>` for all the functions.
