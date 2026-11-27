Plotting
========

``g2ltk.plotting`` sets up matplotlib for figures that fit the page of an article, a thesis or a presentation, and
saves them.

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from g2ltk import plotting

Styles
------

``activate_saveplot`` renders the text with LaTeX, with the fonts and sizes of a style: ``'aps'``, ``'jfm'``,
``'presentation'``, ``'thesis'``... (LaTeX must be installed). ``deactivate_saveplot`` goes back to the faster
rendering of matplotlib, for working.

.. code-block:: python

    plotting.activate_saveplot(style='jfm')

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

``save_graphe`` saves the current figure in the ``figures`` folder, as png, pdf and svg. ``saveif`` only saves it
when ``activate_saveplot`` is active, so that the same script displays the figures quickly while working, and saves
them when they are final.

.. code-block:: python

    x = np.linspace(0, 2 * np.pi, 100)
    fig, ax = plt.subplots(figsize=plotting.figsize('simple'))
    ax.plot(x, np.sin(x), color=plotting.blue)
    plotting.saveif('sine')   # figures/sine.png, figures/sine.pdf, figures/sine.svg

See the :doc:`API reference <../api/plotting>` for all the functions.
