Plotting (``g2ltk.plotting``)
=============================

.. currentmodule:: g2ltk.plotting

The functions of ``g2ltk.plotting``, used as ``from g2ltk import plotting`` (see the :doc:`tutorial
<../tutorials/plotting>`).

Saving figures
--------------

.. autofunction:: activate_saveplot
.. autofunction:: deactivate_saveplot
.. autofunction:: is_saveplot_activated
.. autofunction:: save_figure
.. autofunction:: saveif

Styles and figure sizes
-----------------------

These functions are in ``g2ltk.plotting.styling``; ``configure_mpl``, ``figsize``, ``set_figw``,
``latex_preamble`` and ``register_style`` are also available directly in ``g2ltk.plotting``. The resolution of the
screen is the setting ``g2ltk.settings.screen_dpi`` (see :doc:`settings`).

.. currentmodule:: g2ltk.plotting.styling

.. autofunction:: configure_mpl
.. autofunction:: figsize
.. autofunction:: set_figw
.. autofunction:: register_style
.. autofunction:: get_screen_dpi
.. autofunction:: fetch_styledict
.. autofunction:: styled
.. autofunction:: latex_preamble

.. currentmodule:: g2ltk.plotting

Figure layout
-------------

.. autofunction:: force_aspect_ratio
.. autofunction:: subplots_adjust

Axes
----

.. autofunction:: correct_limits
.. autofunction:: correct_extent
.. autofunction:: set_yaxis_rad
.. autofunction:: set_yaxis_log
.. autofunction:: remove_ticklabels_trailing_zeros
.. autofunction:: set_bottom_xlabels
.. autofunction:: set_top_xlabels
.. autofunction:: set_left_ylabels
.. autofunction:: set_right_ylabels
.. autofunction:: set_ylabel_right
.. autofunction:: grids

Colors
------

``g2ltk.plotting`` also has colors (``gray``, ``red``, ``blue``, ``green``), cyclic colormaps for angles
(``anglecmap``, ``anglecmap_shifted`` and their reversed versions ``_r``), and the default style of error bars and
filled areas (``errorbar_kw_default``, ``fill_between_kw_default``).

.. autofunction:: cmap_from_white

Presentations with Voilà
------------------------

.. autofunction:: is_voila_active
.. autofunction:: apply_css
.. autofunction:: end_slide
