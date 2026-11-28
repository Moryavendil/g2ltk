import os

from g2ltk._optional import require_extra
# IPython (also in the extra plot) is needed only by the Voilà helpers, which import it when they are used
require_extra('g2ltk.plotting', 'plot', {'matplotlib': 'matplotlib'})

import matplotlib.pyplot as plt

from g2ltk import settings
from g2ltk.customlog import log_debug

# The verbosity of g2ltk can also be set from here (plotting.set_verbose('debug')): it applies to all of g2ltk
from g2ltk.customlog import set_verbose, verbosity

# The public names of g2ltk.plotting
__all__ = ['IN_PER_MM', 'IN_PER_PT', 'IN_PER_PC', 'activate_saveplot', 'deactivate_saveplot', 'is_saveplot_activated',
           'save_figure', 'saveif',
           # also available here: from g2ltk.plotting.styling, g2ltk.arrtools and g2ltk.customlog
           'configure_mpl', 'set_figw', 'latex_preamble', 'figsize', 'register_style', 'correct_limits',
           'correct_extent', 'set_verbose', 'verbosity',
           # from g2ltk.plotting.colorscheme
           'errorbar_kw_default', 'fill_between_kw_default', 'gray', 'red', 'blue', 'green', 'anglecmap', 'anglecmap_r',
           'anglecmap_shifted', 'anglecmap_shifted_r', 'cmap_from_white',
           # from g2ltk.plotting.figlayout
           'force_aspect_ratio', 'subplots_adjust',
           # from g2ltk.plotting.axessetup
           'colorbar_kw_default', 'set_yaxis_rad', 'set_yaxis_log', 'remove_ticklabels_trailing_zeros',
           'set_bottom_xlabels', 'set_top_xlabels', 'set_left_ylabels', 'set_right_ylabels', 'set_ylabel_right',
           'grids',
           # from g2ltk.plotting.voila
           'is_voila_active', 'apply_css', 'end_slide']

# Conversions of lengths to inches: millimeters, points and picas (of TeX)
IN_PER_MM = 1 / 25.4
IN_PER_PT = 0.01384
IN_PER_PC = 0.16605

from .styling import configure_mpl, set_figw, latex_preamble, figsize, register_style

def activate_saveplot(activate=True, font_size=None, style=None):
    """
    Activates LaTeX use with specified font size and style

    Available styles:

    * aps
    * jfm
    * presentation / prez / ppt /pptx

    and those added with styling.register_style.

    Parameters
    ----------
    activate : bool, optional
        Whether to render the text with LaTeX. Default is True.
    font_size : float or 'inset', optional
        The font size of the figures, in pt. 'inset' is the font size of the insets of the style. The default is the
        font size of the style.
    style : str, optional
        The name of the style. The default is the default style.
    """
    plt.rcParams['text.usetex'] = activate
    if activate:
        plt.rcParams['pgf.texsystem'] = 'pdflatex'
        plt.rcParams['text.latex.preamble'] = latex_preamble(style=style)

    configure_mpl(font_size=font_size, style=style)

def deactivate_saveplot(font_size=None, style=None):
    """Goes back to the rendering of matplotlib, without LaTeX, faster for working."""
    # stop using LaTeX for faster display
    activate_saveplot(activate=False, font_size=font_size, style=style)

def is_saveplot_activated():
    """Checks if activate_saveplot is active (the text is rendered with LaTeX)."""
    return plt.rcParams['text.usetex']


def save_figure(graph_name, imageonly=False, directory=None, **kwargs):
    """
    Saves the current figure as png, pdf and svg (or jpg with imageonly), in a folder.

    Parameters
    ----------
    graph_name : str
        The name of the files, without extension.
    imageonly : bool, optional
        Whether to save only a jpg image, instead of png, pdf and svg. Default is False.
    directory : str or path-like, optional
        The folder of the files, created if needed. Default is g2ltk.settings.figures_directory (figures in the
        current folder, by default).
    **kwargs
        Passed to matplotlib's savefig. By default, bbox_inches='tight', pad_inches=0, and dpi=600 for png, pdf and
        svg.
    """
    if directory is None:
        directory = settings.figures_directory
    os.makedirs(directory, exist_ok=True)
    raw_path = os.path.join(directory, graph_name)
    if 'bbox_inches' not in kwargs:
        kwargs['bbox_inches'] = 'tight'
    if 'pad_inches' not in kwargs:
        kwargs['pad_inches'] = 0
    if imageonly:
        plt.savefig(raw_path + '.jpg', **kwargs)
    else:
        if 'dpi' not in kwargs:
            kwargs['dpi'] = 600
        plt.savefig(raw_path + '.png', **kwargs)
        plt.savefig(raw_path + '.pdf', **kwargs)
        plt.savefig(raw_path + '.svg', **kwargs)

def saveif(graph_name, imageonly=False, directory=None, **kwargs):
    """Saves the current figure with save_figure (same arguments), if activate_saveplot is active."""
    if is_saveplot_activated():
        save_figure(graph_name, imageonly=imageonly, directory=directory, **kwargs)

from .colorscheme import (errorbar_kw_default, fill_between_kw_default, gray, red, blue, green, anglecmap, anglecmap_r,
                          anglecmap_shifted, anglecmap_shifted_r, cmap_from_white)

from .figlayout import force_aspect_ratio, subplots_adjust

# correct_limits and correct_extent are those of g2ltk.arrtools, also available here
from g2ltk.arrtools import correct_limits, correct_extent

from .axessetup import (colorbar_kw_default, set_yaxis_rad, set_yaxis_log,
                        remove_ticklabels_trailing_zeros, set_bottom_xlabels, set_top_xlabels, set_left_ylabels,
                        set_right_ylabels, set_ylabel_right, grids)

from .voila import is_voila_active, apply_css, end_slide
