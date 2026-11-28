from typing import Any, Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
from g2ltk.plotting import IN_PER_MM, IN_PER_PC
import g2ltk
from g2ltk import customlog
from .latexstyles import general_latex_preamble, jfm_latex_preamble

# The public names of g2ltk.plotting.styling
__all__ = ['fetch_styledict', 'styled', 'register_style', 'get_screen_dpi', 'figsize', 'set_figw',
           # from g2ltk.plotting.styling.latexstyles
           'latex_preamble', 'general_latex_preamble', 'jfm_latex_preamble',
           # from g2ltk.plotting.styling.mplstyles
           'configure_mpl']

def fetch_styledict(style:Optional[str]=None) -> Dict[str, Any]:
    """
    Returns the settings of a style.

    Parameters
    ----------
    style : str, optional
        The name of a style (see register_style). The default (None) is the default style.

    Returns
    -------
    dict
        The settings of the style.

    Raises
    ------
    ValueError
        If there is no style of this name.
    """
    if style is None:
        return styledict_default
    if style not in styledicts:
        raise ValueError(f'Unknown style {style!r}: use one of {sorted(styledicts)}, or register it with register_style.')
    return styledicts[style]

def styled(key:str, style:Optional[str]=None):
    """Returns the value of a setting in a style (or in the default style, if the style does not set it)."""
    styledict = fetch_styledict(style)

    return styledict.get(key, styledict_default.get(key, None))

""" FIGURE STYLES
APS - Conform with the APS and AIP templates (revtex4)
* column width: 86 mm | text width: 180 mm

JFM - Conform with the Journal of Fluid Mechanics template
* textsize: 32 pc (=134.96 mm) | single column
* textheight: 49 baselineskip (12 pt) = 210 mm
* text font size: 10.5 pt | Fig/legend font size: 9 pt
* font: newtxt, MUST INCLUDE jfm_latex_preamble

PRESENTATION - PowerPoint standard presentation
* half-screen : 150 mm x 150 mm square domain for plots
"""


# for APS & AIP (latex revtex4 2024)
figw_aps:Dict[str, float] = {'simple': 86 * IN_PER_MM, 'wide': 140 * IN_PER_MM, 'double': 180 * IN_PER_MM,
                             'inset': 40 * IN_PER_MM}
# for JFM (2025)
figw_jfm:Dict[str, float] = {'simple': 15*IN_PER_PC, 'wide': 21*IN_PER_PC, 'double': 32*IN_PER_PC,
                             'inset': 7*IN_PER_PC}
# for presentations (slides)
figw_presentation:Dict[str, float] = {'simple': 160 * IN_PER_MM, 'wide': 200 * IN_PER_MM, 'double': 300 * IN_PER_MM,
                                      'inset': 70*IN_PER_MM, 'small': 100*IN_PER_MM}
# for viewing confort, on a screen
figw_confort:Dict[str, float] = {'simple': 120*IN_PER_MM, 'wide': 190*IN_PER_MM, 'double': 250*IN_PER_MM,
                                 'inset': 60*IN_PER_MM}

figw = {}
def set_figw(new_figw:Dict[str, float]):
    """Sets the named figure widths used by figsize."""
    global figw
    figw = {**new_figw}

set_figw(figw_confort)

# The settings of a style: 'textfontsize' (pt), 'fontsize' (pt, of the figures), 'fontsize_inset' (pt, of the insets),
# 'latex_preamble' (the LaTeX code specific to the style, see latex_preamble) and 'figw' (the named figure widths, in
# inches, see figsize)
styledict_default = {'name': 'default', 'textfontsize': 12, 'fontsize': 10, 'latex_preamble': '%', 'figw': figw_confort}
styledict_presentation = {'name': 'presentation', 'textfontsize': 18, 'fontsize': 18, 'fontsize_inset': 16, 'figw': figw_presentation}
styledict_jfm = {'name': 'jfm', 'textfontsize': 10.5, 'fontsize': 9, 'latex_preamble': jfm_latex_preamble, 'figw': figw_jfm}
styledict_aps = {'name': 'aps', 'textfontsize': 10, 'fontsize': 9, 'fontsize_inset': 8, 'figw': figw_aps}

styledicts = {'jfm': styledict_jfm, 'aps': styledict_aps,
              'presentation': styledict_presentation,
              'prez': styledict_presentation,
              'ppt': styledict_presentation,
              'pptx': styledict_presentation,
              'default': styledict_default}

def register_style(name: str, settings: Dict[str, Any]) -> None:
    r"""
    Adds a style (or replaces one), to use with activate_saveplot(style=name), configure_mpl, latex_preamble...

    For example, a style for a thesis, with its own fonts and LaTeX macros::

        register_style('thesis', {'textfontsize': 11, 'fontsize': 10, 'fontsize_inset': 9,
                                  'figw': {'simple': 70 * IN_PER_MM, 'double': 155 * IN_PER_MM},
                                  'latex_preamble': r'\usepackage{erewhon}\newcommand{\Rey}{\textit{Re}}'})

    Parameters
    ----------
    name : str
        The name of the style.
    settings : dict
        The settings of the style, among 'textfontsize', 'fontsize', 'fontsize_inset' (in pt), 'latex_preamble'
        (LaTeX code, added to the preamble when the text is rendered with LaTeX) and 'figw' (the named figure widths,
        in inches, as {'simple': ..., 'double': ...}). The settings not given are those of the default style, as
        well as the figure widths not given.

    Raises
    ------
    ValueError
        If a setting is not one of these.
    """
    unknown = sorted(set(settings) - {'name', 'textfontsize', 'fontsize', 'fontsize_inset', 'latex_preamble', 'figw'})
    if unknown:
        raise ValueError(f'register_style: unknown settings {unknown}')
    figw_style = {**styledict_default['figw'], **settings.get('figw', {})}
    styledicts[name] = {**styledict_default, **settings, 'figw': figw_style, 'name': name}

def get_screen_dpi() -> float:
    """
    Returns the resolution of the screen, in dots per inch, used to display the figures: g2ltk.settings.screen_dpi,
    or the default resolution of matplotlib if it is not set.
    """
    if g2ltk.settings.screen_dpi is None:
        return plt.rcParamsDefault['figure.dpi']
    return g2ltk.settings.screen_dpi


def figsize(w:Optional[Union[float, int, str]], h:Optional[Union[float, int, str]]=None,
            ratio:Optional[float]=None, unit: str='mm') ->Tuple[float, float]:
    """Returns the size (width, height) of a figure in inches, from a width of the style or in mm."""
    default_width = 'simple'
    width_in = figw[default_width]
    if unit not in ('mm', 'in'):
        raise ValueError(f"Unrecognized unit for figsize {unit!r}: use 'mm' or 'in'.")
    if isinstance(w, str):
        width_in = figw.get(w, None)
        if width_in is None:
            raise ValueError(f'Unrecognized figure width {w!r}: use a number, or one of {list(figw)}.')
    elif unit == 'mm' and w is not None:
        width_in = float(w)*IN_PER_MM
    elif unit == 'in' and w is not None:
        width_in = float(w)

    height_in = width_in / 1.618
    if h is None:
        if ratio is not None:
            ratio = float(ratio)  # raises if it is not a number
        if ratio is None:
            ratio = 1.618
        height_in = width_in / ratio # by default
    else:
        if isinstance(h, str):
            height_in = figw.get(h, None)
            if height_in is None:
                raise ValueError(f'Unrecognized figure height {h!r}: use a number, or one of {list(figw)}.')
        elif unit == 'mm':
            height_in = float(h)*IN_PER_MM
        else:
            height_in = float(h)

    return (width_in, height_in)

from .latexstyles import latex_preamble

from .mplstyles import configure_mpl

