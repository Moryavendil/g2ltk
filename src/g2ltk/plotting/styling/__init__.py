from typing import Any, Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
from g2ltk.plotting import in_per_mm, in_per_pc
from g2ltk import customlog
from .latexstyles import general_latex_preamble, jfm_latex_preamble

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
figw_aps:Dict[str, float] = {'simple': 86 * in_per_mm, 'wide': 140 * in_per_mm, 'double': 180 * in_per_mm,
                             'inset': 40 * in_per_mm}
# for JFM (2025)
figw_jfm:Dict[str, float] = {'simple': 15*in_per_pc, 'wide': 21*in_per_pc, 'double': 32*in_per_pc,
                             'inset': 7*in_per_pc}
# for presentations (slides)
figw_presentation:Dict[str, float] = {'simple': 160 * in_per_mm, 'wide': 200 * in_per_mm, 'double': 300 * in_per_mm,
                                      'inset': 70*in_per_mm, 'small': 100*in_per_mm}
# for viewing confort, on a screen
figw_confort:Dict[str, float] = {'simple': 120*in_per_mm, 'wide': 190*in_per_mm, 'double': 250*in_per_mm,
                                 'inset': 60*in_per_mm}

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
                                  'figw': {'simple': 70 * in_per_mm, 'double': 155 * in_per_mm},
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

# The resolution of the screen, in dots per inch, so that the figures are displayed at their real size
# (see set_screen_dpi). None: the default of matplotlib.
_screen_dpi: Optional[float] = None

def set_screen_dpi(dpi: Optional[float]) -> None:
    """
    Sets the resolution of the screen, used by configure_mpl to display the figures at their real size.

    Parameters
    ----------
    dpi : float or None
        The resolution of the screen, in dots per inch (e.g. 92.6 for a 23.8 inch screen of 1920 x 1080 pixels).
        None goes back to the default of matplotlib (100).
    """
    global _screen_dpi
    if dpi is not None and not dpi > 0:
        raise ValueError(f'The resolution of the screen must be positive, not {dpi}')
    _screen_dpi = dpi

def get_screen_dpi() -> float:
    """Returns the resolution of the screen, in dots per inch (see set_screen_dpi), used to display the figures."""
    if _screen_dpi is None:
        return plt.rcParamsDefault['figure.dpi']
    return _screen_dpi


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
        width_in = float(w)*in_per_mm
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
            height_in = float(h)*in_per_mm
        else:
            height_in = float(h)

    return (width_in, height_in)

from .latexstyles import latex_preamble

from .mplstyles import configure_mpl

