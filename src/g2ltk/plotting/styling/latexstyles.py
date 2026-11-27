### latex

# The names g2ltk.plotting.styling imports from this module: add new public functions here and to that import
__all__ = ['latex_preamble', 'general_latex_preamble', 'jfm_latex_preamble']


def latex_preamble(style=None):
    """
    Returns the LaTeX preamble of a style: the general preamble, then the one of the style (its 'latex_preamble').

    Parameters
    ----------
    style : str, optional
        The name of a style (see register_style). The default (None) is the default style.

    Returns
    -------
    str
    """
    from . import styled  # imported here: styling imports this module
    style_specific_latex_preamble = styled('latex_preamble', style=style)

    return fr"""%
    %
    {general_latex_preamble}
    %
    {style_specific_latex_preamble}
    %
    %"""


general_latex_preamble = r"""%
%
%%% QOL
%
\setlength{\parindent}{0pt}% no indent
%"""

jfm_latex_preamble = r"""%
%
%%% JFM
%
\usepackage{newtxtext}
\usepackage{newtxmath}
%"""
