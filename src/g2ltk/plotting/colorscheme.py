from typing import Optional

import matplotlib.colors as col

# The names g2ltk.plotting imports from this module: add new public functions here and to that import
__all__ = ['errorbar_kw_default', 'fill_between_kw_default', 'gray', 'red', 'blue', 'green',
           'anglecmap', 'anglecmap_r', 'anglecmap_shifted', 'anglecmap_shifted_r', 'cmap_from_white']

# default settings
errorbar_kw_default = {'capsize':3, 'ls':''}
fill_between_kw_default = {'lw':0.0}


gray = '#808080'
red = '#ff0000'
blue = '#0000ff'
green = '#00ff00'
anglecmap = col.LinearSegmentedColormap.from_list('anglecmap', [green, blue, gray, red, green], N=256, gamma=1)
anglecmap_r = col.LinearSegmentedColormap.from_list('anglecmap_r', [green, blue, gray, red, green][::-1], N=256, gamma=1)
anglecmap_shifted = col.LinearSegmentedColormap.from_list('anglecmap_shifted', [gray, blue, green, red, gray], N=256, gamma=1)
anglecmap_shifted_r = col.LinearSegmentedColormap.from_list('anglecmap_shifted_r', [gray, blue, green, red, gray][::-1], N=256, gamma=1)

def cmap_from_white(color: str, name: Optional[str] = None) -> col.LinearSegmentedColormap:
    """
    Returns the colormap going from white to a color, e.g. for the intensity of a quantity drawn in this color.

    Parameters
    ----------
    color : str or tuple
        A matplotlib color ('#3d5da9', 'tab:blue', (0.2, 0.4, 0.7)...).
    name : str, optional
        The name of the colormap. The default is ``'white_to_'`` followed by the color.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
    """
    if name is None:
        name = f'white_to_{color}'
    return col.LinearSegmentedColormap.from_list(name, ['white', color], N=256)
