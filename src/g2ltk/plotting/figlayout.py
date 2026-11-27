import matplotlib.pyplot as plt

from g2ltk.plotting import in_per_mm
from g2ltk import log_trace, log_subtrace

# The names g2ltk.plotting imports from this module: add new public functions here and to that import
__all__ = ['force_aspect_ratio', 'subplots_adjust']



def force_aspect_ratio(ax: plt.Axes, aspect=1):
    """Sets the ratio width / height of the box of ax, whatever its limits."""
    # old version, for images
    # im = ax.get_images()
    # extent =  im[0].get_extent()
    extent = [*ax.get_xlim(), *ax.get_ylim()]
    ax.set_aspect(abs((extent[1]-extent[0])/(extent[3]-extent[2]))/aspect)

    # # IF THIS DOES NOT WORK, TRY
    # ax.set_box_aspect(1.)


def subplots_adjust(fig: plt.Figure, left=None, bottom=None, right=None, top=None, wspace=None, hspace=None, unit='rel'):
    """Like fig.subplots_adjust, with the margins in fraction of the figure, in mm or in inches."""
    width_in, height_in = fig.get_size_inches()

    factor_w, factor_h = 1, 1
    if unit == 'mm': # millimeters
        factor_w = in_per_mm
        factor_h = in_per_mm
    elif unit == 'in': # inches
        factor_w = 1
        factor_h = 1
    elif unit == 'rel': # relative (the usual way, but now can be negative)
        factor_w = width_in
        factor_h = height_in
    else:
        raise ValueError(f"Unrecognized unit {unit!r}: use 'rel', 'mm' or 'in'.")
    log_subtrace(f'subplots_adjust: unit is {unit}, factor is {factor_w, factor_h}')


    if left is not None:
        left_in = left * factor_w
        if left_in >= 0:
            left = left_in / width_in
        else:
            left = (width_in - (-left_in)) / width_in

    if right is not None:
        right_in = right * factor_w
        if right_in >= 0:
            right = right_in / width_in
        else:
            right = (width_in - (-right_in)) / width_in

    if bottom is not None:
        bottom_in = bottom * factor_h
        if bottom_in >= 0:
            bottom = bottom_in / height_in
        else:
            bottom = (height_in - (-bottom_in)) / height_in

    if top is not None:
        top_in = top * factor_h
        if top_in >= 0:
            top = top_in / height_in
        else:
            top = (height_in - (-top_in)) / height_in

    if wspace is not None:
        wspace_in = wspace * factor_w
        wspace = wspace_in / width_in

    if hspace is not None:
        hspace_in = hspace * factor_h
        hspace = hspace_in / width_in

    log_trace('lauching subplots_adjust with')
    log_trace(f'    left={left} | bottom={bottom} | right={right} | top={top}')
    log_trace(f'    wspace={wspace} | hspace={hspace}')
    fig.subplots_adjust(left, bottom, right, top, wspace=wspace, hspace=hspace)

