import matplotlib.pyplot as plt
import numpy as np
from typing import Union, Tuple, Optional
import math

from g2ltk.arrtools import step
from g2ltk.fourier import attenuate_power

# The names g2ltk.plotting imports from this module: add new public functions here and to that import
__all__ = ['cb_magic_args', 'correct_limits', 'correct_extent', 'set_yaxis_rad', 'set_yaxis_log',
           'remove_ticklabels_trailing_zeros', 'set_bottom_xlabels', 'set_top_xlabels',
           'set_left_ylabels', 'set_right_ylabels', 'set_ylabel_right', 'grids']


# This is from https://stackoverflow.com/questions/18195758/set-matplotlib-colorbar-size-to-match-graph
cb_magic_args = {'fraction':0.046, 'pad':0.04}
'''
You can correct for the case where image is too wide using this trick: 
im_ratio = data.shape[0]/data.shape[1] plt.colorbar(im,fraction=0.046*im_ratio, pad=0.04) where data is your image

The shrink keyword argument, which defaults to 1.0, may also be useful for further fine tuned adjustments. 
I found that shrink=0.9 helped get it just right when I had two square subplots side by side
'''
def correct_limits(arr: np.ndarray) -> Tuple[float, float]:
    """Returns the limits of arr widened by half a step, for image pixels centered on its values."""
    return arr.min() - step(arr) / 2, arr.max() + step(arr) / 2

def correct_extent(arr_x: np.ndarray, arr_y: np.ndarray, origin='upper') -> Tuple[float, float, float, float]:
    """Returns the extent for plt.imshow, for pixels centered on the values of arr_x and arr_y."""
    xlim = correct_limits(arr_x)
    ylim = correct_limits(arr_y)
    if origin == 'upper':
        return xlim[0], xlim[1], ylim[1], ylim[0]
    elif origin == 'lower':
        return xlim[0], xlim[1], ylim[0], ylim[1]


def set_yaxis_rad(ax: plt.Axes):
    """Puts the ticks of the y axis of ax at multiples of pi."""
    ymin, ymax = ax.get_ylim()
    major_spacing = np.pi/2
    major_label = r'\pi/2'
    if ymax - ymin > 2*np.pi*1.1:
        major_spacing = np.pi
        major_label = r'\pi'
    elif ymax - ymin > 4*np.pi*1.1:
        major_spacing = 2*np.pi
        major_label = r'2\,\pi'
    elif ymax - ymin > 8*np.pi*1.1:
        major_spacing = 4*np.pi
        major_label = r'4\,\pi'
    minor_spacing = major_spacing/2
    n_major = np.arange(math.floor(ymin/major_spacing)-1, math.ceil(ymax/major_spacing)+2)
    n_minor = np.arange(math.floor(ymin/minor_spacing)-1, math.ceil(ymax/minor_spacing)+2)
    yticks_major = n_major * major_spacing
    def tickformat(n):
        if n == 0:
            return r'$0$'
        elif n == 1:
            return rf'${major_label}$'
        elif n == -1:
            return rf'$-{major_label}$'
        elif n % 2 == 0 and major_label == r'\pi/2':
            return rf'${n//2}\,\pi$'
        elif major_label == r'2\,\pi':
            return rf'${n*2}\,\pi$'
        elif major_label == r'4\,\pi':
            return rf'${n*4}\,\pi$'
        return rf'${n}\,{major_label}$'
    yticklabels = [tickformat(n) for n in n_major]
    yticks_minor = n_minor * minor_spacing
    ax.set_yticks(yticks_minor, minor=True)
    ax.set_yticks(yticks_major, minor=False)
    ax.set_yticklabels(yticklabels, minor=False)
    ax.set_ylim(ymin, ymax)

def set_yaxis_log(ax: plt.Axes, maximum_amplitude:float, range_db:Union[int, float], text:bool=True,
                  step_minor=None):
    """Puts the ticks of the y axis of ax in decibels below maximum_amplitude."""
    step_major = 40
    if range_db < 200:
        step_major = 20
    if range_db < 100:
        step_major = 20
    if range_db < 60:
        step_major = 10
    if range_db < 30:
        step_major = 5
    if step_minor is None:
        step_minor = 20
        if range_db < 200:
            step_minor = 10
        if range_db < 100:
            step_minor = 5
        if range_db < 60:
            step_minor = 2
        if range_db < 30:
            step_minor = 1
    # it seems unreasonable to have range_db > 100 or < 10
    att_db_major = np.arange(0, range_db+1, step_major)
    att_db_minor = np.arange(0, range_db+1, step_minor)
    cbticks_major = [attenuate_power(maximum_amplitude, att_db) for att_db in att_db_major]
    cbticklabels = ['0 dB' if att_db == 0 else f'-{att_db} dB' for att_db in att_db_major]
    cbticks_minor = [attenuate_power(maximum_amplitude, att_db) for att_db in att_db_minor]

    ax.set_yticks(cbticks_major, minor=False)
    ax.set_yticklabels(cbticklabels if text else [], minor=False)
    ax.set_yticks(cbticks_minor, minor=True)
    ax.set_yticklabels([], minor=True)

import matplotlib.ticker as ticker
def remove_ticklabels_trailing_zeros(ax):
    """Writes the tick labels of ax without trailing zeros (1 instead of 1.0)."""
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:g}'))

def set_bottom_xlabels(axs: list[list[plt.Axes]], label: str):
    """Puts the x label and the ticks on the bottom row of a grid of axes."""
    for i in range(len(axs[-1])):
        axs[-1][i].set_xlabel(label)
        axs[-1][i].xaxis.set_ticks_position('bottom')
        axs[-1][i].xaxis.set_label_position('bottom')

def set_top_xlabels(axs: list[list[plt.Axes]], label: str):
    """Puts the x label and the ticks on the top row of a grid of axes."""
    for j in range(len(axs[0])):
        axs[0][j].set_xlabel(label)
        axs[0][j].xaxis.set_ticks_position('top')
        axs[0][j].xaxis.set_label_position('top')


def set_left_ylabels(axs: list[list[plt.Axes]], label: str):
    """Puts the y label and the ticks on the left column of a grid of axes."""
    for i in range(len(axs)):
        axs[i][0].set_ylabel(label)
        axs[i][0].yaxis.set_ticks_position('left')
        axs[i][0].yaxis.set_label_position('left')


def set_right_ylabels(axs: list[list[plt.Axes]], label: Optional[str] = None):
    """Puts the y label (if given) and the ticks on the right column of a grid of axes."""
    for i in range(len(axs)):
        if label is not None: axs[i][-1].set_ylabel(label)
        axs[i][-1].yaxis.set_ticks_position('right')
        axs[i][-1].yaxis.set_label_position('right')

def set_ylabel_right(ax: plt.Axes, label: Optional[str] = None):
    """Puts the y label (if given) and the ticks of ax on its right."""
    if label is not None: ax.set_ylabel(label)
    ax.yaxis.set_ticks_position('right')
    ax.yaxis.set_label_position('right')


def grids(axs: list[list[plt.Axes]], which='major', axis='both', **kwargs):
    """Shows the grid on every axes of a grid of axes."""
    for i in range(len(axs)):
        for j in range(len(axs[i])):
            axs[i][j].grid(which=which, axis=axis, **kwargs)