"""
Deprecated: this module was renamed to g2ltk.arrtools. Kept so that existing code keeps working.
"""
from g2ltk import customlog
from g2ltk.arrtools import (is_regularly_spaced, step, span, argval, interp_unexplicit_roots, interp_roots, der,
                            find_extrema, find_global_peak, find_global_max, correct_limits, correct_extent, gaussian,
                            gaussian_unnormalized)

customlog.log_warning('g2ltk.peakfinder is deprecated. Please use g2ltk.arrtools')
