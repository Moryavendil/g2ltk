import os
import sys

# The public names of g2ltk
__all__ = ['DISPLAY_WIDTH', 'force_print', 'G2LWarning', 'throw_warning',
           # from g2ltk.customlog
           'SUBINFO', 'TRACE', 'SUBTRACE', 'LEVELS', 'logger', 'set_verbose', 'verbosity', 'log_critical', 'log_error',
           'log_warning', 'log_info', 'log_subinfo', 'log_debug', 'log_trace', 'log_subtrace',
           # from g2ltk._settings
           'Settings', 'settings', 'using']

# The width of the text printed by force_print, in characters
DISPLAY_WIDTH: int = 80

def force_print(text:str, flush:bool=True, end:str='\n', padding:bool=True):
    """
    Prints a text over the current line of the terminal (e.g. to show the progress of a computation).

    Parameters
    ----------
    text : str
        The text to print.
    flush : bool, optional
        Whether to flush the output, so that the text is shown at once. Default is True.
    end : str, optional
        What is printed after the text. Default is a new line; use '\\r' to print the next text over this one.
    padding : bool, optional
        Whether to pad the text with spaces up to DISPLAY_WIDTH (80) characters, to erase a longer text printed before.
        Default is True.
    """
    text = str(text)
    text = '\r' + text + max(DISPLAY_WIDTH - len(text), 0) * ' ' * padding
    print(text, flush=flush, end=end)


__version__ = '1.3.4'

import warnings
_warn_skips = (os.path.dirname(__file__),)

class G2LWarning(UserWarning):
    """Category of the warnings of g2ltk."""
    pass

def throw_warning(text:str):
    """Issues a G2LWarning with the given text."""
    warnings.warn('Warning: ' + text, category=G2LWarning, stacklevel=3
                  # skip_file_prefixes=_warn_skips # THIS ONLY WORKS FOR PYTHON >= 3.12
                  )
    sys.stderr.flush()

from .customlog import (SUBINFO, TRACE, SUBTRACE, LEVELS, logger, set_verbose, verbosity, log_critical,
                        log_error, log_warning, log_info, log_subinfo, log_debug, log_trace, log_subtrace)

# The settings of g2ltk (folders, screen resolution): g2ltk.settings, and g2ltk.using to change them for a block
from ._settings import Settings, settings, using
