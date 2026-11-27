import os
import sys

__DISPLAYSIZE__:int = 80

def force_print(text:str, flush:bool=True, end:str='\n', padding:bool=True, displaytype:str=""):
    """Prints a text over the current line of the terminal."""
    text = str(text)
    text = '\r' + text + max(__DISPLAYSIZE__ - len(text), 0) * ' ' * padding
    print(text, flush=flush, end=end)


VIOLET = '#4f0e51'
JAUNE = '#eaac3f'

__version__ = '1.3.4'

import warnings
_warn_skips = (os.path.dirname(__file__),)

class G2LWarning(UserWarning):
    """Category of the warnings of g2ltk."""
    pass

def throw_G2L_warning(text:str):
    """Issues a G2LWarning with the given text."""
    warnings.warn('Warning: ' + text, category=G2LWarning, stacklevel=3
                  # skip_file_prefixes=_warn_skips # THIS ONLY WORKS FOR PYTHON >= 3.12
                  )
    sys.stderr.flush()

from .customlog import (SUBINFO, TRACE, SUBTRACE, LEVELS, logger, set_verbose, verbosity, log_criticalFailure,
                        log_error, log_warning, log_info, log_subinfo, log_debug, log_trace, log_subtrace)

# log_info('Loading g2ltk version '+__version__)


def display(text:str, flush:bool=True, end:str='\n', padding:bool=True, displaytype:str=""):
    """Prints a text over the current line of the terminal (deprecated: use force_print)."""
    log_warning('The use of g2ltk.display function is deprecated !')
    force_print(text, flush=flush, end=end, padding=padding, displaytype=displaytype)
        

