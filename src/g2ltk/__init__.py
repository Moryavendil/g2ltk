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


__version__ = '2.0.0.dev0'  # in development: 2.0.0 is not released yet

import warnings

class G2LWarning(UserWarning):
    """Category of the warnings of g2ltk."""
    pass

# The files of g2ltk: the warnings are attributed to the first frame of the call stack outside them
_PACKAGE_PREFIX = os.path.join(os.path.dirname(__file__), '')
# warnings.warn skips the frames of some files (skip_file_prefixes) since Python 3.12
_HAS_SKIP_FILE_PREFIXES = sys.version_info >= (3, 12)

def _is_skipped_frame(frame) -> bool:
    """Whether a frame is skipped to find the code calling g2ltk: in g2ltk, or in the import machinery (which
    warnings.warn skips too, e.g. for a warning issued when g2ltk is imported)."""
    filename = frame.f_code.co_filename
    return filename.startswith(_PACKAGE_PREFIX) or ('importlib' in filename and '_bootstrap' in filename)

def throw_warning(text: str) -> None:
    """
    Issues a G2LWarning with the given text, attributed to the code calling g2ltk.

    The warning points to the first line outside g2ltk in the call stack (e.g. the line of a script calling
    videoreading.get_frames), however deep in g2ltk it is issued: this line is the one shown with the warning, and the
    one the warning filters see (by default, a warning is shown once for each line of code where it occurs).

    The warnings of g2ltk can be hidden with ``warnings.filterwarnings('ignore', category=g2ltk.G2LWarning)``, or
    turned into errors (with a traceback to where they are issued) with
    ``warnings.simplefilter('error', g2ltk.G2LWarning)``.

    Parameters
    ----------
    text : str
        The text of the warning.
    """
    if _HAS_SKIP_FILE_PREFIXES:
        warnings.warn(text, G2LWarning, skip_file_prefixes=(_PACKAGE_PREFIX,))
    else:
        # The same, before Python 3.12: the first frame outside g2ltk, and the warning issued there
        frame = sys._getframe(1)
        while frame.f_back is not None and _is_skipped_frame(frame):
            frame = frame.f_back
        # like warnings.warn: the module and the registry (of the warnings already shown) of the frame, without its
        # globals (with them, warn_explicit asks the loader of the module for its source, which fails for python -c)
        module_globals = frame.f_globals
        warnings.warn_explicit(text, G2LWarning, frame.f_code.co_filename, frame.f_lineno,
                               module=module_globals.get('__name__', '<unknown>'),
                               registry=module_globals.setdefault('__warningregistry__', {}))
    if sys.stderr is not None:
        sys.stderr.flush()

from .customlog import (SUBINFO, TRACE, SUBTRACE, LEVELS, logger, set_verbose, verbosity, log_critical,
                        log_error, log_warning, log_info, log_subinfo, log_debug, log_trace, log_subtrace)

# The settings of g2ltk (folders, screen resolution): g2ltk.settings, and g2ltk.using to change them for a block
from ._settings import Settings, settings, using
