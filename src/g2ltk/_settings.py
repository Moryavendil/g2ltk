"""
The settings of g2ltk, in one object, ``g2ltk.settings``: the folders that g2ltk reads and writes by default, and the
resolution of the screen.

    import g2ltk
    g2ltk.settings.root_path = '~/experiments'      # for the rest of the session, in every thread
    with g2ltk.using(root_path='~/other'):          # only in this block, in this thread
        ...

The value of a setting is, by priority:

1. the one given to ``g2ltk.using``, in the block (in the current thread or asyncio task only);
2. the one assigned (``g2ltk.settings.root_path = ...``), for the whole session, in every thread;
3. the one of its environment variable (``G2LTK_ROOT_PATH``...), read when g2ltk is imported;
4. its default.

The paths are made absolute (and ``~`` is expanded) when they are set, so that changing the current folder afterwards
does not change them. The default folders are in the current folder at the time they are used.
"""
from typing import Any, Callable, Dict, Iterator, Optional, Union
import contextlib
import contextvars
import math
import numbers
import os
import threading
import warnings
from dataclasses import dataclass
from types import MappingProxyType

__all__ = ['Settings', 'settings', 'using']


class _Unset:
    """No value at this level: the value of the next level is used (see the docstring of the module)."""
    def __repr__(self) -> str:
        return '<unset>'


_UNSET = _Unset()


### THE CHECKS OF THE VALUES

def _path(value: Any, name: str) -> str:
    """A path, made absolute"""
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f'The setting {name} is a path: a string or a path-like object, not {value!r}.')
    path = os.fspath(value)
    if not isinstance(path, str) or not path:
        raise ValueError(f'The setting {name} must be a non-empty path, not {value!r}.')
    return os.path.abspath(os.path.expanduser(path))


def _folder(value: Any, name: str) -> str:
    """A path to an existing folder, made absolute"""
    path = _path(value, name)
    if not os.path.isdir(path):
        raise NotADirectoryError(f'The setting {name} must be an existing folder: {path} is not one.')
    return path


def _dpi(value: Any, name: str) -> float:
    """A resolution, in dots per inch: a positive number"""
    if isinstance(value, str):  # from an environment variable
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f'The setting {name} must be a number, not {value!r}.') from None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'The setting {name} must be a number, not {value!r}.')
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f'The setting {name} must be positive, not {value!r}.')
    return float(value)


@dataclass(frozen=True)
class _Setting:
    name: str
    environment_variable: str
    default: Any  # a path is relative to the current folder at the time it is used
    check: Callable[[Any, str], Any]

    def default_value(self) -> Any:
        return os.path.abspath(self.default) if isinstance(self.default, str) else self.default


_SETTINGS: Dict[str, _Setting] = {setting.name: setting for setting in [
    _Setting('root_path', 'G2LTK_ROOT_PATH', '.', _folder),
    _Setting('cache_directory', 'G2LTK_CACHE_DIR', '.datacache', _path),
    _Setting('figures_directory', 'G2LTK_FIGURES_DIR', 'figures', _path),
    _Setting('screen_dpi', 'G2LTK_SCREEN_DPI', None, _dpi),
]}


def _checked(name: str, value: Any) -> Any:
    """The value of a setting, checked and converted; None (the default) gives _UNSET"""
    return _UNSET if value is None else _SETTINGS[name].check(value, name)


### THE LEVELS OF VALUES (see the docstring of the module)

# Given to g2ltk.using: {name: value}, for the current thread or asyncio task (a context variable)
_overrides: contextvars.ContextVar = contextvars.ContextVar('g2ltk_settings_overrides', default=MappingProxyType({}))

# Assigned: {name: value}, for every thread
_assigned: Dict[str, Any] = {}
_assigned_lock = threading.Lock()

# From the environment variables, read when g2ltk is imported: {name: value}
_environment: Dict[str, Any] = {}


def _read_environment() -> None:
    _environment.clear()
    for setting in _SETTINGS.values():
        text = os.environ.get(setting.environment_variable)
        if not text:
            continue
        try:
            _environment[setting.name] = setting.check(text, setting.name)
        except (TypeError, ValueError, OSError) as error:
            # A warning, not an error: a wrong environment variable should not prevent importing g2ltk
            from g2ltk import G2LWarning
            warnings.warn(f'The environment variable {setting.environment_variable} is ignored: {error}', G2LWarning,
                          stacklevel=2)


def _get(name: str) -> Any:
    value = _overrides.get().get(name, None)
    if value is None:  # not given to using
        value = _assigned.get(name, _UNSET)
    if value is _UNSET:
        value = _environment.get(name, _UNSET)
    if value is _UNSET:
        value = _SETTINGS[name].default_value()
    return value


def _set(name: str, value: Any) -> None:
    value = _checked(name, value)
    with _assigned_lock:
        if value is _UNSET:
            _assigned.pop(name, None)
        else:
            _assigned[name] = value


_PathLike = Union[str, 'os.PathLike[str]']


class Settings:
    """
    The settings of g2ltk. Its only instance is ``g2ltk.settings``: read and assign its attributes, or change them for
    a block of code with ``g2ltk.using``.

    Assigning None to a setting goes back to its default (or to its environment variable, if it is set). Assigning an
    unknown setting raises AttributeError.

    Examples
    --------
    >>> import g2ltk
    >>> g2ltk.settings.root_path = '~/experiments'
    >>> g2ltk.settings.root_path
    '/home/me/experiments'
    >>> g2ltk.settings
    Settings(root_path='/home/me/experiments', cache_directory='/home/me/analysis/.datacache', ...)
    """
    __slots__ = ()

    @property
    def root_path(self) -> str:
        """
        The folder containing the datasets, used by g2ltk.videoreading when no root_path is given. It must exist.
        Environment variable: G2LTK_ROOT_PATH. Default: the current folder.
        """
        return _get('root_path')

    @root_path.setter
    def root_path(self, value: Optional[_PathLike]) -> None:
        _set('root_path', value)

    @property
    def cache_directory(self) -> str:
        """
        The folder of the data saved by g2ltk.datasaving, created when needed. Environment variable:
        G2LTK_CACHE_DIR. Default: .datacache in the current folder.
        """
        return _get('cache_directory')

    @cache_directory.setter
    def cache_directory(self, value: Optional[_PathLike]) -> None:
        _set('cache_directory', value)

    @property
    def figures_directory(self) -> str:
        """
        The folder of the figures saved by g2ltk.plotting.save_figure, created when needed. Environment variable:
        G2LTK_FIGURES_DIR. Default: figures in the current folder.
        """
        return _get('figures_directory')

    @figures_directory.setter
    def figures_directory(self, value: Optional[_PathLike]) -> None:
        _set('figures_directory', value)

    @property
    def screen_dpi(self) -> Optional[float]:
        """
        The resolution of the screen, in dots per inch (e.g. 92.6 for a 23.8 inch screen of 1920 x 1080 pixels), used
        by g2ltk.plotting.configure_mpl to display the figures at their real size. Environment variable:
        G2LTK_SCREEN_DPI. Default: None, the resolution of matplotlib (100).
        """
        return _get('screen_dpi')

    @screen_dpi.setter
    def screen_dpi(self, value: Optional[float]) -> None:
        _set('screen_dpi', value)

    def reset(self) -> None:
        """Forgets the values assigned: the settings are back to their environment variables, or defaults."""
        with _assigned_lock:
            _assigned.clear()

    def __repr__(self) -> str:
        values = ', '.join(f'{name}={_get(name)!r}' for name in _SETTINGS)
        return f'Settings({values})'


settings = Settings()


@contextlib.contextmanager
def using(**changes: Any) -> Iterator[Settings]:
    """
    Changes settings of g2ltk for a block of code, and restores them after it, even if it raises.

    The change applies only to the code run in the block in the current thread (or asyncio task): other threads keep
    the settings of the session, so that this is safe with threads. It also works as a decorator.

    Parameters
    ----------
    **changes
        The settings to change (see g2ltk.Settings): root_path, cache_directory, figures_directory, screen_dpi.
        None gives the default (or the value of the environment variable, if it is set).

    Yields
    ------
    Settings
        g2ltk.settings.

    Raises
    ------
    TypeError
        If a setting is unknown, or if a value has the wrong type.
    ValueError
        If a value is not valid.
    NotADirectoryError
        If root_path is not an existing folder.

    Examples
    --------
    >>> with g2ltk.using(root_path='/data/experiments', cache_directory='/tmp/cache'):
    ...     frames = videoreading.get_frames(dataset='ds', acquisition='acq')
    """
    unknown = sorted(set(changes) - set(_SETTINGS))
    if unknown:
        raise TypeError(f'using: unknown settings {unknown}: the settings are {list(_SETTINGS)}.')
    checked = {name: _checked(name, value) for name, value in changes.items()}
    token = _overrides.set(MappingProxyType({**_overrides.get(), **checked}))
    try:
        yield settings
    finally:
        _overrides.reset(token)


_read_environment()
