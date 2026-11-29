"""
A cache of computed data on disk: the result of a computation is saved with what produced it, and read back the next
time the same computation is asked for.

Each entry of a cache is two files in its folder:

- ``<datatype>-<key>.npz``: the data, as named arrays in numpy's npz format, read without pickle;
- ``<datatype>-<key>.json``: what identifies the data (datatype, parameters, function, version), and when it was saved.

The key is a hash of the datatype, the parameters, the function that computed the data and its version: data is found
only under exactly the same ones. There is no shared index: several processes can use a cache at once, a save that is
interrupted leaves no broken entry, and reading never writes.

The data can be an array, a number, a string, None, or a dict, list or tuple of them (nested as deep as needed): it is
loaded back as it was saved. Anything else (objects, arrays of objects...) raises TypeError when saving.
"""
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import contextlib
import datetime
import functools
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass

import numpy as np

from g2ltk import __version__
from g2ltk import customlog, throw_warning
from g2ltk import settings
from g2ltk._acquisition_paths import split_acquisition_path

# The public names of g2ltk.datasaving
__all__ = ['Cache', 'Entry', 'default_cache', 'cache_parameters', 'fetch_or_generate',
           'fetch_or_generate_data_from_parameters', 'save_data', 'fetch_saved_data', 'erase_items', 'erase_datatype',
           'erase_all', 'nuke_all', 'migrate_from_1x']

# The version of the format of the entries, written in their .json file
_FORMAT = 'g2ltk.datasaving/2'

# The fields of the .json file of an entry
_RECORD_FIELDS = ('format', 'key', 'datatype', 'parameters', 'function', 'version', 'saved', 'g2ltk_version',
                  'data_file')

# The name, in the .npz file, of the description of the structure of the data. The names of the arrays of the data
# never contain a lone '%' (see _array_name), so it cannot be one of them
_STRUCTURE_KEY = '%g2ltk_structure'

# The types of Python stored as a number or a string, and given back as such
_PYTHON_SCALARS = {'bool': bool, 'int': int, 'float': float, 'complex': complex, 'str': str}

# The folders already warned about holding a cache of g2ltk 1.x (once per folder)
_warned_old_caches: Set[str] = set()


class _Any:
    """The default of the filters of Cache.find and Cache.erase: any value matches."""
    def __repr__(self) -> str:
        return '<any>'


_ANY = _Any()


### PARAMETERS AND KEYS

def cache_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parameters under which data is saved and looked up.

    The acquisition is always stored without its video extension, so that data computed with
    acquisition='acq' and acquisition='acq.mp4' is the same entry.
    The parameters given are not modified.

    Parameters
    ----------
    parameters : dict
        The parameters of the data.

    Returns
    -------
    dict
        The parameters, with the acquisition without its video extension.
    """
    acquisition = parameters.get('acquisition', None)
    if not isinstance(acquisition, str):
        return parameters
    return {**parameters, 'acquisition': split_acquisition_path(acquisition)[0]}


def _canonical(value: Any, where: str) -> Any:
    """
    The value of a parameter in JSON, the same for values that are equal in Python: 4 and 4.0, np.int64(4) and 4, a
    tuple, a list and an array of the same numbers. Booleans stay apart from numbers (True is not 1).

    Raises
    ------
    TypeError
        If the value cannot identify data (an object, an array of objects...).
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return int(value) if math.isfinite(value) and value.is_integer() else value
    if isinstance(value, (complex, np.complexfloating)):
        return {'complex': [_canonical(value.real, where), _canonical(value.imag, where)]}
    if isinstance(value, os.PathLike):
        return _canonical(os.fspath(value), where)
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return _canonical(value.tolist(), where)
    if isinstance(value, (list, tuple)):
        return [_canonical(item, f'{where}[{i}]') for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        canonical = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f'The parameter {where} is a dict with the key {key!r}: the keys of the dicts of '
                                f'parameters must be strings.')
            canonical[key] = _canonical(item, f'{where}[{key!r}]')
        return canonical
    raise TypeError(f'The parameter {where} is a {type(value).__name__}, which cannot identify saved data: give it as '
                    f'a number, a string, None, or a list, dict or array of them.')


def _dumps(value: Any) -> str:
    """The canonical JSON text of a value (sorted keys, no spaces): equal values give the same text."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=True)


def _function_name(function: Union[str, Callable, None]) -> Optional[str]:
    """The name of a function in the key: its qualified name (not its module: a script run directly is __main__)."""
    if function is None or isinstance(function, str):
        return function
    name = getattr(function, '__qualname__', None)
    if not isinstance(name, str):
        raise TypeError(f'{function!r} has no name (__qualname__): give the name of the function as a string.')
    return name


def _check_datatype(datatype: Any) -> str:
    if not isinstance(datatype, str) or not datatype:
        raise TypeError(f'The datatype must be a non-empty string, not {datatype!r}.')
    return datatype


@dataclass(frozen=True)
class _Identity:
    """What identifies saved data, in canonical form, and its key (the hash of all of it)."""
    datatype: str
    parameters: Dict[str, Any]
    function: Optional[str]
    version: Any

    @property
    def key(self) -> str:
        text = _dumps({'datatype': self.datatype, 'parameters': self.parameters, 'function': self.function,
                       'version': self.version})
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    @property
    def stem(self) -> str:
        """The name of the files of the entry, without extension: <datatype>-<the first 16 characters of the key>"""
        datatype = re.sub(r'[^A-Za-z0-9._-]+', '_', self.datatype).strip('._')[:64] or 'data'
        return f'{datatype}-{self.key[:16]}'

    def describe(self) -> str:
        text = f'datatype {self.datatype!r}, parameters {self.parameters}'
        if self.function is not None:
            text += f', function {self.function!r}'
        if self.version is not None:
            text += f', version {self.version!r}'
        return text


def _identity(datatype: str, parameters: Optional[Mapping[str, Any]], kwargs: Mapping[str, Any],
              function: Union[str, Callable, None], version: Any) -> _Identity:
    merged = cache_parameters({**(parameters if parameters is not None else {}), **kwargs})
    return _Identity(datatype=_check_datatype(datatype),
                     parameters={name: _canonical(value, repr(name)) for name, value in merged.items()},
                     function=_function_name(function),
                     version=_canonical(version, 'version'))


### DATA <-> NAMED ARRAYS

def _array_name(path: str, key: str) -> str:
    """The name, in the .npz file, of an item of a dict or list: the path of its keys, joined by '/'.
    '%' and '/' in the keys are escaped (as %25 and %2F), and an empty key is a lone '%', so that names are unique."""
    part = key.replace('%', '%25').replace('/', '%2F') if key else '%'
    return f'{path}/{part}' if path else part


def _flatten(data: Any, path: str, arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Stores the arrays of the data in arrays, under names given by their place in the data, and returns the description
    of the structure of the data (JSON).

    Raises
    ------
    TypeError
        If the data cannot be stored without pickle.
    """
    where = repr(path) if path else 'the data'
    name = path or 'data'
    if data is None:
        return {'type': 'none'}
    if isinstance(data, np.ndarray):
        if isinstance(data, np.ma.MaskedArray):
            raise TypeError(f'{where} is a masked array: save its values and its mask, as a dict '
                            f'{{"data": array.data, "mask": array.mask}}.')
        if data.dtype.hasobject:
            raise TypeError(f'{where} is an array of Python objects (dtype object), which cannot be saved without '
                            f'pickle: give it as an array of numbers, or as a list or dict of arrays.')
        arrays[name] = np.asarray(data)
        return {'type': 'array', 'name': name}
    if isinstance(data, np.generic):
        arrays[name] = np.asarray(data)
        return {'type': 'numpy_scalar', 'name': name}
    if type(data) in _PYTHON_SCALARS.values():
        array = np.asarray(data)
        if array.dtype.hasobject:
            raise TypeError(f'{where} ({data!r}) is too large to be stored as a number.')
        arrays[name] = array
        return {'type': type(data).__name__, 'name': name}
    if isinstance(data, dict):
        items = []
        for key, value in data.items():
            if not isinstance(key, str):
                raise TypeError(f'{where} is a dict with the key {key!r}: the keys of the dicts of data must be '
                                f'strings.')
            items.append([key, _flatten(value, _array_name(path, key), arrays)])
        return {'type': 'dict', 'items': items}
    if isinstance(data, (list, tuple)):
        return {'type': 'tuple' if isinstance(data, tuple) else 'list',
                'items': [_flatten(item, _array_name(path, str(i)), arrays) for i, item in enumerate(data)]}
    raise TypeError(f'{where} is a {type(data).__name__}, which cannot be saved without pickle: save arrays, numbers, '
                    f'strings or None, or dicts, lists and tuples of them.')


def _unflatten(structure: Dict[str, Any], arrays: Mapping[str, np.ndarray]) -> Any:
    """The data described by structure (see _flatten), rebuilt from its arrays."""
    kind = structure['type']
    if kind == 'none':
        return None
    if kind == 'array':
        return arrays[structure['name']]
    if kind == 'numpy_scalar':
        return arrays[structure['name']][()]
    if kind in _PYTHON_SCALARS:
        return _PYTHON_SCALARS[kind](arrays[structure['name']][()])
    if kind == 'dict':
        return {key: _unflatten(item, arrays) for key, item in structure['items']}
    if kind in ('list', 'tuple'):
        items = [_unflatten(item, arrays) for item in structure['items']]
        return tuple(items) if kind == 'tuple' else items
    raise ValueError(f'Unknown type of saved data {kind!r}: was it saved by a newer version of g2ltk?')


def _load_data_file(path: str) -> Any:
    """The data of a .npz file of a cache, read without pickle."""
    def read_arrays() -> Dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as npz:
            return {name: npz[name] for name in npz.files}
    arrays = _retrying_on_windows(read_arrays)
    structure = json.loads(str(arrays.pop(_STRUCTURE_KEY)[()]))
    return _unflatten(structure, arrays)


### FILES

# On Windows, several processes using a cache at once collide: a file that another process has open cannot be replaced
# or removed, and a file that another process is replacing cannot be opened for a moment. These raise PermissionError,
# and are tried again, for 5 s. Elsewhere, PermissionError is a real lack of permission: it is raised at once.
_RETRY_ATTEMPTS = 50
_RETRY_DELAY = 0.1  # s

def _retrying_on_windows(operation: Callable[[], Any]) -> Any:
    """operation(), tried again on Windows if it raises PermissionError (see _RETRY_ATTEMPTS)."""
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            return operation()
        except PermissionError:
            if sys.platform != 'win32' or attempt == _RETRY_ATTEMPTS - 1:
                raise
            time.sleep(_RETRY_DELAY)


def _replace(source: str, destination: str) -> None:
    """os.replace (atomic), tried again on Windows while another process reads the destination."""
    _retrying_on_windows(lambda: os.replace(source, destination))


def _write_atomically(path: str, write: Callable[[Any], None]) -> None:
    """
    Writes a file with write(file), to a temporary file of the same folder renamed at the end: the file is either the
    previous one or the new one, never a partly written one.
    """
    directory, filename = os.path.split(path)
    temporary_path = os.path.join(directory, f'.tmp-{filename}-{uuid.uuid4().hex[:12]}')
    try:
        # os.open (unlike tempfile) gives the file the usual permissions (those of the umask)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
        with os.fdopen(os.open(temporary_path, flags, 0o666), 'wb') as file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        _replace(temporary_path, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(temporary_path)
        raise


def _read_record(path: str) -> Optional[Dict[str, Any]]:
    """The content of the .json file of an entry, or None if there is none, or it is not one of an entry."""
    def read_record() -> Any:
        with open(path, encoding='utf-8') as file:
            return json.load(file)
    try:
        record = _retrying_on_windows(read_record)  # (while another process replaces it, on Windows)
    except FileNotFoundError:  # erased meanwhile
        return None
    except (ValueError, UnicodeDecodeError):  # not written by datasaving (its writings are atomic)
        customlog.log_debug(f'datasaving: {path} is not the description of saved data: ignored')
        return None
    if (not isinstance(record, dict) or record.get('format') != _FORMAT
            or any(field not in record for field in _RECORD_FIELDS)):
        return None
    return record


def _warn_if_old_cache(directory: str) -> None:
    if directory in _warned_old_caches or not os.path.isfile(os.path.join(directory, 'index.npz')):
        return
    _warned_old_caches.add(directory)
    throw_warning(f'The folder {directory} holds data saved by g2ltk 1.x, which g2ltk 2 does not read: '
                  f'convert it with datasaving.migrate_from_1x({directory!r}).')


### ENTRIES AND CACHES

@dataclass(frozen=True)
class Entry:
    """
    An entry of a cache: data saved, and what identifies it. Given by Cache.find and Cache.save.

    Attributes
    ----------
    datatype : str
        The type of the data.
    parameters : dict
        The parameters of the data, as stored (see Cache.save).
    function : str or None
        The name of the function that computed the data, if given.
    version : any
        The version of the computation, if given.
    saved : str
        When the data was saved (ISO 8601, UTC).
    g2ltk_version : str
        The version of g2ltk that saved the data.
    path : str
        The path of the .npz file of the data.
    key : str
        The hash identifying the data.
    """
    datatype: str
    parameters: Dict[str, Any]
    function: Optional[str]
    version: Any
    saved: str
    g2ltk_version: str
    path: str
    key: str

    def load(self) -> Any:
        """
        The data of the entry.

        Returns
        -------
        any
            The data, as it was saved.

        Raises
        ------
        FileNotFoundError
            If the entry was erased.
        """
        return _load_data_file(self.path)


class Cache:
    """
    A cache of computed data in a folder.

    Parameters
    ----------
    directory : str or path-like, optional
        The folder of the cache, created at the first save. It is made absolute when the cache is created, so that
        changing the current folder afterwards does not change it. By default, g2ltk.settings.cache_directory
        (.datacache in the current folder, by default).

    Notes
    -----
    The methods take the parameters of the data either as a dict (``parameters``), or as keywords, or both::

        cache.save(psd, 'psd', acquisition='acq', window='hann')
        cache.save(psd, 'psd', {'acquisition': 'acq', 'window': 'hann'})

    A parameter named like an argument of the method (``function``, ``version``...) is given in the dict.

    Parameters that are equal in Python are the same parameter: 4 and 4.0, a list, a tuple and an array of the same
    numbers. The acquisition is stored without its video extension (see cache_parameters).

    Examples
    --------
    >>> cache = Cache('.datacache')
    >>> cache.save({'psd': psd, 'f': f}, 'psd', acquisition='acq', zpf=4)
    >>> cache.load('psd', acquisition='acq', zpf=4)
    {'psd': array([...]), 'f': array([...])}
    """

    def __init__(self, directory: Union[str, 'os.PathLike[str]', None] = None):
        self.directory: str = os.path.abspath(os.fspath(directory if directory is not None
                                                        else settings.cache_directory))

    def __repr__(self) -> str:
        return f'Cache({self.directory!r})'

    def _paths(self, identity: _Identity) -> Tuple[str, str]:
        """The paths of the .npz and .json files of the entry of identity"""
        base = os.path.join(self.directory, identity.stem)
        return base + '.npz', base + '.json'

    @staticmethod
    def _entry(record: Dict[str, Any], record_path: str) -> Entry:
        return Entry(datatype=record['datatype'], parameters=record['parameters'], function=record['function'],
                     version=record['version'], saved=record['saved'], g2ltk_version=record['g2ltk_version'],
                     path=os.path.join(os.path.dirname(record_path), record['data_file']), key=record['key'])

    def save(self, data: Any, datatype: str, parameters: Optional[Mapping[str, Any]] = None, *,
             function: Union[str, Callable, None] = None, version: Any = None, compress: bool = False,
             **kwargs: Any) -> Entry:
        """
        Saves data, replacing the data saved under exactly the same datatype, parameters, function and version.

        Parameters
        ----------
        data : any
            The data: an array, a number, a string, None, or a dict (with string keys), list or tuple of them, nested
            as deep as needed. It is loaded back as it was saved.
        datatype : str
            The type of the data (e.g. 'psd'), also the beginning of the names of its files.
        parameters : dict, optional
            The parameters of the data: numbers, strings, None, or lists, dicts or arrays of them.
        function : str or callable, optional
            The function that computed the data (or its name), part of what identifies the data.
        version : int or str, optional
            The version of the computation, part of what identifies the data: change it when the computation changes,
            so that the data saved before is not used any more.
        compress : bool, optional
            Whether to compress the arrays (slower; worth it for data with many repeated values, like images).
            Default is False.
        **kwargs
            More parameters of the data.

        Returns
        -------
        Entry
            The saved entry.

        Raises
        ------
        TypeError
            If the data or the parameters cannot be stored (see above). Nothing is written then.
        """
        identity = _identity(datatype, parameters, kwargs, function, version)
        arrays: Dict[str, np.ndarray] = {}
        structure = _flatten(data, '', arrays)
        arrays[_STRUCTURE_KEY] = np.array(json.dumps(structure, ensure_ascii=False))

        data_path, record_path = self._paths(identity)
        record = {'format': _FORMAT, 'key': identity.key, 'datatype': identity.datatype,
                  'parameters': identity.parameters, 'function': identity.function, 'version': identity.version,
                  'saved': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                  'g2ltk_version': __version__, 'data_file': os.path.basename(data_path)}
        record_text = json.dumps(record, indent=1, ensure_ascii=False, allow_nan=True)

        os.makedirs(self.directory, exist_ok=True)
        savez = np.savez_compressed if compress else np.savez
        # The data first, then its description: an entry exists once its .json file does, and its .npz is then
        # complete (each file is replaced atomically)
        _write_atomically(data_path, lambda file: savez(file, **arrays))
        _write_atomically(record_path, lambda file: file.write(record_text.encode('utf-8')))
        customlog.log_debug(f'datasaving: saved {os.path.basename(data_path)} ({identity.describe()})')
        return self._entry(record, record_path)

    def _load(self, identity: _Identity) -> Tuple[bool, Any]:
        """(True, the data) if data is saved under identity, else (False, None)"""
        data_path, record_path = self._paths(identity)
        record = _read_record(record_path)
        if record is None or record['key'] != identity.key:
            return False, None
        try:
            data = _load_data_file(data_path)
        except FileNotFoundError:  # erased meanwhile
            return False, None
        customlog.log_debug(f'datasaving: loaded {identity.stem} ({identity.describe()})')
        return True, data

    def load(self, datatype: str, parameters: Optional[Mapping[str, Any]] = None, *,
             function: Union[str, Callable, None] = None, version: Any = None, **kwargs: Any) -> Any:
        """
        The data saved under exactly this datatype, parameters, function and version.

        Parameters
        ----------
        datatype : str
            The type of the data.
        parameters : dict, optional
            The parameters of the data.
        function : str or callable, optional
            The function that computed the data (or its name), if it was saved with one.
        version : int or str, optional
            The version of the computation, if it was saved with one.
        **kwargs
            More parameters of the data.

        Returns
        -------
        any
            The data, as it was saved.

        Raises
        ------
        KeyError
            If there is no data saved under them.
        TypeError
            If the parameters cannot identify data.
        """
        identity = _identity(datatype, parameters, kwargs, function, version)
        found, data = self._load(identity)
        if not found:
            _warn_if_old_cache(self.directory)
            raise KeyError(f'No data saved in {self.directory} with {identity.describe()}')
        return data

    def contains(self, datatype: str, parameters: Optional[Mapping[str, Any]] = None, *,
                 function: Union[str, Callable, None] = None, version: Any = None, **kwargs: Any) -> bool:
        """
        Whether data is saved under exactly this datatype, parameters, function and version.

        Parameters
        ----------
        datatype : str
            The type of the data.
        parameters : dict, optional
            The parameters of the data.
        function : str or callable, optional
            The function that computed the data (or its name).
        version : int or str, optional
            The version of the computation.
        **kwargs
            More parameters of the data.

        Returns
        -------
        bool
        """
        identity = _identity(datatype, parameters, kwargs, function, version)
        data_path, record_path = self._paths(identity)
        record = _read_record(record_path)
        return record is not None and record['key'] == identity.key and os.path.isfile(data_path)

    def find(self, datatype: Optional[str] = None, parameters: Optional[Mapping[str, Any]] = None, *,
             function: Any = _ANY, version: Any = _ANY, **kwargs: Any) -> List[Entry]:
        """
        The entries matching what is given: the parameters given must be among their parameters, with the same value
        (they can have more).

        Parameters
        ----------
        datatype : str, optional
            The type of the data. By default, any.
        parameters : dict, optional
            Parameters the entries must have, with these values.
        function : str or callable, optional
            The function that computed the data (None for the data saved without one). By default, any.
        version : int or str, optional
            The version of the computation (None for the data saved without one). By default, any.
        **kwargs
            More parameters the entries must have.

        Returns
        -------
        list of Entry
            The entries, sorted by the names of their files.
        """
        wanted = cache_parameters({**(parameters if parameters is not None else {}), **kwargs})
        wanted = {name: _dumps(_canonical(value, repr(name))) for name, value in wanted.items()}
        function_name = _function_name(function) if function is not _ANY else _ANY
        version_text = _dumps(_canonical(version, 'version')) if version is not _ANY else _ANY
        try:
            filenames = sorted(name for name in os.listdir(self.directory)
                               if name.endswith('.json') and not name.startswith('.tmp-'))
        except FileNotFoundError:
            return []

        entries = []
        for filename in filenames:
            record_path = os.path.join(self.directory, filename)
            record = _read_record(record_path)
            if record is None:
                continue
            if datatype is not None and record['datatype'] != datatype:
                continue
            if function_name is not _ANY and record['function'] != function_name:
                continue
            if version_text is not _ANY and _dumps(record['version']) != version_text:
                continue
            stored = record['parameters']
            if any(name not in stored or _dumps(stored[name]) != text for name, text in wanted.items()):
                continue
            entries.append(self._entry(record, record_path))
        return entries

    def erase(self, datatype: Optional[str] = None, parameters: Optional[Mapping[str, Any]] = None, *,
              function: Any = _ANY, version: Any = _ANY, **kwargs: Any) -> int:
        """
        Erases the entries matching what is given, as found by find (they can have more parameters).

        Parameters
        ----------
        datatype : str, optional
            The type of the data. By default, any.
        parameters : dict, optional
            Parameters the entries must have, with these values.
        function : str or callable, optional
            The function that computed the data. By default, any.
        version : int or str, optional
            The version of the computation. By default, any.
        **kwargs
            More parameters the entries must have.

        Returns
        -------
        int
            The number of entries erased.

        Raises
        ------
        ValueError
            If nothing is given (to erase every entry, use clear).
        """
        if datatype is None and not parameters and not kwargs and function is _ANY and version is _ANY:
            raise ValueError('Cache.erase without anything to match would erase every entry: use Cache.clear for it.')
        entries = self.find(datatype, parameters, function=function, version=version, **kwargs)
        for entry in entries:
            _erase_entry(entry)
        customlog.log_debug(f'datasaving: erased {len(entries)} entries of {self.directory}')
        return len(entries)

    def clear(self) -> int:
        """
        Erases every entry of the cache. The other files of its folder are kept.

        Returns
        -------
        int
            The number of entries erased.
        """
        entries = self.find()
        for entry in entries:
            _erase_entry(entry)
        customlog.log_info(f'datasaving: erased the {len(entries)} entries of {self.directory}')
        return len(entries)

    def memoize(self, datatype: Optional[str] = None, *, version: Any = None,
                ignore: Sequence[str] = ()) -> Callable[[Callable], Callable]:
        """
        Decorator saving the results of a function in the cache: calling it again with the same arguments loads its
        result instead of computing it.

        The data is identified by the datatype, the arguments of the call (with the default values of those not
        given: ``f(1)`` and ``f(1, b=2)`` are the same call if b is 2 by default), the name of the function and the
        version.

        Parameters
        ----------
        datatype : str, optional
            The type of the data. By default, the name of the function.
        version : int or str, optional
            The version of the computation: change it when the function changes, so that the results saved before are
            not used any more.
        ignore : sequence of str, optional
            Arguments that do not change the result (e.g. 'verbose'), left out of what identifies it.

        Returns
        -------
        callable
            The decorator. The decorated function computes without the cache as ``function.__wrapped__``.

        Raises
        ------
        ValueError
            If ignore names arguments that the function does not have.
        TypeError
            When the function is called, if an argument cannot identify data (an object...): add it to ignore if it
            does not change the result, or give a value that identifies it instead.

        Examples
        --------
        >>> @cache.memoize('psd', version=2)
        ... def compute_psd(acquisition, window='hann', zpf=4):
        ...     ...
        ...     return {'psd': psd, 'f': f}
        """
        def decorator(function: Callable) -> Callable:
            signature = inspect.signature(function)
            function_datatype = datatype if datatype is not None else function.__name__
            unknown = sorted(set(ignore) - set(signature.parameters))
            if unknown:
                raise ValueError(f'{function.__qualname__} has no arguments {unknown} to ignore.')

            @functools.wraps(function)
            def memoized(*args, **kwargs):
                arguments = signature.bind(*args, **kwargs)
                arguments.apply_defaults()
                parameters = {name: value for name, value in arguments.arguments.items() if name not in ignore}
                found, data = self._load(_identity(function_datatype, parameters, {}, function, version))
                if found:
                    return data
                data = function(*args, **kwargs)
                self.save(data, function_datatype, parameters, function=function, version=version)
                return data

            return memoized
        return decorator


def _erase_entry(entry: Entry) -> None:
    # The description first: without it, the entry no longer exists, even if the data file cannot be removed
    for path in (os.path.splitext(entry.path)[0] + '.json', entry.path):
        with contextlib.suppress(FileNotFoundError):
            _retrying_on_windows(lambda: os.remove(path))  # (while another process reads it, on Windows)


def default_cache() -> Cache:
    """
    The cache used by the module functions (fetch_or_generate, save_data...): in the folder
    g2ltk.settings.cache_directory (when the function is called).

    Returns
    -------
    Cache
    """
    return Cache(settings.cache_directory)


### THE FUNCTIONS OF G2LTK 1.X, ON THE DEFAULT CACHE

def _datatype_and_parameters(parameters: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """The datatype ('data' by default) and the other parameters, of parameters including the datatype"""
    parameters = dict(parameters)
    return parameters.pop('datatype', 'data'), parameters


def save_data(data: Any, parameters: dict) -> Entry:
    """
    Saves data in the default cache, replacing the data saved with exactly the same parameters.

    Parameters
    ----------
    data : any
        The data to save (see Cache.save), not None.
    parameters : dict
        The parameters of the data, including its datatype (``'datatype'``, 'data' by default).

    Returns
    -------
    Entry
        The saved entry.

    Raises
    ------
    TypeError
        If parameters is None, or if the data or the parameters cannot be stored.
    ValueError
        If data is None.
    """
    if parameters is None:
        raise TypeError('save_data: the parameters of the data must be a dict, not None')
    if data is None:
        raise ValueError('save_data: there is no data to save (None)')
    datatype, parameters = _datatype_and_parameters(parameters)
    return default_cache().save(data, datatype, parameters)


def fetch_saved_data(parameters: dict) -> Any:
    """
    The data saved in the default cache with exactly these parameters.

    Parameters
    ----------
    parameters : dict
        The parameters of the data, including its datatype (``'datatype'``, 'data' by default).

    Returns
    -------
    any
        The data, or None if there is no data saved with these parameters.
    """
    datatype, parameters = _datatype_and_parameters(parameters)
    try:
        return default_cache().load(datatype, parameters)
    except KeyError:
        customlog.log_subinfo(f'fetch_saved_data: no data saved with the datatype {datatype!r} and the parameters '
                              f'{parameters}')
        return None


def fetch_or_generate(datatype: Optional[str] = None, dataset: Optional[str] = None, acquisition: Optional[str] = None,
                      parameters: dict = None, data_generating_fn=None, version: Any = None) -> Any:
    """
    Convenience wrapper around `fetch_or_generate_data_from_parameters`.

    Builds a parameters dict from the explicit ``dataset`` and ``acquisition``
    arguments, merges any extra entries from ``parameters``, then delegates to
    `fetch_or_generate_data_from_parameters`.

    Parameters
    ----------
    datatype : str, optional
        Type of data to fetch or generate (e.g. ``'psd'``).
    dataset : str, optional
        Dataset identifier.
    acquisition : str, optional
        Acquisition identifier.
    parameters : dict, optional
        Additional parameters merged into the call (default ``None``, treated
        as an empty dict).  ``'dataset'`` and ``'acquisition'`` keys in this
        dict are overridden by the explicit arguments.
    data_generating_fn : callable, optional
        Custom generation function; forwarded verbatim.
    version : int or str, optional
        The version of the computation; forwarded verbatim.

    Returns
    -------
    Any
        Cached or freshly generated data.
    """
    extra = {**parameters} if parameters is not None else {}
    if acquisition is not None:
        extra['acquisition'] = acquisition
    if dataset is not None:
        extra['dataset'] = dataset
    return fetch_or_generate_data_from_parameters(datatype, extra, data_generating_fn=data_generating_fn,
                                                  version=version)


def fetch_or_generate_data_from_parameters(datatype: str, parameters: dict, data_generating_fn=None,
                                           version: Any = None) -> Any:
    """
    Return data for `datatype`, using the default cache when possible.

    If data is saved with exactly this datatype, these parameters and this version, it is returned. Otherwise,
    `data_generating_fn` is called, its result is saved, and returned.

    Parameters
    ----------
    datatype : str
        Type of data (e.g. ``'psd'``).
    parameters : dict
        Generation / retrieval parameters.  ``'datatype'`` is added
        automatically, to a copy: the dict given is not modified.
    data_generating_fn : callable, optional
        Function with signature ``fn(parameters: dict) -> Any`` used to
        produce data when the cache misses (it receives the parameters with the datatype). It can be omitted only to
        fetch data that is already cached.
    version : int or str, optional
        The version of the computation: change it when data_generating_fn changes, so that the data saved before is
        not used any more.

    Returns
    -------
    Any
        Cached or freshly generated data.

    Raises
    ------
    ValueError
        If the data is not cached, and there is no data_generating_fn to generate it.
    TypeError
        If data_generating_fn returns None, or if the data or the parameters cannot be stored.
    NotImplementedError
        If ``'framenumbers'`` is in the parameters: the video mode (caching data computed frame by frame, and
        computing only the frames that are not cached) is not available for now.
    """
    customlog.log_subinfo(f'fetch_or_generate_data_from_parameters: "{datatype}"')
    customlog.log_subtrace(f'Parameters: {parameters}')
    parameters = {**parameters, 'datatype': datatype}  # a copy: the dict of the caller is not modified

    # TODO: the video mode (caching data computed frame by frame, and computing only the frames that are not cached)
    #  is not available: its former implementation depended on the rivulet analyses, which are no longer in g2ltk.
    if 'framenumbers' in parameters:
        raise NotImplementedError('fetch_or_generate_data_from_parameters: the video mode (framenumbers in the '
                                  'parameters) is not available for now')

    cache = default_cache()
    _, other_parameters = _datatype_and_parameters(parameters)
    found, data = cache._load(_identity(datatype, other_parameters, {}, None, version))
    if found:
        customlog.log_subinfo('fetch_or_generate_data_from_parameters: cache hit — returning cached data')
        return data

    customlog.log_debug('fetch_or_generate_data_from_parameters: cache miss — generating data')
    if data_generating_fn is None:
        _warn_if_old_cache(cache.directory)
        raise ValueError(f'No data saved with the parameters {parameters}, and no data_generating_fn to generate it.')
    data = data_generating_fn(parameters)
    if data is None:
        raise TypeError(f'fetch_or_generate_data_from_parameters: the data_generating_fn {data_generating_fn} '
                        f'returned None instead of the data')
    cache.save(data, datatype, other_parameters, version=version)
    return data


def erase_items(parameters: dict, total_match: bool = False) -> int:
    """
    Erases the data of the default cache saved with these parameters.

    Parameters
    ----------
    parameters : dict
        The parameters of the data to erase, including its datatype (``'datatype'``) if it is to match.
    total_match : bool, optional
        If True, only the data saved with exactly these parameters is erased. If False (default), the data saved with
        these parameters and more is erased too.

    Returns
    -------
    int
        The number of entries erased.

    Raises
    ------
    TypeError
        If parameters is None.
    """
    if parameters is None:
        raise TypeError('erase_items: the parameters of the data to erase must be a dict, not None')
    parameters = dict(parameters)
    datatype = parameters.pop('datatype', None)
    entries = default_cache().find(datatype, parameters)
    if total_match:
        exact = _dumps(_identity(datatype or 'data', parameters, {}, None, None).parameters)
        entries = [entry for entry in entries if _dumps(entry.parameters) == exact]
    for entry in entries:
        _erase_entry(entry)
    customlog.log_debug(f'erase_items: {len(entries)} entries erased')
    return len(entries)


def erase_datatype(datatype: Optional[str] = None) -> int:
    """
    Erases the data of the default cache of a datatype.

    Parameters
    ----------
    datatype : str, optional
        The datatype. Default is 'data'.

    Returns
    -------
    int
        The number of entries erased.
    """
    return default_cache().erase(datatype if datatype is not None else 'data')


def erase_all() -> int:
    """
    Erases all the data of the default cache. The other files of its folder are kept; to delete also the files of the
    entries left incomplete and of a cache of g2ltk 1.x, and the folder if nothing else is in it, see `nuke_all`.

    Returns
    -------
    int
        The number of entries erased.
    """
    return default_cache().clear()


# The files of the entries of a cache (<datatype>-<16 characters of the key>.npz and .json, see _Identity.stem)
_ENTRY_FILE = re.compile(r'^.+-[0-9a-f]{16}\.(npz|json)$')


def _is_a_cache_file(filename: str) -> bool:
    """
    Whether a file name is one of the files a cache writes in its folder: those of its entries, the temporary files of
    the saves that were interrupted, and those of a cache of g2ltk 1.x (index.npz and g2ltk_v*.npz).
    """
    return (_ENTRY_FILE.match(filename) is not None or filename.startswith('.tmp-') or filename == 'index.npz'
            or (filename.startswith('g2ltk_v') and filename.endswith('.npz')))


def nuke_all() -> None:
    """
    Irrevocably delete all the files of the default cache, and its folder if nothing else is in it.

    Only the files written by g2ltk are deleted: the entries (see Cache.clear), the files of entries left incomplete,
    the temporary files of the saves that were interrupted, and the files of a cache of g2ltk 1.x (index.npz and
    g2ltk_v*.npz: see migrate_from_1x to keep their data). If the folder (g2ltk.settings.cache_directory) also contains
    other files or folders, they are kept, and so is the folder (this is logged at the info level).

    .. danger::
        This cannot be undone. All the saved data of the folder is removed.
    """
    save_directory = settings.cache_directory
    if not os.path.isdir(save_directory):
        customlog.log_info(f'nuke_all: there is no cache folder "{save_directory}": nothing to delete')
        return
    customlog.log_info(f'nuke_all: deleting the saved data in "{save_directory}"')
    default_cache().clear()
    for file in os.listdir(save_directory):
        full_path = os.path.join(save_directory, file)
        if _is_a_cache_file(file) and os.path.isfile(full_path):
            os.remove(full_path)
            customlog.log_trace(f'nuke_all: deleted "{full_path}"')
    other_files = sorted(os.listdir(save_directory))
    if other_files:
        customlog.log_info(f'nuke_all: the cache folder "{save_directory}" is kept, since it contains files that '
                           f'are not saved data of g2ltk: {other_files}')
    else:
        os.rmdir(save_directory)
    customlog.log_info('nuke_all: done')


### CONVERSION OF THE CACHES OF G2LTK 1.X

def migrate_from_1x(old_directory: Union[str, 'os.PathLike[str]'] = '.datacache', cache: Optional[Cache] = None,
                    erase_old: bool = False) -> Tuple[List[Entry], Dict[str, str]]:
    """
    Converts the data saved by g2ltk 1.x (an index.npz file and data files) to entries of a cache of g2ltk 2.

    g2ltk 1.x stored its index and some of its data with pickle, which can run code when it is read: convert only
    the caches that you made.

    Parameters
    ----------
    old_directory : str or path-like, optional
        The folder of the cache of g2ltk 1.x. Default is '.datacache'.
    cache : Cache, optional
        The cache to save the data in. By default, a cache in old_directory (the old and new files can share a folder).
    erase_old : bool, optional
        Whether to remove the old files of the data converted (and the old index, if all the data was converted).
        Default is False.

    Returns
    -------
    converted : list of Entry
        The entries saved.
    skipped : dict
        The old files that could not be converted, with the reason.

    Raises
    ------
    FileNotFoundError
        If there is no index of g2ltk 1.x (index.npz) in old_directory.
    """
    old_directory = os.fspath(old_directory)
    cache = cache if cache is not None else Cache(old_directory)
    index_path = os.path.join(old_directory, 'index.npz')
    if not os.path.isfile(index_path):
        raise FileNotFoundError(f'There is no cache of g2ltk 1.x (no index.npz) in {old_directory}')
    with np.load(index_path, allow_pickle=True) as npz:
        index = npz['index'][()]

    converted: List[Entry] = []
    skipped: Dict[str, str] = {}
    for filename, old_parameters in index.items():
        path = os.path.join(old_directory, filename)
        if not os.path.isfile(path):
            skipped[filename] = 'the file is missing'
            continue
        try:
            with np.load(path, allow_pickle=True) as npz:
                data = npz['data'][()]
            if isinstance(data, np.ndarray) and data.dtype.hasobject:  # a list of arrays of different shapes
                data = data.tolist()
            datatype, parameters = _datatype_and_parameters(old_parameters)
            parameters.pop('verbose', None)  # g2ltk 1.x ignored it when looking data up
            converted.append(cache.save(data, datatype, parameters))
        except Exception as error:  # reported, for the user to see what could not be converted
            skipped[filename] = f'{type(error).__name__}: {error}'
            continue
        if erase_old:
            os.remove(path)

    if erase_old and not skipped:
        os.remove(index_path)
    customlog.log_info(f'migrate_from_1x: {len(converted)} entries converted, {len(skipped)} skipped')
    return converted, skipped
