from typing import Optional, Any, Dict, List
import numpy as np
import os

from g2ltk import __version__
from g2ltk import customlog
from g2ltk import settings
from g2ltk._acquisition_paths import split_acquisition_path

# The public names of g2ltk.datasaving
__all__ = ['cache_parameters', 'ensure_save_directory_exists', 'find_filename_without_duplicates',
           'generate_appropriate_filename', 'set_index', 'clean_index', 'get_index', 'get_items',
           'framenumbers_available', 'fetch_saved_data', 'erase_items', 'erase_datatype', 'erase_all', 'nuke_all',
           'add_item_to_index', 'save_data', 'fetch_or_generate', 'fetch_or_generate_data_from_parameters']

_INDEX_NAME = 'index'


def _save_directory() -> str:
    """The folder of the saved data: g2ltk.settings.cache_directory"""
    return settings.cache_directory


def _index_path() -> str:
    """The path of the index of the saved data"""
    return os.path.join(settings.cache_directory, _INDEX_NAME + '.npz')


def cache_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parameters under which data is saved and looked up in the index.

    The acquisition is always stored without its video extension, so that data computed with
    acquisition='acq' and acquisition='acq.mp4' share the same file name and index entry.
    The parameters given are not modified.
    """
    acquisition = parameters.get('acquisition', None)
    if not isinstance(acquisition, str):
        return parameters
    return {**parameters, 'acquisition': split_acquisition_path(acquisition)[0]}


def ensure_save_directory_exists():
    """
    Create the save directory if it does not already exist.

    Notes
    -----
    The folder is g2ltk.settings.cache_directory.
    Does nothing if the directory already exists.
    """
    os.makedirs(_save_directory(), exist_ok=True)


def find_filename_without_duplicates(folder: str, name: str, extension: str = 'txt') -> str:
    """
    Return a filename that does not collide with any existing file in `folder`.

    If `name.extension` already exists, appends ` - 1`, ` - 2`, … until a
    free name is found.

    Parameters
    ----------
    folder : str
        Directory in which to search for existing files.
    name : str
        Base filename (without extension).
    extension : str, optional
        File extension, with or without a leading dot (default ``'txt'``).

    Returns
    -------
    str
        A filename (base + extension, **no directory prefix**) guaranteed not
        to exist in `folder` at the time of the call.

    Notes
    -----
    There is an inherent TOCTOU race between this check and the actual file
    creation — not a concern for single-process use.
    """
    if extension[0] == '.':
        extension = extension[1:]
    ID = 0
    file_name = name
    while os.path.exists(os.path.join(folder, file_name + '.' + extension)):
        ID += 1
        file_name = name + ' - ' + f'{ID:04}'
    return file_name + '.' + extension


def generate_appropriate_filename(parameters: Dict[str, Any]) -> str:
    """
    Build a versioned, human-readable filename for a data file.

    The name encodes the toolkit version, datatype, dataset, and acquisition
    so that saved files are self-describing.  A duplicate-avoiding suffix is
    appended when needed (see `find_filename_without_duplicates`).

    Parameters
    ----------
    parameters : dict
        Must contain at least ``'datatype'``.  Optionally ``'dataset'`` and
        ``'acquisition'`` are appended to the stem when present and not
        ``None``.

    Returns
    -------
    str
        Filename (including ``.npz`` extension, **no directory prefix**).

    Notes
    -----
    .. warning::
        ``parameters.get('dataset', None)`` and ``parameters.get('acquisition', None)``
        are fetched *before* being cast to ``str``, so the ``None`` guard
        works correctly. Previous versions cast first, making the guard
        always ``True``.
    """
    parameters = cache_parameters(parameters)
    toolsversion_str = 'g2ltk_v' + __version__
    datatype = parameters.get('datatype', 'unknown-dtype')

    # SANITY: fetch raw values first so the None check is meaningful
    dataset_raw = parameters.get('dataset', None)
    acquisition_raw = parameters.get('acquisition', None)

    dataset_part = ('-' + str(dataset_raw)) if dataset_raw is not None else ''
    acquisition_part = ('-' + str(acquisition_raw)) if acquisition_raw is not None else ''

    name = toolsversion_str + '-' + datatype + dataset_part + acquisition_part
    return find_filename_without_duplicates(_save_directory(), name, extension='npz')


def set_index(index: Dict[str, Any]):
    """
    Overwrite the on-disk index with `index`.

    Parameters
    ----------
    index : dict
        Mapping of filename → parameters dict.  The whole dict is stored as
        a single pickled object inside an ``.npz`` archive.

    Notes
    -----
    Writes to the index in g2ltk.settings.cache_directory.  Any previous
    content is silently replaced.
    """
    ensure_save_directory_exists()
    np.savez(_index_path(), index=index)


def clean_index(index: Dict[str, Any]):
    """
    Remove entries from `index` whose backing files no longer exist on disk.

    Mutates `index` in place **and** persists the cleaned version via
    `set_index`.

    Parameters
    ----------
    index : dict
        Mapping of filename → parameters dict, as returned by `get_index`.
        Modified in place.

    Notes
    -----
    Entries are removed from the dict; the corresponding files, if somehow
    still present despite being flagged as missing, are also deleted.  In
    practice that second branch should never trigger (the item was added
    because the file was absent), but it is kept as a safety net.
    """
    bad_items = [
        item for item in index.keys()
        if not os.path.isfile(os.path.join(_save_directory(), item))
    ]
    customlog.log_debug(f'clean_index: {len(bad_items)} stale entry/entries found')

    for item in bad_items:
        if item not in index:
            continue  # already removed by a previous iteration (shouldn't happen)
        customlog.log_info(
            f'Removing item {item} from index since it no longer exists '
            f'(did you delete it manually?)'
        )
        index.pop(item)
        customlog.log_debug(f'Removed item {item} from index')

        # NOTE: this branch is effectively dead — the item was listed because
        # the file was absent — but kept as a defensive measure.
        file_path = os.path.join(_save_directory(), item)
        if os.path.isfile(file_path):
            os.remove(file_path)
            customlog.log_debug(f'Deleted orphan file {file_path}')

    set_index(index)


def get_index() -> Dict[str, Any]:
    """
    Load the on-disk index, cleaning stale entries before returning it.

    Creates an empty index file if none exists yet.

    Returns
    -------
    dict
        Mapping of filename → parameters dict for every currently valid
        cached file.
    """
    ensure_save_directory_exists()
    if not os.path.isfile(_index_path()):
        customlog.log_debug('No index file found — creating an empty one')
        np.savez(_index_path(), index={})
    index = np.load(_index_path(), allow_pickle=True)['index'][()]
    customlog.log_trace(f'get_index: loaded {len(index)} raw entry/entries before cleaning')
    clean_index(index)
    customlog.log_trace(f'get_index: {len(index)} entry/entries after cleaning')
    return index


def get_items(parameters: dict, total_match: bool = False) -> List[str]:
    """
    Return filenames whose stored parameters match `parameters`.

    Parameters
    ----------
    parameters : dict
        Query parameters.  The keys ``'framenumbers'`` and ``'verbose'`` are
        always ignored during matching (they are considered transient).
    total_match : bool, optional
        If ``True``, the candidate's key set must equal `parameters`'s key
        set exactly (after ignoring the transient keys).
        If ``False`` (default), every key in `parameters` (except transient
        ones) must be present and equal in the candidate.

    Returns
    -------
    list of str
        Filenames (no directory prefix) of matching cached files, in
        index-iteration order.

    Notes
    -----
    Value comparison uses ``np.prod(candidate == query)`` so that numpy
    arrays are compared element-wise and scalars work uniformly.
    """
    IGNORED_KEYS = {'framenumbers', 'verbose'}

    parameters = cache_parameters(parameters)
    index = get_index()
    items = []

    dtype = parameters.get('datatype', 'data')
    acq = parameters.get('acquisition', '???')
    ds = parameters.get('dataset', '???')
    customlog.log_trace(f'get_items: searching index ({len(index)} entries) for "{dtype}" of {acq} ({ds})')
    customlog.log_subtrace(f'get_items: searching for {parameters}')

    query_keys = [k for k in parameters.keys() if k not in IGNORED_KEYS]

    for candidate_file_name, candidate_parameters in index.items():
        candidate_parameters = cache_parameters(candidate_parameters)  # entries saved before cache_parameters existed
        # --- key-set check ---
        if total_match:
            candidate_keys = [k for k in candidate_parameters.keys() if k not in IGNORED_KEYS]
            query_keys_set = set(query_keys)
            if set(candidate_keys) != query_keys_set:
                continue
        else:
            if not all(k in candidate_parameters for k in query_keys):
                continue

        # --- value check ---
        matches = []
        for key in query_keys:
            try:
                result = np.prod(candidate_parameters[key] == parameters[key])
            except ValueError:
                customlog.log_debug(f'Failed to compare keys {key}')
                customlog.log_trace(f'{key} [compared]: {parameters[key]}')
                customlog.log_trace(f'{key} [candidate]: {candidate_parameters[key]}')
                result = False
            # Collapse any remaining array dims to a scalar bool
            while np.asarray(result).shape != ():
                result = np.prod(result)
            matches.append(bool(result))
            if not bool(result):
                customlog.log_subtrace(
                    f'get_items: key "{key}" mismatch in "{candidate_file_name}" '
                    f'(stored={candidate_parameters[key]!r}, query={parameters[key]!r})'
                )

        if all(matches):
            customlog.log_trace(f'get_items: match → "{candidate_file_name}"')
            items.append(candidate_file_name)

    customlog.log_trace(
        f'get_items: found {len(items)} item(s) with '
        f'{"total" if total_match else "partial"} match'
    )
    customlog.log_subtrace(f'get_items: matched files = {items}')
    return items


def framenumbers_available(parameters: dict) -> Optional[np.ndarray]:
    """
    Return the framenumbers already cached for the given parameters.

    Parameters
    ----------
    parameters : dict
        Must contain ``'acquisition'`` and ``'dataset'`` for logging.
        Other keys are forwarded to `get_items`.

    Returns
    -------
    numpy.ndarray or None
        * ``None``  — a matching file exists but stores no ``'framenumbers'``
          key (interpreted as *all* frames available).
        * Empty array — no matching file found.
        * Non-empty array — the framenumbers stored in the first matching
          file.

    Notes
    -----
    Only the first matching item is used.  If multiple matches exist the
    extras are silently ignored.
    """
    acq = parameters.get('acquisition', '???')
    ds = parameters.get('dataset', '???')
    customlog.log_debug(f'framenumbers_available: checking cache for {acq} ({ds})')

    items = get_items(parameters, total_match=True)
    if not items:
        customlog.log_debug('framenumbers_available: no matching item found')
        return np.empty(0, int)

    index = get_index()
    for item in items:
        file_path = os.path.join(_save_directory(), item)
        if os.path.isfile(file_path):
            framenumbers = index[item].get('framenumbers', None)
            customlog.log_trace(
                f'framenumbers_available: "{item}" → '
                f'{"all frames" if framenumbers is None else f"{len(framenumbers)} frame(s)"}'
            )
            return framenumbers
        else:
            customlog.log_warning(f'framenumbers_available: index entry "{item}" has no file ?!')

    return np.empty(0, int)


def fetch_saved_data(parameters: dict) -> Any:
    """
    Load and return the first cached data array saved with exactly `parameters`.

    Parameters
    ----------
    parameters : dict
        Query parameters forwarded to `get_items`.  ``'datatype'``,
        ``'acquisition'``, and ``'dataset'`` are used for log messages.

    Returns
    -------
    Any
        The ``'data'`` payload from the ``.npz`` file, or ``None`` if no
        match is found.

    Notes
    -----
    Only the first matching file is loaded.
    """
    dtype = parameters.get('datatype', 'data')
    acq = parameters.get('acquisition', '???')
    ds = parameters.get('dataset', '???')
    customlog.log_debug(f'fetch_saved_data: fetching "{dtype}" of {acq} ({ds})')

    # Exact match: data saved with more parameters (e.g. another zero-padding) is other data
    items = get_items(parameters, total_match=True)
    for item in items:
        file_path = os.path.join(_save_directory(), item)
        if os.path.isfile(file_path):
            customlog.log_trace(f'fetch_saved_data: loading "{item}"')
            return np.load(file_path, allow_pickle=True)['data'][()]

    customlog.log_subinfo('fetch_saved_data: no matching file found')
    return None


def erase_items(parameters: dict, total_match: bool = False) -> None:
    """
    Delete all cached files (and their index entries) matching `parameters`.

    Parameters
    ----------
    parameters : dict
        Query parameters forwarded to `get_items`.
    total_match : bool, optional
        Forwarded to `get_items` (default ``False``).

    Returns
    -------
    None
    """
    if parameters is None:
        raise TypeError('erase_items: the parameters of the data to erase must be a dict, not None')

    customlog.log_trace('erase_items: starting')
    index = get_index()
    items = get_items(parameters=parameters, total_match=total_match)
    customlog.log_debug(f'erase_items: {len(items)} item(s) to remove')

    for item in items:
        if item not in index:
            continue
        index.pop(item)
        customlog.log_trace(f'erase_items: removed "{item}" from index')
        file_path = os.path.join(_save_directory(), item)
        if os.path.isfile(file_path):
            os.remove(file_path)
            customlog.log_trace(f'erase_items: deleted file "{file_path}"')
        else:
            customlog.log_warning(f'erase_items: expected file "{file_path}" not found on disk')

    set_index(index)


def erase_datatype(datatype: Optional[str] = None):
    """Erases the saved data of a datatype ('data' by default)."""
    if datatype is None: datatype = 'data'
    generic_parameters = {'datatype': datatype}
    erase_items(generic_parameters, total_match=False)

def erase_all() -> None:
    """
    Erase all the saved data: every file of the index, and their entries in the index.

    The save directory and the (now empty) index are kept, as well as the files of the save directory that are not
    in the index. To delete the whole save directory, see `nuke_all`.

    Returns
    -------
    None
    """
    index = get_index()  # only the entries whose file exists (see clean_index)
    customlog.log_info(f'erase_all: erasing the {len(index)} saved data file(s) of "{_save_directory()}"')
    for item in index:
        file_path = os.path.join(_save_directory(), item)
        if os.path.isfile(file_path):
            os.remove(file_path)
            customlog.log_trace(f'erase_all: deleted file "{file_path}"')
    set_index({})


def _is_a_data_file(filename: str) -> bool:
    """Whether a file name is one given by generate_appropriate_filename to the data saved by g2ltk."""
    return filename.startswith('g2ltk_v') and filename.endswith('.npz')


def nuke_all() -> None:
    """
    Irrevocably delete all the files of the saved data: the data files, the index, and the save directory if nothing
    else is in it.

    Only the files written by g2ltk are deleted: the data files of the index, the index, and the data files left
    without an entry in the index (their names start with 'g2ltk_v'). If the save directory (g2ltk.settings.
    cache_directory) also contains other files or folders, they are kept, and so is the directory, with a warning.

    .. danger::
        This cannot be undone.  All cached data and the index are permanently
        removed.

    Returns
    -------
    None
    """
    save_directory = _save_directory()
    if not os.path.isdir(save_directory):
        customlog.log_info(f'nuke_all: there is no save directory "{save_directory}": nothing to delete')
        return
    customlog.log_info(f'nuke_all: deleting the saved data in "{save_directory}"')
    erase_all()
    # the data files left without an entry in the index (e.g. by an index written by another process)
    for file in os.listdir(save_directory):
        full_path = os.path.join(save_directory, file)
        if _is_a_data_file(file) and os.path.isfile(full_path):
            os.remove(full_path)
            customlog.log_trace(f'nuke_all: deleted "{full_path}"')
    if os.path.isfile(_index_path()):
        os.remove(_index_path())
    other_files = sorted(os.listdir(save_directory))
    if other_files:
        customlog.log_warning(f'nuke_all: the save directory "{save_directory}" is kept, since it contains files that '
                              f'are not saved data of g2ltk: {other_files}')
    else:
        os.rmdir(save_directory)
    customlog.log_info('nuke_all: done')


def add_item_to_index(item: str, parameters: dict,
                      remove_similar_older_entries: bool = False) -> None:
    """
    Register a file in the index under its generating parameters.

    Parameters
    ----------
    item : str
        Filename (no directory prefix) of the file to register.
    parameters : dict
        Parameters that generated the file.
    remove_similar_older_entries : bool, optional
        If ``True``, erases the entries saved with exactly the same parameters
        (`erase_items` with ``total_match=True``) before adding the new entry,
        preventing accumulation of stale files (default ``False``).

    Returns
    -------
    None
    """
    if parameters is None:
        raise TypeError('add_item_to_index: the parameters of the item must be a dict, not None')

    # SANITY: item should be a bare filename, not a full path
    if os.sep in item:
        customlog.log_warning(
            f'add_item_to_index: "item" contains a path separator — '
            f'expected a bare filename, got "{item}"'
        )

    if remove_similar_older_entries:
        customlog.log_trace(f'add_item_to_index: erasing similar older entries before adding "{item}"')
        # Exact match: only the data saved with the same parameters is replaced, not the data saved with more
        erase_items(parameters=parameters, total_match=True)

    index = get_index()
    index[item] = cache_parameters(parameters)
    set_index(index)
    customlog.log_trace(f'add_item_to_index: registered "{item}"')


def save_data(data: Any, parameters: dict) -> None:
    """
    Persist `data` to disk and register it in the index.

    Any previously cached file with exactly the same parameters is replaced
    (via `add_item_to_index` with ``remove_similar_older_entries=True``).

    Parameters
    ----------
    data : Any
        Data to save.  Must be serialisable by ``numpy.savez``, and not ``None``.
    parameters : dict
        Parameters that produced `data`.

    Returns
    -------
    None
    """
    if parameters is None:
        raise TypeError('save_data: the parameters of the data must be a dict, not None')
    if data is None:
        raise ValueError('save_data: there is no data to save (None)')

    customlog.log_trace('save_data: saving item')
    filename = generate_appropriate_filename(parameters)
    file_path = os.path.join(_save_directory(), filename)
    # The file is written before being added to the index (which also removes the older data saved
    # under these parameters), so that a failed writing neither leaves the index referring to a broken
    # file nor loses the older data
    ensure_save_directory_exists()
    try:
        np.savez(file_path, data=data)
    except Exception:
        # np.savez may have created the file before failing: it is not in the index, so remove it
        if os.path.isfile(file_path):
            os.remove(file_path)
        raise
    add_item_to_index(filename, parameters, remove_similar_older_entries=True)
    customlog.log_trace(f'save_data: saved "{filename}"')


def fetch_or_generate(datatype: Optional[str] = None, dataset: Optional[str] = None, acquisition: Optional[str] = None,
                      parameters: dict = None, data_generating_fn=None) -> Any:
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

    Returns
    -------
    Any
        Cached or freshly generated data.
    """
    # SANITY: parameters=None would crash on **parameters
    extra = {** parameters} if parameters is not None else {}
    if acquisition is not None:
        extra['acquisition'] = acquisition
    if dataset is not None:
        extra['dataset'] = dataset
    return fetch_or_generate_data_from_parameters(datatype, extra,
                                                  data_generating_fn=data_generating_fn)


def fetch_or_generate_data_from_parameters(datatype: str, parameters: dict,
                                            data_generating_fn=None) -> Any:
    """
    Return data for `datatype`, using the cache when possible.

    The function operates in one of two modes depending on whether
    ``'framenumbers'`` is present as a key in `parameters`:

    **Generic mode** (``'framenumbers'`` key absent)
        A simple fetch-or-generate cycle: if a matching entry exists in the
        cache it is returned immediately; otherwise `data_generating_fn` is
        called once, the result is saved, and returned.  No chunking is
        performed.

    **Video mode** (``'framenumbers'`` key present)
        *Not available for now*: raises NotImplementedError. It is meant to
        cache data computed frame by frame, and to compute only the frames
        that are not cached yet.

    Parameters
    ----------
    datatype : str
        Type of data (e.g. ``'psd'``), part of the parameters under which it
        is saved.
    parameters : dict
        Generation / retrieval parameters.  ``'datatype'`` is added
        automatically, to a copy: the dict given is not modified.
    data_generating_fn : callable, optional
        Function with signature ``fn(parameters: dict) -> Any`` used to
        produce data when the cache misses. It can be omitted only to fetch
        data that is already cached.

    Returns
    -------
    Any
        Cached or freshly generated data.

    Raises
    ------
    ValueError
        If the data is not cached, and there is no data_generating_fn to generate it.
    TypeError
        If data_generating_fn returns None.
    NotImplementedError
        In video mode (``'framenumbers'`` in the parameters), not available for now.
    """
    customlog.log_subinfo(f'fetch_or_generate_data_from_parameters: "{datatype}"')
    customlog.log_subtrace(f'Parameters: {parameters}')

    parameters = {**parameters, 'datatype': datatype}  # a copy: the dict of the caller is not modified

    # ------------------------------------------------------------------ #
    # GENERIC MODE — no framenumbers key in parameters                    #
    # ------------------------------------------------------------------ #
    if 'framenumbers' not in parameters:
        customlog.log_debug('fetch_or_generate_data_from_parameters: generic mode (no framenumbers)')

        cached = fetch_saved_data(parameters)
        if cached is not None:
            customlog.log_subinfo('fetch_or_generate_data_from_parameters: cache hit — returning cached data')
            return cached

        customlog.log_debug('fetch_or_generate_data_from_parameters: cache miss — generating data')
        if data_generating_fn is None:
            raise ValueError(f'No data saved with the parameters {parameters}, and no data_generating_fn to '
                             f'generate it.')
        data = data_generating_fn(parameters)
        if data is None:
            raise TypeError(f'fetch_or_generate_data_from_parameters: the data_generating_fn {data_generating_fn} '
                            f'returned None instead of the data')
        save_data(data, parameters)
        return data

    # ------------------------------------------------------------------ #
    # VIDEO MODE — framenumbers key is present                            #
    # ------------------------------------------------------------------ #
    # TODO: the video mode (caching data computed frame by frame, and computing only the frames that are not cached)
    #  is not available: its former implementation depended on the rivulet analyses, which are no longer in g2ltk.
    raise NotImplementedError('fetch_or_generate_data_from_parameters: the video mode (framenumbers in the '
                              'parameters) is not available for now')
