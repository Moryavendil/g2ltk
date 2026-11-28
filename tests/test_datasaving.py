"""
Tests for g2ltk.datasaving: the cache of computed data (Cache), and the module functions of g2ltk 1.x that use it.
"""
import json
import multiprocessing
import os
import subprocess
import sys

import numpy as np
import pytest

import g2ltk
from g2ltk import customlog
from g2ltk import datasaving
from g2ltk.datasaving import Cache, Entry


@pytest.fixture(autouse=True)
def quiet_logs():
    with customlog.verbosity('error'):
        yield


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / 'cache')


@pytest.fixture
def ds(tmp_path):
    """The datasaving module, its default cache in a temporary folder"""
    with g2ltk.using(cache_directory=tmp_path / 'cache'):
        yield datasaving


def assert_same(loaded, saved):
    """loaded is saved: same types (also inside dicts, lists and tuples), same values, same dtypes"""
    assert type(loaded) is type(saved), f'{type(loaded)} is not {type(saved)}'
    if isinstance(saved, dict):
        assert list(loaded) == list(saved)  # also the order of the keys
        for key in saved:
            assert_same(loaded[key], saved[key])
    elif isinstance(saved, (list, tuple)):
        assert len(loaded) == len(saved)
        for loaded_item, saved_item in zip(loaded, saved):
            assert_same(loaded_item, saved_item)
    elif isinstance(saved, (np.ndarray, np.generic)):
        assert loaded.dtype == saved.dtype
        assert np.shape(loaded) == np.shape(saved)
        np.testing.assert_array_equal(loaded, saved)
    elif isinstance(saved, float) and np.isnan(saved):
        assert np.isnan(loaded)
    else:
        assert loaded == saved


def files_of(cache):
    return sorted(os.listdir(cache.directory)) if os.path.isdir(cache.directory) else []


### WHAT CAN BE SAVED

ROUND_TRIPS = {
    'float array': np.linspace(0, 1, 7),
    '2-D uint16 array': np.arange(12, dtype=np.uint16).reshape(3, 4),
    'complex array': np.array([1 + 2j, 3 - 1j]),
    'bool array': np.array([True, False]),
    'string array': np.array(['a', 'bc']),
    'empty array': np.empty((0, 3)),
    '0-d array': np.array(2.5),
    'structured array': np.array([(1, 2.)], dtype=[('a', 'i4'), ('b', 'f8')]),
    'datetime array': np.array(['2026-01-01', '2026-02-01'], dtype='datetime64[D]'),
    'dict of arrays': {'psd': np.arange(3.), 'f': np.arange(3)},
    'nested dict': {'a': {'b': np.ones(2), 'c': {'d': np.zeros(1)}}, 'e': np.arange(2)},
    'list of arrays': [np.arange(3), np.arange(5.)],
    'tuple of arrays': (np.arange(3), np.ones((2, 2))),
    'ragged list': [np.arange(1), np.arange(4), np.arange(2)],
    'python scalars': [1, 2.5, 1 + 1j, True, 'text', None, float('nan'), 2 ** 62],
    'numpy scalars': (np.float32(1.5), np.int8(-3), np.bool_(True), np.str_('s')),
    'empty containers': {'list': [], 'tuple': (), 'dict': {}},
    'mixed': {'frames': [np.arange(4).reshape(2, 2)], 'settings': {'fps': 25., 'name': 'acq', 'roi': (1, 2, 3, 4)},
              'notes': None},
    'odd keys': {'a/b': np.arange(1), 'a': {'b': np.arange(2)}, '%': np.arange(3), '%25': np.arange(4),
                 '': np.arange(5), '%g2ltk_structure': np.arange(6), 'data': np.arange(7)},
    'one number': 3,
    'one string': 'only text',
    'None': None,
}


@pytest.mark.parametrize('data', ROUND_TRIPS.values(), ids=ROUND_TRIPS.keys())
def test_round_trip(cache, data):
    cache.save(data, 'mydata', acquisition='acq')
    assert_same(cache.load('mydata', acquisition='acq'), data)


@pytest.mark.parametrize('data', ROUND_TRIPS.values(), ids=ROUND_TRIPS.keys())
def test_data_files_are_read_without_pickle(cache, data):
    entry = cache.save(data, 'mydata', compress=True)
    with np.load(entry.path, allow_pickle=False) as npz:
        assert all(npz[name].dtype != object for name in npz.files)
    assert_same(entry.load(), data)


def test_arrays_are_named_after_their_place_in_the_data(cache):
    entry = cache.save({'psd': np.arange(3.), 'f': np.arange(3), 'fit': [np.ones(2), {'a': 1.}]}, 'psd')
    with np.load(entry.path, allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz['psd'], np.arange(3.))  # readable without g2ltk
        assert sorted(npz.files) == sorted(['psd', 'f', 'fit/0', 'fit/1/a', '%g2ltk_structure'])
    entry = cache.save(np.arange(3), 'single')
    with np.load(entry.path, allow_pickle=False) as npz:
        assert 'data' in npz.files


class Unstorable:
    pass


@pytest.mark.parametrize('data, message', [
    (np.array([np.arange(2), np.arange(3)], dtype=object), 'dtype object'),
    ({'a': Unstorable()}, "'a' is a Unstorable"),
    ([np.arange(2), {1, 2}], "'1' is a set"),
    ({1: np.arange(2)}, 'the key 1'),
    (np.ma.masked_array([1, 2], mask=[0, 1]), 'masked array'),
    (2 ** 80, 'too large'),
    (b'bytes', 'bytes'),
], ids=['object array', 'object', 'set', 'int key', 'masked array', 'huge int', 'bytes'])
def test_unstorable_data_raises_before_writing(cache, data, message):
    with pytest.raises(TypeError, match=message):
        cache.save(data, 'mydata')
    assert files_of(cache) == []


@pytest.mark.parametrize('parameter', [Unstorable(), {1: 'a'}, [1, Unstorable()], np.array([None])],
                         ids=['object', 'int key', 'object in a list', 'object array'])
def test_unstorable_parameter_raises(cache, parameter):
    with pytest.raises(TypeError, match='parameter'):
        cache.save(np.arange(2), 'mydata', p=parameter)
    with pytest.raises(TypeError, match='parameter'):
        cache.load('mydata', p=parameter)
    assert files_of(cache) == []


@pytest.mark.parametrize('datatype', [None, '', 3])
def test_datatype_must_be_a_string(cache, datatype):
    with pytest.raises(TypeError, match='datatype'):
        cache.save(np.arange(2), datatype)


### WHAT IDENTIFIES THE DATA

def test_load_needs_exactly_the_same_parameters(cache):
    cache.save(np.arange(4), 'psd', window='hann', zpf=4)
    assert_same(cache.load('psd', window='hann', zpf=4), np.arange(4))
    for parameters in [{'window': 'hann'}, {'window': 'hann', 'zpf': 4, 'other': 1}, {'window': 'hamming', 'zpf': 4}]:
        with pytest.raises(KeyError, match='No data saved'):
            cache.load('psd', parameters)
        assert not cache.contains('psd', parameters)
    with pytest.raises(KeyError):
        cache.load('other', window='hann', zpf=4)
    assert cache.contains('psd', window='hann', zpf=4)


def test_saving_again_replaces_the_data(cache):
    cache.save(np.arange(4), 'psd', zpf=4)
    cache.save({'new': np.arange(2)}, 'psd', zpf=4)
    assert_same(cache.load('psd', zpf=4), {'new': np.arange(2)})
    assert len(files_of(cache)) == 2  # one .npz and its .json


@pytest.mark.parametrize('saved, loaded', [
    ({'zpf': 4}, {'zpf': 4.0}),
    ({'zpf': 4}, {'zpf': np.int64(4)}),
    ({'x': 0.1}, {'x': np.float64(0.1)}),
    ({'roi': (1, 2, 3)}, {'roi': [1, 2, 3]}),
    ({'roi': (1, 2, 3)}, {'roi': np.array([1, 2, 3])}),
    ({'a': 1, 'b': 2}, {'b': 2, 'a': 1}),
    ({'flag': True}, {'flag': np.bool_(True)}),
    ({'acquisition': 'acq.mp4'}, {'acquisition': 'acq'}),
    ({'acquisition': 'acq.gcv'}, {'acquisition': 'acq.mkv'}),
    ({'nested': {'a': [1, 2.0]}}, {'nested': {'a': (1.0, 2)}}),
    ({'z': 1 + 2j}, {'z': np.complex64(1 + 2j)}),
    ({'x': float('nan')}, {'x': float('nan')}),
], ids=['int-float', 'int-numpy', 'float-numpy', 'tuple-list', 'tuple-array', 'order', 'bool-numpy',
        'extension', 'other extension', 'nested', 'complex', 'nan'])
def test_equal_parameters_are_the_same_parameters(cache, saved, loaded):
    cache.save(np.arange(3), 'mydata', saved)
    assert_same(cache.load('mydata', loaded), np.arange(3))


@pytest.mark.parametrize('saved, loaded', [
    ({'flag': True}, {'flag': 1}),
    ({'zpf': 4}, {'zpf': '4'}),
    ({'x': None}, {'x': 0}),
    ({'roi': [1, 2]}, {'roi': [2, 1]}),
    ({'acquisition': 'acq.mp4'}, {'acquisition': 'acq.mp42'}),
    ({'x': 0.1}, {'x': np.float32(0.1)}),
], ids=['bool-int', 'int-str', 'none-zero', 'order of a list', 'not an extension', 'float32 rounding'])
def test_different_parameters_are_not_mixed(cache, saved, loaded):
    cache.save(np.arange(3), 'mydata', saved)
    with pytest.raises(KeyError):
        cache.load('mydata', loaded)


def test_parameters_as_dict_and_as_keywords(cache):
    cache.save(np.arange(3), 'mydata', {'a': 1}, b=2)
    assert_same(cache.load('mydata', a=1, b=2), np.arange(3))
    assert_same(cache.load('mydata', {'a': 1, 'b': 2}), np.arange(3))
    # a parameter named like an argument of the methods, in the dict
    cache.save(np.arange(4), 'mydata', {'version': 'of the camera'})
    assert_same(cache.load('mydata', {'version': 'of the camera'}), np.arange(4))
    with pytest.raises(KeyError):
        cache.load('mydata', version='of the camera')


def test_function_and_version_identify_the_data(cache):
    def compute():
        pass

    cache.save(np.arange(1), 'psd', zpf=4)
    cache.save(np.arange(2), 'psd', zpf=4, version=2)
    cache.save(np.arange(3), 'psd', zpf=4, function=compute, version=2)
    assert_same(cache.load('psd', zpf=4), np.arange(1))
    assert_same(cache.load('psd', zpf=4, version=2), np.arange(2))
    assert_same(cache.load('psd', zpf=4, function=compute, version=2), np.arange(3))
    assert_same(cache.load('psd', zpf=4, function=compute.__qualname__, version=2), np.arange(3))
    with pytest.raises(KeyError):
        cache.load('psd', zpf=4, version=3)
    with pytest.raises(KeyError):
        cache.load('psd', zpf=4, function='another_function', version=2)


def test_files_of_an_entry(cache):
    entry = cache.save(np.arange(3), 'psd/2D', acquisition='acq', zpf=4, version=1)
    stem = os.path.splitext(os.path.basename(entry.path))[0]
    assert stem.startswith('psd_2D-') and len(stem) == len('psd_2D-') + 16
    assert files_of(cache) == [stem + '.json', stem + '.npz']
    with open(os.path.join(cache.directory, stem + '.json'), encoding='utf-8') as file:
        record = json.load(file)
    assert record['datatype'] == 'psd/2D'
    assert record['parameters'] == {'acquisition': 'acq', 'zpf': 4}
    assert record['version'] == 1 and record['function'] is None
    assert record['key'] == entry.key and entry.key.startswith(stem[-16:])
    assert record['g2ltk_version'] == datasaving.__version__


def test_directory_is_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache = Cache('relative')
    assert cache.directory == str(tmp_path / 'relative')
    (tmp_path / 'elsewhere').mkdir()
    monkeypatch.chdir(tmp_path / 'elsewhere')
    cache.save(np.arange(2), 'mydata')
    assert os.path.isdir(tmp_path / 'relative') and not os.path.exists(tmp_path / 'elsewhere' / 'relative')


def test_default_directory_is_the_setting(tmp_path):
    with g2ltk.using(cache_directory=tmp_path / 'from_settings'):
        assert Cache().directory == str(tmp_path / 'from_settings')
        assert datasaving.default_cache().directory == str(tmp_path / 'from_settings')


def test_default_directory_from_the_environment(tmp_path):
    code = 'from g2ltk import datasaving; print(datasaving.Cache().directory)'
    env = {**os.environ, 'G2LTK_CACHE_DIR': str(tmp_path / 'from_env')}
    output = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True)
    assert output.stdout.strip() == str(tmp_path / 'from_env')


### MEMOIZE

def test_memoize(cache):
    calls = []

    @cache.memoize(version=1)
    def compute(acquisition, window='hann', zpf=4):
        calls.append((acquisition, window, zpf))
        return {'psd': np.arange(zpf), 'window': window}

    assert_same(compute('acq'), {'psd': np.arange(4), 'window': 'hann'})
    assert_same(compute('acq', zpf=4), {'psd': np.arange(4), 'window': 'hann'})  # the same call, with the default
    assert_same(compute(acquisition='acq.mp4', window='hann'), {'psd': np.arange(4), 'window': 'hann'})
    assert calls == [('acq', 'hann', 4)]
    assert_same(compute('acq', zpf=8), {'psd': np.arange(8), 'window': 'hann'})
    assert len(calls) == 2

    entry, = cache.find(zpf=4)
    assert (entry.datatype, entry.function, entry.version) == ('compute', compute.__qualname__, 1)
    assert entry.parameters == {'acquisition': 'acq', 'window': 'hann', 'zpf': 4}
    assert compute.__name__ == 'compute'
    compute.__wrapped__('acq')  # without the cache
    assert len(calls) == 3


def test_memoize_version_change_recomputes(cache):
    calls = []

    def compute(x):
        calls.append(x)
        return np.arange(x)

    cache.memoize('mydata', version=1)(compute)(3)
    cache.memoize('mydata', version=1)(compute)(3)
    assert calls == [3]
    cache.memoize('mydata', version=2)(compute)(3)
    assert calls == [3, 3]
    assert len(cache.find('mydata')) == 2


def test_memoize_ignore(cache):
    calls = []

    @cache.memoize(ignore=['verbose', 'progress'])
    def compute(x, verbose=False, progress=None):
        calls.append(x)
        return np.arange(x)

    compute(3)
    compute(3, verbose=True, progress=object())  # an object, ignored
    assert calls == [3]
    assert cache.find()[0].parameters == {'x': 3}
    with pytest.raises(ValueError, match='verbos'):
        cache.memoize(ignore=['verbos'])(compute.__wrapped__)


def test_memoize_varargs_and_unstorable_arguments(cache):
    @cache.memoize()
    def total(*values, **weights):
        return float(sum(values) + sum(weights.values()))

    assert total(1, 2, a=3) == 6.
    assert total(1, 2, a=3) == 6.
    assert cache.find('total')[0].parameters == {'values': [1, 2], 'weights': {'a': 3}}
    with pytest.raises(TypeError, match='parameter'):
        total(Unstorable())


def test_memoize_can_cache_none(cache):
    calls = []

    @cache.memoize()
    def nothing():
        calls.append(1)

    assert nothing() is None and nothing() is None
    assert calls == [1]


### FIND, ERASE, CLEAR

@pytest.fixture
def filled(cache):
    cache.save(np.arange(1), 'psd', acquisition='acq1', zpf=4)
    cache.save(np.arange(2), 'psd', acquisition='acq2', zpf=4)
    cache.save(np.arange(3), 'psd', acquisition='acq1', zpf=8, version=2)
    cache.save(np.arange(4), 'borders', acquisition='acq1', threshold=3, function='find_borders')
    return cache


def test_find(filled):
    assert len(filled.find()) == 4
    assert len(filled.find('psd')) == 3
    assert len(filled.find(acquisition='acq1')) == 3
    assert len(filled.find(acquisition='acq1.mp4')) == 3
    assert len(filled.find('psd', zpf=4.0)) == 2
    assert len(filled.find('psd', {'acquisition': 'acq1'}, zpf=4)) == 1
    assert len(filled.find(version=2)) == 1
    assert len(filled.find(version=None)) == 3
    assert len(filled.find(function='find_borders')) == 1
    assert len(filled.find(function=None)) == 3
    assert filled.find('psd', missing=1) == []
    assert filled.find('nothing') == []
    entry, = filled.find('borders')
    assert isinstance(entry, Entry)
    assert entry.parameters == {'acquisition': 'acq1', 'threshold': 3}
    assert_same(entry.load(), np.arange(4))
    assert [e.path for e in filled.find()] == sorted(e.path for e in filled.find())


def test_find_in_a_missing_folder(tmp_path):
    assert Cache(tmp_path / 'missing').find() == []


def test_erase(filled):
    assert filled.erase('psd', zpf=4) == 2
    assert [e.parameters['zpf'] for e in filled.find('psd')] == [8]
    assert filled.erase(acquisition='acq1') == 2
    assert filled.find() == []
    assert filled.erase('psd') == 0
    assert files_of(filled) == []


def test_erase_needs_something_to_match(filled):
    with pytest.raises(ValueError, match='clear'):
        filled.erase()
    assert len(filled.find()) == 4


def test_clear_keeps_the_other_files(filled):
    notes = os.path.join(filled.directory, 'notes.txt')
    with open(notes, 'w') as file:
        file.write('not saved data')
    assert filled.clear() == 4
    assert filled.find() == []
    assert files_of(filled) == ['notes.txt']
    assert filled.clear() == 0


def test_foreign_and_broken_json_files_are_ignored(filled):
    for name, content in [('other.json', '{"a": 1}'), ('broken.json', '{"form'), ('list.json', '[1, 2]')]:
        with open(os.path.join(filled.directory, name), 'w') as file:
            file.write(content)
    assert len(filled.find()) == 4
    assert filled.clear() == 4
    assert sorted(files_of(filled)) == ['broken.json', 'list.json', 'other.json']


def test_entry_erased_meanwhile(filled):
    entry = filled.find('borders')[0]
    os.remove(entry.path)  # the data file only
    assert not filled.contains('borders', acquisition='acq1', threshold=3, function='find_borders')
    with pytest.raises(KeyError):
        filled.load('borders', acquisition='acq1', threshold=3, function='find_borders')
    with pytest.raises(FileNotFoundError):
        entry.load()


### SAFETY

def test_reads_never_write(filled, tmp_path):
    def state():
        return {name: os.stat(os.path.join(filled.directory, name)).st_mtime_ns for name in files_of(filled)}

    before = state()
    filled.load('psd', acquisition='acq1', zpf=4)
    filled.contains('psd', acquisition='acq1', zpf=4)
    filled.find('psd')
    with pytest.raises(KeyError):
        filled.load('psd', acquisition='missing')
    assert state() == before

    missing = Cache(tmp_path / 'missing')
    with pytest.raises(KeyError):
        missing.load('psd')
    assert not missing.contains('psd')
    assert not os.path.exists(missing.directory)


def test_interrupted_save_keeps_the_previous_data(cache, monkeypatch):
    cache.save(np.arange(5), 'mydata', p=1)
    files_before = files_of(cache)

    def failing_savez(file, **arrays):
        file.write(b'PK\x03\x04 partly written')
        raise OSError('disk full')

    monkeypatch.setattr(np, 'savez', failing_savez)
    with pytest.raises(OSError, match='disk full'):
        cache.save(np.arange(7), 'mydata', p=1)
    monkeypatch.undo()

    assert files_of(cache) == files_before  # no temporary file left
    assert_same(cache.load('mydata', p=1), np.arange(5))


def test_interrupted_save_of_a_new_entry_leaves_no_entry(cache, monkeypatch):
    real_write = datasaving._write_atomically

    def write_data_only(path, write):
        if path.endswith('.json'):
            raise KeyboardInterrupt
        real_write(path, write)

    monkeypatch.setattr(datasaving, '_write_atomically', write_data_only)
    with pytest.raises(KeyboardInterrupt):
        cache.save(np.arange(3), 'mydata')
    monkeypatch.undo()
    # the data file without its description is not an entry, and saving again works
    assert cache.find() == [] and not cache.contains('mydata')
    cache.save(np.arange(4), 'mydata')
    assert_same(cache.load('mydata'), np.arange(4))


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX permissions')
def test_files_have_the_usual_permissions(cache):
    umask = os.umask(0o022)
    try:
        entry = cache.save(np.arange(2), 'mydata')
    finally:
        os.umask(umask)
    for path in (entry.path, os.path.splitext(entry.path)[0] + '.json'):
        assert os.stat(path).st_mode & 0o777 == 0o644  # readable by the others, like the files written by open()


def _save_and_load_repeatedly(directory, worker, repeats):
    """Run in another process: saves its own entry and a shared one, and loads the shared one, repeatedly."""
    cache = Cache(directory)
    torn = 0
    for i in range(repeats):
        cache.save(np.full(10_000, worker), 'own', worker=worker)
        cache.save({'values': np.full(10_000, i), 'worker': worker}, 'shared')
        try:
            data = cache.load('shared')
        except KeyError:
            continue
        torn += not (np.all(data['values'] == data['values'][0]) and data['values'].shape == (10_000,))
    return torn


@pytest.fixture
def windows(monkeypatch):
    """As on Windows, where the files that other processes use raise PermissionError for a moment (without delay)"""
    monkeypatch.setattr(datasaving.sys, 'platform', 'win32')
    monkeypatch.setattr(datasaving, '_RETRY_DELAY', 0)


def fails_first(function, n_failures: int):
    """function, raising PermissionError the first n_failures times it is called"""
    calls = []

    def flaky(*args, **kwargs):
        calls.append(None)
        if len(calls) <= n_failures:
            raise PermissionError('in use by another process')
        return function(*args, **kwargs)
    return flaky


def test_permission_errors_are_tried_again_on_windows_only(monkeypatch):
    monkeypatch.setattr(datasaving, '_RETRY_DELAY', 0)
    monkeypatch.setattr(datasaving.sys, 'platform', 'win32')
    assert datasaving._retrying_on_windows(fails_first(lambda: 'done', 3)) == 'done'
    with pytest.raises(PermissionError):  # for 5 s at most
        datasaving._retrying_on_windows(fails_first(lambda: 'done', datasaving._RETRY_ATTEMPTS))
    monkeypatch.setattr(datasaving.sys, 'platform', 'linux')
    with pytest.raises(PermissionError):  # a real lack of permission
        datasaving._retrying_on_windows(fails_first(lambda: 'done', 1))


def test_load_an_entry_that_another_process_replaces_on_windows(cache, windows, monkeypatch):
    # the record and the data file cannot be opened for a moment, while another process replaces them
    cache.save(np.arange(3), 'shared')
    monkeypatch.setattr(datasaving.np, 'load', fails_first(np.load, 2))
    monkeypatch.setattr('builtins.open', fails_first(open, 2))
    assert_same(cache.load('shared'), np.arange(3))


def test_save_and_erase_an_entry_that_another_process_reads_on_windows(cache, windows, monkeypatch):
    # a file open by another process cannot be replaced or removed for a moment
    cache.save(np.arange(3), 'shared')
    monkeypatch.setattr(datasaving.os, 'replace', fails_first(os.replace, 2))
    cache.save(np.arange(4), 'shared')
    assert_same(cache.load('shared'), np.arange(4))
    monkeypatch.setattr(datasaving.os, 'remove', fails_first(os.remove, 2))
    cache.erase('shared')
    assert not cache.contains('shared')


def test_several_processes_at_once(cache):
    n_workers, repeats = 4, 25
    context = multiprocessing.get_context('spawn')
    with context.Pool(n_workers) as pool:
        torn = pool.starmap(_save_and_load_repeatedly, [(cache.directory, worker, repeats)
                                                         for worker in range(n_workers)])
    assert torn == [0] * n_workers
    for worker in range(n_workers):
        assert_same(cache.load('own', worker=worker), np.full(10_000, worker))
    shared = cache.load('shared')
    assert shared['worker'] in range(n_workers)
    assert len(cache.find()) == n_workers + 1
    assert not [name for name in files_of(cache) if name.startswith('.tmp-')]


### THE MODULE FUNCTIONS (G2LTK 1.X), ON THE DEFAULT CACHE

def test_default_cache(ds, tmp_path):
    assert ds.default_cache().directory == str(tmp_path / 'cache')
    ds.save_data(np.arange(3), {'datatype': 'bos', 'acquisition': 'acq'})
    assert_same(Cache(tmp_path / 'cache').load('bos', acquisition='acq'), np.arange(3))


@pytest.mark.parametrize('acquisition, expected', [
    ('acq', 'acq'),
    ('acq.mp4', 'acq'),
    ('acq.gcv', 'acq'),
    ('flow_1.5mlmin', 'flow_1.5mlmin'),
    ('flow_1.5mlmin.mkv', 'flow_1.5mlmin'),
])
def test_cache_parameters(acquisition, expected):
    parameters = {'datatype': 'bos', 'dataset': 'ds', 'acquisition': acquisition}
    assert datasaving.cache_parameters(parameters) == {'datatype': 'bos', 'dataset': 'ds', 'acquisition': expected}
    assert parameters['acquisition'] == acquisition  # the given parameters are not modified


def test_cache_parameters_without_acquisition():
    assert datasaving.cache_parameters({'datatype': 'bos'}) == {'datatype': 'bos'}
    assert datasaving.cache_parameters({'datatype': 'bos', 'acquisition': None}) == {'datatype': 'bos',
                                                                                     'acquisition': None}


def test_saved_under_the_name_without_extension(ds):
    parameters = {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp4'}
    entry = ds.save_data(np.arange(5), parameters)
    assert entry.parameters == {'dataset': 'ds', 'acquisition': 'acq'}
    assert entry.datatype == 'bos'
    assert parameters['acquisition'] == 'acq.mp4'  # the caller's parameters are not modified


@pytest.mark.parametrize('saved_as, fetched_as', [
    ('acq.mp4', 'acq'), ('acq', 'acq.mp4'), ('acq.mp4', 'acq.gcv'), ('acq.gcv', 'acq.gcv'),
])
def test_fetch_with_or_without_extension(ds, saved_as, fetched_as):
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': saved_as})
    data = ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': fetched_as})
    np.testing.assert_array_equal(data, np.arange(5))


def test_extension_does_not_create_a_second_entry(ds):
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'})
    ds.save_data(np.arange(7), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp4'})
    assert len(ds.default_cache().find()) == 1  # the second save replaced the first
    np.testing.assert_array_equal(ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'}),
                                  np.arange(7))


def test_other_acquisitions_are_not_matched(ds):
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp4'})
    assert ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq2'}) is None
    assert ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp42'}) is None


def test_datatype_defaults_to_data(ds):
    ds.save_data(np.arange(2), {'acquisition': 'acq'})
    assert ds.default_cache().find()[0].datatype == 'data'
    np.testing.assert_array_equal(ds.fetch_saved_data({'acquisition': 'acq'}), np.arange(2))


def test_erase_items(ds):
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'})
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq', 'threshold': 2})
    assert ds.erase_items({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.gcv'}, total_match=True) == 1
    assert ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq', 'threshold': 2}) is not None
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'})
    assert ds.erase_items({'datatype': 'bos', 'acquisition': 'acq.gcv'}) == 2
    assert ds.default_cache().find() == []
    with pytest.raises(TypeError):
        ds.erase_items(None)


def test_erase_datatype(ds):
    ds.save_data(np.arange(2), {'datatype': 'bos', 'acquisition': 'acq'})
    ds.save_data(np.arange(2), {'acquisition': 'acq'})
    assert ds.erase_datatype('bos') == 1
    assert ds.erase_datatype() == 1  # 'data'
    assert ds.default_cache().find() == []


def test_erase_all(ds):
    all_parameters = [{'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'},
                      {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq2'},
                      {'datatype': 'borders', 'dataset': 'other', 'acquisition': 'acq', 'threshold': 3}]
    for i, parameters in enumerate(all_parameters):
        ds.save_data(np.arange(i + 2), parameters)
    # a file of the save directory that is not saved data
    with open(os.path.join(g2ltk.settings.cache_directory, 'notes.txt'), 'w') as file:
        file.write('not saved data')

    assert ds.erase_all() == 3

    for parameters in all_parameters:
        assert ds.fetch_saved_data(parameters) is None
    assert os.listdir(g2ltk.settings.cache_directory) == ['notes.txt']
    ds.save_data(np.arange(4), all_parameters[0])
    np.testing.assert_array_equal(ds.fetch_saved_data(all_parameters[0]), np.arange(4))
    assert ds.erase_all() == 1
    assert ds.erase_all() == 0


def test_nuke_all(ds):
    ds.save_data(np.arange(2), {'datatype': 'bos'})
    ds.nuke_all()
    assert not os.path.exists(g2ltk.settings.cache_directory)


def test_nuke_all_keeps_the_other_files_and_the_folder(ds):
    ds.save_data(np.arange(2), {'datatype': 'bos'})
    directory = g2ltk.settings.cache_directory
    leftovers = ['psd-0123456789abcdef.npz',  # an entry without its .json
                 '.tmp-bos-0123456789abcdef.json-0123456789ab',  # a save interrupted
                 'index.npz', 'g2ltk_v1.3.4-psd-ds-acq.npz']  # a cache of g2ltk 1.x
    for name in leftovers + ['notes.txt']:
        open(os.path.join(directory, name), 'wb').close()
    os.mkdir(os.path.join(directory, 'subfolder'))
    ds.nuke_all()
    assert sorted(os.listdir(directory)) == ['notes.txt', 'subfolder']


def test_failed_save_keeps_the_previous_data(ds):
    parameters = {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'}
    ds.save_data(np.arange(5), parameters)
    files_before = sorted(os.listdir(g2ltk.settings.cache_directory))
    with pytest.raises(TypeError):
        ds.save_data({'data': Unstorable()}, parameters)
    np.testing.assert_array_equal(ds.fetch_saved_data(parameters), np.arange(5))
    assert sorted(os.listdir(g2ltk.settings.cache_directory)) == files_before


def test_fetch_or_generate_with_extension(ds):
    # 'acq.mp4' reuses what was generated for 'acq'
    calls = []

    def generate(parameters):
        calls.append(parameters)
        return np.arange(4)

    for acquisition in ['acq', 'acq.mp4']:
        data = ds.fetch_or_generate('bos', dataset='ds', acquisition=acquisition, data_generating_fn=generate)
        np.testing.assert_array_equal(data, np.arange(4))
    assert calls == [{'acquisition': 'acq', 'dataset': 'ds', 'datatype': 'bos'}]  # generated once


def test_fetch_or_generate_any_data(ds):
    data = {'psd': np.arange(3.), 'f': np.arange(3), 'peaks': [np.arange(1), np.arange(2)]}
    ds.fetch_or_generate('psd', acquisition='acq', parameters={'zpf': 4}, data_generating_fn=lambda p: data)
    assert_same(ds.fetch_or_generate('psd', acquisition='acq', parameters={'zpf': 4}), data)


def test_fetch_or_generate_version(ds):
    calls = []

    def generate(parameters):
        calls.append(1)
        return np.arange(len(calls))

    for version in [None, None, 2, 2, 3]:
        ds.fetch_or_generate('psd', acquisition='acq', data_generating_fn=generate, version=version)
    assert len(calls) == 3
    np.testing.assert_array_equal(ds.fetch_or_generate('psd', acquisition='acq', version=2), np.arange(2))


def test_video_mode_is_disabled(ds):
    # With 'framenumbers' in the parameters, fetch_or_generate_data_from_parameters raises without generating
    calls = []

    def generate(parameters):
        calls.append(parameters)
        return np.arange(4)

    with pytest.raises(NotImplementedError, match='video mode'):
        ds.fetch_or_generate('bos', dataset='ds', acquisition='acq',
                             parameters={'framenumbers': None}, data_generating_fn=generate)
    assert calls == []


def test_generating_none_raises(ds):
    with pytest.raises(TypeError, match='returned None'):
        ds.fetch_or_generate('bos', dataset='ds', acquisition='acq', data_generating_fn=lambda p: None)


@pytest.mark.parametrize('data, parameters, error', [(None, {'datatype': 'x'}, ValueError),
                                                     (np.arange(2), None, TypeError)])
def test_save_data_without_data_or_parameters_raises(ds, data, parameters, error):
    with pytest.raises(error):
        ds.save_data(data, parameters)


def test_fetch_without_data_generating_fn(ds):
    # cached data can be fetched without a data_generating_fn, but not generated
    with pytest.raises(ValueError, match='no data_generating_fn'):
        ds.fetch_or_generate('psd', dataset='ds', acquisition='acq')
    ds.fetch_or_generate('psd', dataset='ds', acquisition='acq', data_generating_fn=lambda p: np.arange(3))
    np.testing.assert_array_equal(ds.fetch_or_generate('psd', dataset='ds', acquisition='acq'), np.arange(3))


### CONVERSION OF THE CACHES OF G2LTK 1.X

def write_cache_1x(directory, entries):
    """A cache as g2ltk 1.x wrote it: {file name: (parameters, data)}, with a pickled index"""
    os.makedirs(directory, exist_ok=True)
    for filename, (_, data) in entries.items():
        np.savez(os.path.join(directory, filename), data=data)
    np.savez(os.path.join(directory, 'index.npz'),
             index={filename: parameters for filename, (parameters, data) in entries.items()})


OLD_ENTRIES = {
    'g2ltk_v1.3.4-psd-ds-acq.npz': ({'datatype': 'psd', 'dataset': 'ds', 'acquisition': 'acq', 'zpf': 4},
                                    np.arange(5.)),
    'g2ltk_v1.3.4-fit-ds-acq.npz': ({'datatype': 'fit', 'dataset': 'ds', 'acquisition': 'acq', 'verbose': 3},
                                    {'a': np.arange(2), 'b': 1.5}),
    'g2ltk_v1.3.4-peaks-ds-acq.npz': ({'datatype': 'peaks', 'dataset': 'ds', 'acquisition': 'acq'},
                                      np.array([np.arange(1), np.arange(3)], dtype=object)),  # a ragged list
}


def test_migrate_from_1x(tmp_path):
    old = tmp_path / 'old'
    write_cache_1x(old, {**OLD_ENTRIES,
                         'g2ltk_v1.3.4-obj-ds-acq.npz': ({'datatype': 'obj'}, {'set': {1, 2}}),
                         'g2ltk_v1.3.4-gone-ds-acq.npz': ({'datatype': 'gone'}, np.arange(1))})
    os.remove(old / 'g2ltk_v1.3.4-gone-ds-acq.npz')

    converted, skipped = datasaving.migrate_from_1x(old)

    assert len(converted) == 3
    assert sorted(skipped) == ['g2ltk_v1.3.4-gone-ds-acq.npz', 'g2ltk_v1.3.4-obj-ds-acq.npz']
    assert 'set' in skipped['g2ltk_v1.3.4-obj-ds-acq.npz']
    cache = Cache(old)
    assert_same(cache.load('psd', dataset='ds', acquisition='acq', zpf=4), np.arange(5.))
    assert_same(cache.load('fit', dataset='ds', acquisition='acq'), {'a': np.arange(2), 'b': 1.5})  # without verbose
    assert_same(cache.load('peaks', dataset='ds', acquisition='acq'), [np.arange(1), np.arange(3)])
    assert os.path.isfile(old / 'index.npz')  # the old files are kept by default


def test_migrate_from_1x_to_another_cache_and_erase(tmp_path):
    old = tmp_path / 'old'
    write_cache_1x(old, OLD_ENTRIES)
    new = Cache(tmp_path / 'new')
    converted, skipped = datasaving.migrate_from_1x(old, cache=new, erase_old=True)
    assert len(converted) == 3 and skipped == {}
    assert os.listdir(old) == []
    assert len(new.find()) == 3


def test_migrate_from_1x_without_old_cache(tmp_path):
    with pytest.raises(FileNotFoundError, match='index.npz'):
        datasaving.migrate_from_1x(tmp_path)


def test_old_cache_is_warned_about(tmp_path, monkeypatch):
    write_cache_1x(tmp_path / 'old', OLD_ENTRIES)
    monkeypatch.setattr(datasaving, '_warned_old_caches', set())
    cache = Cache(tmp_path / 'old')
    with pytest.warns(g2ltk.G2LWarning, match='migrate_from_1x') as record:
        for _ in range(2):
            with pytest.raises(KeyError):
                cache.load('psd', dataset='ds', acquisition='acq', zpf=4)
    assert len(record) == 1  # once per folder
