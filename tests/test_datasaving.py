"""
Tests for the saved-data index of g2ltk.datasaving:
data is always saved and looked up under the acquisition name without its video extension.
"""
import os

import numpy as np
import pytest

from g2ltk import customlog
from g2ltk import datasaving

MODULES = [datasaving]


@pytest.fixture(autouse=True)
def quiet_logs():
    with customlog.verbosity('error'):
        yield


@pytest.fixture(params=MODULES, ids=['datasaving'])
def ds(request, tmp_path, monkeypatch):
    """The datasaving module, saving into a temporary directory"""
    module = request.param
    save_directory = str(tmp_path / 'cache')
    monkeypatch.setattr(module, 'save_directory', save_directory)
    monkeypatch.setattr(module, 'index_path', os.path.join(save_directory, module.index_name + '.npz'))
    return module


@pytest.mark.parametrize('acquisition, expected', [
    ('acq', 'acq'),
    ('acq.mp4', 'acq'),
    ('acq.gcv', 'acq'),
    ('flow_1.5mlmin', 'flow_1.5mlmin'),
    ('flow_1.5mlmin.mkv', 'flow_1.5mlmin'),
])
def test_cache_parameters(ds, acquisition, expected):
    parameters = {'datatype': 'bos', 'dataset': 'ds', 'acquisition': acquisition}
    assert ds.cache_parameters(parameters) == {'datatype': 'bos', 'dataset': 'ds', 'acquisition': expected}
    assert parameters['acquisition'] == acquisition  # the given parameters are not modified


def test_cache_parameters_without_acquisition(ds):
    assert ds.cache_parameters({'datatype': 'bos'}) == {'datatype': 'bos'}
    assert ds.cache_parameters({'datatype': 'bos', 'acquisition': None}) == {'datatype': 'bos', 'acquisition': None}


def test_saved_under_the_name_without_extension(ds):
    parameters = {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp4'}
    ds.save_data(np.arange(5), parameters)

    index = ds.get_index()
    assert len(index) == 1
    (filename, stored_parameters), = index.items()
    assert filename.endswith('-ds-acq.npz')
    assert stored_parameters['acquisition'] == 'acq'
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
    index = ds.get_index()
    assert len(index) == 1  # the second save replaced the first
    np.testing.assert_array_equal(ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'}),
                                  np.arange(7))


def test_other_acquisitions_are_not_matched(ds):
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp4'})
    assert ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq2'}) is None
    assert ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp42'}) is None


def test_entries_saved_with_an_extension_before_are_found(ds):
    # An index entry written before acquisitions were stored without extension
    ds.ensure_save_directory_exists()
    filename = 'old-bos-ds-acq.mp4.npz'
    np.savez(os.path.join(ds.save_directory, filename), data=np.arange(3))
    ds.set_index({filename: {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq.mp4'}})

    for acquisition in ['acq', 'acq.mp4']:
        data = ds.fetch_saved_data({'datatype': 'bos', 'dataset': 'ds', 'acquisition': acquisition})
        np.testing.assert_array_equal(data, np.arange(3))


def test_erase_items_with_extension(ds):
    ds.save_data(np.arange(5), {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'})
    ds.erase_items({'datatype': 'bos', 'acquisition': 'acq.gcv'})
    assert ds.get_index() == {}


def test_erase_all(ds):
    all_parameters = [{'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'},
                      {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq2'},
                      {'datatype': 'borders', 'dataset': 'other', 'acquisition': 'acq', 'threshold': 3}]
    for i, parameters in enumerate(all_parameters):
        ds.save_data(np.arange(i + 2), parameters)
    # a file of the save directory that is not saved data
    not_indexed = os.path.join(ds.save_directory, 'notes.txt')
    with open(not_indexed, 'w') as file:
        file.write('not saved data')
    assert len(ds.get_index()) == 3

    ds.erase_all()

    assert ds.get_index() == {}
    for parameters in all_parameters:
        assert ds.fetch_saved_data(parameters) is None
    # only the index and the file that is not saved data are left
    assert sorted(os.listdir(ds.save_directory)) == sorted([os.path.basename(ds.index_path), 'notes.txt'])

    # data can be saved again, and erasing nothing works
    ds.save_data(np.arange(4), all_parameters[0])
    np.testing.assert_array_equal(ds.fetch_saved_data(all_parameters[0]), np.arange(4))
    ds.erase_all()
    ds.erase_all()
    assert ds.get_index() == {}


class Unsaveable:
    """Data that np.savez cannot save: converting it to an array fails."""
    def __array__(self, *args, **kwargs):
        raise ValueError('cannot be converted to an array')


def test_failed_save_keeps_the_previous_data(ds):
    parameters = {'datatype': 'bos', 'dataset': 'ds', 'acquisition': 'acq'}
    ds.save_data(np.arange(5), parameters)
    files_before = sorted(os.listdir(ds.save_directory))

    with pytest.raises(ValueError):
        ds.save_data(Unsaveable(), parameters)

    # the index does not refer to the file that could not be written, the previous data is still
    # there, and no partially written file is left
    assert len(ds.get_index()) == 1
    np.testing.assert_array_equal(ds.fetch_saved_data(parameters), np.arange(5))
    assert sorted(os.listdir(ds.save_directory)) == files_before


def test_fetch_or_generate_with_extension(tmp_path, monkeypatch):
    # Generic mode (no framenumbers) of g2ltk.datasaving: 'acq.mp4' reuses what was generated for 'acq'
    save_directory = str(tmp_path / 'cache')
    monkeypatch.setattr(datasaving, 'save_directory', save_directory)
    monkeypatch.setattr(datasaving, 'index_path', os.path.join(save_directory, 'index.npz'))
    calls = []

    def generate(parameters):
        calls.append(parameters['acquisition'])
        return np.arange(4)

    for acquisition in ['acq', 'acq.mp4']:
        data = datasaving.fetch_or_generate('bos', dataset='ds', acquisition=acquisition, data_generating_fn=generate)
        np.testing.assert_array_equal(data, np.arange(4))
    assert calls == ['acq']  # generated once, fetched the second time


def test_video_mode_is_disabled(tmp_path, monkeypatch):
    # With 'framenumbers' in the parameters, fetch_or_generate_data_from_parameters raises without generating
    save_directory = str(tmp_path / 'cache')
    monkeypatch.setattr(datasaving, 'save_directory', save_directory)
    monkeypatch.setattr(datasaving, 'index_path', os.path.join(save_directory, 'index.npz'))
    calls = []

    def generate(parameters):
        calls.append(parameters)
        return np.arange(4)

    with pytest.raises(NotImplementedError, match='video mode'):
        datasaving.fetch_or_generate('bos', dataset='ds', acquisition='acq',
                                     parameters={'framenumbers': None}, data_generating_fn=generate)
    assert calls == []


def test_generating_none_raises(tmp_path, monkeypatch):
    save_directory = str(tmp_path / 'cache')
    monkeypatch.setattr(datasaving, 'save_directory', save_directory)
    monkeypatch.setattr(datasaving, 'index_path', os.path.join(save_directory, 'index.npz'))
    with pytest.raises(TypeError, match='returned None'):
        datasaving.fetch_or_generate('bos', dataset='ds', acquisition='acq', data_generating_fn=lambda p: None)


@pytest.mark.parametrize('data, parameters, error', [(None, {'datatype': 'x'}, ValueError), (np.arange(2), None, TypeError)])
def test_save_data_without_data_or_parameters_raises(tmp_path, monkeypatch, data, parameters, error):
    save_directory = str(tmp_path / 'cache')
    monkeypatch.setattr(datasaving, 'save_directory', save_directory)
    monkeypatch.setattr(datasaving, 'index_path', os.path.join(save_directory, 'index.npz'))
    with pytest.raises(error):
        datasaving.save_data(data, parameters)

def test_fetch_without_data_generating_fn(tmp_path, monkeypatch):
    save_directory = str(tmp_path / 'cache')
    monkeypatch.setattr(datasaving, 'save_directory', save_directory)
    monkeypatch.setattr(datasaving, 'index_path', os.path.join(save_directory, 'index.npz'))
    # cached data can be fetched without a data_generating_fn, but not generated
    with pytest.raises(ValueError, match='no data_generating_fn'):
        datasaving.fetch_or_generate('psd', dataset='ds', acquisition='acq')
    datasaving.fetch_or_generate('psd', dataset='ds', acquisition='acq', data_generating_fn=lambda p: np.arange(3))
    np.testing.assert_array_equal(datasaving.fetch_or_generate('psd', dataset='ds', acquisition='acq'), np.arange(3))
