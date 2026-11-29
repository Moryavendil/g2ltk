"""
Tests for g2ltk.videoreading on the reference videos in test_data/:
    - test_mp4.mp4  : lossy compressed video (H.264)
    - test_mkv.mkv  : losslessly compressed video (FFV1)
    - test_gcv.gcv/ : GevCapture video (meta + stamps + raw video)
The mp4 and mkv videos were recorded with Limrendir: captured at 25 fps and played at 30 fps, with the recording
settings (capture frame rate...) in their comment tag.
"""
import contextlib
import os
import shutil
import warnings
from functools import lru_cache

import numpy as np
import pytest

import g2ltk
from g2ltk import customlog

vr = pytest.importorskip('g2ltk.videoreading')  # skipped without the optional dependencies (g2ltk[video])
from g2ltk.videoreading import reading_gcv

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'test_data')

# Camera timestamps of the second and last frames of the gcv reference video, in s (from its stamps file)
GCV_T1_S = 0.040003
GCV_TLAST_S = 0.800878

# Expected properties of the reference videos
EXPECTED = {
    # mp4 and mkv frequency is the capture frame rate measured by Limrendir (measuredCaptureFrequency in their tags),
    # not the frame rate of the video file (30 fps)
    'test_mp4': {'type': 'mp4', 'n_frames': 43, 'height': 256, 'width': 256, 'fps': 24.999524},
    'test_mkv': {'type': 'mkv', 'n_frames': 53, 'height': 256, 'width': 256, 'fps': 24.994953},
    # gcv frequency is computed from the camera timestamps: (N - 1) / (t_last - t_0), close to the nominal 25 Hz
    'test_gcv': {'type': 'gcv', 'n_frames': 21, 'height': 256, 'width': 256, 'fps': 20 / GCV_TLAST_S},
}
ACQUISITIONS = list(EXPECTED)

TYPE_CHECKERS = {'mp4': vr.is_this_a_mp4, 'mkv': vr.is_this_a_mkv, 'gcv': vr.is_this_a_gcv}

pytestmark = pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason=f'No test data directory at {DATA_DIR}')


@pytest.fixture(autouse=True, scope='module')
def quiet_logs():
    # the logs of g2ltk (not its warnings, which fail the tests that do not expect them): keep the test output readable
    with customlog.verbosity('error'):
        yield


def warnings_containing(record, text: str) -> list:
    """The messages of the warnings recorded by pytest.warns that contain text"""
    return [str(warning.message) for warning in record if text in str(warning.message)]


@contextlib.contextmanager
def no_warning():
    """Fails if g2ltk warns in the block: what the configuration of pytest does for every test, here explicitly"""
    with warnings.catch_warnings():
        warnings.simplefilter('error', g2ltk.G2LWarning)
        yield


def path_of(acquisition: str) -> str:
    return os.path.join(DATA_DIR, acquisition)


@lru_cache(maxsize=None)
def all_frames(acquisition: str) -> np.ndarray:
    return vr.get_frames(path_of(acquisition))


### DETECTION

@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_is_a_video(acquisition):
    assert vr.is_this_a_video(path_of(acquisition))


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_detected_type(acquisition):
    expected_type = EXPECTED[acquisition]['type']
    for videotype, is_this_a in TYPE_CHECKERS.items():
        assert is_this_a(path_of(acquisition)) == (videotype == expected_type), videotype


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_get_video_type(acquisition):
    assert vr.get_video_type(path_of(acquisition)) == EXPECTED[acquisition]['type']


def test_not_a_video():
    assert not vr.is_this_a_video(path_of('this_video_does_not_exist'))
    assert vr.get_video_type(path_of('this_video_does_not_exist')) is None


### METADATA

@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_number_of_frames(acquisition):
    assert vr.get_number_of_available_frames(path_of(acquisition)) == EXPECTED[acquisition]['n_frames']


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_geometry(acquisition):
    exp = EXPECTED[acquisition]
    assert vr.get_geometry(path_of(acquisition)) == (exp['n_frames'], exp['height'], exp['width'])


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_geometry_subregion_and_framenumbers(acquisition):
    # subregion is (start_x, start_y, end_x, end_y)
    geometry = vr.get_geometry(path_of(acquisition), framenumbers=[2, 5, 9], subregion=(10, 20, 110, 70))
    assert geometry == (3, 50, 100)


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_frame_rate(acquisition):
    fps = vr.get_acquisition_frequency(path_of(acquisition), unit='Hz')
    assert fps == pytest.approx(EXPECTED[acquisition]['fps'])


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_times(acquisition):
    n_frames = EXPECTED[acquisition]['n_frames']
    t = vr.get_t_s(path_of(acquisition))
    assert len(t) == n_frames
    assert t[0] == 0.
    assert np.all(np.diff(t) > 0)
    fps = vr.get_acquisition_frequency(path_of(acquisition), unit='Hz')
    assert np.mean(np.diff(t)) == pytest.approx(1 / fps)


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_duration(acquisition):
    # The duration is the time elapsed between the first and the last frame, i.e. (N - 1) / fps, for every format
    acquisition_path = path_of(acquisition)
    n_frames = EXPECTED[acquisition]['n_frames']
    fps = vr.get_acquisition_frequency(acquisition_path, unit='Hz')
    duration = vr.get_acquisition_duration(acquisition_path, framenumbers=None, unit='s')
    t = vr.get_t_s(acquisition_path)

    assert duration == pytest.approx((n_frames - 1) / fps)
    assert duration == pytest.approx(t[-1] - t[0])


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_duration_of_selected_frames(acquisition):
    acquisition_path = path_of(acquisition)
    t = vr.get_t_s(acquisition_path)
    duration = vr.get_acquisition_duration(acquisition_path, framenumbers=np.array([2, 5, 9]), unit='s')
    assert duration == pytest.approx(t[9] - t[2])


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_no_missing_frames(acquisition):
    assert vr.missing_frames(path_of(acquisition)) == []
    assert not vr.are_there_missing_frames(path_of(acquisition))


### FRAMES

@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_all_frames(acquisition):
    exp = EXPECTED[acquisition]
    frames = all_frames(acquisition)
    assert frames.shape == (exp['n_frames'], exp['height'], exp['width'])
    assert frames.dtype == np.uint8


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_first_and_last_frames(acquisition):
    acquisition_path = path_of(acquisition)
    exp = EXPECTED[acquisition]
    last = exp['n_frames'] - 1

    first_frame = vr.get_frame(acquisition_path, 0)
    last_frame = vr.get_frame(acquisition_path, last)

    for frame in (first_frame, last_frame):
        assert frame.shape == (exp['height'], exp['width'])
        assert frame.dtype == np.uint8
        assert frame.min() < frame.max()  # not a blank image

    # the reference videos are moving patterns: first and last frames differ
    assert not np.array_equal(first_frame, last_frame)

    # reading one frame gives the same as reading the whole video
    np.testing.assert_array_equal(first_frame, all_frames(acquisition)[0])
    np.testing.assert_array_equal(last_frame, all_frames(acquisition)[last])


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_frames_in_any_order(acquisition):
    last = EXPECTED[acquisition]['n_frames'] - 1
    framenumbers = np.array([last, 3, 7, 8, 0])
    frames = vr.get_frames(path_of(acquisition), framenumbers)
    np.testing.assert_array_equal(frames, all_frames(acquisition)[framenumbers])


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_frames_subregion(acquisition):
    subregion = (10, 20, 110, 70)  # start_x, start_y, end_x, end_y
    frames = vr.get_frames(path_of(acquisition), np.array([0, 1]), subregion=subregion)
    np.testing.assert_array_equal(frames, all_frames(acquisition)[:2, 20:70, 10:110])


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_out_of_range_framenumbers(acquisition):
    acquisition_path = path_of(acquisition)
    n_frames = EXPECTED[acquisition]['n_frames']
    with pytest.raises(IndexError, match=f'{n_frames} frames'):
        vr.get_frames(acquisition_path, np.array([n_frames]))
    with pytest.raises(IndexError, match='Negative'):
        vr.get_frames(acquisition_path, np.array([-1]))
    with pytest.raises(TypeError, match='integers'):
        vr.get_frames(acquisition_path, np.array([1.5]))
    assert vr.get_frames(acquisition_path, []).shape == (0, EXPECTED[acquisition]['height'], EXPECTED[acquisition]['width'])


### ROOT PATH

def test_set_default_root_path(tmp_path):
    vr.set_default_root_path(str(tmp_path))
    assert g2ltk.settings.root_path == str(tmp_path)  # set_default_root_path sets the setting

    # None is ignored, and paths that are not directories raise
    vr.set_default_root_path(None)
    with pytest.raises(NotADirectoryError):
        vr.set_default_root_path(str(tmp_path / 'not_a_directory'))
    assert g2ltk.settings.root_path == str(tmp_path)


def test_root_path_setting_is_the_default_root_path(tmp_path):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    with g2ltk.using(root_path=tmp_path):
        assert vr.find_available_datasets() == ['dataset']
        assert vr.generate_acquisition_path('acq', dataset='dataset') == str(tmp_path / 'dataset' / 'acq')
        assert vr.get_number_of_available_frames(dataset='dataset', acquisition='acq') == EXPECTED['test_mp4']['n_frames']


### DATASET DESCRIPTION

def test_describe_dataset_lists_types(tmp_path, capsys):
    # A dataset with one video of each type, and an acquisition that exists both as a gcv and as a mp4
    dataset_path = tmp_path / 'dataset'
    dataset_path.mkdir()
    for name, filename in [('test_gcv', 'test_gcv.gcv'), ('test_mp4', 'test_mp4.mp4'), ('test_mkv', 'test_mkv.mkv'),
                           ('both', 'test_gcv.gcv'), ('both', 'test_mp4.mp4')]:
        extension = os.path.splitext(filename)[1]
        (dataset_path / (name + extension)).symlink_to(os.path.abspath(os.path.join(DATA_DIR, filename)))

    vr.describe_dataset(dataset='dataset', root_path=str(tmp_path))
    output = capsys.readouterr().out

    assert "- 'test_gcv' (gcv)" in output
    assert "- 'test_mp4' (mp4)" in output
    assert "- 'test_mkv' (mkv)" in output
    assert "- 'both' (gcv, mp4)" in output
    assert output.count("- 'both'") == 1  # listed once, with both types
    assert 'TODO' not in output


def test_missing_dataset_raises(tmp_path):
    # a dataset that is not a directory
    with pytest.raises(NotADirectoryError, match='is not a directory'):
        vr.find_available_videos(dataset='missing', root_path=str(tmp_path))
    with pytest.raises(NotADirectoryError, match='is not a directory'):
        vr.find_available_videos(dataset='missing', root_path=str(tmp_path), videotype='gcv')
    with pytest.raises(NotADirectoryError, match='is not a directory'):
        vr.describe_acquisition(dataset='missing', root_path=str(tmp_path))


def test_no_dataset_to_auto_select(tmp_path):
    with pytest.raises(FileNotFoundError, match='No dataset'):
        vr.find_default_dataset(str(tmp_path))


def test_no_acquisition_to_auto_select(tmp_path):
    (tmp_path / 'dataset').mkdir()
    with pytest.raises(FileNotFoundError, match='No acquisition'):
        vr.find_default_acquisition(dataset='dataset', root_path=str(tmp_path))


def test_unknown_videotype_raises(tmp_path):
    (tmp_path / 'dataset').mkdir()
    with pytest.raises(ValueError, match='webm'):
        vr.find_available_videos(dataset='dataset', root_path=str(tmp_path), videotype='webm')


@pytest.mark.parametrize('function', [vr.get_frames, vr.get_number_of_available_frames, vr.get_acquisition_frequency,
                                      vr.get_t_s, vr.get_geometry])
def test_reading_a_missing_video_raises(function):
    with pytest.raises(FileNotFoundError, match='There is no video'):
        function(path_of('this_video_does_not_exist'))


def test_get_frame_without_framenumber():
    with pytest.raises(TypeError, match='framenumber'):
        vr.get_frame(path_of('test_mp4'))


def test_unknown_units_raise():
    with pytest.raises(ValueError, match='hours'):
        vr.get_times(path_of('test_mp4'), unit='hours')
    with pytest.raises(ValueError, match='kHz'):
        vr.get_acquisition_frequency(path_of('test_mp4'), unit='kHz')


def test_tiff_frequency_unknown(tmp_path):
    frames8 = np.zeros((2, 4, 4), dtype=np.uint8)
    acquisition_path = write_tiff_video(tmp_path / 'acq8', frames8)
    with pytest.raises(ValueError, match='unknown'):
        vr.get_acquisition_frequency(acquisition_path)
    with pytest.raises(ValueError, match='unknown'):
        vr.get_t_s(acquisition_path)


def test_video_with_another_codec_is_not_read(tmp_path):
    # A mkv file with another codec than FFV1 (here, the H.264 of the mp4 reference video): warned about, once
    (tmp_path / 'acq.mkv').symlink_to(os.path.abspath(os.path.join(DATA_DIR, 'test_mp4.mp4')))
    with pytest.warns(g2ltk.G2LWarning) as record:
        assert not vr.is_this_a_mkv(str(tmp_path / 'acq'))
        assert not vr.is_this_a_video(str(tmp_path / 'acq'))
    assert len(warnings_containing(record, 'It is not read as a video')) == 1
    with pytest.raises(ValueError, match='codec'):
        vr.capture_mkv(str(tmp_path / 'acq'))


### GCV-SPECIFIC

def test_gcv_meta():
    meta = vr.retrieve_meta(path_of('test_gcv'))
    assert meta['cameraRegionX'] == '128'
    assert meta['cameraRegionY'] == '128'
    assert meta['cameraRegionWidth'] == '256'
    assert meta['cameraRegionHeight'] == '256'
    assert meta['usingROI'] == 'false'
    assert meta['pixelFormat'] == '"Mono8"'
    assert float(meta['captureFrequency']) == 25.
    assert vr.get_frame_geometry_gcv(path_of('test_gcv')) == (256, 256)  # (height, width)


@pytest.fixture
def tall_gcv(tmp_path):
    """The reference gcv video, whose frames of 256x256 px are read as frames 128 px wide and 512 px high.

    The reference videos are square: they do not tell the height from the width."""
    gcv_path = tmp_path / 'tall.gcv'
    shutil.copytree(os.path.join(DATA_DIR, 'test_gcv.gcv'), gcv_path)
    meta_path = gcv_path / 'metainfo.meta'
    meta = meta_path.read_text()
    for prefix in ('cameraRegion', 'viewerRegion', 'subRegion'):
        meta = meta.replace(f'{prefix}Width=256', f'{prefix}Width=128').replace(f'{prefix}Height=256', f'{prefix}Height=512')
    meta_path.write_text(meta)
    raw = np.fromfile(gcv_path / 'rawvideo.raw', dtype=np.uint8).reshape((-1, 512, 128))
    return str(tmp_path / 'tall'), raw


def test_gcv_geometry_is_height_then_width(tall_gcv):
    acquisition_path, raw = tall_gcv
    assert vr.get_frame_geometry_gcv(acquisition_path) == (512, 128)
    assert vr.get_geometry(acquisition_path) == (21, 512, 128)
    assert vr.get_number_of_available_frames(acquisition_path) == 21
    assert len(vr.get_z_px(acquisition_path)) == 512
    assert len(vr.get_x_px(acquisition_path)) == 128
    # consecutive frames are read at once, the others one by one
    np.testing.assert_array_equal(vr.get_frames(acquisition_path, framenumbers=np.arange(3, 8)), raw[3:8])
    np.testing.assert_array_equal(vr.get_frames(acquisition_path, framenumbers=[1, 6, 9]), raw[[1, 6, 9]])
    frames = vr.get_frames(acquisition_path, framenumbers=[2, 5], subregion=(10, 20, 110, 300))
    np.testing.assert_array_equal(frames, raw[[2, 5], 20:300, 10:110])


def test_gcv_frequency_close_to_nominal():
    fps = vr.get_acquisition_frequency(path_of('test_gcv'), unit='Hz')
    nominal_fps = float(vr.retrieve_meta(path_of('test_gcv'))['captureFrequency'])
    assert fps == pytest.approx(nominal_fps, rel=1e-2)


def test_gcv_stamps_match_rawvideo():
    acquisition_path = path_of('test_gcv')
    n_frames = EXPECTED['test_gcv']['n_frames']
    assert vr.get_number_of_available_frames_stamps(acquisition_path) == n_frames
    assert vr.get_number_of_available_frames_rawvideo(acquisition_path) == n_frames


def test_gcv_timestamps():
    t = vr.get_t_s(path_of('test_gcv'))
    assert t[1] == pytest.approx(GCV_T1_S)
    assert t[-1] == pytest.approx(GCV_TLAST_S)


def test_gcv_frames_are_the_raw_bytes():
    raw_path = os.path.join(DATA_DIR, 'test_gcv.gcv', 'rawvideo.raw')
    exp = EXPECTED['test_gcv']
    raw = np.fromfile(raw_path, dtype=np.uint8).reshape((exp['n_frames'], exp['height'], exp['width']))
    np.testing.assert_array_equal(all_frames('test_gcv'), raw)


### GCV CACHE (the meta and stamps files are read once, see reading_gcv)

def copy_of_test_gcv(tmp_path) -> str:
    """Acquisition path of a copy of the gcv reference video, that a test can modify."""
    shutil.copytree(os.path.join(DATA_DIR, 'test_gcv.gcv'), tmp_path / 'acq.gcv')
    return str(tmp_path / 'acq')


def test_gcv_files_are_read_once():
    vr.clear_gcv_cache()
    for framenumber in [0, 5, 20]:
        vr.get_frame(path_of('test_gcv'), framenumber)
    assert reading_gcv._parse_stamps_file.cache_info().misses == 1
    assert reading_gcv._parse_meta_file.cache_info().misses == 1


def test_gcv_cached_stamps_cannot_be_changed_by_the_caller():
    stamps = vr.retrieve_stamps(path_of('test_gcv'))
    expected = {key: values.copy() for key, values in stamps.items()}
    stamps['camera_time'][:] = 0
    stamps['framenumber'] = None
    stamps = vr.retrieve_stamps(path_of('test_gcv'))
    assert stamps.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(stamps[key], expected[key])


def test_gcv_cached_meta_cannot_be_changed_by_the_caller():
    meta = vr.retrieve_meta(path_of('test_gcv'))
    meta['captureFrequency'] = '1'
    del meta['usingROI']
    meta = vr.retrieve_meta(path_of('test_gcv'))
    assert float(meta['captureFrequency']) == 25.
    assert meta['usingROI'] == 'false'


def test_gcv_stamps_file_read_again_when_it_changes(tmp_path):
    acquisition_path = copy_of_test_gcv(tmp_path)
    n_frames = EXPECTED['test_gcv']['n_frames']
    assert len(vr.retrieve_stamps(acquisition_path)['framenumber']) == n_frames
    stamps_path = os.path.join(acquisition_path + '.gcv', 'stamps.stamps')
    with open(stamps_path) as stamps_file:
        lines = stamps_file.readlines()
    with open(stamps_path, 'w') as stamps_file:
        stamps_file.writelines(lines[:-1])
    assert len(vr.retrieve_stamps(acquisition_path)['framenumber']) == n_frames - 1


def test_gcv_meta_file_read_again_when_it_changes(tmp_path):
    acquisition_path = copy_of_test_gcv(tmp_path)
    assert float(vr.retrieve_meta(acquisition_path)['captureFrequency']) == 25.
    meta_path = os.path.join(acquisition_path + '.gcv', 'metainfo.meta')
    mtime_ns = os.stat(meta_path).st_mtime_ns
    with open(meta_path) as meta_file:
        meta = meta_file.read()
    # same size: the change is seen through the modification time only
    with open(meta_path, 'w') as meta_file:
        meta_file.write(meta.replace('captureFrequency=25.000000', 'captureFrequency=50.000000'))
    # the modification time is only updated every few ms: make sure that it changed
    os.utime(meta_path, ns=(mtime_ns + 10 ** 9, mtime_ns + 10 ** 9))
    assert float(vr.retrieve_meta(acquisition_path)['captureFrequency']) == 50.


### ACQUISITION PATHS WITH AN EXTENSION

EXTENSIONS = {'test_mp4': '.mp4', 'test_mkv': '.mkv', 'test_gcv': '.gcv'}


@pytest.mark.parametrize('acquisition_path, expected', [
    ('d/acq', ('d/acq', None)),
    ('d/acq.gcv', ('d/acq', 'gcv')),
    ('d/acq.gcv/', ('d/acq', 'gcv')),  # trailing separator, from tab completion
    ('d/acq.mp4', ('d/acq', 'mp4')),
    ('d/acq.mkv', ('d/acq', 'mkv')),
    ('d/acq.MOV', ('d/acq', 'mov')),
    ('d/acq.mov', ('d/acq', 'mov')),  # extensions are recognized case-insensitively
    ('d/acq.avi', ('d/acq', 'avi')),
    ('d/flow_1.5mlmin', ('d/flow_1.5mlmin', None)),  # unknown suffix: part of the name
    ('d/flow_1.5mlmin.mp4', ('d/flow_1.5mlmin', 'mp4')),
])
def test_split_acquisition_path(acquisition_path, expected):
    assert vr.split_acquisition_path(acquisition_path) == expected


def test_video_path_for_type():
    assert vr.video_path_for_type('d/acq', 'mp4') == 'd/acq.mp4'
    assert vr.video_path_for_type('d/acq', 'mov') == 'd/acq.MOV'
    assert vr.video_path_for_type('d/acq.mp4', 'mp4') == 'd/acq.mp4'
    assert vr.video_path_for_type('d/acq.gcv/', 'gcv') == 'd/acq.gcv'
    assert vr.video_path_for_type('d/acq.mp4', 'gcv') is None  # the extension names another type


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_acquisition_path_with_extension(acquisition):
    path_with_extension = path_of(acquisition) + EXTENSIONS[acquisition]
    exp = EXPECTED[acquisition]

    assert vr.is_this_a_video(path_with_extension)
    for videotype, is_this_a in TYPE_CHECKERS.items():
        assert is_this_a(path_with_extension) == (videotype == exp['type']), videotype
    assert not vr.is_this_a_t16(path_with_extension)
    assert not vr.is_this_a_t8(path_with_extension)

    assert vr.get_number_of_available_frames(path_with_extension) == exp['n_frames']
    assert vr.get_geometry(path_with_extension) == (exp['n_frames'], exp['height'], exp['width'])
    assert vr.get_acquisition_frequency(path_with_extension, unit='Hz') == pytest.approx(exp['fps'])
    np.testing.assert_array_equal(vr.get_t_s(path_with_extension), vr.get_t_s(path_of(acquisition)))
    np.testing.assert_array_equal(vr.get_frames(path_with_extension), all_frames(acquisition))


def test_gcv_path_with_trailing_separator():
    path = path_of('test_gcv') + '.gcv' + os.sep
    assert vr.is_this_a_gcv(path)
    np.testing.assert_array_equal(vr.get_frames(path), all_frames('test_gcv'))


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_acquisition_path_with_wrong_extension(acquisition):
    for extension in EXTENSIONS.values():
        if extension != EXTENSIONS[acquisition]:
            assert not vr.is_this_a_video(path_of(acquisition) + extension)


def make_dataset(tmp_path, links, name='dataset'):
    """Creates tmp_path/name with symlinks {name in the dataset: reference video in test_data}"""
    dataset_path = tmp_path / name
    dataset_path.mkdir()
    for name, filename in links.items():
        (dataset_path / name).symlink_to(os.path.abspath(os.path.join(DATA_DIR, filename)))
    return dataset_path


def test_extension_selects_the_video_type(tmp_path):
    # The same acquisition exists as a gcv and as a mp4: the extension chooses which one is read
    dataset_path = make_dataset(tmp_path, {'both.gcv': 'test_gcv.gcv', 'both.mp4': 'test_mp4.mp4'})
    both = str(dataset_path / 'both')

    assert vr.get_number_of_available_frames(both) == EXPECTED['test_gcv']['n_frames']  # gcv comes first
    assert vr.get_number_of_available_frames(both + '.gcv') == EXPECTED['test_gcv']['n_frames']
    assert vr.get_number_of_available_frames(both + '.mp4') == EXPECTED['test_mp4']['n_frames']
    assert not vr.is_this_a_gcv(both + '.mp4')
    np.testing.assert_array_equal(vr.get_frames(both + '.mp4'), all_frames('test_mp4'))


def test_acquisition_name_with_dots(tmp_path):
    dataset_path = make_dataset(tmp_path, {'flow_1.5mlmin.mp4': 'test_mp4.mp4'})
    assert vr.find_available_videos(dataset='dataset', root_path=str(tmp_path)) == ['flow_1.5mlmin']
    for acquisition in ['flow_1.5mlmin', 'flow_1.5mlmin.mp4']:
        assert vr.is_this_a_mp4(str(dataset_path / acquisition))
        assert vr.get_number_of_available_frames(str(dataset_path / acquisition)) == EXPECTED['test_mp4']['n_frames']


def test_generate_acquisition_path_with_extension(tmp_path):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    acquisition_path = vr.generate_acquisition_path('acq.mp4', dataset='dataset', root_path=str(tmp_path))
    assert acquisition_path == os.path.join(str(tmp_path), 'dataset', 'acq.mp4')
    assert vr.is_this_a_mp4(acquisition_path)


def test_save_acquisition_with_extension_to_video(tmp_path):
    dataset_path = make_dataset(tmp_path, {'acq.gcv': 'test_gcv.gcv'})
    vr.save_acquisition_to_video(str(dataset_path / 'acq.gcv'), do_timestamp=False, filetype='mkv')
    # saved as 'acq.mkv', not 'acq.gcv.mkv'
    assert os.path.isfile(dataset_path / 'acq.mkv')
    assert not os.path.exists(dataset_path / 'acq.gcv.mkv')
    assert vr.get_number_of_available_frames(str(dataset_path / 'acq.mkv')) == EXPECTED['test_gcv']['n_frames']


### DESIGNATING AN ACQUISITION: BY DATASET, OR BY PATH

@pytest.fixture
def other_root_path(tmp_path):
    """A default root path containing an unrelated dataset, for the test only"""
    other_root = tmp_path / 'other_root'
    (other_root / 'other_dataset').mkdir(parents=True)
    (other_root / 'other_dataset' / 'other.mp4').symlink_to(os.path.abspath(os.path.join(DATA_DIR, 'test_mp4.mp4')))
    with g2ltk.using(root_path=other_root):
        yield str(other_root)


def test_acquisition_by_dataset_uses_root_path(tmp_path, other_root_path):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    # explicit root path
    acquisition_path = vr.generate_acquisition_path('acq', dataset='dataset', root_path=str(tmp_path))
    assert acquisition_path == os.path.join(str(tmp_path), 'dataset', 'acq')
    # default root path
    acquisition_path = vr.generate_acquisition_path('other', dataset='other_dataset')
    assert acquisition_path == os.path.join(other_root_path, 'other_dataset', 'other')
    assert vr.is_this_a_mp4(acquisition_path)


@pytest.mark.parametrize('extension', ['', '.mp4'])
def test_acquisition_by_path_ignores_root_path(tmp_path, other_root_path, monkeypatch, extension):
    dataset_path = make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    monkeypatch.chdir(tmp_path)  # on Windows, a relative path only exists to a folder on the same drive
    for path in [str(dataset_path / 'acq') + extension, os.path.relpath(str(dataset_path / 'acq')) + extension]:
        # the default root path (which has a dataset that could be auto-selected) does not apply
        assert vr.generate_acquisition_path(path) == path
        # nor an explicit one, without a dataset (warned about)
        with pytest.warns(g2ltk.G2LWarning, match='is ignored, since no dataset is given'):
            assert vr.generate_acquisition_path(path, root_path=other_root_path) == path
        assert vr.get_number_of_available_frames(vr.generate_acquisition_path(path)) == EXPECTED['test_mp4']['n_frames']


def test_describe_acquisition_by_path(tmp_path, other_root_path, capsys):
    dataset_path = make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    vr.describe_acquisition(acquisition=str(dataset_path / 'acq'))
    output = capsys.readouterr().out
    assert f'Acquisition path: "{dataset_path / "acq"}"' in output
    assert 'Video type: mp4' in output
    assert f'{EXPECTED["test_mp4"]["n_frames"]} frames' in output
    assert 'other_dataset' not in output


@pytest.mark.parametrize('relative', [False, True])
def test_describe_acquisition_by_positional_path(tmp_path, other_root_path, capsys, monkeypatch, relative):
    # like the functions reading videos, describe_acquisition takes the path as its first argument
    dataset_path = make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    acquisition_path = str(dataset_path / 'acq')
    if relative:
        monkeypatch.chdir(tmp_path)  # on Windows, a relative path only exists to a folder on the same drive
        acquisition_path = os.path.relpath(acquisition_path)
    vr.describe_acquisition(acquisition_path)
    output = capsys.readouterr().out
    assert f'Acquisition path: "{acquisition_path}"' in output
    assert 'Video type: mp4' in output
    assert f'{EXPECTED["test_mp4"]["n_frames"]} frames' in output
    assert 'other_dataset' not in output


def test_describe_acquisition_old_positional_call_raises(tmp_path, other_root_path):
    # describe_acquisition(dataset, acquisition) used to be valid: it now fails clearly instead of misreading them
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    with pytest.raises(TypeError, match='no longer supported'):
        vr.describe_acquisition('dataset', 'acq')
    with pytest.raises(TypeError, match='no longer supported'):
        vr.describe_acquisition('dataset', 'acq', str(tmp_path))


def test_describe_acquisition_designated_twice_raises(tmp_path, other_root_path):
    dataset_path = make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    with pytest.raises(ValueError, match='designated twice'):
        vr.describe_acquisition(str(dataset_path / 'acq'), dataset='dataset', root_path=str(tmp_path))


def test_describe_acquisition_auto_selects_in_dataset(tmp_path, other_root_path, capsys):
    # dataset given without acquisition: the acquisition is auto-selected in this dataset
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    vr.describe_acquisition(dataset='dataset', root_path=str(tmp_path))
    output = capsys.readouterr().out
    assert '"acq" (dataset)' in output
    assert f'{EXPECTED["test_mp4"]["n_frames"]} frames' in output


def test_describe_acquisition_by_dataset(tmp_path, other_root_path, capsys):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    vr.describe_acquisition(dataset='dataset', acquisition='acq', root_path=str(tmp_path))
    output = capsys.readouterr().out
    assert 'Acquisition: "acq" (dataset)' in output
    assert 'Acquisition path' not in output
    assert 'Video type: mp4' in output
    assert f'{EXPECTED["test_mp4"]["n_frames"]} frames' in output


def test_describe_acquisition_auto_selects(other_root_path, capsys):
    # neither dataset nor acquisition given: both are auto-selected in the default root path
    vr.describe_acquisition()
    output = capsys.readouterr().out
    assert '"other" (other_dataset)' in output


### READING FUNCTIONS WITH THE dataset=, acquisition= KEYWORDS

# (function, extra arguments): every reading function accepting the dataset=, acquisition=, root_path= keywords
KEYWORD_FUNCTIONS = [
    (vr.is_this_a_video, {}),
    (vr.get_video_type, {}),
    (vr.get_number_of_available_frames, {}),
    (vr.get_acquisition_frequency, {'unit': 'Hz'}),
    (vr.get_acquisition_duration, {'unit': 's'}),
    (vr.get_t_frames, {}),
    (vr.get_times, {'unit': 's'}),
    (vr.get_t_s, {}),
    (vr.get_t_ms, {}),
    (vr.missing_frames, {}),
    (vr.missing_frames_in_framenumbers, {}),
    (vr.are_there_missing_frames, {}),
    (vr.get_geometry, {'framenumbers': [1, 4], 'subregion': (10, 20, 110, 70)}),
    (vr.get_z_px, {'resize_factor': 2}),
    (vr.get_x_px, {}),
    (vr.get_x_mm, {'px_per_mm': 10.}),
    (vr.get_x_m, {'px_per_mm': 10.}),
    (vr.get_x_um, {'px_per_mm': 10.}),
    (vr.get_frames, {'framenumbers': [3, 1], 'subregion': (10, 20, 110, 70)}),
    (vr.get_frame, {'framenumber': 2}),
]


def assert_same_result(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


@pytest.mark.parametrize('function, kwargs', KEYWORD_FUNCTIONS, ids=[f.__name__ for f, _ in KEYWORD_FUNCTIONS])
def test_reading_by_dataset_or_by_path(tmp_path, other_root_path, function, kwargs):
    dataset_path = make_dataset(tmp_path, {'acq.gcv': 'test_gcv.gcv'})
    expected = function(str(dataset_path / 'acq'), **kwargs)
    assert expected is not None
    # by dataset, with an explicit root path
    assert_same_result(function(dataset='dataset', acquisition='acq', root_path=str(tmp_path), **kwargs), expected)
    # by path, given as the acquisition keyword (the default root path does not apply)
    assert_same_result(function(acquisition=str(dataset_path / 'acq'), **kwargs), expected)


def test_reading_by_dataset_with_default_root_path(other_root_path):
    frames = vr.get_frames(dataset='other_dataset', acquisition='other', framenumbers=[0])
    np.testing.assert_array_equal(frames, all_frames('test_mp4')[[0]])
    assert vr.get_geometry(dataset='other_dataset', acquisition='other') == \
        (EXPECTED['test_mp4']['n_frames'], EXPECTED['test_mp4']['height'], EXPECTED['test_mp4']['width'])


def test_reading_acquisition_designated_twice(tmp_path):
    dataset_path = make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    with pytest.raises(ValueError):
        vr.get_frames(str(dataset_path / 'acq'), dataset='dataset', acquisition='acq', root_path=str(tmp_path))
    with pytest.raises(ValueError):
        vr.get_geometry(str(dataset_path / 'acq'), root_path=str(tmp_path))


def test_reading_without_acquisition():
    with pytest.raises(ValueError):
        vr.get_frames()
    with pytest.raises(ValueError):
        vr.get_t_s(dataset='dataset')
    with pytest.raises(ValueError):
        vr.is_this_a_video()


def test_is_not_a_video_by_dataset_or_by_path(tmp_path, other_root_path, capsys):
    # no video: is_this_a_video answers False, without warning (unlike generate_acquisition_path)
    dataset_path = make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    with no_warning():
        assert not vr.is_this_a_video(dataset='dataset', acquisition='missing', root_path=str(tmp_path))
        assert not vr.is_this_a_video(dataset='missing_dataset', acquisition='acq', root_path=str(tmp_path))
        assert not vr.is_this_a_video(acquisition=str(dataset_path / 'missing'))
        assert not vr.is_this_a_video(str(dataset_path / 'missing'))
        # the default root path applies with a dataset
        assert vr.is_this_a_video(dataset='other_dataset', acquisition='other')
        assert not vr.is_this_a_video(dataset='other_dataset', acquisition='acq')
    assert capsys.readouterr().out == ''


### VIDEOS RECORDED WITH LIMRENDIR (mkv, mp4): RECORDING SETTINGS IN THEIR TAGS

from g2ltk.videoreading import reading_videotags

LIMRENDIR_SETTINGS = {
    'test_mp4': {'captureFrequency': '25.000000', 'playbackFrequency': '30', 'measuredCaptureFrequency': '24.999524',
                 'recordedFrames': '43', 'lostFrames': '0', 'captureProg': 'Limrendir version 0.8.2'},
    'test_mkv': {'captureFrequency': '25.000000', 'playbackFrequency': '30', 'measuredCaptureFrequency': '24.994953',
                 'recordedFrames': '53', 'lostFrames': '0', 'captureProg': 'Limrendir version 0.8.2'},
}


@pytest.mark.parametrize('acquisition', list(LIMRENDIR_SETTINGS))
def test_limrendir_recording_settings(acquisition):
    settings = vr.get_recording_settings(path_of(acquisition))
    for key, value in LIMRENDIR_SETTINGS[acquisition].items():
        assert settings[key] == value, key
    # the number of frames of the video is the one recorded
    assert vr.get_number_of_available_frames(path_of(acquisition)) == int(settings['recordedFrames'])


@pytest.mark.parametrize('acquisition', list(LIMRENDIR_SETTINGS))
def test_limrendir_times_use_capture_frequency(acquisition):
    # the video files are played at 30 fps, but the times are those of the capture
    fps = float(LIMRENDIR_SETTINGS[acquisition]['measuredCaptureFrequency'])
    t = vr.get_t_s(path_of(acquisition))
    np.testing.assert_allclose(t, np.arange(EXPECTED[acquisition]['n_frames']) / fps)
    t = vr.get_t_ms(dataset='.', acquisition=acquisition, root_path=DATA_DIR)
    np.testing.assert_allclose(t, np.arange(EXPECTED[acquisition]['n_frames']) / fps * 1e3)


def test_limrendir_settings_by_extension(tmp_path):
    # the settings are those of the video read: with an explicit extension, the one of that type
    dataset_path = make_dataset(tmp_path, {'both.mkv': 'test_mkv.mkv', 'both.mp4': 'test_mp4.mp4'})
    assert vr.get_recording_settings(str(dataset_path / 'both.mp4'))['recordedFrames'] == '43'
    assert vr.get_recording_settings(str(dataset_path / 'both.mkv'))['recordedFrames'] == '53'
    assert vr.get_recording_settings(str(dataset_path / 'both'))['recordedFrames'] == '53'  # mkv is read first


def test_video_without_recording_settings(tmp_path):
    # a mkv video written by g2ltk (from the gcv video) has no tags: its frame rate is the one of the file
    dataset_path = make_dataset(tmp_path, {'acq.gcv': 'test_gcv.gcv'})
    vr.save_acquisition_to_video(str(dataset_path / 'acq.gcv'), do_timestamp=False, filetype='mkv', fps=12.)
    acquisition_path = str(dataset_path / 'acq.mkv')
    assert vr.get_recording_settings(acquisition_path) is None
    assert vr.get_acquisition_frequency(acquisition_path, unit='Hz') == pytest.approx(12.)
    assert vr.get_recording_settings(path_of('test_gcv')) is None


def test_unreadable_tags(tmp_path):
    # files that are not valid mkv / mp4 have no settings, without error
    for name, content in [('garbage.mkv', b'\x1a\x45\xdf\xa3' + bytes(range(256)) * 3), ('garbage.mp4', b'\x00\x00\x00\x10moov' + b'\xff' * 50),
                          ('empty.mkv', b''), ('empty.mp4', b'')]:
        (tmp_path / name).write_bytes(content)
        assert reading_videotags.get_recording_settings_of_file(str(tmp_path / name)) is None
    assert reading_videotags.get_recording_settings_of_file(str(tmp_path / 'does_not_exist.mkv')) is None


def test_parse_recording_settings():
    tags = ['x264',
            'Recorded at 156.00 fps, played at 30 fps (5.20x slower)\ncaptureFrequency=156.000000\nslowdownFactor=5.2',
            'Recorded at 156.00 fps\ncaptureFrequency=156.000000\nlostFrames=2\nmeasuredCaptureFrequency=155.5\n',
            'title=not settings']
    settings = reading_videotags.parse_recording_settings(tags)
    # the later tags (written at the end of the recording) complete the earlier ones
    assert settings == {'captureFrequency': '156.000000', 'slowdownFactor': '5.2', 'lostFrames': '2',
                        'measuredCaptureFrequency': '155.5'}
    assert reading_videotags.parse_recording_settings(['x264', 'title=a=b']) is None
    assert reading_videotags.parse_recording_settings([]) is None


def test_recorded_capture_frequency():
    frequency = reading_videotags.recorded_capture_frequency
    assert frequency({'captureFrequency': '156.0', 'measuredCaptureFrequency': '155.5'}) == 155.5
    # the measured frequency is only there when the recording was ended properly
    assert frequency({'captureFrequency': '156.0'}) == 156.
    assert frequency({'captureFrequency': '156.0', 'measuredCaptureFrequency': 'nan?'}) == 156.
    assert frequency({'captureFrequency': '0'}) is None
    assert frequency({}) is None
    assert frequency(None) is None


def test_unescape_gstreamer_string():
    unescape = reading_videotags._unescape_gstreamer_string
    assert unescape(b'"Recorded\\ at\\ 25.00\\ fps\\,\\ x\\012captureFrequency\\=25.000000\\012"') == \
        b'Recorded at 25.00 fps, x\ncaptureFrequency=25.000000\n'
    assert unescape('"caf\\303\\251\\ \\"q\\"\\\\"'.encode()).decode() == 'caf\u00e9 "q"\\'
    # not serialized: as is
    assert unescape(b'captureFrequency=25') == b'captureFrequency=25'


### MISSING FRAMES OF VIDEOS WITHOUT FRAME NUMBERS

@pytest.mark.parametrize('acquisition', ['test_mp4', 'test_mkv'])
def test_no_missing_frames_warning(acquisition):
    with no_warning():
        vr.describe_acquisition(acquisition=path_of(acquisition))
        assert not vr.are_there_missing_frames(path_of(acquisition))


def test_lost_frames_warned_once(tmp_path):
    # a Limrendir recording in which frames were lost: the frames cannot be located, this is warned once
    content = open(os.path.join(DATA_DIR, 'test_mp4.mp4'), 'rb').read()
    assert content.count(b'lostFrames=0') == 1
    (tmp_path / 'lost.mp4').write_bytes(content.replace(b'lostFrames=0', b'lostFrames=3'))
    acquisition_path = str(tmp_path / 'lost')
    with pytest.warns(g2ltk.G2LWarning) as record:
        assert vr.missing_frames(acquisition_path) == []
        vr.describe_acquisition(acquisition=acquisition_path)
    assert len(warnings_containing(record, '3 frames were lost')) == 1


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_time_units(acquisition):
    acquisition_path = path_of(acquisition)
    t_s = vr.get_t_s(acquisition_path)
    np.testing.assert_allclose(vr.get_t_ms(acquisition_path), t_s * 1e3)
    np.testing.assert_allclose(vr.get_times(acquisition_path, unit='us'), t_s * 1e6)
    duration_s = vr.get_acquisition_duration(acquisition_path, unit='s')
    assert vr.get_acquisition_duration(acquisition_path, unit='ms') == pytest.approx(duration_s * 1e3)


### TIFF VIDEOS (t16, t8): FOLDERS OF TIFF IMAGES, GENERATED BY THE TESTS

def write_tiff_video(folder, frames: np.ndarray) -> str:
    from PIL import Image
    os.makedirs(folder)
    for i_frame, frame in enumerate(frames):
        Image.fromarray(frame).save(os.path.join(folder, f'img_{i_frame:04d}.tiff'))
    return str(folder)


def test_t16_frames(tmp_path):
    frames16 = (np.arange(3 * 12 * 10).reshape(3, 12, 10) * 180).astype(np.uint16)  # spans the 16 bits
    acquisition_path = write_tiff_video(tmp_path / 'acq16', frames16)
    assert vr.is_this_a_t16(acquisition_path)
    assert not vr.is_this_a_t8(acquisition_path)
    np.testing.assert_array_equal(vr.get_frames_t16(acquisition_path, np.arange(3)), frames16)
    # get_frames keeps the 16 bits of t16 videos
    frames = vr.get_frames(acquisition_path)
    assert frames.dtype == np.uint16
    np.testing.assert_array_equal(frames, frames16)
    np.testing.assert_array_equal(vr.get_frames(acquisition_path, framenumbers=[0, 2]), frames16[[0, 2]])


def test_t16_saved_as_8_bit_video_and_gcv(tmp_path):
    frames16 = (np.arange(3 * 12 * 10).reshape(3, 12, 10) * 180).astype(np.uint16)
    acquisition_path = write_tiff_video(tmp_path / 'acq16', frames16)
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=50., exposure_time=100)
    np.testing.assert_array_equal(vr.get_frames(str(tmp_path / 'acq16_gcv')), frames16 // 2**8)
    vr.set_acquisition_frequency(acquisition_path, 50.)
    try:
        vr.save_acquisition_to_video(acquisition_path, do_timestamp=True)
    finally:
        vr.set_acquisition_frequency(acquisition_path, None)
    assert vr.is_this_a_mkv(str(tmp_path / 'acq16'))


def test_t8_frames(tmp_path):
    frames8 = (np.arange(3 * 12 * 10).reshape(3, 12, 10) % 256).astype(np.uint8)
    acquisition_path = write_tiff_video(tmp_path / 'acq8', frames8)
    assert vr.is_this_a_t8(acquisition_path)
    assert not vr.is_this_a_t16(acquisition_path)
    frames = vr.get_frames(acquisition_path)
    assert frames.dtype == np.uint8
    np.testing.assert_array_equal(frames, frames8)
    np.testing.assert_array_equal(vr.get_frames(acquisition_path, framenumbers=[1]), frames8[[1]])


def test_tiff_frequency_set_by_the_user(tmp_path):
    frames8 = np.zeros((4, 4, 4), dtype=np.uint8)
    acquisition_path = write_tiff_video(tmp_path / 'acq8', frames8)
    vr.set_acquisition_frequency(acquisition_path, 100.)
    try:
        assert vr.get_acquisition_frequency(acquisition_path) == 100.
        np.testing.assert_allclose(vr.get_t_s(acquisition_path), [0, 0.01, 0.02, 0.03])
        assert vr.get_acquisition_duration(acquisition_path, framenumbers=[0, 2], unit='ms') == pytest.approx(20.)
        # the same video, designated by another path
        assert vr.get_acquisition_frequency(str(tmp_path / '.' / 'acq8')) == 100.
    finally:
        vr.set_acquisition_frequency(acquisition_path, None)
    with pytest.raises(ValueError, match='set_acquisition_frequency'):
        vr.get_acquisition_frequency(acquisition_path)


def test_set_acquisition_frequency_of_another_video():
    with pytest.raises(ValueError, match='tiff'):
        vr.set_acquisition_frequency(path_of('test_mp4'), 25.)


### VIDEOS IN COLOR (only their first channel is read)

def write_color_mkv(path, frames_bgr: np.ndarray) -> None:
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 25, (frames_bgr.shape[2], frames_bgr.shape[1]))
    for frame in frames_bgr:
        writer.write(frame)
    writer.release()


def test_color_video_is_warned_about_once(tmp_path):
    frames = np.zeros((3, 16, 16, 3), dtype=np.uint8)
    frames[..., 0] = 40   # blue
    frames[..., 2] = 200  # red
    write_color_mkv(tmp_path / 'color.mkv', frames)
    acquisition_path = str(tmp_path / 'color')
    with pytest.warns(g2ltk.G2LWarning) as record:
        first_channel = vr.get_frames(acquisition_path)
        vr.get_frames(acquisition_path, framenumbers=[1])
    np.testing.assert_array_equal(first_channel, 40)
    assert len(warnings_containing(record, 'is in color')) == 1


@pytest.mark.parametrize('acquisition', ['test_mp4', 'test_mkv'])
def test_grayscale_video_is_not_warned_about(acquisition):
    with no_warning():
        vr.get_frames(path_of(acquisition), framenumbers=[0, 1])


### DETECTION OF THE VIDEO TYPE (from the extension and the files that exist, then cached)

def test_candidate_videotypes(tmp_path):
    from g2ltk.videoreading import _candidate_videotypes
    dataset_path = make_dataset(tmp_path, {'both.gcv': 'test_gcv.gcv', 'both.mp4': 'test_mp4.mp4'})
    both = str(dataset_path / 'both')
    assert _candidate_videotypes(both) == ['gcv', 'mp4']
    assert _candidate_videotypes(both + '.mp4') == ['mp4']  # the extension leaves only its type
    assert _candidate_videotypes(both + '.mkv') == []
    assert _candidate_videotypes(str(dataset_path / 'missing')) == []
    assert vr.get_video_type(both) == 'gcv'
    assert vr.get_video_type(both + '.mp4') == 'mp4'


def test_video_type_checked_again_when_the_file_changes(tmp_path):
    video = tmp_path / 'acq.mkv'
    video.symlink_to(os.path.abspath(os.path.join(DATA_DIR, 'test_mp4.mp4')))  # H.264: not read as a mkv
    with pytest.warns(g2ltk.G2LWarning, match='It is not read as a video'):
        assert vr.get_video_type(str(tmp_path / 'acq')) is None
    video.unlink()
    video.symlink_to(os.path.abspath(os.path.join(DATA_DIR, 'test_mkv.mkv')))
    assert vr.get_video_type(str(tmp_path / 'acq')) == 'mkv'


def test_reading_frames_opens_the_video_file_twice(monkeypatch):
    # once to count the frames (checking the frame numbers), once to read them: the video type is cached
    import cv2
    from g2ltk.videoreading import _opencv
    opened = []
    real_capture = cv2.VideoCapture
    monkeypatch.setattr(_opencv.cv2, 'VideoCapture', lambda *args: opened.append(args) or real_capture(*args))
    vr.get_frames(path_of('test_mp4'), framenumbers=[0])
    opened.clear()
    vr.get_frames(path_of('test_mp4'), framenumbers=[0])
    assert len(opened) == 2


### TIMES

@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_default_time_unit_is_the_second(acquisition):
    acquisition_path = path_of(acquisition)
    np.testing.assert_allclose(vr.get_times(acquisition_path), vr.get_t_s(acquisition_path))
    expected_duration_s = (EXPECTED[acquisition]['n_frames'] - 1) / EXPECTED[acquisition]['fps']
    assert vr.get_acquisition_duration(acquisition_path) == pytest.approx(expected_duration_s)


@pytest.mark.parametrize('acquisition', ACQUISITIONS)
def test_duration_of_no_frames(acquisition):
    assert vr.get_acquisition_duration(path_of(acquisition), framenumbers=[]) == 0.


### GCV VIDEOS WRITTEN BY THE TESTS: MISSING FRAMES, INCOMPLETE OR MALFORMED FILES

GCV_HEIGHT, GCV_WIDTH = 4, 6


def gcv_frames(n_frames: int) -> np.ndarray:
    """The frames of the videos of write_gcv: frame i is filled with i"""
    return np.repeat(np.arange(n_frames, dtype=np.uint8), GCV_HEIGHT * GCV_WIDTH).reshape(n_frames, GCV_HEIGHT, GCV_WIDTH)


def write_gcv(folder, camera_numbers, interval_ms: int = 10, capture_frequency: float = 99.) -> str:
    """
    A gcv video of frames of 4 x 6 px (see gcv_frames), whose frames have these camera numbers.

    The camera takes a frame every interval_ms (camera time: camera_number * interval_ms), and the computer times start
    at 1000 ms. The nominal capture frequency of the meta file (99 Hz) differs from the one of the timestamps (100 Hz),
    to tell them apart.
    """
    gcv_folder = str(folder) + '.gcv'
    os.makedirs(gcv_folder)
    with open(os.path.join(gcv_folder, 'metainfo.meta'), 'w') as meta_file:
        meta_file.write(f'cameraRegionWidth={GCV_WIDTH}\ncameraRegionHeight={GCV_HEIGHT}\nusingROI=false\n'
                        f'pixelFormat="Mono8"\ncaptureFrequency={capture_frequency}\n')
    with open(os.path.join(gcv_folder, 'stamps.stamps'), 'w') as stamps_file:
        for number in camera_numbers:
            stamps_file.write(f'{number}\t{number * interval_ms * 10**6}\t{1000 + number * interval_ms}\n')
    gcv_frames(len(camera_numbers)).tofile(os.path.join(gcv_folder, 'rawvideo.raw'))
    return str(folder)


def test_gcv_times_with_missing_frames(tmp_path):
    # the camera frames 3 and 4 were not recorded: the times of the frames after them are those of the camera
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2, 5, 6])
    assert vr.get_number_of_available_frames(acquisition_path) == 5
    np.testing.assert_array_equal(vr.camera_framenumbers_gcv(acquisition_path), [0, 1, 2, 5, 6])
    np.testing.assert_allclose(vr.get_t_s(acquisition_path), [0, 0.01, 0.02, 0.05, 0.06])
    np.testing.assert_allclose(vr.get_t_ms(acquisition_path, framenumbers=[2, 3]), [20, 50])
    assert vr.get_acquisition_duration(acquisition_path, unit='ms') == pytest.approx(60)
    assert vr.get_acquisition_duration(acquisition_path, framenumbers=[3, 4], unit='ms') == pytest.approx(10)
    # the frames read are the ones recorded, in order
    np.testing.assert_array_equal(vr.get_frames(acquisition_path), gcv_frames(5))


def test_gcv_frequency_with_missing_frames_is_the_nominal_one(tmp_path):
    # from the camera timestamps (every 10 ms) if no frame is missing, else from the meta file (99 Hz): the timestamps
    # of a video with missing frames are not evenly spaced
    complete = write_gcv(tmp_path / 'complete', [0, 1, 2, 3, 4])
    assert vr.get_acquisition_frequency(complete, unit='Hz') == pytest.approx(100.)
    incomplete = write_gcv(tmp_path / 'incomplete', [0, 1, 2, 5, 6])
    assert vr.get_acquisition_frequency(incomplete, unit='Hz') == pytest.approx(99.)


def test_describe_gcv_with_missing_frames(tmp_path, capsys):
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2, 5, 6])
    vr.describe_acquisition(acquisition_path)
    whole_video = capsys.readouterr().out
    vr.describe_acquisition(acquisition_path, framenumbers=[0, 1, 2])
    before_the_gap = capsys.readouterr().out
    assert 'There are 1 missing chunks (2 frames total)' in whole_video
    assert 'Missing chunks: [[3, 4]]' in whole_video
    assert 'missing chunks' not in before_the_gap


def test_monotonic_timebound(tmp_path):
    # the computer times of the first and last frames given
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2, 5, 6])
    assert vr.get_monotonic_timebound(acquisition_path) == pytest.approx((1.0, 1.06))
    assert vr.get_monotonic_timebound(acquisition_path, framenumbers=np.array([1, 3]), unit='ms') == \
        pytest.approx((1010., 1050.))


def test_identify_missing_framenumbers():
    np.testing.assert_array_equal(vr.identify_missing_framenumbers(np.array([1, 2, 3, 7, 8, 9, 11])), [4, 5, 6, 10])
    missing = vr.identify_missing_framenumbers(np.arange(5, 10))
    assert missing.size == 0 and np.issubdtype(missing.dtype, np.integer)
    for framenumbers in ([1, 3, 3], [1, 3, 2]):
        with pytest.raises(ValueError, match='Non-increasing'):
            vr.identify_missing_framenumbers(np.array(framenumbers))


def stamps_of(tmp_path, camera_numbers):
    return vr.retrieve_stamps(write_gcv(tmp_path / 'acq', camera_numbers))


def test_regularly_spaced_stamps(tmp_path):
    stamps = stamps_of(tmp_path, list(range(10)))
    selected = vr.get_regularly_spaced_stamps(stamps, start_framenumber=2, end_framenumber=8, interval=3)
    assert selected.keys() == stamps.keys()
    for key in stamps:
        np.testing.assert_array_equal(selected[key], stamps[key][[2, 5, 8]])
    # by default, all the frames, and end_framenumber=-1 is the last one
    for key in stamps:
        np.testing.assert_array_equal(vr.get_regularly_spaced_stamps(stamps)[key], stamps[key])
    selected = vr.get_regularly_spaced_stamps(stamps, start_framenumber=1, end_framenumber=-1, interval=4)
    np.testing.assert_array_equal(selected['framenumber'], [1, 5, 9])


def test_regularly_spaced_stamps_are_numbered_from_the_first_frame_recorded():
    # the camera numbers of the reference video start at 1: frame 0 is the first one recorded, like for missing_frames
    stamps = vr.retrieve_stamps(path_of('test_gcv'))
    assert stamps['framenumber'][0] == 1
    selected = vr.get_regularly_spaced_stamps(stamps, start_framenumber=0, end_framenumber=10, interval=5)
    np.testing.assert_array_equal(selected['framenumber'], [1, 6, 11])  # the stamps, as in the stamps file
    np.testing.assert_array_equal(selected['camera_time'], stamps['camera_time'][[0, 5, 10]])
    # up to the last frame recorded: 20, numbered from the first one
    selected = vr.get_regularly_spaced_stamps(stamps, start_framenumber=15)
    np.testing.assert_array_equal(selected['framenumber'], [16, 17, 18, 19, 20, 21])
    with pytest.raises(IndexError, match=r'after the last recorded frame \(20\)'):
        vr.get_regularly_spaced_stamps(stamps, start_framenumber=21)


def test_regularly_spaced_stamps_with_missing_frames(tmp_path):
    # camera numbers from 1: the frames 4 and 5 are missing, which are 3 and 4 from the first frame recorded
    stamps = stamps_of(tmp_path, [1, 2, 3, 6, 7, 8, 9])
    assert vr.missing_frames(str(tmp_path / 'acq')) == [[3, 4]]
    # the frames 0, 2, 4, 6 and 8 requested: 4 is missing (numbered like missing_frames, as a plain integer)
    with pytest.warns(g2ltk.G2LWarning, match=r'The frames \[4\] requested are missing'):
        selected = vr.get_regularly_spaced_stamps(stamps, interval=2)
    np.testing.assert_array_equal(selected['framenumber'], [1, 3, 7, 9])
    # missing frames, but not among those requested: evenly spaced, without warning
    with no_warning():
        selected = vr.get_regularly_spaced_stamps(stamps, start_framenumber=5)
        np.testing.assert_array_equal(selected['framenumber'], [6, 7, 8, 9])
        selected = vr.get_regularly_spaced_stamps(stamps, interval=5)  # 0 and 5, around the missing 3 and 4
        np.testing.assert_array_equal(selected['framenumber'], [1, 6])


def test_regularly_spaced_stamps_up_to_a_frame_after_the_last_one(tmp_path):
    stamps = stamps_of(tmp_path, list(range(10)))
    with pytest.warns(g2ltk.G2LWarning, match='after the last recorded frame'):
        selected = vr.get_regularly_spaced_stamps(stamps, start_framenumber=6, end_framenumber=20, interval=2)
    np.testing.assert_array_equal(selected['framenumber'], [6, 8])


@pytest.mark.parametrize('kwargs, error, match', [
    ({'start_framenumber': -1}, IndexError, 'negative'),
    ({'end_framenumber': -2}, IndexError, 'negative'),
    ({'start_framenumber': 10}, IndexError, 'after the last recorded frame'),
    ({'start_framenumber': 5, 'end_framenumber': 4}, ValueError, 'after the requested end frame'),
    ({'interval': 0}, ValueError, 'positive'),
])
def test_regularly_spaced_stamps_of_an_invalid_selection_raise(tmp_path, kwargs, error, match):
    stamps = stamps_of(tmp_path, list(range(10)))
    with pytest.raises(error, match=match):
        vr.get_regularly_spaced_stamps(stamps, **kwargs)


@pytest.mark.parametrize('change, is_a_gcv', [
    (lambda gcv_folder: None, True),
    # the frames are not there, but the meta and stamps files are
    (lambda gcv_folder: (gcv_folder / 'rawvideo.raw').unlink(), True),
    (lambda gcv_folder: (gcv_folder / 'notes.txt').write_text('notes'), False),
    (lambda gcv_folder: (gcv_folder / 'rawvideo.raw').rename(gcv_folder / 'notes.txt'), False),
    (lambda gcv_folder: (gcv_folder / 'stamps.stamps').unlink(), False),
    (lambda gcv_folder: (gcv_folder / 'metainfo.meta').rename(gcv_folder / 'metainfo.txt'), False),
    (lambda gcv_folder: shutil.copy(gcv_folder / 'stamps.stamps', gcv_folder / 'other.stamps'), False),
], ids=['complete', 'without raw video', 'with another file', 'another file instead of the raw video',
        'without stamps', 'without meta', 'two stamps files'])
def test_gcv_folder_contents(tmp_path, change, is_a_gcv):
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2])
    change(tmp_path / 'acq.gcv')
    assert vr.is_this_a_gcv(acquisition_path) == is_a_gcv
    assert vr.is_this_a_video(acquisition_path) == is_a_gcv


def test_gcv_without_raw_video(tmp_path):
    # the stamps give the number of frames and their times, but the frames cannot be read
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2])
    os.remove(os.path.join(acquisition_path + '.gcv', 'rawvideo.raw'))
    assert vr.get_number_of_available_frames(acquisition_path) == 3
    np.testing.assert_allclose(vr.get_t_ms(acquisition_path), [0, 10, 20])
    assert vr.get_geometry(acquisition_path) == (3, GCV_HEIGHT, GCV_WIDTH)
    with pytest.raises(FileNotFoundError, match='raw video'):
        vr.get_frames(acquisition_path)


def test_gcv_with_fewer_frames_than_stamps(tmp_path):
    # e.g. a recording that stopped while writing: the frames in the raw video can be read
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2, 3, 4])
    gcv_frames(3).tofile(os.path.join(acquisition_path + '.gcv', 'rawvideo.raw'))
    with pytest.warns(g2ltk.G2LWarning, match='The stamps file mentions 5 frames while there are 3 frames'):
        assert vr.get_number_of_available_frames(acquisition_path) == 3
        np.testing.assert_array_equal(vr.get_frames(acquisition_path), gcv_frames(3))


def test_gcv_raw_video_ending_in_the_middle_of_a_frame(tmp_path):
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2, 3])
    with open(os.path.join(acquisition_path + '.gcv', 'rawvideo.raw'), 'r+b') as raw_file:
        raw_file.truncate(3 * GCV_HEIGHT * GCV_WIDTH + 5)  # 3 frames, and a part of the fourth
    with pytest.warns(g2ltk.G2LWarning) as record:  # (and that the stamps mention 4 frames)
        assert vr.get_number_of_available_frames(acquisition_path) == 3
        np.testing.assert_array_equal(vr.get_frames(acquisition_path), gcv_frames(3))
    assert warnings_containing(record, 'Bad formatting of rawvideo file')
    # the incomplete frame cannot be read, alone or with the frames before it
    with pytest.raises(EOFError, match='before frame 3'):
        vr.get_frames_rawvideo(acquisition_path, np.array([3]))
    with pytest.raises(EOFError, match='before frame 3'):
        vr.get_frames_rawvideo(acquisition_path, np.array([2, 3]))


def test_gcv_needs_one_meta_and_one_stamps_file(tmp_path):
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1])
    gcv_folder = tmp_path / 'acq.gcv'
    shutil.copy(gcv_folder / 'stamps.stamps', gcv_folder / 'other.stamps')
    with pytest.raises(FileNotFoundError, match='one stamps file, not 2'):
        vr.retrieve_stamps(acquisition_path)
    (gcv_folder / 'metainfo.meta').unlink()
    with pytest.raises(FileNotFoundError, match='one meta file, not 0'):
        vr.retrieve_meta(acquisition_path)


@pytest.mark.parametrize('filename, function', [('metainfo.meta', vr.retrieve_meta),
                                                ('stamps.stamps', vr.retrieve_stamps)])
def test_gcv_files_that_are_not_text_raise(tmp_path, filename, function):
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1])
    # bytes that are neither UTF-8 nor cp1252 (the default encoding on Windows)
    (tmp_path / 'acq.gcv' / filename).write_bytes(b'\x81\x8d\x8f\x90\x9d' * 4)
    with pytest.raises(ValueError, match='not a text file'):
        function(acquisition_path)


def test_gcv_meta_value_containing_an_equal_sign(tmp_path):
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1])
    with open(tmp_path / 'acq.gcv' / 'metainfo.meta', 'a') as meta_file:
        meta_file.write('cameraName=cam=1\n')
    with pytest.warns(g2ltk.G2LWarning, match='rogue'):
        meta = vr.retrieve_meta(acquisition_path)
    assert meta['cameraName'] == 'cam=1'  # split at the first equal sign


### DATASETS (the folders of the root path containing videos)

def test_datasets_are_the_folders_containing_videos(tmp_path):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'}, name='b')
    make_dataset(tmp_path, {'acq.gcv': 'test_gcv.gcv'}, name='a')
    (tmp_path / 'empty').mkdir()
    (tmp_path / 'notes').mkdir()
    (tmp_path / 'notes' / 'notes.txt').write_text('not a video')
    (tmp_path / 'file.txt').write_text('not a dataset')
    root_path = str(tmp_path)
    assert vr.find_available_datasets(root_path) == ['a', 'b']
    assert vr.is_this_a_dataset('a', root_path=root_path)
    for not_a_dataset in ['empty', 'notes', 'file.txt', 'missing', None]:
        assert not vr.is_this_a_dataset(not_a_dataset, root_path=root_path)
    with g2ltk.using(root_path=tmp_path):
        assert vr.is_this_a_dataset('a')
        assert not vr.is_this_a_dataset('empty')


def test_several_datasets_and_acquisitions_auto_select_the_first(tmp_path):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'}, name='b')
    make_dataset(tmp_path, {'second.mp4': 'test_mp4.mp4', 'first.mkv': 'test_mkv.mkv'}, name='a')
    root_path = str(tmp_path)
    with pytest.warns(g2ltk.G2LWarning) as record:
        assert vr.find_default_dataset(root_path) == 'a'
        assert vr.find_default_acquisition(root_path=root_path) == 'first'
        assert vr.find_dataset(root_path=root_path) == 'a'
        assert vr.generate_dataset_path(root_path=root_path) == os.path.join(root_path, 'a')
    assert "Several datasets available: ['a', 'b']. Auto-selected dataset a" in warnings_containing(record, 'datasets')
    assert "Several acquisitions available: ['first', 'second']. Auto-selected acquisition first" in \
        warnings_containing(record, 'acquisitions')


def test_find_dataset(tmp_path):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'}, name='a')
    (tmp_path / 'empty').mkdir()
    assert vr.find_dataset('a', root_path=str(tmp_path)) == 'a'
    with pytest.raises(FileNotFoundError, match='not a dataset'):
        vr.find_dataset('empty', root_path=str(tmp_path))
    with g2ltk.using(root_path=tmp_path):
        assert vr.find_dataset() == 'a'


def test_find_available_videos_by_type(tmp_path):
    dataset_path = make_dataset(tmp_path, {'g.gcv': 'test_gcv.gcv', 'm.mp4': 'test_mp4.mp4', 'k.mkv': 'test_mkv.mkv'})
    write_tiff_video(dataset_path / 't8', np.zeros((2, 4, 4), np.uint8))
    write_tiff_video(dataset_path / 't16', np.full((2, 4, 4), 1000, np.uint16))
    vr.save_frames_to_video(str(dataset_path / 'a'), np.zeros((2, 8, 8), np.uint8), filetype='avi')
    (dataset_path / 'notes.txt').write_text('not a video')
    (dataset_path / 'empty').mkdir()

    def find(videotype):
        return vr.find_available_videos(dataset='dataset', root_path=str(tmp_path), videotype=videotype)

    assert find('gcv') == ['g']
    assert find('mp4') == ['m']
    assert find('mkv') == ['k']
    assert find('avi') == ['a']
    assert find('t8') == ['t8']
    assert find('t16') == ['t16']
    assert find('tiff') == ['t16', 't8']
    assert find(None) == find('all') == ['a', 'g', 'k', 'm', 't16', 't8']


def test_describe_root_path(tmp_path, capsys):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'}, name='b')
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'}, name='a')
    (tmp_path / 'empty').mkdir()
    vr.describe_root_path(str(tmp_path))
    with g2ltk.using(root_path=tmp_path):
        vr.describe_root_path()
    assert capsys.readouterr().out.count("Available datasets: ['a', 'b']") == 2


def test_describe_dataset_short_and_by_type(tmp_path, capsys):
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4', 'other.gcv': 'test_gcv.gcv'})
    root_path = str(tmp_path)
    vr.describe_dataset(root_path=root_path, short=True)  # the only dataset of the root path
    short = capsys.readouterr().out
    vr.describe_dataset('dataset', root_path=root_path, videotype='gcv')
    gcv_only = capsys.readouterr().out
    vr.describe_dataset('dataset', root_path=root_path, videotype='mkv')
    no_mkv = capsys.readouterr().out
    assert 'Dataset: dataset' in short
    assert "Available acquisitions: ['acq', 'other']" in short
    assert "- 'other' (gcv)" in gcv_only
    assert "'acq'" not in gcv_only
    assert 'No videos of type mkv found in dataset dataset' in no_mkv


def test_describe_a_folder_without_videos(tmp_path, capsys):
    (tmp_path / 'empty').mkdir()
    vr.describe_dataset('empty', root_path=str(tmp_path))
    output = capsys.readouterr().out
    assert output.splitlines() == ['Dataset: empty', f'No videos found in dataset empty ({tmp_path})']


def test_describe_functions_print_whatever_the_verbosity(tmp_path, capsys):
    # the descriptions are printed, not logged: shown even when the logs are not, and without the prefixes of the logs
    make_dataset(tmp_path, {'acq.mp4': 'test_mp4.mp4'})
    with customlog.verbosity('critical'):
        vr.describe_root_path(str(tmp_path))
        vr.describe_dataset('dataset', root_path=str(tmp_path))
        vr.describe_acquisition(dataset='dataset', acquisition='acq', root_path=str(tmp_path))
    output = capsys.readouterr().out
    assert "Available datasets: ['dataset']" in output
    assert "- 'acq' (mp4)" in output
    assert 'Video type: mp4' in output
    assert 'INFO' not in output


def test_describe_acquisition_prints_without_set_verbose():
    # in a new interpreter, where g2ltk has no log handler: by default, the logs below the warnings are not shown
    import subprocess
    import sys
    code = f'import g2ltk.videoreading as vr; vr.describe_acquisition({path_of("test_mp4")!r})'
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert 'Video type: mp4' in result.stdout
    assert f'{EXPECTED["test_mp4"]["n_frames"]} frames' in result.stdout


def test_describe_acquisition_of_unknown_frequency(tmp_path, capsys):
    # a tiff video whose acquisition frequency was not set: described, without error
    acquisition_path = write_tiff_video(tmp_path / 'acq8', np.zeros((2, 4, 4), np.uint8))
    vr.describe_acquisition(acquisition_path)
    output = capsys.readouterr().out
    assert 'Video type: t8' in output
    assert 'Acquisition frequency: unknown' in output


def test_file_that_opencv_cannot_open(tmp_path):
    (tmp_path / 'acq.mp4').write_bytes(b'not a video' * 10)
    acquisition_path = str(tmp_path / 'acq')
    with pytest.warns(g2ltk.G2LWarning) as record:
        assert not vr.is_this_a_mp4(acquisition_path)
        assert not vr.is_this_a_video(acquisition_path)
    assert len(warnings_containing(record, 'OpenCV cannot open the video file')) == 1  # warned about once
    with pytest.raises(OSError, match='cannot open'):
        vr.capture_mp4(acquisition_path)


### FRAME PROCESSING

def test_remove_background_from_frames():
    background = np.random.default_rng(0).integers(0, 200, (4, 6)).astype(np.uint8)
    pattern = np.zeros((2, 4, 6))
    pattern[0, 1, 2], pattern[1, 3, 4] = 1, 2
    frames = (background + 10 * pattern).astype(np.uint8)
    # the frames minus the background, rescaled to [0, 255]
    np.testing.assert_allclose(vr.remove_background_from_frames(frames, background), pattern * 127.5)
    np.testing.assert_allclose(vr.remove_background_from_frame(frames[1], background), pattern[1] * 127.5)
    # without background, the frames as they are
    assert vr.remove_background_from_frames(frames) is frames


def test_crop_frames():
    frames = np.arange(2 * 4 * 6).reshape(2, 4, 6)
    # (start_x, start_y, end_x, end_y): x along the width, y along the height
    np.testing.assert_array_equal(vr.crop_frames(frames, (1, 2, 5, 4)), frames[:, 2:4, 1:5])
    np.testing.assert_array_equal(vr.crop_frames(frames, (None, 1, 3, None)), frames[:, 1:, :3])
    np.testing.assert_array_equal(vr.crop_frame(frames[1], (1, 2, 5, 4)), frames[1, 2:4, 1:5])
    assert vr.crop_frames(frames) is frames


def test_resize_frame():
    frame = (np.arange(12).reshape(3, 4) * 20).astype(np.uint8)
    resized = vr.resize_frame(frame, resize_factor=2)
    assert resized.shape == (6, 8) and resized.dtype == np.uint8
    np.testing.assert_array_equal(resized, vr.resize_frames(frame[np.newaxis], resize_factor=2)[0])
    np.testing.assert_array_equal(vr.resize_frame(frame), frame)
    np.testing.assert_array_equal(vr.resize_frame(np.full((3, 4), 7, np.uint8), resize_factor=3), 7)


@pytest.mark.parametrize('bit_depth', [12., '12', True])
def test_convert_frames_to_8_bits_with_a_bit_depth_that_is_not_an_integer(bit_depth):
    with pytest.raises(TypeError, match='bit depth must be an integer'):
        vr.convert_frames_to_8_bits(np.array([0, 4000], np.uint16), bit_depth=bit_depth)


def test_convert_frames_to_8_bits_with_a_numpy_integer_bit_depth():
    np.testing.assert_array_equal(vr.convert_frames_to_8_bits(np.array([0, 4000], np.uint16), bit_depth=np.int64(12)),
                                  [0, 250])


### SAVING VIDEOS

def test_save_all_gcv_videos(tmp_path):
    # the gcv videos of a dataset of the default root path, as lossless mkv videos (the other videos are left alone)
    make_dataset(tmp_path, {'a.gcv': 'test_gcv.gcv', 'b.gcv': 'test_gcv.gcv', 'c.mp4': 'test_mp4.mp4'})
    with g2ltk.using(root_path=tmp_path):
        vr.save_all_gcv_videos('dataset', do_timestamp=False, fps=10.)
    assert sorted(os.listdir(tmp_path / 'dataset')) == ['a.gcv', 'a.mkv', 'b.gcv', 'b.mkv', 'c.mp4']
    for acquisition in ['a', 'b']:
        mkv_path = str(tmp_path / 'dataset' / f'{acquisition}.mkv')
        np.testing.assert_array_equal(vr.get_frames(mkv_path), all_frames('test_gcv'))
        assert vr.get_acquisition_frequency(mkv_path, unit='Hz') == pytest.approx(10.)


def test_save_all_gcv_videos_of_a_dataset_of_another_root_path(tmp_path, other_root_path):
    # the default root path has a dataset of its own: the root path given is the one used
    make_dataset(tmp_path, {'a.gcv': 'test_gcv.gcv'})
    vr.save_all_gcv_videos('dataset', str(tmp_path), do_timestamp=False)
    assert sorted(os.listdir(tmp_path / 'dataset')) == ['a.gcv', 'a.mkv']
    assert sorted(os.listdir(os.path.join(other_root_path, 'other_dataset'))) == ['other.mp4']


def test_save_acquisition_of_another_type_raises():
    with pytest.raises(ValueError, match='Only gcv and t16'):
        vr.save_acquisition_to_video(path_of('test_mp4'))


def test_save_frames_of_another_dtype_with_values_in_8_bits(tmp_path):
    frames = (np.arange(3 * 8 * 8).reshape(3, 8, 8) % 256).astype(np.int64)
    vr.save_frames_to_video(str(tmp_path / 'video'), frames, filetype='mkv')
    saved = vr.get_frames(str(tmp_path / 'video.mkv'))
    assert saved.dtype == np.uint8
    np.testing.assert_array_equal(saved, frames)


def test_mp4_without_capture_frequency_uses_its_frame_rate(tmp_path):
    # the mp4 reference video, whose tags have neither captureFrequency nor measuredCaptureFrequency (they are then not
    # recording settings): the frame rate of the file (30 fps) is the acquisition frequency
    content = open(os.path.join(DATA_DIR, 'test_mp4.mp4'), 'rb').read()
    assert content.count(b'aptureFrequency=') == 2
    (tmp_path / 'acq.mp4').write_bytes(content.replace(b'aptureFrequency=', b'aptureFrequencx='))
    acquisition_path = str(tmp_path / 'acq')
    assert vr.get_recording_settings(acquisition_path) is None
    assert vr.get_acquisition_frequency(acquisition_path, unit='Hz') == pytest.approx(30.)
    np.testing.assert_allclose(vr.get_t_s(acquisition_path), np.arange(EXPECTED['test_mp4']['n_frames']) / 30.)


def test_convert_tiff_to_gcv_keeps_the_tiff_tags_apart(tmp_path):
    # tiff images written like ImageJ does: their description has several lines, of the form key=value
    import tifffile
    acquisition_path = str(tmp_path / 'acq')
    os.makedirs(acquisition_path)
    for i_frame in range(3):
        tifffile.imwrite(os.path.join(acquisition_path, f'img_{i_frame:04d}.tif'), np.full((4, 6), 10 * i_frame, np.uint8),
                         imagej=True)
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=10., exposure_time=100)
    with no_warning():  # in particular, not for the "=" of the description
        meta = vr.retrieve_meta(str(tmp_path / 'acq_gcv'))
    # the tags, with the prefix tiff:, each on one line
    assert meta['tiff:ImageWidth'] == '6' and meta['tiff:ImageLength'] == '4'
    assert meta['tiff:ImageDescription'].startswith('ImageJ=')
    assert '\\nimages=' in meta['tiff:ImageDescription']
    # apart from the fields of the gcv video, which have no prefix
    assert 'images' not in meta and 'ImageWidth' not in meta
    assert all(key.startswith('tiff:') for key in meta if key[0].isupper())
    assert meta['cameraRegionWidth'] == '6' and meta['captureFrequency'] == '10.0'


def test_convert_tiff_to_gcv_names_the_camera_of_the_tiff_tags(tmp_path):
    from PIL import Image
    acquisition_path = str(tmp_path / 'acq')
    os.makedirs(acquisition_path)
    for i_frame in range(2):
        Image.fromarray(np.zeros((4, 6), np.uint8)).save(os.path.join(acquisition_path, f'img_{i_frame}.tiff'),
                                                         tiffinfo={272: 'Camera 3'})  # the tag Model
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=10., exposure_time=100)
    meta = vr.retrieve_meta(str(tmp_path / 'acq_gcv'))
    assert meta['tiff:Model'] == 'Camera 3'
    assert meta['captureCameraName'] == 'Camera 3'


def test_convert_tiff_to_gcv_does_not_overwrite_a_gcv(tmp_path):
    acquisition_path = write_tiff_video(tmp_path / 'acq', np.zeros((2, 4, 4), np.uint8))
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=10., exposure_time=100)
    with pytest.raises(FileExistsError, match='already exists'):
        vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=20., exposure_time=100)
    assert float(vr.retrieve_meta(str(tmp_path / 'acq_gcv'))['captureFrequency']) == 10.


### VIDEOS WRITTEN BY g2ltk (save_frames_to_video), READ BACK

def frames_to_write(n_frames: int = 30, height: int = 48, width: int = 64) -> np.ndarray:
    """Frames of distinct levels, with a moving square (sharp edges): frame i is at 8 i, its square at 255 - 8 i"""
    frames = np.zeros((n_frames, height, width), np.uint8)
    for i in range(n_frames):
        frames[i] = 8 * i
        frames[i, 10:30, 10 + i:30 + i] = 255 - 8 * i
    return frames


@pytest.mark.parametrize('filetype', ['mkv', 'mp4', 'avi'])
def test_videos_written_by_g2ltk_are_read(tmp_path, filetype):
    # with the default codecs: FFV1 (mkv), mp4v (mp4) and MJPG (avi)
    frames = frames_to_write()
    acquisition_path = str(tmp_path / 'acq')
    vr.save_frames_to_video(acquisition_path, frames, fps=12., filetype=filetype)
    # without warning: in particular, not as a video in color (the frames are written in grayscale)
    with no_warning():
        assert vr.get_video_type(acquisition_path) == filetype
        assert vr.get_video_type(acquisition_path + '.' + filetype) == filetype
        assert vr.get_geometry(acquisition_path) == frames.shape
        assert vr.get_acquisition_frequency(acquisition_path, unit='Hz') == pytest.approx(12.)
        np.testing.assert_allclose(vr.get_t_s(acquisition_path), np.arange(len(frames)) / 12.)
        read = vr.get_frames(acquisition_path)
    if filetype == 'mkv':
        np.testing.assert_array_equal(read, frames)  # lossless
    else:
        # each frame read is the one written (their mean levels differ by 6), with the errors of a lossy codec
        np.testing.assert_allclose(read.mean(axis=(1, 2)), frames.mean(axis=(1, 2)), atol=2)
        assert np.abs(read.astype(int) - frames).max() <= 32
    # frames read in any order, seeking in the video, are the same
    order = [17, 3, 29, 0, 16, 16]
    np.testing.assert_array_equal(vr.get_frames(acquisition_path, framenumbers=order), read[order])


def test_gcv_saved_as_mp4_and_avi_videos_are_read(tmp_path):
    dataset_path = make_dataset(tmp_path, {'acq.gcv': 'test_gcv.gcv'})
    for filetype in ['mp4', 'avi']:
        vr.save_acquisition_to_video(str(dataset_path / 'acq.gcv'), do_timestamp=False, filetype=filetype, fps=10.)
        video_path = str(dataset_path / f'acq.{filetype}')
        assert vr.get_geometry(video_path) == vr.get_geometry(path_of('test_gcv'))
        assert vr.get_acquisition_frequency(video_path, unit='Hz') == pytest.approx(10.)
    assert vr.find_available_videos(dataset='dataset', root_path=str(tmp_path), videotype='all') == ['acq'] * 3


def test_gcv_whose_meta_file_gives_no_frame_size(tmp_path):
    # the frames of the raw video cannot be counted (it raised ZeroDivisionError), nor read
    acquisition_path = write_gcv(tmp_path / 'acq', [0, 1, 2])
    (tmp_path / 'acq.gcv' / 'metainfo.meta').write_text('usingROI=false\npixelFormat="Mono8"\ncaptureFrequency=99.0\n')
    with pytest.warns(g2ltk.G2LWarning, match='gives no frame size'):
        assert vr.get_number_of_available_frames_rawvideo(acquisition_path) == 0
    with pytest.warns(g2ltk.G2LWarning, match='gives no frame size'):
        assert vr.get_number_of_available_frames(acquisition_path) == 3  # from the stamps
        with pytest.raises(ValueError, match='gives no frame size'):
            vr.get_frames(acquisition_path)
