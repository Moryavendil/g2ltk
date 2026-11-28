"""
Regression tests for the bugs fixed for g2ltk 2.0: each test failed before its fix.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import g2ltk
from g2ltk import customlog
from g2ltk import datasaving
import g2ltk.fourier as ft

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'test_data')


@pytest.fixture(autouse=True)
def quiet_logs():
    with customlog.verbosity('critical'):
        yield


### ARRTOOLS

@pytest.mark.parametrize('peak_category', ['max', 'raw'])
def test_global_peak_at_an_edge_is_not_moved_to_another_peak(peak_category):
    # The maximum, at the edge, was "refined" to the closest extremum, a smaller peak far from it
    x = np.linspace(0, 10, 101)
    y = x + 0.5 * np.exp(-(x - 2) ** 2 / 0.1)
    assert g2ltk.arrtools.find_global_peak(y, x, peak_category=peak_category) == 10.
    assert g2ltk.arrtools.find_global_peak(-y, x, peak_category='min') == 10.


def test_global_peak_is_still_refined_between_the_samples():
    x = np.linspace(0, 10, 50)
    y = np.exp(-(x - 6.3) ** 2) + 0.5 * np.exp(-(x - 2) ** 2)
    assert g2ltk.arrtools.find_global_max(y, x) == pytest.approx(6.3, abs=0.01)
    assert g2ltk.arrtools.find_global_max(y, x) != x[np.argmax(y)]


### FOURIER

@pytest.mark.parametrize('N', [64, 65])
@pytest.mark.parametrize('zpf', [1, 3])
def test_rpsd1d_of_several_signals_along_last_axis(N, zpf):
    # The x 2 of the one-sided spectrum was applied along axis 0, whatever the axis of the transform
    t = np.arange(N) * 0.1
    sigs = np.random.default_rng(0).normal(size=(3, N))
    rows = np.array([ft.rpsd1d(sig, x=t, zpf=zpf) for sig in sigs])
    np.testing.assert_allclose(ft.rpsd1d(sigs, x=t, zpf=zpf, axis=-1), rows)
    np.testing.assert_allclose(ft.rpsd1d(sigs.T, x=t, zpf=zpf, axis=0), rows.T)


@pytest.mark.parametrize('N', [1000, 1021, 1025])
@pytest.mark.parametrize('welch_factor', [2, 4])
def test_welch1d_has_the_frequencies_of_dual1d(N, welch_factor):
    # With nfft='auto', welch1d used an nfft aligned on welch_factor, that dual1d does not know about
    t = np.arange(N) * 0.01
    sig = np.cos(2 * np.pi * 5 * t)
    assert len(ft.welch1d(sig, x=t, welch_factor=welch_factor, nfft='auto')) == len(ft.dual1d(t, nfft='auto'))
    assert len(ft.psd(sig, x=t, welch_factor=welch_factor, nfft='auto')) == len(ft.dual1d(t, nfft='auto'))
    assert len(ft.rwelch1d(sig, x=t, welch_factor=welch_factor, nfft='auto')) == len(ft.rdual1d(t, nfft='auto'))


@pytest.mark.parametrize('function', [ft.psd1d, ft.rpsd1d])
@pytest.mark.parametrize('zpf', [1, 3])
def test_psd1d_without_x_has_a_spacing_of_1(function, zpf):
    # Without x, the PSD was divided by span(None) = 1 instead of the duration N: N times too large
    sig = np.random.default_rng(1).normal(size=(2, 100))
    np.testing.assert_allclose(function(sig, zpf=zpf), function(sig, x=np.arange(100.), zpf=zpf))


@pytest.mark.parametrize('function', [ft.psd2d, ft.rpsd2d])
def test_psd2d_without_x_and_y_has_a_spacing_of_1(function):
    # Without x and y, the PSD was divided by span(None) ** 2 = 1 instead of N0 * N1
    z = np.random.default_rng(2).normal(size=(30, 40))
    np.testing.assert_allclose(function(z), function(z, x=np.arange(40.), y=np.arange(30.)))


def test_psd1d_without_x_gives_the_power_of_the_signal():
    # Parseval: the integral of the PSD over the frequencies is the mean power of the signal
    sig = np.random.default_rng(3).normal(size=256)
    f = ft.dual1d(np.arange(256.))
    assert np.sum(ft.psd1d(sig)) * (f[1] - f[0]) == pytest.approx(np.var(sig))


def test_ift_without_frequencies_inverts_ft_without_coordinates():
    rng = np.random.default_rng(4)
    sig = rng.normal(size=64)
    np.testing.assert_allclose(ft.ift1d(ft.ft1d(sig, remove_mean=False)).real, sig, atol=1e-12)
    z = rng.normal(size=(16, 24))
    np.testing.assert_allclose(ft.ift2d(ft.ft2d(z, remove_mean=False)).real, z, atol=1e-12)


def test_every_window_defaults_to_boxcar():
    # rwelch1d used hann by default, while welch1d and rpsd(welch_factor=...) used boxcar
    import inspect
    for name in dir(ft):
        function = getattr(ft, name)
        if not callable(function) or isinstance(function, type):
            continue
        try:
            parameters = inspect.signature(function).parameters
        except (TypeError, ValueError):
            continue
        for parameter in ('window', 'windows'):
            if parameter in parameters and parameters[parameter].default is not inspect.Parameter.empty:
                assert parameters[parameter].default == ft.DEFAULT_WINDOW == 'boxcar', name


def test_the_welch_functions_agree_by_default():
    t = np.arange(1000) * 0.01
    sig = np.random.default_rng(5).normal(size=1000)
    np.testing.assert_allclose(ft.rwelch1d(sig, t, welch_factor=4), ft.rpsd(sig, t, welch_factor=4))
    np.testing.assert_allclose(ft.rwelch1d(sig, t, welch_factor=4), ft.rwelch1d(sig, t, welch_factor=4, window='boxcar'))


def test_hilbert_of_an_integer_signal():
    # The mean of an integer signal could not be removed in place (UFuncTypeError)
    sig = np.array([0, 3, 5, 3, 0, -3, -5, -3, 1])
    np.testing.assert_allclose(ft.hilbert(sig), ft.hilbert(sig.astype(float)))


def test_peak_contour2d_with_x_of_the_wrong_length():
    # The shape check formatted y.shape while y was None: AttributeError instead of an explicit error
    z = np.ones((8, 10))
    with pytest.raises(ValueError, match='shaped'):
        ft.peak_contour2d(0., 0., z, 20, x=np.arange(7))


def plane_wave_psd2d(zpf):
    x = np.arange(200) * 0.02
    y = np.arange(100) * 0.02
    z = 0.5 * np.cos(2 * np.pi * (1.5 * x[np.newaxis, :] + 2 * y[:, np.newaxis]))
    kx, ky = ft.dual2d(x, y, zpf=zpf)
    psd = ft.psd2d(z, x, y, window='hann', zpf=zpf)
    iy, ix = np.unravel_index(np.argmax(psd), psd.shape)
    return kx[ix], ky[iy], psd, kx, ky


def test_peak_max_area_does_not_depend_on_the_zero_padding():
    # The maximum area was in pixels of the spectrum: with zpf=4 (16 times more pixels per peak), the contour of the
    # peak at -30 dB (115 px², 7 resolution cells) was too big for the default maximum area (100)
    peak_x, peak_y, psd, kx, ky = plane_wave_psd2d(zpf=4)
    contours = ft.peak_contour2d(peak_x, peak_y, psd, 30, x=kx, y=ky, zpf=4)
    unlimited = ft.peak_contour2d(peak_x, peak_y, psd, 30, x=kx, y=ky, peak_max_area=np.inf)
    assert len(contours) == len(unlimited) == 2
    assert [c.area for c in contours] == pytest.approx([c.area for c in unlimited])
    # in resolution cells, the contour of the peak (4 to 7 cells) is accepted whatever the zero padding
    for zpf in (1, 2, 4):
        peak_x, peak_y, psd, kx, ky = plane_wave_psd2d(zpf=zpf)
        cell = zpf * ft.step(kx) * zpf * ft.step(ky)
        contours = ft.peak_contour2d(peak_x, peak_y, psd, 30, x=kx, y=ky, zero_pad_factor=zpf, peak_max_area=10)
        unlimited = ft.peak_contour2d(peak_x, peak_y, psd, 30, x=kx, y=ky, peak_max_area=np.inf)
        assert [c.area for c in contours] == pytest.approx([c.area for c in unlimited])
        assert all(4 < c.area / cell < 10 for c in contours)
        power = ft.power_near_peak2d(peak_x, peak_y, psd, 30, x=kx, y=ky, zpf=zpf)
        assert np.sqrt(2 * power) == pytest.approx(0.5, rel=0.03)


@pytest.mark.parametrize('function', [ft.ft, ft.psd])
def test_ft_dispatcher_names_the_nffts_given(function):
    # The message of the error named the windows instead of the nffts
    with pytest.raises(NotImplementedError, match=r'nffts given \(\(4, 4\)\)'):
        function(np.ones((4, 4)), nffts=(4, 4))


### DATASAVING

@pytest.fixture
def ds(tmp_path):
    """The datasaving module, saving into a temporary directory"""
    with g2ltk.using(cache_directory=tmp_path / 'cache'):
        yield datasaving


def test_nuke_all_deletes_only_the_files_of_g2ltk(ds, tmp_path):
    # Every file of the save directory was deleted: with cache_directory set to a folder of other data, they were lost
    folder = tmp_path / 'my_data'
    (folder / 'subfolder').mkdir(parents=True)
    (folder / 'precious.txt').write_text('measurements')
    (folder / 'g2ltk_v1.3.4-psd-orphan.npz').write_bytes(b'')  # a data file without entry in the index
    with g2ltk.using(cache_directory=folder):
        ds.save_data(np.arange(3), {'datatype': 'psd', 'acquisition': 'acq'})
        ds.nuke_all()
    assert sorted(os.listdir(folder)) == ['precious.txt', 'subfolder']
    assert (folder / 'precious.txt').read_text() == 'measurements'


def test_nuke_all_deletes_a_save_directory_of_g2ltk_only(ds, tmp_path):
    ds.save_data(np.arange(3), {'datatype': 'psd', 'acquisition': 'acq'})
    assert os.path.isdir(tmp_path / 'cache')
    ds.nuke_all()
    assert not os.path.exists(tmp_path / 'cache')
    ds.nuke_all()  # nothing to delete


def test_fetch_does_not_return_data_saved_with_more_parameters(ds):
    # Fetching {psd, hann} returned the data saved with {psd, hann, zpf=4}
    ds.save_data(np.arange(4), {'datatype': 'psd', 'window': 'hann', 'zpf': 4})
    assert ds.fetch_saved_data({'datatype': 'psd', 'window': 'hann'}) is None
    np.testing.assert_array_equal(ds.fetch_saved_data({'datatype': 'psd', 'window': 'hann', 'zpf': 4}), np.arange(4))


def test_save_does_not_erase_data_saved_with_more_parameters(ds):
    # Saving {psd, hann} erased the data saved with {psd, hann, zpf=4}
    ds.save_data(np.arange(4), {'datatype': 'psd', 'window': 'hann', 'zpf': 4})
    ds.save_data(np.arange(3), {'datatype': 'psd', 'window': 'hann'})
    np.testing.assert_array_equal(ds.fetch_saved_data({'datatype': 'psd', 'window': 'hann', 'zpf': 4}), np.arange(4))
    np.testing.assert_array_equal(ds.fetch_saved_data({'datatype': 'psd', 'window': 'hann'}), np.arange(3))
    # saving again under the same parameters still replaces the data
    ds.save_data(np.arange(2), {'datatype': 'psd', 'window': 'hann'})
    np.testing.assert_array_equal(ds.fetch_saved_data({'datatype': 'psd', 'window': 'hann'}), np.arange(2))
    assert len(ds.get_index()) == 2


def test_datasaving_does_not_need_videoreading():
    # cache_parameters imported g2ltk.videoreading, which needs the optional dependencies g2ltk[video]
    code = ("import sys; from g2ltk import datasaving; "
            "assert datasaving.cache_parameters({'acquisition': 'acq.mp4'}) == {'acquisition': 'acq'}; "
            "assert 'g2ltk.videoreading' not in sys.modules and 'cv2' not in sys.modules")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_fetch_or_generate_does_not_modify_the_parameters(ds):
    # 'datatype' was added to the dict of the caller
    parameters = {'window': 'hann'}
    ds.fetch_or_generate_data_from_parameters('psd', parameters, data_generating_fn=lambda p: np.arange(3))
    assert parameters == {'window': 'hann'}


### VIDEOREADING

vr = pytest.importorskip('g2ltk.videoreading')


def test_computer_timestamps_units():
    # The computer time is stored in ms: 'ns' and 'us' divided by 10**6 and 10**3 instead of multiplying
    stamps = {'computer_time': np.array([1000, 2000], dtype=np.int64)}
    np.testing.assert_allclose(vr.get_computer_timestamps(stamps, unit='ns'), [1e9, 2e9])
    np.testing.assert_allclose(vr.get_computer_timestamps(stamps, unit='us'), [1e6, 2e6])
    np.testing.assert_allclose(vr.get_computer_timestamps(stamps, unit='ms'), [1000, 2000])
    np.testing.assert_allclose(vr.get_computer_timestamps(stamps, unit='s'), [1, 2])
    np.testing.assert_allclose(vr.get_computer_timestamps(stamps, unit='min'), [1 / 60, 2 / 60])


def test_camera_timestamps_units():
    # (they were right: checked along with the computer timestamps, that share their conversion)
    stamps = {'camera_time': np.array([5 * 10**9, 6 * 10**9, 7 * 10**9], dtype=np.int64)}  # ns
    np.testing.assert_allclose(vr.get_camera_timestamps(stamps, unit='s'), [0, 1, 2])
    np.testing.assert_allclose(vr.get_camera_timestamps(stamps, unit='ms'), [0, 1000, 2000])
    np.testing.assert_allclose(vr.get_camera_timestamps(stamps, unit='ns'), [0, 1e9, 2e9])


@pytest.mark.parametrize('function', [vr.get_camera_timestamps, vr.get_computer_timestamps])
def test_timestamps_unknown_unit_raises(function):
    # An unknown unit was printed, and the timestamps returned in another unit
    stamps = {'camera_time': np.array([0, 1], dtype=np.int64), 'computer_time': np.array([0, 1], dtype=np.int64)}
    with pytest.raises(ValueError, match='hours'):
        function(stamps, unit='hours')


def test_resize_frames_keeps_16_bits():
    # The frames were cast to uint8 first: 300 -> 44, 1000 -> 232
    frames = np.full((2, 3, 4), 1000, dtype=np.uint16)
    frames[1] = 65535
    resized = vr.resize_frames(frames, resize_factor=2)
    assert resized.dtype == np.uint16
    assert resized.shape == (2, 6, 8)
    np.testing.assert_array_equal(resized[0], 1000)
    np.testing.assert_array_equal(resized[1], 65535)
    assert vr.resize_frames(frames, resize_factor=1).dtype == np.uint16


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
@pytest.mark.parametrize('resize_factor', [2, 3, 4])
@pytest.mark.parametrize('bicubic', [False, True])
def test_pixel_coordinates_of_resized_frames(resize_factor, bicubic):
    # The coordinates were np.arange(n * f) / f, while cv2.resize aligns the centers of the pixels: after a resizing by
    # 2, the pixel 1 is at 0.25 original pixel, not 0.5
    height, width = vr.get_frame_geometry_gcv(gcv_path())
    # frames whose values are their x (or z) coordinate, in pixels
    x_ramp = np.broadcast_to(np.arange(width, dtype=float), (1, height, width))
    z_ramp = np.broadcast_to(np.arange(height, dtype=float)[:, np.newaxis], (1, height, width))
    x = vr.get_x_px(gcv_path(), resize_factor=resize_factor)
    z = vr.get_z_px(gcv_path(), resize_factor=resize_factor)
    inside = slice(2 * resize_factor, -2 * resize_factor)  # the edges are clamped
    # the bicubic interpolation of OpenCV does not give a linear ramp exactly (it ripples by ~0.05 pixel)
    atol = 0.05 if bicubic else 1e-9
    resized = vr.resize_frames(np.ascontiguousarray(x_ramp), resize_factor=resize_factor, bicubic=bicubic)[0]
    np.testing.assert_allclose(resized[inside, inside], np.broadcast_to(x[inside], resized[inside, inside].shape),
                               atol=atol)
    resized = vr.resize_frames(np.ascontiguousarray(z_ramp), resize_factor=resize_factor, bicubic=bicubic)[0]
    np.testing.assert_allclose(resized[inside, inside],
                               np.broadcast_to(z[inside, np.newaxis], resized[inside, inside].shape), atol=atol)
    np.testing.assert_array_equal(vr.get_x_px(gcv_path()), np.arange(width))


def test_resize_frames_of_a_dtype_opencv_cannot_resize():
    frames = np.full((1, 2, 2), 100_000, dtype=np.int64)
    resized = vr.resize_frames(frames, resize_factor=2)
    assert resized.dtype == np.float64
    np.testing.assert_array_equal(resized, 100_000)


def test_save_frames_to_video_refuses_values_beyond_8_bits(tmp_path):
    # 16-bit frames were silently wrapped around to 8 bits
    frames = np.full((2, 4, 4), 1000, dtype=np.uint16)
    with pytest.raises(ValueError, match='8-bit'):
        vr.save_frames_to_video(str(tmp_path / 'video'), frames)
    assert not os.path.exists(tmp_path / 'video.mkv')


def test_save_frames_to_video_in_a_folder_that_does_not_exist_raises(tmp_path):
    # OpenCV did not write anything, and "Video ... saved" was printed
    with pytest.raises(FileNotFoundError, match='does not exist'):
        vr.save_frames_to_video(str(tmp_path / 'no_folder' / 'video'), np.zeros((3, 16, 16), np.uint8))


def test_save_frames_to_video_with_a_codec_opencv_cannot_write_raises(tmp_path):
    with pytest.raises(OSError, match="'ZZZZ'"):
        vr.save_frames_to_video(str(tmp_path / 'video'), np.zeros((3, 16, 16), np.uint8), filetype='avi', codec='ZZZZ')


@pytest.mark.parametrize('filetype', ['mkv', 'avi', 'mp4'])
def test_save_frames_to_video_with_the_default_codecs(tmp_path, filetype):
    # The default codec of avi videos, H264, cannot be written by the opencv-python packages: nothing was written
    frames = np.zeros((3, 16, 16), np.uint8)
    frames[:, 4:12, 4:12] = 200
    vr.save_frames_to_video(str(tmp_path / 'video'), frames, filetype=filetype)
    import cv2
    video = cv2.VideoCapture(str(tmp_path / f'video.{filetype}'))
    assert video.isOpened() and int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    video.release()


def test_remove_background_of_frames_equal_to_it():
    # Frames equal to the background were divided by 0 (NaN)
    frames = np.full((2, 3, 3), 7, dtype=np.uint8)
    result = vr.remove_background_from_frames(frames, background=np.full((3, 3), 7.))
    np.testing.assert_array_equal(result, 0)


def gcv_path():
    return os.path.join(DATA_DIR, 'test_gcv')


def raw_frames():
    meta_geometry = vr.get_frame_geometry_gcv(gcv_path())
    raw = np.fromfile(os.path.join(DATA_DIR, 'test_gcv.gcv', 'rawvideo.raw'), dtype=np.uint8)
    return raw.reshape((-1, *meta_geometry))


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
@pytest.mark.parametrize('framenumbers', [[3, 2, 3], [0, 1, 0, 1], [5, 4], [18, 19, 20], [20], [0, 2, 4]])
def test_gcv_frames_in_any_order(framenumbers):
    # The frames were read in one go as soon as the largest step between frame numbers was 1: [3, 2, 3] gave 3, 4, 5
    np.testing.assert_array_equal(vr.get_frames_rawvideo(gcv_path(), np.array(framenumbers)),
                                  raw_frames()[framenumbers])


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
def test_gcv_frames_can_be_modified():
    frames = vr.get_frames(gcv_path(), framenumbers=[3, 4, 5])
    frames[0] = 0  # the consecutive frames were a read-only view of the bytes read


def write_gcv_with_missing_frames(folder, camera_numbers) -> str:
    """A gcv video of 256 x 256 frames (the meta of the test video), whose frames have these camera numbers"""
    gcv_folder = str(folder) + '.gcv'
    os.makedirs(gcv_folder)
    shutil.copy(os.path.join(DATA_DIR, 'test_gcv.gcv', 'metainfo.meta'), gcv_folder)
    with open(os.path.join(gcv_folder, 'stamps.stamps'), 'w') as stamps:
        for number in camera_numbers:
            stamps.write(f'{number}\t{number * 40_000_000}\t{number * 40}\n')
    np.zeros((len(camera_numbers), 256, 256), np.uint8).tofile(os.path.join(gcv_folder, 'rawvideo.raw'))
    return str(folder)


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
@pytest.mark.parametrize('framenumbers, missing', [
    ([3, 4], []),  # camera frames 6 and 7, after the missing ones
    ([0, 1, 2], []),
    ([2, 3], [[3, 4]]),
    (None, [[3, 4]]),
])
def test_gcv_missing_frames_among_framenumbers(tmp_path, framenumbers, missing):
    # The missing frames, numbered by the camera, were compared to the positions of the frames recorded: the frames 3
    # and 4 read (camera frames 6 and 7) were said to be missing
    acquisition_path = write_gcv_with_missing_frames(tmp_path / 'acq', [1, 2, 3, 6, 7])
    assert vr.missing_frames(acquisition_path) == [[3, 4]]
    assert vr.missing_frames_in_framenumbers(acquisition_path, framenumbers) == missing
    assert vr.are_there_missing_frames(acquisition_path, framenumbers) == bool(missing)


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
def test_gcv_missing_frames_beyond_the_number_of_frames_recorded(tmp_path):
    # Only the missing frames whose camera number was below the number of frames recorded were found among them
    acquisition_path = write_gcv_with_missing_frames(tmp_path / 'acq', [0, 1, 9])
    assert vr.missing_frames_in_framenumbers(acquisition_path) == [list(range(2, 9))]


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
def test_gcv_files_without_end_of_line_at_the_end(tmp_path):
    # The last character of each line was removed, assuming it was the end of line: the last line lost a digit
    acquisition_path = write_gcv_with_missing_frames(tmp_path / 'acq', [0, 1, 2])
    gcv_folder = acquisition_path + '.gcv'
    meta = [line for line in open(os.path.join(gcv_folder, 'metainfo.meta')).read().splitlines()
            if not line.startswith('captureFrequency')]
    with open(os.path.join(gcv_folder, 'metainfo.meta'), 'w') as meta_file:
        meta_file.write('\n'.join(meta + ['captureFrequency=100']))
    stamps_path = os.path.join(gcv_folder, 'stamps.stamps')
    with open(stamps_path, 'w') as stamps_file:
        stamps_file.write('0\t0\t1000\n1\t10000000\t1010\n2\t20000000\t1020')
    assert vr.retrieve_meta(acquisition_path)['captureFrequency'] == '100'
    assert vr.retrieve_meta(acquisition_path)['subRegionHeight'] == '256'
    np.testing.assert_array_equal(vr.retrieve_stamps(acquisition_path)['computer_time'], [1000, 1010, 1020])
    np.testing.assert_array_equal(vr.retrieve_stamps(acquisition_path)['camera_time'], [0, 10000000, 20000000])


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
def test_gcv_lines_that_cannot_be_parsed_are_warned_about(tmp_path):
    # The warning called customlog.throw_warning, which does not exist: AttributeError
    acquisition_path = write_gcv_with_missing_frames(tmp_path / 'acq', [0, 1])
    with open(os.path.join(acquisition_path + '.gcv', 'metainfo.meta'), 'a') as meta_file:
        meta_file.write('a line without equal sign\n\n')
    with open(os.path.join(acquisition_path + '.gcv', 'stamps.stamps'), 'a') as stamps_file:
        stamps_file.write('2\t80000000\n')
    with pytest.warns(g2ltk.G2LWarning, match='line 25'):
        assert vr.retrieve_meta(acquisition_path)['subRegionHeight'] == '256'
    with pytest.warns(g2ltk.G2LWarning, match='line 3'):
        assert len(vr.retrieve_stamps(acquisition_path)['framenumber']) == 2


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
@pytest.mark.parametrize('pixel_format', ['Mono12', '"Mono16"', '"RGB8"'])
def test_gcv_in_another_pixel_format_than_mono8_raises(tmp_path, pixel_format):
    # The raw video was always read with one byte per pixel: a Mono16 video gave twice its frames, all wrong
    acquisition_path = write_gcv_with_missing_frames(tmp_path / 'acq', [0, 1])
    meta_path = os.path.join(acquisition_path + '.gcv', 'metainfo.meta')
    meta = open(meta_path).read().replace('pixelFormat="Mono8"', f'pixelFormat={pixel_format}')
    open(meta_path, 'w').write(meta)
    assert vr.get_video_type(acquisition_path) == 'gcv'
    with pytest.raises(NotImplementedError, match=pixel_format.strip('"')):
        vr.get_frames(acquisition_path)
    with pytest.raises(NotImplementedError):
        vr.get_frames_rawvideo(acquisition_path, np.arange(2))


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
def test_gcv_without_pixel_format_is_mono8(tmp_path):
    acquisition_path = write_gcv_with_missing_frames(tmp_path / 'acq', [0, 1])
    meta_path = os.path.join(acquisition_path + '.gcv', 'metainfo.meta')
    meta = [line for line in open(meta_path).read().splitlines() if not line.startswith('pixelFormat')]
    open(meta_path, 'w').write('\n'.join(meta) + '\n')
    assert vr.get_frames(acquisition_path).shape == (2, 256, 256)


@pytest.mark.skipif(not os.path.isdir(DATA_DIR), reason='No test data')
def test_gcv_number_of_frames_with_two_rawvideo_files(tmp_path):
    # Two raw video files were not detected (the check was > 2)
    shutil.copytree(os.path.join(DATA_DIR, 'test_gcv.gcv'), tmp_path / 'acq.gcv')
    shutil.copy(tmp_path / 'acq.gcv' / 'rawvideo.raw', tmp_path / 'acq.gcv' / 'other.raw')
    with pytest.raises(ValueError, match='several raw video files'):
        vr.get_number_of_available_frames_rawvideo(str(tmp_path / 'acq'))


class FailingVideo:
    """A cv2.VideoCapture whose frames cannot be read"""
    def __init__(self):
        self.released = False

    def get(self, prop):
        import cv2
        return {cv2.CAP_PROP_FRAME_HEIGHT: 4, cv2.CAP_PROP_FRAME_WIDTH: 5}.get(prop, 0)

    def set(self, prop, value):
        return True

    def read(self):
        return False, None

    def release(self):
        self.released = True


@pytest.mark.parametrize('videotype', ['mp4', 'mkv', 'mov'])
def test_unreadable_frame_raises(videotype, monkeypatch):
    # A frame that could not be read was printed, and left as uninitialized memory in the frames returned
    import importlib
    module = importlib.import_module(f'g2ltk.videoreading.reading_{videotype}')
    video = FailingVideo()
    monkeypatch.setattr(module, f'capture_{videotype}', lambda acquisition_path: video)
    with pytest.raises(OSError, match='frame 2'):
        getattr(module, f'get_frames_{videotype}')('acq', np.array([2]))
    assert video.released


def write_tiff_video(folder, frames: np.ndarray, extension: str = '.tiff') -> str:
    from PIL import Image
    os.makedirs(folder)
    for i_frame, frame in enumerate(frames):
        Image.fromarray(frame).save(os.path.join(folder, f'img_{i_frame:04d}{extension}'))
    return str(folder)


def test_tif_extension(tmp_path):
    # Folders of .tif images were not recognized
    frames8 = (np.arange(2 * 6 * 5).reshape(2, 6, 5) % 256).astype(np.uint8)
    acquisition_path = write_tiff_video(tmp_path / 'dataset' / 'acq', frames8, extension='.tif')
    assert vr.is_this_a_t8(acquisition_path)
    np.testing.assert_array_equal(vr.get_frames_t8(acquisition_path, np.arange(2)), frames8)
    assert vr.find_available_tiffs(str(tmp_path / 'dataset')) == ['acq']


def test_tiff_frames_numbered_without_leading_zeros_are_in_order(tmp_path):
    # The images were sorted alphabetically: img_0, img_1, img_10, img_11, img_2...
    from PIL import Image
    folder = tmp_path / 'acq'
    folder.mkdir()
    for i_frame in [11, 0, 2, 10, 1, 9]:
        Image.fromarray(np.full((3, 4), i_frame, dtype=np.uint8)).save(folder / f'img_{i_frame}.tif')
    np.testing.assert_array_equal(vr.get_frames(str(folder))[:, 0, 0], [0, 1, 2, 9, 10, 11])


def test_empty_folder_is_not_a_tiff_video(tmp_path):
    # find_available_tiffs listed empty folders (np.prod of an empty list is 1)
    (tmp_path / 'empty').mkdir()
    assert vr.find_available_tiffs(str(tmp_path)) == []


def test_convert_tiff_to_gcv_computer_time_in_ms(tmp_path):
    # The mock computer time was written in us, but the stamps file stores it in ms
    frames8 = (np.arange(3 * 6 * 5).reshape(3, 6, 5) % 256).astype(np.uint8)
    acquisition_path = write_tiff_video(tmp_path / 'acq', frames8)
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=100., exposure_time=100)
    stamps = vr.retrieve_stamps(str(tmp_path / 'acq_gcv'))
    np.testing.assert_allclose(vr.get_computer_timestamps(stamps, unit='s'), [0, 0.01, 0.02])
    np.testing.assert_allclose(vr.get_camera_timestamps(stamps, unit='s'), [0, 0.01, 0.02])
    np.testing.assert_array_equal(vr.get_frames(str(tmp_path / 'acq_gcv')), frames8)


def frames_of_a_12_bit_camera():
    return (np.arange(3 * 12 * 10).reshape(3, 12, 10) * 11).astype(np.uint16)  # values up to 3949 < 4096


def test_convert_frames_to_8_bits():
    frames12 = frames_of_a_12_bit_camera()
    np.testing.assert_array_equal(vr.convert_frames_to_8_bits(frames12), frames12 >> 4)
    np.testing.assert_array_equal(vr.convert_frames_to_8_bits(frames12, bit_depth=16), frames12 // 256)
    assert vr.convert_frames_to_8_bits(frames12).dtype == np.uint8
    frames8 = np.arange(10, dtype=np.uint8)
    assert vr.convert_frames_to_8_bits(frames8) is frames8
    np.testing.assert_array_equal(vr.convert_frames_to_8_bits(np.array([0, 255], np.uint16)), [0, 255])
    with pytest.raises(ValueError, match='more than 10 bits'):
        vr.convert_frames_to_8_bits(frames12, bit_depth=10)
    with pytest.raises(ValueError, match='between 8 and 16'):
        vr.convert_frames_to_8_bits(frames12, bit_depth=17)
    with pytest.raises(TypeError):
        vr.convert_frames_to_8_bits(frames12.astype(float))


def test_t16_of_a_12_bit_camera_converted_to_gcv_and_video(tmp_path):
    # The 16-bit frames were divided by 256: those of a 12-bit camera (up to 4095) became almost black (up to 15)
    frames12 = frames_of_a_12_bit_camera()
    acquisition_path = write_tiff_video(tmp_path / 'acq', frames12)
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=50., exposure_time=100)
    np.testing.assert_array_equal(vr.get_frames(str(tmp_path / 'acq_gcv')), frames12 >> 4)
    vr.set_acquisition_frequency(acquisition_path, 50.)
    try:
        vr.save_acquisition_to_video(acquisition_path, do_timestamp=False)
        vr.save_acquisition_to_video(acquisition_path, do_timestamp=False, filetype='avi', bit_depth=16)
    finally:
        vr.set_acquisition_frequency(acquisition_path, None)
    np.testing.assert_array_equal(vr.get_frames(str(tmp_path / 'acq.mkv')), frames12 >> 4)  # FFV1 is lossless
    assert vr.get_frames(str(tmp_path / 'acq.mkv')).max() > 200


@pytest.mark.parametrize('subregion', [(2, 1, 7, 10), (None, 3, -2, None), (0, 0, 10, 12)])
def test_convert_tiff_to_gcv_with_a_subregion(tmp_path, subregion):
    # The meta file had the size of the whole images, the raw video the cropped frames: the gcv could not be read
    frames8 = (np.arange(3 * 12 * 10).reshape(3, 12, 10) % 256).astype(np.uint8)
    acquisition_path = write_tiff_video(tmp_path / 'acq', frames8)
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=100., exposure_time=100, subregion=subregion)
    gcv_path = str(tmp_path / 'acq_gcv')
    expected = vr.crop_frames(frames8, subregion)
    assert vr.get_geometry(gcv_path) == expected.shape
    np.testing.assert_array_equal(vr.get_frames(gcv_path), expected)
    meta = vr.retrieve_meta(gcv_path)
    assert int(meta['cameraRegionX']) == slice(subregion[0], subregion[2]).indices(10)[0]
    assert int(meta['cameraRegionY']) == slice(subregion[1], subregion[3]).indices(12)[0]


def test_convert_tiff_to_gcv_that_fails_leaves_no_gcv(tmp_path, monkeypatch):
    # A gcv partly written stayed, and the conversion could not be done again (FileExistsError)
    import g2ltk.videoreading.saving_videos as saving_videos
    acquisition_path = write_tiff_video(tmp_path / 'acq', np.zeros((2, 4, 5), dtype=np.uint8))

    class Unwritable(np.ndarray):
        """Frames whose raw video cannot be written"""
        def tofile(self, *args, **kwargs):
            raise OSError('disk full')
    get_frames = saving_videos.get_frames
    monkeypatch.setattr(saving_videos, 'get_frames', lambda *args, **kwargs: get_frames(*args, **kwargs).view(Unwritable))
    with pytest.raises(OSError, match='disk full'):
        vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=100., exposure_time=100)
    assert not os.path.exists(tmp_path / 'acq_gcv.gcv')
    monkeypatch.undo()
    vr.convert_tiff_to_gcv(acquisition_path, acquisition_frequency=100., exposure_time=100)  # it can be done again
    assert vr.get_frames(str(tmp_path / 'acq_gcv')).shape == (2, 4, 5)


def test_available_datasets_are_sorted(tmp_path):
    # The datasets were listed in the order of os.listdir, and the default one picked in that order
    for name in ['b', 'c', 'a']:
        (tmp_path / name).mkdir()
        (tmp_path / name / 'acq.mp4').symlink_to(os.path.abspath(os.path.join(DATA_DIR, 'test_mp4.mp4')))
    assert vr.find_available_datasets(str(tmp_path)) == ['a', 'b', 'c']


def test_create_worksheet_without_columns(tmp_path):
    # Creating a worksheet without columns iterated over None
    pd = pytest.importorskip('pandas')
    pytest.importorskip('openpyxl')
    dataset_path = tmp_path / 'dataset'
    dataset_path.mkdir()
    (dataset_path / 'acq1.mp4').symlink_to(os.path.abspath(os.path.join(DATA_DIR, 'test_mp4.mp4')))
    with pd.ExcelWriter(dataset_path / 'dataworkbook.xlsx', engine='openpyxl') as writer:
        pd.DataFrame([['header'], ['header'], ['acquisition'], ['acq1']]).to_excel(
            writer, sheet_name='metainfo', index=False, header=False)
    worksheet = vr.load_or_create_worksheet('dataset', 'results', root_path=str(tmp_path))
    assert list(worksheet['acquisition']) == ['acq1']

