from typing import Optional, Tuple, Dict, List
from functools import lru_cache
import numpy as np
import os # to navigate in the directories

from .. import customlog, throw_warning

from . import are_there_missing_frames, format_framenumbers, video_path_for_type

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['Meta', 'Stamps', 'find_available_gcv', 'gcv_path_of', 'is_this_a_gcv',
           'get_number_of_available_frames_gcv', 'get_acquisition_frequency_gcv',
           'get_acquisition_duration_gcv', 'get_times_gcv', 'get_frames_gcv', 'clear_gcv_cache',
           'retrieve_meta', 'get_frame_geometry_gcv', 'retrieve_stamps',
           'get_number_of_available_frames_stamps', 'missing_framenumbers_gcv', 'camera_framenumbers_gcv',
           'identify_missing_framenumbers', 'get_camera_timestamps', 'get_computer_timestamps',
           'get_monotonic_timebound', 'get_regularly_spaced_stamps',
           'get_number_of_available_frames_rawvideo', 'get_frames_rawvideo']

Meta = Dict[str, str]
Stamps = Dict[str, np.ndarray]

###### GEVCAPTURE VIDEO (gcv) READING

def find_available_gcv(dataset_path:str) ->List[str]:
    """Lists the gcv acquisitions of a dataset folder."""
    available_acquisitions = [f[:-4] for f in os.listdir(dataset_path) if f.endswith('.gcv') and is_this_a_gcv(os.path.join(dataset_path, f[:-4]))]
    available_acquisitions.sort()
    return available_acquisitions

def gcv_path_of(acquisition_path: str) -> str:
    """Path of the gcv folder of the acquisition. Raises if the acquisition path has the extension of another video type."""
    gcv_path = video_path_for_type(acquisition_path, 'gcv')
    if gcv_path is None:
        raise ValueError(f'{acquisition_path} has the extension of another video type: it is not a gcv.')
    return gcv_path

def is_this_a_gcv(acquisition_path:str) -> bool:
    """
    Checks if there is a GevCapture Video (GCV) for the given acquisition path.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    bool
    """
    customlog.log_subtrace(f'func: is_this_a_gcv ({acquisition_path})')
    gcv_path = video_path_for_type(acquisition_path, 'gcv')
    if gcv_path is None: return False  # the acquisition path has the extension of another video type
    # check that we indeed have a folder containing the right files
    if not os.path.isdir(gcv_path): return False
    # check that the folder contain the right number of files
    files = os.listdir(gcv_path)
    stampsfiles = [f for f in files if f.endswith('.stamps')]
    metafiles = [f for f in files if f.endswith('.meta')]
    # check that we have one stamp file
    if len(stampsfiles) != 1: return False
    if len(metafiles) != 1: return False
    if len(files) == 3:
        rawvideofiles = [f for f in files if f.endswith('.raw')]
        if len(rawvideofiles) != 1:
            customlog.log_trace(f'Video {acquisition_path}: {3} files: stamps, meta but no rawvideo?')
            return False
    elif len(files) == 2:
        # customlog.log_warning(f'Video {acquisition_path}: No rawvideo file!')
        customlog.log_trace(f'Video {acquisition_path}: It is a GCV without a rawvideo file!')
        return True
    else:
        customlog.log_trace(f'Video {acquisition_path}: {len(files)} files?! Too much to be a gcv.')
        return False
    return True

def get_number_of_available_frames_gcv(acquisition_path:str) -> int:
    """Returns the number of frames of a gcv video."""
    n_frames_stamps = get_number_of_available_frames_stamps(acquisition_path)
    n_frames_rawvideo = get_number_of_available_frames_rawvideo(acquisition_path)

    if (n_frames_stamps != n_frames_rawvideo) and (n_frames_rawvideo > 0):
        throw_warning(f'Video {acquisition_path}: The stamps file mentions {n_frames_stamps} frames while there are '
                      f'{n_frames_rawvideo} frames available in the raw video file.')
    if n_frames_rawvideo > 0:
        return n_frames_rawvideo
    return n_frames_stamps

def get_acquisition_frequency_gcv(acquisition_path:str) -> float:
    """Returns the acquisition frequency of a gcv video, in Hz, from its camera timestamps (from its meta file if frames are missing)."""
    meta_info = retrieve_meta(acquisition_path)
    freq_meta = float(meta_info['captureFrequency']) # Hz

    if are_there_missing_frames(acquisition_path):
        return freq_meta

    full_stamps = retrieve_stamps(acquisition_path)
    camera_timestamps = get_camera_timestamps(full_stamps, unit='s')

    # (the computer timestamps are too imprecise to be useful)
    freq_camera_timestamps = 1/np.mean(camera_timestamps[1:]-camera_timestamps[:-1])

    return float(freq_camera_timestamps)

def get_acquisition_duration_gcv(acquisition_path:str, framenumbers:np.ndarray, unit = None) -> float:
    """Returns the duration spanned by `framenumbers` in a gcv video."""
    full_stamps = retrieve_stamps(acquisition_path)
    camera_timestamps = get_camera_timestamps(full_stamps, unit=unit)

    camera_timestamps = camera_timestamps[framenumbers]

    return np.max(camera_timestamps) - np.min(camera_timestamps)

def get_times_gcv(acquisition_path:str, framenumbers:np.ndarray, unit=None) -> np.ndarray:
    """Returns the camera timestamps of `framenumbers` in a gcv video."""
    full_stamps = retrieve_stamps(acquisition_path)
    camera_timestamps = get_camera_timestamps(full_stamps, unit=unit)

    times = camera_timestamps[framenumbers]

    return times

def get_frames_gcv(acquisition_path:str, framenumbers:np.ndarray) -> np.ndarray:
    """Reads frames of a gcv video."""
    return get_frames_rawvideo(acquisition_path, framenumbers=framenumbers)

### CACHE

# The meta and stamps files are read once and kept in a cache: reading a frame needs them (number of frames, frame
# geometry), and parsing the stamps file of a long video takes time (~10 ms for 20 000 frames).
# The cache is keyed on the path, modification time and size of the file, so that a file that changed (a video
# recorded again, or still being recorded) is read again.
# 16 files of each kind are kept (the stamps of a video of 100 000 frames take ~2.4 MB).

def _file_version(path: str) -> Tuple[int, int]:
    """Modification time (ns) and size (bytes) of a file: the cached content of a file is read again when they change."""
    stat = os.stat(path)
    return stat.st_mtime_ns, stat.st_size

def clear_gcv_cache() -> None:
    """Forgets the meta and stamps files read until now: they will be read again."""
    _parse_meta_file.cache_clear()
    _parse_stamps_file.cache_clear()

### META READING

def retrieve_meta(acquisition_path: str) -> Meta:
    """Reads the meta file of a gcv video, as a dictionary."""
    gcv_path = gcv_path_of(acquisition_path)
    meta_filenames = [f for f in os.listdir(gcv_path) if f.endswith('.meta')]
    if len(meta_filenames) != 1:
        raise FileNotFoundError(f'The gcv video {acquisition_path} must have one meta file, not {len(meta_filenames)}')
    meta_path = os.path.join(gcv_path, meta_filenames[0])
    # a copy, so that changing the meta returned does not change the cached one
    return dict(_parse_meta_file(meta_path, *_file_version(meta_path)))

# The prefix of the fields of the meta files that are tags of tiff images (written by convert_tiff_to_gcv): their
# values are the texts of the tags, which can contain "="
_TIFF_FIELD_PREFIX = 'tiff:'

@lru_cache(maxsize=16)
def _parse_meta_file(meta_path: str, mtime_ns: int, size: int) -> Meta:
    """Content of a meta file. Cached: mtime_ns and size (see _file_version) are not used, but are part of the cache key."""
    meta:Meta = {}
    # the file exists (checked by retrieve_meta), and an OSError when reading it names it
    try:
        with open(meta_path, 'r') as meta_file:
            lines = meta_file.readlines()
    except UnicodeDecodeError as e:
        raise ValueError(f'The {meta_path} meta file is not a text file.') from e
    for i_line, line in enumerate(lines):
        # without the end of line, which the last line may not have
        line = line.rstrip('\r\n')
        if not line:
            continue
        if '=' in line:
            if line.count('=') > 1 and not line.startswith(_TIFF_FIELD_PREFIX):
                throw_warning(f'Ambiguity when parsing line {i_line + 1} of the {meta_path} meta file: is there a '
                              f'rogue "=" somewhere in it?')
            variable, value = line.split('=', 1)
            meta[variable] = value
        else:
            throw_warning(f'Could not parse line {i_line + 1} of the {meta_path} meta file: {line!r}')

    customlog.log_subtrace(f'Meta file {meta_path} read: meta={meta}')

    return meta

def get_frame_geometry_gcv(acquisition_path: str) -> Tuple[int, int]:
    """Returns the size (height, width) of the frames of a gcv video."""
    customlog.log_subtrace('func:get_frame_geometry_gcv')
    # returns the geometry from the metafile, in the format height, width (like the frames arrays, and mp4 and mov)
    meta:Meta = retrieve_meta(acquisition_path)

    usingROI = meta.get('usingROI', 'false') == 'true'
    camera_region_width  = int(meta.get('cameraRegionWidth', '0'))
    camera_region_height = int(meta.get('cameraRegionHeight', '0'))
    viewer_region_width  = int(meta.get('viewerRegionWidth', '0'))
    viewer_region_height = int(meta.get('viewerRegionHeight', '0'))

    legacy_width  = int(meta.get('subRegionWidth', '0'))
    legacy_height = int(meta.get('subRegionHeight', '0'))

    width:int  =  camera_region_width if not usingROI else viewer_region_width
    height:int =  camera_region_height if not usingROI else viewer_region_height
    if width  == 0: width = legacy_width
    if height == 0: height = legacy_height

    # OLD CODE
    # width:int = int(meta.get('subRegionWidth', '0'))
    # height:int = int(meta.get('subRegionHeight', '0'))

    customlog.log_debug(f'Video {acquisition_path}: Retrieved frame geometry from metafile.')
    customlog.log_trace(f'Video {acquisition_path}: Frame geometry: (h,w)=({height},{width})')

    return height, width

# The pixel formats of the gcv videos that can be read (one byte per pixel, grayscale). A gcv video without pixelFormat
# in its meta file (written by older versions of the acquisition programs) is Mono8.
_READABLE_PIXEL_FORMATS = ('Mono8',)


def _check_pixel_format(acquisition_path: str) -> None:
    """Raises NotImplementedError if the frames of the gcv video are not in a pixel format that can be read (Mono8)."""
    pixel_format = retrieve_meta(acquisition_path).get('pixelFormat', 'Mono8').strip().strip('"')
    if pixel_format not in _READABLE_PIXEL_FORMATS:
        raise NotImplementedError(f'The gcv video {acquisition_path} has the pixel format {pixel_format!r}: only the '
                                  f'gcv videos in {" or ".join(_READABLE_PIXEL_FORMATS)} (8-bit grayscale, one byte '
                                  f'per pixel) can be read for now.')


### STAMPS READING

def retrieve_stamps(acquisition_path:str) -> Stamps:
    """Gets all the stamps of a video
    """
    # get the info in the .stamps file
    # camera time is in ns and computer time in ms
    gcv_path = gcv_path_of(acquisition_path)
    stamps_filenames = [f for f in os.listdir(gcv_path) if f.endswith('.stamps')]
    if len(stamps_filenames) != 1:
        raise FileNotFoundError(f'The gcv video {acquisition_path} must have one stamps file, not {len(stamps_filenames)}')
    stamps_path = os.path.join(gcv_path, stamps_filenames[0])
    # copies, so that changing the stamps returned does not change the cached ones
    return {key: values.copy() for key, values in _parse_stamps_file(stamps_path, *_file_version(stamps_path)).items()}

@lru_cache(maxsize=16)
def _parse_stamps_file(stamps_path: str, mtime_ns: int, size: int) -> Stamps:
    """Content of a stamps file. Cached: mtime_ns and size (see _file_version) are not used, but are part of the cache key."""
    framenumber, camera_time, computer_time = [], [], []
    # the file exists (checked by retrieve_stamps), and an OSError when reading it names it
    try:
        with open(stamps_path, 'r') as stamps_file:
            lines = stamps_file.readlines()
    except UnicodeDecodeError as e:
        raise ValueError(f'The {stamps_path} stamps file is not a text file.') from e
    for i_line, line in enumerate(lines):
        # without the end of line, which the last line may not have
        fields = line.rstrip('\r\n').split('\t')
        if fields == ['']:
            continue
        if len(fields) == 3:
            framenumber.append(fields[0])     # The frame number given by the camera (int)
            camera_time.append(fields[1])     # The time given by the camera, in ns (int)
            computer_time.append(fields[2])   # The time given by the computer, in ms (int)
        else:
            throw_warning(f'Could not parse line {i_line + 1} of the {stamps_path} stamps file: {line!r}')
    #Todo: check if a typecasting error can happen here ?
    stamps:Stamps = {'framenumber': np.array(framenumber, dtype=int),
                     'camera_time': np.array(camera_time, dtype=np.int64),
                     'computer_time': np.array(computer_time, dtype=np.int64)}
    return stamps

def get_number_of_available_frames_stamps(acquisition_path: str) -> int:
    """Returns the number of frames listed in the stamps file of a gcv video."""
    full_stamps:Stamps = retrieve_stamps(acquisition_path)
    n_frames_tot:int = len(full_stamps['framenumber'])
    return n_frames_tot

def missing_framenumbers_gcv(acquisition_path: str) -> List:
    """
    Identifies missing frame in a GCV video using the timestamps.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    list of list of int
        the missing frames, by chunks of consecutive frames, in the numbering of the camera from the first frame
        recorded (0) (see camera_framenumbers_gcv): they are not positions among the frames recorded.
    """
    full_stamps = retrieve_stamps(acquisition_path)
    framenumbers = full_stamps['framenumber']
    gaps = framenumbers[1:] - framenumbers[:-1] - 1
    missing_gaps = gaps[np.where(gaps != 0)[0]]
    first_missing_frames = framenumbers[np.where(gaps != 0)[0]]+1
    first_missing_frames -= framenumbers[0] # relative numerotation of framenumbers
    all_missing_chunks = []
    for i in range(len(missing_gaps)):
        all_missing_chunks.append([])
        for j in range(missing_gaps[i]):
            all_missing_chunks[i].append(int(first_missing_frames[i] + j))
    customlog.log_trace(f'Missing frames for {acquisition_path}:')
    customlog.log_trace(f'{all_missing_chunks}')
    return all_missing_chunks

def camera_framenumbers_gcv(acquisition_path: str) -> np.ndarray:
    """
    The numbers given by the camera to the frames recorded in a gcv video, from the first one (0).

    The frame at position i (framenumber i of get_frames) has the camera number camera_framenumbers_gcv(...)[i]: it is
    i until the first missing frame, and larger after it (see missing_framenumbers_gcv).

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    np.ndarray
        the camera numbers of the frames recorded, in the order of the video
    """
    framenumbers = retrieve_stamps(acquisition_path)['framenumber']
    return framenumbers - framenumbers[0]


def identify_missing_framenumbers(framenumbers:np.ndarray) -> np.ndarray:
    """
    Identifies missing frame using the timestamps.

    For example, if framenumbers is [1, 2, 3, 7, 8, 9, 11], then it logs (trace level)::

        Missing frames numbered from 4 to 6 (3 missing frames)
        Missing frame number 10

    and (debug level)::

        Total: 4 missing frames

    and the function returns [4 5 6 10]

    Parameters
    ----------
    framenumbers : np.ndarray
        the frame numbers, in increasing order

    Returns
    -------
    np.ndarray
        the missing frame numbers
    """
    # Here MF means missing frame (abbreviated for better code lisibility)
    arg_MF = np.where((framenumbers[1:] - framenumbers[:-1]) != 1)[0]
    MF = np.array([], dtype=int)
    for i_MF in arg_MF.astype(int):
        # for each bunch of MFs
        first_MF = framenumbers[i_MF] + 1
        last_MF = framenumbers[i_MF + 1] - 1
        number_of_MFs = last_MF - first_MF + 1
        if number_of_MFs > 1:
            customlog.log_trace(f'Missing frames numbered from {first_MF} to {last_MF} ({number_of_MFs} missing frames)')
        elif number_of_MFs == 1:
            customlog.log_trace(f'Missing frame number {first_MF}')
        else:
            raise ValueError(f'Non-increasing framenumbers: {framenumbers[i_MF]} followed by {framenumbers[i_MF + 1]}')
        MF = np.concatenate((MF, np.arange(first_MF, last_MF + 1, dtype=int)))
    if len(MF) > 0:
        customlog.log_debug(f'Total: {len(MF)} missing frames')

    return MF

# Number of nanoseconds in each time unit, as integers so that the conversions of the stamps are exact
_NS_PER_UNIT = {'ns': 1, 'us': 10**3, 'ms': 10**6, 's': 10**9, 'min': 60 * 10**9}

def _ns_per_unit(unit: str) -> int:
    """Number of nanoseconds in a time unit, for the conversion of the timestamps."""
    if unit not in _NS_PER_UNIT:
        raise ValueError(f'Unrecognized time unit: {unit!r}. Use one of {list(_NS_PER_UNIT)}.')
    return _NS_PER_UNIT[unit]

def get_camera_timestamps(stamps:Stamps, unit:Optional[str] = 's') -> np.ndarray:
    """Returns the camera timestamps of the stamps of a gcv video, from the first frame (in s by default)."""
    if unit is None: # default unit
        unit = 's'
    # the camera time is stored in ns
    camera_timestamps:np.ndarray = stamps['camera_time'].copy()
    camera_timestamps -= camera_timestamps[0] # start of the video is time 0

    return camera_timestamps / _ns_per_unit(unit)

def get_computer_timestamps(stamps:Stamps, unit:Optional[str] = 's') -> np.ndarray:
    """Returns the computer timestamps of the stamps of a gcv video (in s by default)."""
    if unit is None: # default unit
        unit = 's'
    # the computer time is stored in ms: converted to ns (integers, exact), then to the unit
    computer_timestamps:np.ndarray = stamps['computer_time'].astype(np.int64) * _NS_PER_UNIT['ms']

    return computer_timestamps / _ns_per_unit(unit)

def get_monotonic_timebound(acquisition_path:str, framenumbers:Optional[np.ndarray]=None, unit=None) -> Tuple[float, float]:
    """Returns the computer times of the first and last of `framenumbers` in a gcv video."""
    framenumbers = format_framenumbers(acquisition_path, framenumbers)

    # Retrieve the frames
    times = get_computer_timestamps(retrieve_stamps(acquisition_path), unit=unit)

    good_times:np.ndarray = times[framenumbers]

    return float(good_times[0]), float(good_times[-1])

def get_regularly_spaced_stamps(full_stamps:Stamps, start_framenumber:int = 0, end_framenumber:int = -1, interval:int  = 1) -> Stamps:
    """
    The stamps of regularly spaced frames, among all the stamps of a gcv video.

    The frames are numbered like the missing frames (see missing_frames and camera_framenumbers_gcv): by the camera,
    from the first frame recorded (0). The frames selected are evenly spaced in time, but some of them can be missing.

    Parameters
    ----------
    full_stamps : dict
        All the stamps of the video (see retrieve_stamps)
    start_framenumber : int, optional
        The first frame, numbered by the camera from the first frame recorded. Default is 0, the first frame recorded.
    end_framenumber : int, optional
        The last frame, numbered by the camera from the first frame recorded. Default is -1, for the last frame recorded.
    interval : int, optional
        The number of frames from one frame selected to the next. Default is 1.

    Returns
    -------
    dict
        the stamps (as in the stamps file) of the frames from start_framenumber to end_framenumber, every interval
        frames: fewer if some of them are missing (warned about)

    Raises
    ------
    IndexError
        If start_framenumber or end_framenumber are negative, or if start_framenumber is after the last frame.
    ValueError
        If start_framenumber is after end_framenumber, or interval is not positive.
    """
    # numbered by the camera from the first frame recorded (0), like the missing frames (see camera_framenumbers_gcv)
    all_framenumbers = full_stamps['framenumber'] - full_stamps['framenumber'][0]
    last_framenumber = all_framenumbers[-1]
    # Putting end_frame = -1 means the end frame is the last frame
    if end_framenumber == -1:
        end_framenumber = last_framenumber

    ### Check that the frames we are asking for makes sense
    if start_framenumber < 0:
        raise IndexError(f'The requested start frame ({start_framenumber}) is negative')
    if end_framenumber < 0:
        raise IndexError(f'The requested end frame ({end_framenumber}) is negative')
    if start_framenumber > last_framenumber:
        raise IndexError(f'The requested start frame ({start_framenumber}) is after the last recorded frame ({last_framenumber})')
    if start_framenumber > end_framenumber:
        raise ValueError(f'The requested start frame ({start_framenumber}) is after the requested end frame ({end_framenumber})')
    if interval < 1:
        raise ValueError(f'The interval between the frames ({interval}) must be positive')
    if end_framenumber > last_framenumber:
        throw_warning(f'The requested end frame ({end_framenumber}) is after the last recorded frame '
                      f'({last_framenumber}): the frames are selected up to it, you might get fewer frames than '
                      f'expected.')
        end_framenumber = last_framenumber

    ### Check for missing frames, among those requested
    missing_framenumbers = identify_missing_framenumbers(all_framenumbers)
    requested_framenumbers = np.arange(start_framenumber, end_framenumber + 1, interval)
    missing_requested = np.intersect1d(requested_framenumbers, missing_framenumbers)
    if len(missing_requested) > 0:
        throw_warning(f'The frames {missing_requested.tolist()} requested are missing: the frames returned are not '
                      f'evenly spaced.')

    frames_correctly_spaced = (all_framenumbers - start_framenumber) % interval == 0
    frames_after_start = all_framenumbers >= start_framenumber
    frames_before_end = all_framenumbers <= end_framenumber
    valid_frames = frames_correctly_spaced & frames_after_start & frames_before_end

    stamps_wanted = {key: values[valid_frames] for key, values in full_stamps.items()}

    # The frames start, start + interval, ... up to end: fewer only if some of them are missing (warned above)
    n_frames_asked_for = (end_framenumber - start_framenumber) // interval + 1
    n_frames_returned = len(stamps_wanted['framenumber'])
    if n_frames_returned != n_frames_asked_for:
        customlog.log_debug(f'{n_frames_returned} frames returned instead of {n_frames_asked_for}, since some are missing')

    return stamps_wanted


## RAWVIDEO READING

def get_number_of_available_frames_rawvideo(acquisition_path: str) -> int:
    """Returns the number of frames in the raw video file of a gcv video."""
    gcv_path = gcv_path_of(acquisition_path)

    rawvideofiles = [f for f in os.listdir(gcv_path) if f.endswith('.raw')]
    if len(rawvideofiles) == 0:
        # At this point, we were already warned a dozen times by is_this_a_gcv, so no need to spam the user
        # customlog.log_warning(f'Video {acquisition_path}: No rawvideo frames available.')
        return 0
    elif len(rawvideofiles) > 1:
        raise ValueError(f'The gcv video {acquisition_path} has several raw video files: {rawvideofiles}')

    _check_pixel_format(acquisition_path)  # the number of frames depends on the number of bytes per pixel
    rawvideo_filename = rawvideofiles[0]
    rawvideo_path = os.path.join(gcv_path, rawvideo_filename)
    if not(os.path.isfile(rawvideo_path)):
        throw_warning(f'Video {acquisition_path}: No rawvideo file.')
        return 0
    file_size:int = os.path.getsize(rawvideo_path)

    img_h, img_w = get_frame_geometry_gcv(acquisition_path)
    img_s:int = img_w * img_h
    if img_s == 0:
        throw_warning(f'Video {acquisition_path}: its meta file gives no frame size (cameraRegionWidth and '
                      f'cameraRegionHeight, or subRegionWidth and subRegionHeight): the frames of its raw video file '
                      f'cannot be counted')
        return 0
    n_frames_tot:int = file_size // img_s
    if file_size % img_s != 0:
        throw_warning(f'Video {acquisition_path}: Bad formatting of rawvideo file')
    return n_frames_tot

def get_frames_rawvideo(acquisition_path:str, framenumbers:np.ndarray) -> np.ndarray:
    """
    Reads frames from the raw video file of a gcv video.

    Only the requested frames are read from the file: consecutive frame numbers in one read, the others one by one.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition
    framenumbers : np.ndarray
        the numbers of the frames to read (valid ones, see format_framenumbers)

    Returns
    -------
    np.ndarray
        the frames (uint8), shaped (len(framenumbers), height, width)

    Raises
    ------
    NotImplementedError
        If the pixel format of the video is not Mono8 (e.g. Mono12, Mono16 or a color format).
    ValueError
        If the meta file gives no frame size.
    """
    _check_pixel_format(acquisition_path)
    height, width = get_frame_geometry_gcv(acquisition_path)
    if height * width == 0:
        raise ValueError(f'The frames of the gcv video {acquisition_path} cannot be read: its meta file gives no frame '
                         f'size (cameraRegionWidth and cameraRegionHeight, or subRegionWidth and subRegionHeight)')
    framenumbers = np.asarray(framenumbers, dtype=np.int64)
    length:int = len(framenumbers)

    bytes_per_image:int = width * height

    frames = np.empty([length, height, width], np.uint8)

    gcv_path = gcv_path_of(acquisition_path)
    rawvideo_filenames = [f for f in os.listdir(gcv_path) if f.endswith('.raw')]
    if len(rawvideo_filenames) != 1:
        raise FileNotFoundError(f'The gcv video {acquisition_path} has {len(rawvideo_filenames)} raw video files: '
                                f'its frames can be read only from one')
    rawvideo_path = os.path.join(gcv_path, rawvideo_filenames[0])

    with open(rawvideo_path, 'rb') as file:
        if length > 1 and np.all(np.diff(framenumbers) == 1):
            # consecutive frames: a single read, of these frames only
            file.seek(int(framenumbers[0]) * bytes_per_image)
            n_bytes_read = file.readinto(frames)
            if n_bytes_read != frames.nbytes:
                raise EOFError(f'Video {acquisition_path}: the rawvideo file ends before frame '
                               f'{framenumbers[0] + n_bytes_read // bytes_per_image}.')
        else:
            for i_framenumber, framenumber in enumerate(framenumbers):
                file.seek(int(framenumber) * bytes_per_image)
                n_bytes_read = file.readinto(frames[i_framenumber])
                if n_bytes_read != bytes_per_image:
                    raise EOFError(f'Video {acquisition_path}: the rawvideo file ends before frame {framenumber}.')

    return frames
