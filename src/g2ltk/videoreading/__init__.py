import os
import numbers
from functools import lru_cache
from typing import Optional, Tuple, List, Union, Dict

from g2ltk._optional import require_extra
require_extra('g2ltk.videoreading', 'video', {'cv2': 'opencv-python-headless', 'PIL': 'pillow'})

import cv2
import numpy as np

from g2ltk import customlog
from g2ltk import settings

# The verbosity of g2ltk can also be set from here (videoreading.set_verbose('debug')): it applies to all of g2ltk
from g2ltk.customlog import set_verbose, verbosity

# The public names of g2ltk.videoreading
__all__ = ['VIDEOTYPES', 'TIME_UNITS', 'warn_if_no_video', 'is_this_a_video', 'video_path_for_type',
           'find_available_videos', 'set_default_root_path', 'describe_root_path', 'is_this_a_dataset',
           'find_available_datasets', 'find_default_dataset', 'find_dataset', 'generate_dataset_path',
           'describe_dataset', 'find_default_acquisition', 'generate_acquisition_path', 'resolve_acquisition_path',
           'describe_acquisition', 'get_video_type', 'get_number_of_available_frames', 'get_acquisition_frequency',
           'seconds_to', 'get_acquisition_duration', 'format_framenumbers', 'get_t_frames', 'get_times', 'get_t_s',
           'get_t_ms', 'get_recording_settings', 'missing_frames', 'missing_frames_in_framenumbers',
           'are_there_missing_frames', 'get_geometry', 'get_z_px', 'get_x_px', 'get_x_mm', 'get_x_m', 'get_x_um',
           'get_frames', 'get_frame', 'remove_background_from_frames', 'remove_background_from_frame', 'crop_frames',
           'crop_frame', 'resize_frames', 'resize_frame', 'convert_frames_to_8_bits',
           # also available here: from g2ltk._acquisition_paths and g2ltk.customlog
           'VIDEO_EXTENSIONS', 'split_acquisition_path', 'set_verbose', 'verbosity',
           # from g2ltk.videoreading.reading_gcv
           'Meta', 'Stamps', 'find_available_gcv', 'gcv_path_of', 'is_this_a_gcv', 'get_number_of_available_frames_gcv',
           'get_acquisition_frequency_gcv', 'get_acquisition_duration_gcv', 'get_times_gcv', 'get_frames_gcv',
           'clear_gcv_cache', 'retrieve_meta', 'get_frame_geometry_gcv', 'retrieve_stamps',
           'get_number_of_available_frames_stamps', 'missing_framenumbers_gcv', 'camera_framenumbers_gcv',
           'identify_missing_framenumbers', 'get_camera_timestamps', 'get_computer_timestamps',
           'get_monotonic_timebound', 'get_regularly_spaced_stamps', 'get_number_of_available_frames_rawvideo',
           'get_frames_rawvideo',
           # from g2ltk.videoreading.reading_tiffs
           'find_available_tiffs', 'find_available_t16', 'find_available_t8', 'is_this_a_tiff', 'is_this_a_t16',
           'is_this_a_t8', 'get_number_of_available_frames_t16', 'get_number_of_available_frames_t8', 'get_frames_t16',
           'get_frames_t8', 'set_acquisition_frequency', 'get_acquisition_frequency_t16',
           'get_acquisition_frequency_t8',
           # from g2ltk.videoreading.reading_videotags
           'parse_recording_settings', 'recorded_capture_frequency', 'recorded_lost_frames',
           'get_recording_settings_of_file', 'read_mkv_tag_strings', 'read_mp4_tag_strings',
           # from g2ltk.videoreading.reading_mkv
           'find_available_mkv', 'is_this_a_mkv', 'capture_mkv', 'get_number_of_available_frames_mkv',
           'get_recording_settings_mkv', 'get_acquisition_frequency_mkv', 'get_frame_geometry_mkv', 'get_frames_mkv',
           # from g2ltk.videoreading.reading_mp4
           'find_available_mp4', 'is_this_a_mp4', 'capture_mp4', 'get_number_of_available_frames_mp4',
           'get_recording_settings_mp4', 'get_acquisition_frequency_mp4', 'get_frame_geometry_mp4', 'get_frames_mp4',
           # from g2ltk.videoreading.reading_mov
           'find_available_mov', 'is_this_a_mov', 'capture_mov', 'get_number_of_available_frames_mov',
           'get_acquisition_frequency_mov', 'get_frame_geometry_mov', 'get_frames_mov',
           # from g2ltk.videoreading.reading_avi
           'find_available_avi', 'is_this_a_avi', 'capture_avi', 'get_number_of_available_frames_avi',
           'get_acquisition_frequency_avi', 'get_frame_geometry_avi', 'get_frames_avi',
           # from g2ltk.videoreading.saving_videos
           'save_frames_to_video', 'save_acquisition_to_video', 'save_all_gcv_videos', 'convert_tiff_to_gcv']

# Custom typing
Framenumbers = Optional[Union[np.ndarray, List[int]]]
Subregion = Optional[
    Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]]  #  start_x, start_y, end_x, end_y


#### GENERAL VIDEO READING

def warn_if_no_video(acquisition_path: str) -> None:
    """
    Logs a warning if there is no video at the acquisition path.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition
    """
    if not (is_this_a_video(acquisition_path)):
        customlog.log_warning(f'No video named {acquisition_path} exists !')

def is_this_a_video(acquisition_path: Optional[str] = None,
                    *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> bool:
    """
    Checks if there is a video of any kind for the given acquisition, designated like in the functions reading videos:
    either by its path (acquisition_path, as first argument), or with the keywords dataset, acquisition and root_path

        is_this_a_video('path/to/dataset/acq')  or  is_this_a_video(dataset='dataset', acquisition='acq')

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset)

    Returns
    -------
    bool
    """
    return get_video_type(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path) is not None

# Video types that find_available_videos can look for ('mkv' is a losslessly compressed video, with codec FFV1; 'mp4',
# 'mov' and 'avi' are videos with any codec that OpenCV reads), in the order in which they are looked for
VIDEOTYPES = ['gcv', 't16', 't8', 'mkv', 'mp4', 'mov', 'avi']

# The extension of each video type stored as a file or folder with an extension, and split_acquisition_path, are in
# g2ltk._acquisition_paths, so that g2ltk.datasaving can use them without the optional dependencies of videoreading
from g2ltk._acquisition_paths import VIDEO_EXTENSIONS, split_acquisition_path

def video_path_for_type(acquisition_path: str, videotype: str) -> Optional[str]:
    """
    Path of the file (or folder, for gcv) holding the video of the given type for this acquisition path.

    If the acquisition path has no extension, the extension of the video type is appended.
    If it has the extension of this video type, it is used as is.
    If it has the extension of another video type, there is no video of this type: returns None.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition
    videotype : str
        one of the keys of VIDEO_EXTENSIONS

    Returns
    -------
    str or None
    """
    base, explicit_videotype = split_acquisition_path(acquisition_path)
    if explicit_videotype is None:
        return base + VIDEO_EXTENSIONS[videotype]
    if explicit_videotype == videotype:
        return acquisition_path.rstrip('/\\') or acquisition_path
    return None

def _video_file_of_type(acquisition_path: str, videotype: str) -> Optional[str]:
    """The path of the file or folder that would hold the video of this type, or None if the extension excludes it."""
    if videotype in ('t16', 't8'):
        # folders of tiff images, without extension
        return acquisition_path if split_acquisition_path(acquisition_path)[1] is None else None
    return video_path_for_type(acquisition_path, videotype)

def _candidate_videotypes(acquisition_path: str) -> List[str]:
    """
    The video types that an acquisition can have, in the order of VIDEOTYPES, from the extension of its path and the
    files and folders that exist, without opening them: an acquisition path with the extension of a video type can
    only be of this type, and an acquisition without extension only of the types whose file or folder exists.
    """
    candidates = []
    for videotype in VIDEOTYPES:
        path = _video_file_of_type(acquisition_path, videotype)
        if path is None:
            continue
        is_a_folder = videotype in ('gcv', 't16', 't8')
        if (os.path.isdir(path) if is_a_folder else os.path.isfile(path)):
            candidates.append(videotype)
    return candidates

def _video_files_signature(acquisition_path: str) -> Tuple:
    """
    The candidate video types of an acquisition (see _candidate_videotypes), with the modification time and size of
    their file or folder (and of the first image of a tiff folder): the key under which its video type is cached.
    """
    signature = []
    for videotype in _candidate_videotypes(acquisition_path):
        path = _video_file_of_type(acquisition_path, videotype)
        paths = [path]
        if videotype in ('t16', 't8'):
            images = sorted(os.listdir(path))
            paths += [os.path.join(path, images[0])] if images else []
        try:
            stats = tuple((os.path.abspath(p), os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in paths)
        except OSError:  # removed in the meantime
            continue
        signature.append((videotype, stats))
    return tuple(signature)

@lru_cache(maxsize=256)
def _detect_video_type(acquisition_path: str, signature: Tuple) -> Optional[str]:
    """
    The video type of an acquisition: the first of its candidate types (in signature) that it really is.

    Cached: the signature (see _video_files_signature) is part of the key, so that the files that changed (or that
    appeared) are checked again.
    """
    for videotype, _ in signature:
        if _TYPE_CHECKERS[videotype](acquisition_path):
            return videotype
    return None

def find_available_videos(dataset: Optional[str] = None, root_path: Optional[str] = None,
                          videotype: Optional[str] = None) -> List[str]:
    """
    Lists the available videos of a dataset.

    Parameters
    ----------
    dataset : str, optional
        name of the dataset. The default is the only dataset of the root path (see find_default_dataset).
    root_path : str, optional
        folder containing the dataset. The default is g2ltk.settings.root_path.
    videotype : str, optional
        the type of videos to list: one of VIDEOTYPES ('gcv', 't16', 't8', 'mkv', 'mp4', 'mov', 'avi'), 'tiff' (t16
        and t8) or 'all'. The default (None) is all the types.

    Returns
    -------
    list of str
        the names of the acquisitions, sorted, without their extension

    Raises
    ------
    NotADirectoryError
        If the dataset is not a folder.
    ValueError
        If videotype is not one of the types above.
    """
    if root_path is None:
        root_path = settings.root_path
    if dataset is None:
        dataset = find_default_dataset(root_path)
    dataset_path = generate_dataset_path(dataset, root_path=root_path)
    if not os.path.isdir(dataset_path):
        raise NotADirectoryError(f'Cannot find videos in dataset {dataset}: {dataset_path} is not a directory')

    customlog.log_subtrace(f'Finding available videos of type {videotype or VIDEOTYPES} at {dataset_path}')

    if videotype is None or videotype == 'all':
        available_acquisitions = []
        for subtype in VIDEOTYPES:
            available_acquisitions += find_available_videos(dataset=dataset, root_path=root_path, videotype=subtype)
    elif videotype == 'tiff':
        available_acquisitions = []
        for subtype in ['t8', 't16']:
            available_acquisitions += find_available_videos(dataset=dataset, root_path=root_path, videotype=subtype)
    elif videotype == 'gcv':
        available_acquisitions = find_available_gcv(dataset_path)
    elif videotype == 't16':
        available_acquisitions = find_available_t16(dataset_path)
    elif videotype == 't8':
        available_acquisitions = find_available_t8(dataset_path)
    elif videotype == 'mkv':
        available_acquisitions = find_available_mkv(dataset_path)
    elif videotype == 'mp4':
        available_acquisitions = find_available_mp4(dataset_path)
    elif videotype == 'mov':
        available_acquisitions = find_available_mov(dataset_path)
    elif videotype == 'avi':
        available_acquisitions = find_available_avi(dataset_path)
    else:
        raise ValueError(f"Unsupported video type {videotype!r}: use one of {VIDEOTYPES}, 'tiff' or 'all'.")
    available_acquisitions.sort()
    return available_acquisitions


### ROOT PATH MANAGEMENT
# The default root path is g2ltk.settings.root_path

def set_default_root_path(root_path: Optional[str] = None) -> None:
    """
    Sets the root path that is used by default to find datasets: the same as ``g2ltk.settings.root_path = root_path``.

    Parameters
    ----------
    root_path : str, optional
        the folder containing the datasets. None leaves the default root path unchanged.

    Raises
    ------
    NotADirectoryError
        If root_path is not a directory.
    """
    if root_path is None:
        return
    settings.root_path = root_path

def describe_root_path(root_path: Optional[str] = None) -> None:
    """
    Logs the available datasets of a root path (at the info level).

    Parameters
    ----------
    root_path : str, optional
        the folder containing the datasets. The default is g2ltk.settings.root_path.
    """
    if root_path is None:
        root_path = settings.root_path
    available_datasets = find_available_datasets(root_path=root_path)
    customlog.log_info(f'Available datasets: {available_datasets}')
    pass


### DATASET MANAGEMENT
def is_this_a_dataset(dataset=None, root_path: Optional[str] = None) -> bool:
    """
    Checks if there is a video in the dataset

    Parameters
    ----------
    dataset : str, optional
        name of the dataset (a folder of the root path)
    root_path : str, optional
        folder containing the dataset. The default is g2ltk.settings.root_path.

    Returns
    -------
    bool
        whether the dataset is a folder of the root path containing at least one video
    """
    if root_path is None:
        root_path = settings.root_path
    if dataset is None:
        return False
    if not os.path.isdir(os.path.join(root_path, dataset)):
        customlog.log_trace(
            f'is_this_a_dataset: {dataset} from root path {root_path} is not a dataset: {os.path.join(root_path, dataset)} is not a directory')
        return False
    if len(find_available_videos(dataset=dataset, root_path=root_path)) < 1:
        customlog.log_trace(
            f'is_this_a_dataset: {dataset} from root path {root_path} is not a dataset: {os.path.join(root_path, dataset)} contans no video')
        return False
    return True

def find_available_datasets(root_path: Optional[str] = None) -> List[str]:
    """
    Find datasets from the root path.

    Parameters
    ----------
    root_path : str, optional
        the folder containing the datasets. The default is g2ltk.settings.root_path.

    Returns
    -------
    list of str
        the names of the datasets (the folders of the root path containing videos), sorted
    """
    if root_path is None:
        root_path = settings.root_path
    customlog.log_trace(f'find_available_datasets: Possible datasets in {root_path}: {os.listdir(root_path)}')
    available_datasets = sorted(d for d in os.listdir(root_path) if is_this_a_dataset(d, root_path=root_path))
    customlog.log_debug(f'Found {len(available_datasets)} dataset(s) in {root_path}')
    customlog.log_subtrace(f'find_available_datasets: Dataset found: {available_datasets} in {root_path}')
    return available_datasets

def find_default_dataset(root_path: Optional[str]):
    """
    Finds a default dataset from the root path.

    Parameters
    ----------
    root_path : str, optional
        the folder containing the datasets. The default is g2ltk.settings.root_path.

    Returns
    -------
    str
        the only dataset of the root path (the first one, with a warning, if there are several)

    Raises
    ------
    FileNotFoundError
        If the root path contains no dataset.
    """
    if root_path is None:
        root_path = settings.root_path
    dataset = None
    available_datasets = find_available_datasets(root_path)
    if len(available_datasets) == 1:
        dataset = available_datasets[0]
        customlog.log_info(f'Auto-selected dataset {dataset}')
    elif len(available_datasets) > 1:
        customlog.log_warning(f'Several datasets available: {available_datasets}')
        dataset = available_datasets[0]
        customlog.log_info(f'Auto-selected dataset {dataset}')
    else:
        raise FileNotFoundError(f'No dataset (folder containing videos) in the root path {root_path}')
    return dataset

def find_dataset(dataset: Optional[str] = None, root_path: Optional[str] = None):
    """
    Returns the current dataset, or the default one if None is provided.

    Parameters
    ----------
    dataset : str, optional
        name of the dataset. The default is the only dataset of the root path (see find_default_dataset).
    root_path : str, optional
        folder containing the dataset. The default is g2ltk.settings.root_path.

    Returns
    -------
    str
        the dataset

    Raises
    ------
    FileNotFoundError
        If it is not a dataset of the root path, or if there is none to auto-select.
    """
    if dataset is None:
        dataset = find_default_dataset(root_path)
    if not is_this_a_dataset(dataset, root_path=root_path):
        raise FileNotFoundError(f'{dataset} is not a dataset (a folder containing videos) of the root path '
                                f'{root_path if root_path is not None else settings.root_path}')
    return dataset

def generate_dataset_path(dataset: Optional[str] = None, root_path: Optional[str] = None):
    """Returns the path of a dataset (the default one if None) in the root path."""
    if root_path is None:
        root_path = settings.root_path
    if dataset is None:
        dataset = find_default_dataset(root_path)
    dataset_path = os.path.join(root_path, dataset)
    return dataset_path

def describe_dataset(dataset: Optional[str] = None, root_path: Optional[str] = None,
                     videotype: Optional[str] = None, short: bool = False) -> None:
    """
    Logs the available acquisitions of the dataset (at the info level), with their video types.

    Parameters
    ----------
    dataset : str, optional
        name of the dataset. The default is the only dataset of the root path (see find_default_dataset).
    root_path : str, optional
        folder containing the dataset. The default is g2ltk.settings.root_path.
    videotype : str, optional
        the type of videos to list (see find_available_videos). The default (None) is all the types.
    short : bool, optional
        list the acquisitions on one line, without their video types. Default is False.
    """
    if root_path is None:
        root_path = settings.root_path
    customlog.log_trace(f'describe_dataset: dataset {dataset} from root path {root_path}')
    if dataset is None:
        dataset = find_default_dataset(root_path)
    customlog.log_info(f'Dataset: {dataset}')
    customlog.log_trace(f'Dataset: {dataset} (root path: {root_path})')
    if not is_this_a_dataset(dataset, root_path=root_path):
        customlog.log_warning('Does not seem to be a valid dataset!')
    available_acquisitions = find_available_videos(dataset=dataset, root_path=root_path, videotype=videotype)
    if len(available_acquisitions) == 0:
        customlog.log_warning(
            f'No videos {"" if videotype is None else f"of type {videotype} "}found in dataset {dataset} ({root_path})!')
        return
    if short:
        customlog.log_info(f'Available acquisitions: {available_acquisitions}')
    else:
        # The same acquisition can exist in several types (e.g. 'acq.gcv' and 'acq.mp4'): list it once, with all its types
        types_of_acquisition = {acquisition: [] for acquisition in available_acquisitions}
        for subtype in VIDEOTYPES:
            for acquisition in find_available_videos(dataset=dataset, root_path=root_path, videotype=subtype):
                if acquisition in types_of_acquisition:
                    types_of_acquisition[acquisition].append(subtype)
        customlog.log_info('Available acquisitions:')
        for acquisition, acquisition_types in types_of_acquisition.items():
            customlog.log_info(f"- '{acquisition}' ({', '.join(acquisition_types)})")


### ACQUISITIONS DATA GATHERING

def find_default_acquisition(dataset: Optional[str] = None, root_path:Optional[str] = None):
    """Returns the acquisition of a dataset if it has only one, else None."""
    acquisition = None
    available_videos = find_available_videos(dataset=dataset, root_path=root_path)
    if len(available_videos) == 1:
        acquisition = available_videos[0]
        customlog.log_info(f'Auto-selected acquisition {acquisition}')
    elif len(available_videos) > 1:
        customlog.log_warning(f'Several acquisitions available: {available_videos}')
        acquisition = available_videos[0]
        customlog.log_info(f'Auto-selected acquisition {acquisition}')
    else:
        raise FileNotFoundError(f'No acquisition (video) in the dataset {dataset}')
    return acquisition
def generate_acquisition_path(acquisition: str, dataset: Optional[str] = None, root_path:Optional[str] = None,
                              *, warn_if_no_video: bool = True) -> str:
    """
    Path of an acquisition, to give to the functions reading videos (get_frames, get_geometry...).

    There are two ways of designating an acquisition:

    - by dataset: acquisition is the name of a video in the dataset, and the path is
      root_path/dataset/acquisition (root_path defaults to g2ltk.settings.root_path);
    - by path: dataset is None, and acquisition is the path to the video itself (absolute, or relative to the
      current directory). The root path does not apply, and is ignored if given.

    Parameters
    ----------
    acquisition : str
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    root_path : str, optional
        folder containing the dataset (only used with dataset)
    warn_if_no_video : bool, optional
        log a warning if there is no video at the path (False for is_this_a_video). Default is True.

    Returns
    -------
    str
        The path of the acquisition
    """
    if dataset is None:
        if root_path is not None:
            customlog.log_warning(f'generate_acquisition_path: root_path {root_path} is ignored, since no dataset is given '
                                  f'(acquisition {acquisition} is taken as a path)')
        acquisition_path = acquisition
        if warn_if_no_video and not is_this_a_video(acquisition_path):
            customlog.log_warning(f'There is no video at {acquisition_path}')
        return acquisition_path
    dataset_path = generate_dataset_path(dataset, root_path=root_path)
    acquisition_path = os.path.join(dataset_path, acquisition)
    if warn_if_no_video and not is_this_a_video(acquisition_path):
        customlog.log_warning(f'There is no video named {acquisition} in {dataset}')
    return acquisition_path

def resolve_acquisition_path(acquisition_path: Optional[str] = None, dataset: Optional[str] = None,
                             acquisition: Optional[str] = None, root_path: Optional[str] = None,
                             *, warn_if_no_video: bool = True) -> str:
    """
    Path of the acquisition given to a function reading videos (get_frames, get_geometry, get_t_s...).

    These functions designate the acquisition either by its path (acquisition_path, their first argument),
    or with the keywords dataset, acquisition and root_path (see generate_acquisition_path), but not both.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset)
    warn_if_no_video : bool, optional
        log a warning if there is no video at the path (False for is_this_a_video). Default is True.

    Returns
    -------
    str
        The path of the acquisition
    """
    if acquisition_path is not None:
        if dataset is not None or acquisition is not None or root_path is not None:
            raise ValueError(f'Acquisition designated twice: give either acquisition_path ({acquisition_path}), '
                             f'or the keywords dataset ({dataset}), acquisition ({acquisition}) '
                             f'and root_path ({root_path}), not both.')
        return acquisition_path
    if acquisition is None:
        raise ValueError('No acquisition given: give either acquisition_path, '
                         'or the keyword acquisition (with dataset and root_path if needed).')
    return generate_acquisition_path(acquisition, dataset=dataset, root_path=root_path,
                                     warn_if_no_video=warn_if_no_video)

def describe_acquisition(acquisition_path: Optional[str] = None,
                         framenumbers: Framenumbers = None, subregion: Subregion = None,
                         *, dataset: Optional[str] = None, acquisition: Optional[str] = None,
                         root_path: Optional[str] = None) -> None:
    """
    Logs information about an acquisition, designated like in the functions reading videos: either by its path
    (acquisition_path, the first argument), or with the keywords dataset, acquisition and root_path
    (see resolve_acquisition_path)::

        describe_acquisition('path/to/dataset/acq')  or  describe_acquisition(dataset='dataset', acquisition='acq')

    If no acquisition is given, one is auto-selected in the dataset (itself auto-selected in the root path if not given).

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames to describe, besides the whole video (all of them by default)
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frames to describe (all of it by default)
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset)
    """
    customlog.log_subtrace('func:describe_acquisition')

    # describe_acquisition used to take (dataset, acquisition, root_path, ...) as positional arguments: with the current
    # signature, such a call gives the acquisition name as framenumbers (and the root path as subregion)
    if isinstance(framenumbers, str) or isinstance(subregion, str):
        raise TypeError(f'describe_acquisition: framenumbers ({framenumbers}) and subregion ({subregion}) cannot be '
                        f'strings. describe_acquisition(dataset, acquisition) is no longer supported: use '
                        f'describe_acquisition(acquisition_path) or describe_acquisition(dataset=..., acquisition=...)')

    if acquisition_path is None and acquisition is None:
        if dataset is None:
            dataset = find_default_dataset(root_path=root_path)
        acquisition = find_default_acquisition(dataset=dataset, root_path=root_path)
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition,
                                                root_path=root_path)
    if dataset is None:
        customlog.log_info(f'Acquisition path: "{acquisition_path}"')
    else:
        customlog.log_info(f'Acquisition: "{acquisition}" ({dataset})')

    if not (is_this_a_video(acquisition_path)):
        if dataset is None:
            raise FileNotFoundError(f'There is no video at {acquisition_path}')
        raise FileNotFoundError(f'There is no video named {acquisition} in the dataset {dataset}: its videos are '
                                f'{find_available_videos(dataset=dataset, root_path=root_path)}')

    # general
    customlog.log_info(f'  Video type: {get_video_type(acquisition_path)}')
    try:
        frequency = get_acquisition_frequency(acquisition_path, unit="Hz")
    except ValueError as error:  # the video does not give its frame rate: the rest can still be described
        customlog.log_info(f'  Acquisition frequency: unknown ({error})')
        return
    customlog.log_info(f'  Acquisition frequency: {round(frequency, 2)} Hz')

    # raw video file
    maxlength, maxheight, maxwidth = get_geometry(acquisition_path, framenumbers=None, subregion=None)
    maxsize = maxlength * maxheight * maxwidth
    maxduration = get_acquisition_duration(acquisition_path, framenumbers=None, unit="s")
    maxmissing_chunks = missing_frames_in_framenumbers(acquisition_path, framenumbers=None)
    nbr_of_missing_chunks = len(maxmissing_chunks)
    nbr_of_missing_frames = np.sum([len(chunk) for chunk in maxmissing_chunks])

    customlog.log_debug('  Acquisition information:')
    customlog.log_debug(f'  Frames dimension: {maxheight}x{maxwidth}')
    customlog.log_debug(f'  Length: {maxlength} frames ({round(maxduration, 2)} s - {round(maxsize / 10 ** 6, 0)} MB)')
    if nbr_of_missing_chunks > 0:
        customlog.log_debug(f'  There are {nbr_of_missing_chunks} missing chunks ({nbr_of_missing_frames} frames total)')
        customlog.log_debug(f'  Missing chunks: {maxmissing_chunks}')
    else:
        customlog.log_debug('  No missing frames for this acquisition')

    # chosen data chunk
    length, height, width = get_geometry(acquisition_path, framenumbers=framenumbers, subregion=subregion)
    framesize = height * width
    framesize_kB = int(np.rint(framesize / 10 ** 3))
    framessize = length * framesize
    framessize_MB = int(np.rint(framessize / 10 ** 6))
    duration = get_acquisition_duration(acquisition_path, framenumbers=framenumbers, unit="s")
    missing_chunks = missing_frames_in_framenumbers(acquisition_path, framenumbers=framenumbers)
    nbr_of_missing_chunks = len(missing_chunks)
    nbr_of_missing_frames = np.sum([len(chunk) for chunk in missing_chunks])

    customlog.log_info(f'  Frames dimension: {height}x{width} ({framesize_kB} kB each)')
    customlog.log_info(
        f'  Length: {length} frames ({round(duration, 2)} s - {f"{framessize_MB} MB" if framessize_MB < 1000 else f"{round(framessize_MB / 1000, 3)} GB"})')
    if nbr_of_missing_chunks > 0:
        customlog.log_info(f'  There are {nbr_of_missing_chunks} missing chunks ({nbr_of_missing_frames} frames total)')
        customlog.log_info(f'  Missing chunks: {missing_chunks}')
    else:
        # log_info('  No missing frames in chosen framenumbers')
        pass


# The functions below designate the acquisition either by its path (acquisition_path, their first argument),
# or with the keywords dataset=, acquisition= (and root_path=): see resolve_acquisition_path.
#   get_frames('path/to/dataset/acq')  or  get_frames(dataset='dataset', acquisition='acq')

# Video type
def get_video_type(acquisition_path: Optional[str] = None,
                   *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[str]:
    """
    Type of the video of an acquisition.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset)

    Returns
    -------
    str or None
        one of VIDEOTYPES ('gcv', 't16', 't8', 'mkv', 'mp4', 'mov', 'avi'), or None if there is no video. If there are
        several videos for this acquisition (e.g. 'acq.gcv' and 'acq.mp4'), the first type in this order.

    Notes
    -----
    Only the types allowed by the extension of the path, and whose file or folder exists, are checked (a video file
    is opened to check it). The result is cached until these files change.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition,
                                                root_path=root_path, warn_if_no_video=False)
    videotype = _detect_video_type(acquisition_path, _video_files_signature(acquisition_path))
    if videotype is None:
        customlog.log_debug(f'There is no video at {acquisition_path}: no video type')
    return videotype

# Framenumbers
def get_number_of_available_frames(acquisition_path: Optional[str] = None,
                                   *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> int:
    """
    Returns the number of frames available for this video.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    int
        the number of frames of the video

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    videotype = get_video_type(acquisition_path)
    if videotype is None:
        raise FileNotFoundError(f'There is no video at {acquisition_path}')
    return _NUMBER_OF_FRAMES[videotype](acquisition_path)

def get_acquisition_frequency(acquisition_path: Optional[str] = None, unit=None,
                              *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> float:
    """
    Returns the acquisition frequency (frame rate) of the given video.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    unit : str, optional
        the unit of the frequency: only 'Hz' (the default).
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    float
        the acquisition frequency (frame rate), in Hz: from the camera timestamps for gcv videos, from the recording
        settings (else the frame rate of the file) for mkv and mp4 videos, as given with set_acquisition_frequency for
        tiff videos

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    ValueError
        If the frequency is unknown (tiff videos without set_acquisition_frequency, video files without frame rate), or
        if unit is not 'Hz'.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if unit is not None and unit != 'Hz':
        raise ValueError(f"Unrecognized frequency unit {unit!r}: the frequency is given in 'Hz'.")
    videotype = get_video_type(acquisition_path)
    if videotype is None:
        raise FileNotFoundError(f'There is no video at {acquisition_path}')
    return _ACQUISITION_FREQUENCY[videotype](acquisition_path)

# Time units, as the number of them in a second (same units as the timestamps of gcv videos)
TIME_UNITS = {'ns': 1e9, 'us': 1e6, 'ms': 1e3, 's': 1., 'min': 1 / 60}

def seconds_to(unit: Optional[str]) -> float:
    """Number of the given time unit in a second (None: s), to convert times from seconds."""
    if unit is None:
        return 1.
    if unit not in TIME_UNITS:
        raise ValueError(f'Unrecognized time unit {unit!r}: use one of {list(TIME_UNITS)}.')
    return TIME_UNITS[unit]

def get_acquisition_duration(acquisition_path: Optional[str] = None, framenumbers: Optional[np.ndarray] = None, unit=None,
                             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> float:
    """
    Returns the total duration of the given video.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames whose duration is measured, from the first to the last one. The default (None) is all the frames of
        the video.
    unit : str, optional
        the time unit: 'ns', 'us', 'ms', 's' (the default) or 'min'.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    float
        the time elapsed between the first and the last of the frames, in the unit

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    ValueError
        If the acquisition frequency is unknown, or if the unit is not one of those above.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    customlog.log_subtrace('func:get_acquisition_duration')
    framenumbers = format_framenumbers(acquisition_path, framenumbers)
    if len(framenumbers) == 0:
        return 0.

    if get_video_type(acquisition_path) == 'gcv':
        return get_acquisition_duration_gcv(acquisition_path, framenumbers=framenumbers, unit=unit)
    else:
        # Duration is the time elapsed between the first and the last frame, consistent with gcv:
        # for the whole video (or any contiguous selection) this is (number of frames - 1) / fps
        freq_hz = get_acquisition_frequency(acquisition_path, unit='Hz')
        duration_s = (framenumbers.max() - framenumbers.min()) / freq_hz
        return duration_s * seconds_to(unit)

def format_framenumbers(acquisition_path: str, framenumbers: Framenumbers = None) -> np.ndarray:
    """
    Helper function to ensure a specified `framenumbers` is valid. In particular, transforms `None` into a list of all available framenumbers.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition
    framenumbers : array-like of int, optional
        the frame numbers. The default (None) is all the frames of the video.

    Returns
    -------
    np.ndarray
        the frame numbers, as an array of integers

    Raises
    ------
    FileNotFoundError
        If there is no video at acquisition_path.
    TypeError
        If the frame numbers are not integers.
    IndexError
        If a frame number is negative, or beyond the last frame of the video.
    """
    if not is_this_a_video(acquisition_path):
        raise FileNotFoundError(f'There is no video at {acquisition_path}')
    number_of_available_frames = get_number_of_available_frames(acquisition_path)
    if framenumbers is None:  # Default value for framenumbers
        return np.arange(number_of_available_frames)
    framenumbers = np.array(framenumbers)  # handle the array_like case
    if framenumbers.size == 0:
        return framenumbers.astype(int)
    if not np.issubdtype(framenumbers.dtype, np.integer):
        raise TypeError(f'The frame numbers must be integers, not {framenumbers.dtype}')
    #Check that the demand is reasonable
    if framenumbers.min() < 0:
        raise IndexError(f'Negative frame number requested ({framenumbers.min()}) for the video {acquisition_path}')
    if framenumbers.max() >= number_of_available_frames:
        raise IndexError(f'Frame number {framenumbers.max()} requested, while the video {acquisition_path} has '
                         f'{number_of_available_frames} frames (0 to {number_of_available_frames - 1}).')
    return framenumbers

## Time data
def get_t_frames(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None,
                 *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """Returns the time, in frames (integers)"""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return format_framenumbers(acquisition_path, framenumbers=framenumbers).astype(float)
def get_times(acquisition_path: Optional[str] = None, framenumbers: Optional[np.ndarray] = None, unit=None,
              *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """Returns the times at which `framenumbers` were taken, in the given unit (s by default)."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    framenumbers = format_framenumbers(acquisition_path, framenumbers)

    # Retrieve the frames
    if get_video_type(acquisition_path) == 'gcv':
        times = get_times_gcv(acquisition_path, framenumbers, unit=unit)
    else:
        freq_hz = get_acquisition_frequency(acquisition_path, unit='Hz')
        times = framenumbers / freq_hz * seconds_to(unit)

    return times

def get_t_s(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None,
            *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """
    Returns the time at which `framenumbers` were taken, in seconds.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames whose times are returned. The default (None) is all the frames of the video.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    np.ndarray
        the times of the frames, in s, from the first frame of the video

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    ValueError
        If the acquisition frequency is unknown.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_times(acquisition_path, framenumbers=framenumbers, unit='s')

def get_t_ms(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """
    Returns the time at which `framenumbers` were taken, in milliseconds.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames whose times are returned. The default (None) is all the frames of the video.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    np.ndarray
        the times of the frames, in ms, from the first frame of the video

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    ValueError
        If the acquisition frequency is unknown.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_times(acquisition_path, framenumbers=framenumbers, unit='ms')


## Recording settings
def get_recording_settings(acquisition_path: Optional[str] = None,
                           *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[Dict[str, str]]:
    """
    Recording settings written by Limrendir in the tags of mkv and mp4 videos (see reading_videotags).

    Limrendir plays these videos at a fixed frame rate: the capture frame rate is in these settings, and is used
    instead of the frame rate of the video file (see get_acquisition_frequency).

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset)

    Returns
    -------
    dict or None
        the settings ("key": "value"), or None for other videos
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    videotype = get_video_type(acquisition_path)
    if videotype == 'mkv':
        return get_recording_settings_mkv(acquisition_path)
    if videotype == 'mp4':
        return get_recording_settings_mp4(acquisition_path)
    return None

## Missing frames
def missing_frames(acquisition_path: Optional[str] = None,
                   *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> List:
    """
    Identifies missing frame in a video.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset)

    Returns
    -------
    list of list of int
        the missing frames, by chunks of consecutive frames, in the numbering of the camera from the first frame
        recorded (0): the numbers the frames would have had if none were missing. They are not positions in the
        frames read (the framenumbers of get_frames, get_times...): after a missing frame, the frames recorded have
        a camera number larger than their position. Always empty for the videos other than gcv, which have no frame
        numbers.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if get_video_type(acquisition_path) == 'gcv':
        return missing_framenumbers_gcv(acquisition_path)
    # The other videos have no frame numbers: the frames lost during their recording, if any, cannot be located.
    # Those recorded with Limrendir have the number of lost frames in their tags.
    lost_frames = recorded_lost_frames(get_recording_settings(acquisition_path))
    if lost_frames is not None and lost_frames > 0:
        if acquisition_path not in _warned_lost_frames:  # once per video, this is called often
            _warned_lost_frames.add(acquisition_path)
            customlog.log_warning(f'{lost_frames} frames were lost during the recording of {acquisition_path} '
                                  f'(according to its tags), at unknown positions: '
                                  f'the times of the frames after them are underestimated')
    elif lost_frames is None:
        customlog.log_debug(f'No frame numbers for video {acquisition_path}: missing frames cannot be detected')
    return []

# Videos for which the lost frames were already warned about (see missing_frames)
_warned_lost_frames = set()

def missing_frames_in_framenumbers(acquisition_path: Optional[str] = None, framenumbers: Optional[np.ndarray] = None,
                                   *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> List:
    """
    Returns the chunks of missing frames (see missing_frames) between the first and the last of `framenumbers`.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames read (positions among the frames recorded, as in get_frames). The default (None) is all the frames
        of the video.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset)

    Returns
    -------
    list of list of int
        the missing frames, by chunks of consecutive frames, in the numbering of the camera (see missing_frames),
        that would have been between the first and the last of framenumbers.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    customlog.log_subtrace('func:missing_frames_in_framenumbers')
    all_missing_chunks = missing_frames(acquisition_path)
    explicit_framenumbers = format_framenumbers(acquisition_path, framenumbers)
    if len(all_missing_chunks) == 0 or len(explicit_framenumbers) == 0:
        return []
    # The missing frames are in the numbering of the camera, and framenumbers are positions among the frames recorded:
    # they are compared through the camera numbers of the first and last frames read. Only gcv videos have missing
    # frames, and camera numbers.
    camera_numbers = camera_framenumbers_gcv(acquisition_path)
    first, last = camera_numbers[explicit_framenumbers.min()], camera_numbers[explicit_framenumbers.max()]
    missing_chunks_in_framenumbers = []
    for chunk in all_missing_chunks:
        chunk_missing = [frame for frame in chunk if first < frame < last]
        if len(chunk_missing) > 0:
            missing_chunks_in_framenumbers.append(chunk_missing)
    return missing_chunks_in_framenumbers

def are_there_missing_frames(acquisition_path: Optional[str] = None, framenumbers: Optional[np.ndarray] = None,
                             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> bool:
    """Checks if frames are missing among `framenumbers`."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    missing_chunks = missing_frames_in_framenumbers(acquisition_path, framenumbers=framenumbers)

    nbr_of_missing_chunks = len(missing_chunks)
    nbr_of_missing_frames = np.sum([len(chunk) for chunk in missing_chunks])

    if nbr_of_missing_chunks > 0:
        customlog.log_trace(f'There are {nbr_of_missing_chunks} missing chunks ({nbr_of_missing_frames} frames total)')
        customlog.log_trace(f'Missing chunks: {missing_chunks}')
        return True

    customlog.log_trace('No missing frames')
    return False


###### GET INFO


# ROI | subRegion
def get_geometry(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
                 *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Tuple:
    """
    Returs the triplet (length, height, width) of a video, i.e. its number of frames, and frame geometry in pixels.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames counted in the length. The default (None) is all the frames of the video.
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frames whose size is returned, (start_x, start_y, end_x, end_y) in pixels (each can be None).
        The default (None) is the whole frames.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    (int, int, int)
        (length, height, width): the number of frames, and the size of the frames cropped to subregion, in pixels

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    customlog.log_subtrace('func:get_geometry')
    formatted_fns = format_framenumbers(acquisition_path, framenumbers)

    # get the video length
    length = formatted_fns.size

    # get the geometry of a sample frame
    if get_video_type(acquisition_path) == 'gcv':
        # With gcv we do not need the video, the info is in the meta file
        height, width = get_frame_geometry_gcv(acquisition_path)
        sampleframe = crop_frame(np.empty((height, width)), subregion=subregion)
    else:
        # General method: a sample frame (the first one, so that its number exists even for an empty selection)
        sampleframe = get_frame(acquisition_path, 0, subregion=subregion)
    height, width = sampleframe.shape

    return length, height, width

## Space data

def _resized_pixel_coordinates(n_pixels: int, resize_factor: int) -> np.ndarray:
    """
    The coordinates, in original pixels, of the pixels of a line of n_pixels resized by resize_factor with cv2.resize
    (see resize_frames). cv2.resize aligns the centers of the pixels, not their corners: the new pixel i is at
    (i + 0.5) / resize_factor - 0.5 (with a factor 2: -0.25, 0.25, 0.75...).
    """
    return (np.arange(n_pixels * resize_factor) + 0.5) / resize_factor - 0.5
def get_z_px(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """
    Returns the vertical coordinates of the pixels of the frames cropped to `subregion`, in pixels.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames considered: they must exist, but do not change the result. The default (None) is all the frames of
        the video.
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frames to use, (start_x, start_y, end_x, end_y) in pixels (each can be None). The default (None)
        is the whole frames.
    resize_factor : int, optional
        the factor by which the frames are resized (see resize_frames). Default is 1.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    np.ndarray
        the vertical coordinates of the pixels, in pixels of the frames read (row indices without resizing). With a
        resize_factor, those of the pixels of the frames resized by resize_frames, whose centers are aligned with the
        centers of the original pixels: (np.arange(height * resize_factor) + 0.5) / resize_factor - 0.5

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    length, height, width = get_geometry(acquisition_path, framenumbers=framenumbers, subregion=subregion)
    return _resized_pixel_coordinates(height, resize_factor)

def get_x_px(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """
    Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in pixels.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames considered: they must exist, but do not change the result. The default (None) is all the frames of
        the video.
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frames to use, (start_x, start_y, end_x, end_y) in pixels (each can be None). The default (None)
        is the whole frames.
    resize_factor : int, optional
        the factor by which the frames are resized (see resize_frames). Default is 1.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    np.ndarray
        the horizontal coordinates of the pixels, in pixels of the frames read (column indices without resizing). With
        a resize_factor, those of the pixels of the frames resized by resize_frames, whose centers are aligned with the
        centers of the original pixels: (np.arange(width * resize_factor) + 0.5) / resize_factor - 0.5

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    length, height, width = get_geometry(acquisition_path, framenumbers=framenumbers, subregion=subregion)
    return _resized_pixel_coordinates(width, resize_factor)

def get_x_mm(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1, px_per_mm: float = 1.,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """
    Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in millimeters.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the frames considered: they must exist, but do not change the result. The default (None) is all the frames of
        the video.
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frames to use, (start_x, start_y, end_x, end_y) in pixels (each can be None). The default (None)
        is the whole frames.
    resize_factor : int, optional
        the factor by which the frames are resized (see resize_frames). Default is 1.
    px_per_mm : float, optional
        the scale of the frames, in pixels per mm. Default is 1.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    np.ndarray
        the horizontal coordinates of the pixels, in mm (get_x_px / px_per_mm)

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_x_px(acquisition_path, framenumbers, subregion, resize_factor) / px_per_mm

def get_x_m(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
            resize_factor: int = 1, px_per_mm: float = 1.,
            *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in m."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_x_mm(acquisition_path, framenumbers, subregion, resize_factor, px_per_mm) / 1e3

def get_x_um(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1, px_per_mm: float = 1.,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in um."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_x_mm(acquisition_path, framenumbers, subregion, resize_factor, px_per_mm) * 1e3



# Frames getting
def get_frames(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
               *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """
    Extracts several frames from a video. Using framenumbers=None returns all available frames (can be very heavy).

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumbers : array-like of int, optional
        the numbers of the frames to read. The default (None) is all the frames of the video (which can be very heavy).
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frames to read, (start_x, start_y, end_x, end_y) in pixels (each can be None). The default
        (None) is the whole frames.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    np.ndarray
        the frames, shaped (len(framenumbers), height, width): uint8, or uint16 for t16 videos

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    TypeError
        If the frame numbers are not integers.
    OSError
        If a frame cannot be read.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    framenumbers = format_framenumbers(acquisition_path, framenumbers)

    # Retrieve the frames
    frames = _FRAMES[get_video_type(acquisition_path)](acquisition_path, framenumbers)

    # crop the subregion
    frames = crop_frames(frames, subregion=subregion)

    # # reverse the y direction
    # # so that we can visualize with plt.imshow and origin='lower'
    # # and still have the right lines numbers
    # if frames is not None:
    #     frames = frames[:, ::-1, :]

    return frames

def get_frame(acquisition_path: Optional[str] = None, framenumber: Optional[int] = None, subregion: Subregion = None,
              *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> np.ndarray:
    """
    Extracts a single frame of a video.

    Parameters
    ----------
    acquisition_path : str, optional
        path to the acquisition
    framenumber : int
        the number of the frame to read
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frame to read, (start_x, start_y, end_x, end_y) in pixels (each can be None). The default (None)
        is the whole frame.
    dataset : str, optional
        name of the dataset, or None if acquisition is a path
    acquisition : str, optional
        name of the acquisition in the dataset, or path to the acquisition if dataset is None
    root_path : str, optional
        folder containing the dataset (only used with dataset). The default is g2ltk.settings.root_path.

    Returns
    -------
    np.ndarray
        the frame, shaped (height, width)

    Raises
    ------
    FileNotFoundError
        If there is no video for the acquisition.
    IndexError
        If a frame number is negative or beyond the last frame (see format_framenumbers).
    TypeError
        If framenumber is not given.
    OSError
        If the frame cannot be read.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if framenumber is None:
        raise TypeError('get_frame needs the number of the frame to get (framenumber)')
    return get_frames(acquisition_path, np.array([framenumber]), subregion=subregion)[0]

###### SPECIFIC VIDEO READING
pass

### GCV VIDEO READING

from .reading_gcv import (Meta, Stamps, find_available_gcv, gcv_path_of, is_this_a_gcv,
                          get_number_of_available_frames_gcv, get_acquisition_frequency_gcv,
                          get_acquisition_duration_gcv, get_times_gcv, get_frames_gcv, clear_gcv_cache, retrieve_meta,
                          get_frame_geometry_gcv, retrieve_stamps, get_number_of_available_frames_stamps,
                          missing_framenumbers_gcv, camera_framenumbers_gcv, identify_missing_framenumbers,
                          get_camera_timestamps,
                          get_computer_timestamps, get_monotonic_timebound, get_regularly_spaced_stamps,
                          get_number_of_available_frames_rawvideo, get_frames_rawvideo)

### TIFF 16-BITS VIDEO (t16) READING

from .reading_tiffs import (find_available_tiffs, find_available_t16, find_available_t8, is_this_a_tiff, is_this_a_t16,
                            is_this_a_t8, get_number_of_available_frames_t16, get_number_of_available_frames_t8,
                            get_frames_t16, get_frames_t8,
                            set_acquisition_frequency, get_acquisition_frequency_t16, get_acquisition_frequency_t8)

### LOSSLESSLY COMPRESSED VIDEO (mkv) READING

from .reading_videotags import (parse_recording_settings, recorded_capture_frequency, recorded_lost_frames,
                                get_recording_settings_of_file, read_mkv_tag_strings, read_mp4_tag_strings)
from .reading_mkv import (find_available_mkv, is_this_a_mkv, capture_mkv, get_number_of_available_frames_mkv,
                          get_recording_settings_mkv, get_acquisition_frequency_mkv, get_frame_geometry_mkv,
                          get_frames_mkv)

### COMPRESSED VIDEO (mp4) READING

from .reading_mp4 import (find_available_mp4, is_this_a_mp4, capture_mp4, get_number_of_available_frames_mp4,
                          get_recording_settings_mp4, get_acquisition_frequency_mp4, get_frame_geometry_mp4,
                          get_frames_mp4)

### COMPRESSED VIDEO (mov) READING

from .reading_mov import (find_available_mov, is_this_a_mov, capture_mov, get_number_of_available_frames_mov,
                          get_acquisition_frequency_mov, get_frame_geometry_mov, get_frames_mov)

### COMPRESSED VIDEO (avi) READING

from .reading_avi import (find_available_avi, is_this_a_avi, capture_avi, get_number_of_available_frames_avi,
                          get_acquisition_frequency_avi, get_frame_geometry_avi, get_frames_avi)


### DISPATCH BY VIDEO TYPE (see get_video_type)

_TYPE_CHECKERS = {'gcv': is_this_a_gcv, 't16': is_this_a_t16, 't8': is_this_a_t8,
                  'mkv': is_this_a_mkv, 'mp4': is_this_a_mp4, 'mov': is_this_a_mov, 'avi': is_this_a_avi}
_NUMBER_OF_FRAMES = {'gcv': get_number_of_available_frames_gcv, 't16': get_number_of_available_frames_t16,
                     't8': get_number_of_available_frames_t8, 'mkv': get_number_of_available_frames_mkv,
                     'mp4': get_number_of_available_frames_mp4, 'mov': get_number_of_available_frames_mov,
                     'avi': get_number_of_available_frames_avi}
_ACQUISITION_FREQUENCY = {'gcv': get_acquisition_frequency_gcv, 't16': get_acquisition_frequency_t16,
                          't8': get_acquisition_frequency_t8, 'mkv': get_acquisition_frequency_mkv,
                          'mp4': get_acquisition_frequency_mp4, 'mov': get_acquisition_frequency_mov,
                          'avi': get_acquisition_frequency_avi}
_FRAMES = {'gcv': get_frames_gcv, 't16': get_frames_t16, 't8': get_frames_t8,
           'mkv': get_frames_mkv, 'mp4': get_frames_mp4, 'mov': get_frames_mov, 'avi': get_frames_avi}

### ACQUISITIONS DATA EDITING
pass

# Remove a background
def remove_background_from_frames(frames: np.ndarray, background: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Subtracts a background from frames, and rescales them to [0, 255].

    Parameters
    ----------
    frames : np.ndarray
        shaped (length, height, width)
    background : np.ndarray, optional
        the background, shaped (height, width). If None, the frames are returned as they are.

    Returns
    -------
    np.ndarray
        the frames minus the background (float), rescaled so that they span [0, 255] (all 0 if they are equal to
        the background)
    """
    if background is None:
        return frames
    # this takes time bck of the typecasting
    frames_background_removed = frames.astype(float) - np.expand_dims(background, axis=0)
    frames_background_removed -= np.min(frames_background_removed)  # minimum is zero
    maximum = np.max(frames_background_removed)
    if maximum > 0:  # frames equal to the background stay 0 everywhere
        frames_background_removed *= 255 / maximum  # maximum is 255
    return frames_background_removed

def remove_background_from_frame(frame: np.ndarray, background: Optional[np.ndarray] = None) -> np.ndarray:
    """Subtracts a background from a frame, and rescales it to [0, 255] (see remove_background_from_frames)."""
    return remove_background_from_frames(np.array([frame]), background=background)[0]


# Crop to a subregion
def crop_frames(frames, subregion: Subregion = None):
    """Crops frames to a subregion (start_x, start_y, end_x, end_y)."""
    if subregion is not None:
        start_x, start_y, end_x, end_y = subregion
        return frames[:, start_y:end_y, start_x:end_x]
    return frames

def crop_frame(frame, subregion: Subregion = None):
    """Crops a frame to a subregion (start_x, start_y, end_x, end_y)."""
    return crop_frames(np.array([frame]), subregion=subregion)[0]


# Resize
# The dtypes that cv2.resize handles (with bilinear and bicubic interpolation)
_RESIZABLE_DTYPES = (np.uint8, np.uint16, np.int16, np.float32, np.float64)

def resize_frames(frames: np.ndarray, resize_factor:int = 1, bicubic:bool=False):
    """
    Resizes an array with the given resize factor, using opencv resize function (the fastest).

    The frames keep their dtype if opencv can resize it (uint8, uint16, int16, float32 and float64): 16-bit frames
    stay 16-bit. Frames of other dtypes are resized as float64.

    Parameters
    ----------
    frames : np.ndarray
        shaped (length, height, width)
    resize_factor : int, optional
        Default is 1 (no resizing)
    bicubic : bool, optional
        use a bicubic interpolation instead of a bilinear one. Default is False.

    Returns
    -------
    np.ndarray
        the resized frames, shaped (length, height * resize_factor, width * resize_factor)
    """
    if resize_factor == 1:
        return frames

    if frames.dtype not in _RESIZABLE_DTYPES:
        frames = frames.astype(np.float64)

    length, height, width = frames.shape

    new_height, new_width = height * resize_factor, width * resize_factor

    frames_enhanced = np.zeros((length, new_height, new_width), dtype=frames.dtype)

    interpolation = cv2.INTER_CUBIC if bicubic else cv2.INTER_LINEAR

    for framenumber in range(length):
        # Other possibilites were skimage.resize but it is more than 10 times slower.
        frames_enhanced[framenumber] = cv2.resize(frames[framenumber], (new_width, new_height),
                                                  interpolation=interpolation)

    return frames_enhanced

def resize_frame(frame, resize_factor: int = 1):
    """Resizes a frame with the given resize factor (see resize_frames)."""
    return resize_frames(np.array([frame]), resize_factor=resize_factor)[0]

# Convert to 8 bits
def convert_frames_to_8_bits(frames: np.ndarray, bit_depth: Optional[int] = None) -> np.ndarray:
    """
    Converts frames of more than 8 bits (e.g. those of a t16 video) to 8 bits, keeping their 8 most significant bits.

    The frames of 10-bit or 12-bit cameras are often stored in 16 bits, with values below 1024 or 4096: divided by 256,
    they would be almost black. The values are divided by 2**(bit_depth - 8) instead, so that the bit depth of the
    camera fills [0, 255].

    Parameters
    ----------
    frames : np.ndarray
        The frames, as unsigned integers (uint8 frames are returned as they are).
    bit_depth : int, optional
        The number of bits of the values of the frames, e.g. 12 for values in [0, 4095] (16 divides them by 256). The
        default (None) is the smallest number of bits that holds the largest value of the frames (at least 8): all the
        frames given are converted with the same factor.

    Returns
    -------
    np.ndarray
        The frames, as uint8.

    Raises
    ------
    TypeError
        If the frames are not unsigned integers, or if bit_depth is not an integer.
    ValueError
        If bit_depth is not between 8 and the number of bits of the dtype of the frames, or if the frames have values
        that need more bits.
    """
    frames = np.asarray(frames)
    if not np.issubdtype(frames.dtype, np.unsignedinteger):
        raise TypeError(f'convert_frames_to_8_bits converts frames of unsigned integers, not {frames.dtype}')
    maximum = int(frames.max()) if frames.size > 0 else 0
    if bit_depth is None:
        bit_depth = max(8, maximum.bit_length())
    if isinstance(bit_depth, bool) or not isinstance(bit_depth, numbers.Integral):
        raise TypeError(f'The bit depth must be an integer, not {bit_depth!r}')
    dtype_bits = 8 * frames.dtype.itemsize
    if not 8 <= bit_depth <= dtype_bits:
        raise ValueError(f'The bit depth of {frames.dtype} frames must be between 8 and {dtype_bits}, not {bit_depth}')
    if maximum >= 2 ** bit_depth:
        raise ValueError(f'The frames have values up to {maximum}, which need more than {bit_depth} bits')
    if frames.dtype == np.uint8:
        return frames
    return (frames >> (bit_depth - 8)).astype(np.uint8)


###### VIDEO SAVING

from .saving_videos import save_frames_to_video, save_acquisition_to_video, save_all_gcv_videos, convert_tiff_to_gcv
