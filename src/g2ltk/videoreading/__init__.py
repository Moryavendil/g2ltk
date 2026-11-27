import os
from typing import Optional, Tuple, List, Union, Dict

from g2ltk._optional import require_extra
require_extra('g2ltk.videoreading', 'video', {'cv2': 'opencv-python-headless', 'PIL': 'pillow', 'pandas': 'pandas'})

import cv2
import numpy as np

from g2ltk import customlog

# The verbosity of g2ltk can also be set from here (videoreading.set_verbose('debug')): it applies to all of g2ltk
from g2ltk.customlog import set_verbose, verbosity

# Custom typing
Framenumbers = Optional[Union[np.ndarray, List[int]]]
Subregion = Optional[
    Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]]  #  start_x, start_y, end_x, end_y


#### GENERAL VIDEO READING

def alert_me_if_there_is_no_video(acquisition_path: str) -> None:
    """
    Prints an error message if the acquisition path is missing a video.

    Parameters
    ----------
    acquisition_path

    Returns
    -------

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
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition,
                                                root_path=root_path, warn_if_no_video=False)
    if is_this_a_gcv(acquisition_path):
        return True
    elif is_this_a_t16(acquisition_path):
        return True
    elif is_this_a_t8(acquisition_path):
        return True
    elif is_this_a_mkv(acquisition_path):
        return True
    elif is_this_a_mp4(acquisition_path):
        return True
    elif is_this_a_mov(acquisition_path):
        return True
    else:
        customlog.log_debug(f"There is no video at {acquisition_path}.")
        return False

# Video types that find_available_videos can look for ('mkv' is a losslessly compressed video, with codec FFV1)
VIDEOTYPES = ['gcv', 't16', 't8', 'mkv', 'mp4', 'mov']

# Extension of each video type stored as a file or folder with an extension (tiffs are folders without extension)
VIDEO_EXTENSIONS = {'gcv': '.gcv', 'mkv': '.mkv', 'mp4': '.mp4', 'mov': '.MOV'}

def split_acquisition_path(acquisition_path: str) -> Tuple[str, Optional[str]]:
    """
    Splits an acquisition path into the path without the video extension and the video type the extension names.

    Acquisition paths are usually given without extension ('dataset/acq'), but can also include one ('dataset/acq.mp4').
    Only known video extensions are recognized (case-insensitively), so that acquisition names containing dots
    ('flow_1.5mlmin') are kept whole. A trailing separator ('dataset/acq.gcv/', from tab completion) is ignored.

    Parameters
    ----------
    acquisition_path : str

    Returns
    -------
    path : str
        The acquisition path without extension
    videotype : str or None
        The video type named by the extension, or None
    """
    acquisition_path = acquisition_path.rstrip('/\\') or acquisition_path
    base, extension = os.path.splitext(acquisition_path)
    for videotype, video_extension in VIDEO_EXTENSIONS.items():
        if extension.lower() == video_extension.lower():
            return base, videotype
    return acquisition_path, None

def video_path_for_type(acquisition_path: str, videotype: str) -> Optional[str]:
    """
    Path of the file (or folder, for gcv) holding the video of the given type for this acquisition path.

    If the acquisition path has no extension, the extension of the video type is appended.
    If it has the extension of this video type, it is used as is.
    If it has the extension of another video type, there is no video of this type: returns None.

    Parameters
    ----------
    acquisition_path : str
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

def find_available_videos(dataset_path: Optional[str] = None, dataset: Optional[str] = None,
                          root_path: Optional[str] = None,
                          videotype: Optional[str] = None) -> List[str]:
    """
    Lists available videos in a dataset.

    Parameters
    ----------
    dataset_path
    dataset
    root_path
    videotype

    Returns
    -------

    """
    if root_path is None:
        global __ROOT_PATH__
        root_path = __ROOT_PATH__
    if dataset is None:
        dataset = find_default_dataset(root_path)
    if dataset_path is not None:
        customlog.log_warning('find_available_videos: Passing a path directly is deprecated')
    else:
        if dataset is None:  # no dataset given, and none to auto-select (find_default_dataset logged it)
            return []
        dataset_path = generate_dataset_path(dataset, root_path=root_path)
    if not os.path.isdir(dataset_path):
        customlog.log_error(f'Cannot find videos in dataset {dataset}: {dataset_path} is not a directory')
        return []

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
    else:
        customlog.log_error(f'Unsupported data type: {videotype}')
        return []
    available_acquisitions.sort()
    return available_acquisitions


### ROOT PATH MANAGEMENT
__ROOT_PATH__ = '.'

def set_default_root_path(root_path: Optional[str] = None) -> None:
    """
    Sets the root path that is used by default to find datasets.

    Parameters
    ----------
    root_path

    Returns
    -------

    """
    global __ROOT_PATH__
    if root_path is None:
        return
    if not os.path.isdir(root_path):
        customlog.log_error(f'Cannot set default root path to {root_path}: is not a directory.')
        return
    __ROOT_PATH__ = root_path

def describe_root_path(root_path: Optional[str] = None) -> None:
    """
    Lists the available datasets at a root_path.

    Parameters
    ----------
    root_path

    Returns
    -------

    """
    if root_path is None:
        global __ROOT_PATH__
        root_path = __ROOT_PATH__
    available_datasets = find_available_datasets(root_path=root_path)
    customlog.log_info(f'Available datasets: {available_datasets}')
    pass


### DATASET MANAGEMENT
def is_this_a_dataset(dataset=None, root_path: Optional[str] = None) -> bool:
    """
    Checks if there is a video in the dataset

    Parameters
    ----------
    dataset
    root_path

    Returns
    -------

    """
    if root_path is None:
        global __ROOT_PATH__
        root_path = __ROOT_PATH__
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
    root_path

    Returns
    -------

    """
    if root_path is None:
        global __ROOT_PATH__
        root_path = __ROOT_PATH__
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
    root_path

    Returns
    -------

    """
    if root_path is None:
        global __ROOT_PATH__
        root_path = __ROOT_PATH__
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
        customlog.log_error(f'No datasets available at path {root_path}')
    return dataset

def find_dataset(dataset: Optional[str] = None, root_path: Optional[str] = None):
    """
    Returns the current dataset, or the default one if None is provided.

    Parameters
    ----------
    dataset
    root_path

    Returns
    -------

    """
    if dataset is None:
        dataset = find_default_dataset(root_path)
    if not is_this_a_dataset(dataset, root_path=root_path):
        customlog.log_warning(f'Is not a dataset: {dataset}')
    return dataset

def generate_dataset_path(dataset: Optional[str] = None, root_path: Optional[str] = None):
    """Returns the path of a dataset (the default one if None) in the root path."""
    if root_path is None:
        global __ROOT_PATH__
        root_path = __ROOT_PATH__
    if dataset is None:
        dataset = find_default_dataset(root_path)
    dataset_path = os.path.join(root_path, dataset)
    return dataset_path

def describe_dataset(dataset_path: Optional[str] = None, dataset: Optional[str] = None, root_path: Optional[str] = None,
                     videotype: Optional[str] = None, makeitshort=False) -> None:
    """
    Lists the available acquisitions of the dataset.
    
    Parameters
    ----------
    dataset_path
    dataset
    root_path
    videotype
    makeitshort

    Returns
    -------

    """
    if root_path is None:
        global __ROOT_PATH__
        root_path = __ROOT_PATH__
    if dataset_path is not None:
        customlog.log_warning('describe_dataset: Passing a path directly is deprecated')
    customlog.log_trace(f'describe_dataset: dataset {dataset} from root path {root_path}')
    if dataset is None:
        dataset = find_default_dataset(root_path)
    customlog.log_info(f'Dataset: {dataset}')
    customlog.log_trace(f'Dataset: {dataset} (root path: {root_path})')
    if not is_this_a_dataset(dataset, root_path=root_path):
        customlog.log_warning('Does not seem to be a valid dataset!')
    available_acquisitions = find_available_videos(dataset_path=dataset_path, dataset=dataset, root_path=root_path,
                                                   videotype=videotype)
    if len(available_acquisitions) == 0:
        customlog.log_warning(
            f'No videos {"" if videotype is None else f"of type {videotype} "} found in dataset {dataset} ({root_path})!')
        return
    if makeitshort:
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


### DATASHEET MANAGEMENT

from .reading_datasheets import (possible_acquisition_column_name, generate_dataworkbook_path, obtain_metainfo,
                                 obtain_acquisition_titles, load_or_create_worksheet, overwrite_datasheet)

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
        customlog.log_error(f'No acquisitions available for dataset {dataset}')
    return acquisition
def generate_acquisition_path(acquisition: str, dataset: Optional[str] = None, root_path:Optional[str] = None,
                              *, warn_if_no_video: bool = True) -> str:
    """
    Path of an acquisition, to give to the functions reading videos (get_frames, get_geometry...).

    There are two ways of designating an acquisition:

    - by dataset: acquisition is the name of a video in the dataset, and the path is
      root_path/dataset/acquisition (root_path defaults to the one set with set_default_root_path);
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
            if dataset is None:
                return
        acquisition = find_default_acquisition(dataset=dataset, root_path=root_path)
        if acquisition is None:
            return
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition,
                                                root_path=root_path)
    if dataset is None:
        customlog.log_info(f'Acquisition path: "{acquisition_path}"')
    else:
        customlog.log_info(f'Acquisition: "{acquisition}" ({dataset})')

    if not (is_this_a_video(acquisition_path)):
        if dataset is None:
            customlog.log_error(f'No video at {acquisition_path}')
        else:
            customlog.log_debug(f'Videos in {dataset} are {find_available_videos(dataset=dataset, root_path=root_path)}')
            customlog.log_error(f'No video named {acquisition} in dataset {dataset}')
        return

    # general
    frequency = get_acquisition_frequency(acquisition_path, unit="Hz")

    customlog.log_info(f'  Video type: {get_video_type(acquisition_path)}')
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
        one of VIDEOTYPES ('gcv', 't16', 't8', 'mkv', 'mp4', 'mov'), or None if there is no video
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition,
                                                root_path=root_path, warn_if_no_video=False)
    # same order as is_this_a_video and get_frames, if there are several videos for this acquisition
    if is_this_a_gcv(acquisition_path):
        return 'gcv'
    if is_this_a_t16(acquisition_path):
        return 't16'
    if is_this_a_t8(acquisition_path):
        return 't8'
    if is_this_a_mkv(acquisition_path):
        return 'mkv'
    if is_this_a_mp4(acquisition_path):
        return 'mp4'
    if is_this_a_mov(acquisition_path):
        return 'mov'
    customlog.log_debug(f'There is no video at {acquisition_path}: no video type')
    return None

# Framenumbers
def get_number_of_available_frames(acquisition_path: Optional[str] = None,
                                   *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[int]:
    """
    Returns the number of frames available for this video.

    Parameters
    ----------
    acquisition_path
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if not is_this_a_video(acquisition_path):
        customlog.log_error(f"There is no video at {acquisition_path}. Could not get number of available frames.")
        return None
    if is_this_a_gcv(acquisition_path):
        return get_number_of_available_frames_gcv(acquisition_path)
    elif is_this_a_t16(acquisition_path):
        return get_number_of_available_frames_t16(acquisition_path)
    elif is_this_a_t8(acquisition_path):
        return get_number_of_available_frames_t8(acquisition_path)
    elif is_this_a_mkv(acquisition_path):
        return get_number_of_available_frames_mkv(acquisition_path)
    elif is_this_a_mp4(acquisition_path):
        return get_number_of_available_frames_mp4(acquisition_path)
    elif is_this_a_mov(acquisition_path):
        return get_number_of_available_frames_mov(acquisition_path)
    else:
        customlog.log_error(f'Cannot get number of available frames for {acquisition_path}')
    return None

def get_acquisition_frequency(acquisition_path: Optional[str] = None, unit=None,
                              *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> float:
    """
    Returns the acquisition frequency (frame rate) of the given video.

    Parameters
    ----------
    acquisition_path
    unit
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if not is_this_a_video(acquisition_path):
        customlog.log_error(f"There is no video at {acquisition_path}. Could not get acquisition frequency.")
        return -1.
    if is_this_a_gcv(acquisition_path):
        return get_acquisition_frequency_gcv(acquisition_path, unit=unit)
    if is_this_a_t16(acquisition_path):
        return get_acquisition_frequency_t16(acquisition_path, unit=unit)
    if is_this_a_t8(acquisition_path):
        return get_acquisition_frequency_t8(acquisition_path, unit=unit)
    if is_this_a_mkv(acquisition_path):
        return get_acquisition_frequency_mkv(acquisition_path, unit=unit)
    if is_this_a_mov(acquisition_path):
        return get_acquisition_frequency_mov(acquisition_path, unit=unit)
    if is_this_a_mp4(acquisition_path):
        return get_acquisition_frequency_mp4(acquisition_path, unit=unit)
    else:
        customlog.log_error(f"Could not get acquisition frequency for {acquisition_path}: returning -1.")
        return -1.

# Time units, as the number of them in a second (same units as the timestamps of gcv videos)
TIME_UNITS = {'ns': 1e9, 'us': 1e6, 'ms': 1e3, 's': 1., 'min': 1 / 60}

def seconds_to(unit: Optional[str]) -> float:
    """Number of the given time unit in a second (None: s), to convert times from seconds."""
    if unit is None:
        return 1.
    if unit not in TIME_UNITS:
        customlog.log_warning(f'Unrecognized time unit: {unit}, using s')
        return 1.
    return TIME_UNITS[unit]

def get_acquisition_duration(acquisition_path: Optional[str] = None, framenumbers: Optional[np.ndarray] = None, unit=None,
                             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[float]:
    """
    Returns the total duration of the given video.

    Parameters
    ----------
    acquisition_path
    framenumbers
    unit
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    customlog.log_subtrace('func:get_acquisition_duration')
    framenumbers = format_framenumbers(acquisition_path, framenumbers)
    if framenumbers is None:
        customlog.log_error("ERROR Wrong framenumber, couldnt format it")
        return None

    if is_this_a_gcv(acquisition_path):
        return get_acquisition_duration_gcv(acquisition_path, framenumbers=framenumbers, unit=unit)
    elif is_this_a_t16(acquisition_path):
        return get_acquisition_duration_t16(acquisition_path, framenumbers=framenumbers, unit=unit)
    else:
        # Duration is the time elapsed between the first and the last frame, consistent with gcv:
        # for the whole video (or any contiguous selection) this is (number of frames - 1) / fps
        freq_hz = get_acquisition_frequency(acquisition_path, unit='Hz')
        if not freq_hz:
            # None when the frequency could not be read, 0 when the video does not give it
            customlog.log_error(f'Could not get acquisition duration: unknown acquisition frequency ({freq_hz})')
            return None
        duration_s = (framenumbers.max() - framenumbers.min()) / freq_hz
        return duration_s * seconds_to(unit)

def format_framenumbers(acquisition_path: str, framenumbers: Framenumbers = None) -> Optional[np.ndarray]:
    """
    Helper function to ensure a specified `framenumbers` is valid. In particular, transforms `None` into a list of all available framenumbers.

    Parameters
    ----------
    acquisition_path
    framenumbers

    Returns
    -------

    """
    if not is_this_a_video(acquisition_path):
        customlog.log_debug(f"There is no video at {acquisition_path}. Could not format the framenumbers {framenumbers}.")
        return None
    number_of_available_frames = get_number_of_available_frames(acquisition_path)
    if number_of_available_frames is None:
        customlog.log_debug('No available frames. Formatted framenumber is None.')
        return None
    if framenumbers is None:  # Default value for framenumbers
        framenumbers = np.arange(number_of_available_frames)
    framenumbers = np.array(framenumbers)  # handle the array_like case
    #Check that the demand is reasonable
    if framenumbers.min() < 0:
        customlog.log_error('Asked for negative framenumber ??')
        return None
    if framenumbers.max() >= number_of_available_frames:
        customlog.log_error(
            f'Requested framenumber {framenumbers.max()} while there are only {number_of_available_frames} frames for this dataset.')
        return None
    return framenumbers

## Time data
def get_t_frames(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None,
                 *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """Returns the time, in frames (integers)"""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return format_framenumbers(acquisition_path, framenumbers=framenumbers).astype(float)
def get_times(acquisition_path: Optional[str] = None, framenumbers: Optional[np.ndarray] = None, unit=None,
              *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """Returns the times at which `framenumbers` were taken, in the given unit (s by default)."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    framenumbers = format_framenumbers(acquisition_path, framenumbers)
    if framenumbers is None:
        customlog.log_error("ERROR Wrong framenumber, couldnt format it")
        return None

    # Retrieve the frames
    if is_this_a_gcv(acquisition_path):
        times = get_times_gcv(acquisition_path, framenumbers, unit=unit)
    elif is_this_a_t16(acquisition_path):
        times = (np.arange(framenumbers.max() + 1) / get_acquisition_frequency_t16(acquisition_path))[framenumbers]
        times = times * seconds_to(unit)
    else:
        freq_hz = get_acquisition_frequency(acquisition_path, unit='Hz')
        if not freq_hz:
            # None when the frequency could not be read, 0 when the video does not give it
            customlog.log_error(f'Could not get times: unknown acquisition frequency ({freq_hz})')
            return None
        times = framenumbers / freq_hz * seconds_to(unit)

    return times

def get_t_s(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None,
            *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Returns the time at which `framenumbers` were taken, in seconds.

    Parameters
    ----------
    acquisition_path
    framenumbers
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_times(acquisition_path, framenumbers=framenumbers, unit='s')

def get_t_ms(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Returns the time at which `framenumbers` were taken, in milliseconds.

    Parameters
    ----------
    acquisition_path
    framenumbers
    dataset
    acquisition
    root_path

    Returns
    -------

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
    if is_this_a_gcv(acquisition_path) or is_this_a_t16(acquisition_path) or is_this_a_t8(acquisition_path):
        return None
    if is_this_a_mkv(acquisition_path):
        return get_recording_settings_mkv(acquisition_path)
    if is_this_a_mp4(acquisition_path):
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
        the missing frames, by chunks of consecutive frames, numbered from the first frame of the video. Always empty
        for the videos other than gcv, which have no frame numbers.
    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if is_this_a_gcv(acquisition_path):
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
    """Returns the chunks of missing frames that are in `framenumbers`."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    customlog.log_subtrace('func:get_acquisition_duration')
    all_missing_chunks = missing_frames(acquisition_path)
    explicit_framenumbers = format_framenumbers(acquisition_path, framenumbers)

    # get the missing frames which are in the requested framenumbers
    missing_chunks_in_framenumbers = []
    for chunk in all_missing_chunks:
        chunk_missing = []
        for frame in chunk:
            if frame in explicit_framenumbers:
                chunk_missing.append(frame)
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
                 *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[Tuple]:
    """
    Returs the triplet (length, height, width) of a video, i.e. its number of frames, and frame geometry in pixels.

    Parameters
    ----------
    acquisition_path
    framenumbers
    subregion
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    customlog.log_subtrace('func:get_geometry')
    if not is_this_a_video(acquisition_path):
        customlog.log_error(f"There is no video at {acquisition_path}. Could not get geometry.")
        return None
    formatted_fns = format_framenumbers(acquisition_path, framenumbers)
    if formatted_fns is None: return None

    # get the video length
    length = formatted_fns.size

    # get the geometry of a sample frame
    if is_this_a_gcv(acquisition_path):
        # With gcv we do not need the video, the info is in the meta file
        height, width = get_frame_geometry_gcv(acquisition_path)
        sampleframe = crop_frame(np.empty((height, width)), subregion=subregion)
    else:
        # General method
        sampleframe = get_frame(acquisition_path, int(formatted_fns[0]), subregion=subregion)

        if sampleframe is None:
            customlog.log_error(f'Video {acquisition_path}: Could not get geometry (frame 0 unavailable)')
            return None
    height, width = sampleframe.shape

    return length, height, width

## Space data
def get_z_px(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Returns the vertical coordinates of the pixels of the frames cropped to `subregion`, in pixels.

    Parameters
    ----------
    acquisition_path
    framenumbers
    subregion
    resize_factor
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    length, height, width = get_geometry(acquisition_path, framenumbers=framenumbers, subregion=subregion)
    return np.arange(height * resize_factor) / resize_factor

def get_x_px(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in pixels.

    Parameters
    ----------
    acquisition_path
    framenumbers
    subregion
    resize_factor
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    length, height, width = get_geometry(acquisition_path, framenumbers=framenumbers, subregion=subregion)
    return np.arange(width * resize_factor) / resize_factor

def get_x_mm(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1, px_per_mm: float = 1.,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in millimeters.

    Parameters
    ----------
    acquisition_path
    framenumbers
    subregion
    resize_factor
    px_per_mm
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_x_px(acquisition_path, framenumbers, subregion, resize_factor) / px_per_mm

def get_x_m(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
            resize_factor: int = 1, px_per_mm: float = 1.,
            *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in m."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_x_mm(acquisition_path, framenumbers, subregion, resize_factor, px_per_mm) / 1e3

def get_x_um(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
             resize_factor: int = 1, px_per_mm: float = 1.,
             *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """Returns the horizontal coordinates of the pixels of the frames cropped to `subregion`, in um."""
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    return get_x_mm(acquisition_path, framenumbers, subregion, resize_factor, px_per_mm) * 1e3



# Frames getting
def get_frames(acquisition_path: Optional[str] = None, framenumbers: Framenumbers = None, subregion: Subregion = None,
               *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Extracts several frames from a video. Using framenumbers=None returns all available frames (can be very heavy).

    Parameters
    ----------
    acquisition_path
    framenumbers
    subregion
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if not is_this_a_video(acquisition_path):
        customlog.log_error(f"There is no video at {acquisition_path}. Could not get frames")
        return None
    framenumbers = format_framenumbers(acquisition_path, framenumbers)
    if framenumbers is None:
        customlog.log_warning(f"No framenumbers specified: could not get frames for {acquisition_path}")
        return None

    # Retrieve the frames
    if is_this_a_gcv(acquisition_path):
        frames = get_frames_gcv(acquisition_path, framenumbers)
    elif is_this_a_t16(acquisition_path):
        frames = get_frames_t16(acquisition_path, framenumbers)
    elif is_this_a_t8(acquisition_path):
        frames = get_frames_t8(acquisition_path, framenumbers)
    elif is_this_a_mkv(acquisition_path):
        frames = get_frames_mkv(acquisition_path, framenumbers)
    elif is_this_a_mp4(acquisition_path):
        frames = get_frames_mp4(acquisition_path, framenumbers)
    elif is_this_a_mov(acquisition_path):
        frames = get_frames_mov(acquisition_path, framenumbers)
    else:
        customlog.log_error(f'Cannot get frames: there is no video at {acquisition_path}')
        return None

    # crop the subregion
    frames = crop_frames(frames, subregion=subregion)

    # # reverse the y direction
    # # so that we can visualize with plt.imshow and origin='lower'
    # # and still have the right lines numbers
    # if frames is not None:
    #     frames = frames[:, ::-1, :]

    return frames

def get_frame(acquisition_path: Optional[str] = None, framenumber: Optional[int] = None, subregion: Subregion = None,
              *, dataset: Optional[str] = None, acquisition: Optional[str] = None, root_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Extracts a single frame of a video.

    Parameters
    ----------
    acquisition_path
    framenumber
    subregion
    dataset
    acquisition
    root_path

    Returns
    -------

    """
    acquisition_path = resolve_acquisition_path(acquisition_path, dataset=dataset, acquisition=acquisition, root_path=root_path)
    if not is_this_a_video(acquisition_path):
        customlog.log_error(f"There is no video at {acquisition_path}. Could not get frame {framenumber}.")
        return None
    if framenumber is None:
        customlog.log_warning(f"No framenumber specified: could not get frame for {acquisition_path}")
        return None
    frames = get_frames(acquisition_path, np.array([framenumber]), subregion=subregion)
    if frames is None:
        customlog.log_warning(f"Could not get frame {framenumber} for {acquisition_path}")
        return None
    return frames[0]

###### SPECIFIC VIDEO READING
pass

### GCV VIDEO READING

from .reading_gcv import (Meta, Stamps, find_available_gcv, gcv_path_of, is_this_a_gcv,
                          get_number_of_available_frames_gcv, get_acquisition_frequency_gcv,
                          get_acquisition_duration_gcv, get_times_gcv, get_frames_gcv, clear_gcv_cache, retrieve_meta,
                          get_frame_geometry_gcv, retrieve_stamps, get_number_of_available_frames_stamps,
                          missing_framenumbers_gcv, identify_missing_framenumbers, get_camera_timestamps,
                          get_computer_timestamps, get_monotonic_timebound, get_regularly_spaced_stamps,
                          get_number_of_available_frames_rawvideo, get_frames_rawvideo)

### TIFF 16-BITS VIDEO (t16) READING

from .reading_tiffs import (find_available_tiffs, find_available_t16, find_available_t8, is_this_a_tiff, is_this_a_t16,
                            is_this_a_t8, get_number_of_available_frames_t16, get_number_of_available_frames_t8,
                            get_frames_t16, get_frames_t16_conservequality, get_frames_t8,
                            get_acquisition_frequency_t16, get_acquisition_frequency_t8, get_acquisition_duration_t16)

### LOSSLESSLY COMPRESSED VIDEO (mkv) READING

from .reading_videotags import (parse_recording_settings, recorded_capture_frequency, recorded_lost_frames,
                                get_recording_settings_of_file, read_mkv_tag_strings, read_mp4_tag_strings)
from .reading_mkv import (find_available_mkv, is_this_a_mkv, capture_mkv, get_number_of_available_frames_mkv,
                          get_recording_settings_mkv, get_acquisition_frequency_mkv, get_frames_mkv)

### LOSSY COMPRESSED VIDEO (mp4) READING

from .reading_mp4 import (find_available_mp4, is_this_a_mp4, capture_mp4, get_number_of_available_frames_mp4,
                          get_recording_settings_mp4, get_acquisition_frequency_mp4, get_frame_geometry_mp4,
                          get_frames_mp4)

### LOSSY COMPRESSED VIDEO (mov) READING

from .reading_mov import (find_available_mov, is_this_a_mov, capture_mov, get_number_of_available_frames_mov,
                          get_acquisition_frequency_mov, get_frame_geometry_mov, get_frames_mov)


### ACQUISITIONS DATA EDITING
pass

# Remove a background
def remove_bckgnd_from_frames(frames: np.ndarray, bckgnd: np.ndarray = None):
    """Subtracts a background from frames, and rescales them to [0, 255]."""
    if bckgnd is None:
        return frames
    # this takes time bck of the typecasting
    frames_bckgnd_removed = frames.astype(float) - np.expand_dims(bckgnd, axis=0)  # remove bckgnd
    frames_bckgnd_removed -= np.min(frames_bckgnd_removed)  # minimum is zero
    maximum = np.max(frames_bckgnd_removed)
    if maximum > 0:  # frames equal to the background stay 0 everywhere
        frames_bckgnd_removed *= 255 / maximum  # maximum is 255
    return frames_bckgnd_removed

def remove_bckgnd_from_frame(frame, bckgnd: np.ndarray = None):
    """Subtracts a background from a frame, and rescales it to [0, 255]."""
    return remove_bckgnd_from_frames(np.array([frame]), bckgnd=bckgnd)[0]


# Crop to a subregion
def crop_frames(frames, subregion: Subregion = None):
    """Crops frames to a subregion (start_x, start_y, end_x, end_y)."""
    if frames is None: return None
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


###### VIDEO SAVING

from .saving_videos import save_frames_to_video, save_acquisition_to_video, save_all_gcv_videos, convert_tiff_to_gcv
