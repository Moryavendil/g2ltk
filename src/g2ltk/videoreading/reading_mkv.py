from typing import Dict, List, Optional
import numpy as np
import cv2 # to manipulate images and videos
import os # to navigate in the directories

from . import video_path_for_type
from ._opencv import open_video, is_readable, frame_geometry, number_of_frames, frame_rate, read_frames
from .reading_videotags import get_recording_settings_of_file, recorded_capture_frequency

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['find_available_mkv', 'is_this_a_mkv', 'capture_mkv', 'get_number_of_available_frames_mkv',
           'get_recording_settings_mkv', 'get_acquisition_frequency_mkv', 'get_frame_geometry_mkv',
           'get_frames_mkv']

###### LOSSLESSLY COMPRESSED VIDEO (mkv, codec FFV1) READING

def find_available_mkv(dataset_path: str) ->List[str]:
    """Lists the mkv acquisitions of a dataset folder."""
    extension = '.mkv'
    available_acquisitions = [f[:-len(extension)] for f in os.listdir(dataset_path)
                              if os.path.isfile(os.path.join(dataset_path, f)) and f.endswith(extension)]
    available_acquisitions.sort()
    return available_acquisitions

def is_this_a_mkv(acquisition_path: str) -> bool:
    """
    Checks if there is a losslessly compressed video (mkv, codec FFV1) for the given acquisition path.

    A file that exists but cannot be read (e.g. with another codec) is not a video: it is warned about, once.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    bool
    """
    return is_readable(acquisition_path, capture_mkv)

def capture_mkv(acquisition_path:str) -> cv2.VideoCapture:
    """
    Opens the mkv video of an acquisition with OpenCV.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    cv2.VideoCapture
        The opened video. Release it after use.

    Raises
    ------
    FileNotFoundError
        If there is no mkv video for this acquisition path.
    OSError
        If OpenCV cannot open it.
    ValueError
        If its codec is not 'FFV1'.
    """
    return open_video(video_path_for_type(acquisition_path, 'mkv'), 'mkv', codecs=('FFV1',))

def get_number_of_available_frames_mkv(acquisition_path: str) -> int:
    """Returns the number of frames of a mkv video."""
    video = capture_mkv(acquisition_path)
    try:
        return number_of_frames(video)
    finally:
        video.release()

def get_recording_settings_mkv(acquisition_path: str) -> Optional[Dict[str, str]]:
    """
    Recording settings written by Limrendir in the tags of the mkv video (see reading_videotags), or None.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    dict or None
    """
    video_path = video_path_for_type(acquisition_path, 'mkv')
    if video_path is None:
        return None
    return get_recording_settings_of_file(video_path)

def get_acquisition_frequency_mkv(acquisition_path: str) -> float:
    """
    Returns the acquisition frequency of a mkv video, in Hz (the capture frequency recorded in its tags, else its frame rate).

    Raises
    ------
    ValueError
        If the video does not give its frame rate.
    """
    # Videos recorded with Limrendir are played at a fixed frame rate, which is not the one of the acquisition:
    # the capture frame rate is in their tags
    capture_frequency = recorded_capture_frequency(get_recording_settings_mkv(acquisition_path))
    if capture_frequency is not None:
        return capture_frequency
    video = capture_mkv(acquisition_path)
    try:
        return frame_rate(video, acquisition_path)
    finally:
        video.release()

def get_frame_geometry_mkv(acquisition_path: str) -> tuple:
    """Returns the size (height, width) of the frames of a mkv video."""
    video = capture_mkv(acquisition_path)
    try:
        return frame_geometry(video)
    finally:
        video.release()

def get_frames_mkv(acquisition_path:str, framenumbers:np.ndarray) -> np.ndarray:
    """
    Reads frames of a mkv video, as uint8 (the first channel of each frame).

    Raises
    ------
    OSError
        If a frame cannot be read.
    """
    return read_frames(capture_mkv(acquisition_path), framenumbers, acquisition_path)
