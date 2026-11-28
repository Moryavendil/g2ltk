from typing import Dict, List, Optional
import numpy as np
import cv2 # to manipulate images and videos
import os # to navigate in the directories

from . import video_path_for_type
from ._opencv import open_video, is_readable, frame_geometry, number_of_frames, frame_rate, read_frames
from .reading_videotags import get_recording_settings_of_file, recorded_capture_frequency

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['find_available_mp4', 'is_this_a_mp4', 'capture_mp4', 'get_number_of_available_frames_mp4',
           'get_recording_settings_mp4', 'get_acquisition_frequency_mp4', 'get_frame_geometry_mp4',
           'get_frames_mp4']

###### COMPRESSED VIDEO (mp4) READING: with the codec H.264 for the videos recorded with Limrendir, mp4v for those
###### written by save_frames_to_video, or any other codec that OpenCV reads

def find_available_mp4(dataset_path: str) ->List[str]:
    """Lists the mp4 acquisitions of a dataset folder."""
    extension = '.mp4'
    available_acquisitions = [f[:-len(extension)] for f in os.listdir(dataset_path)
                              if os.path.isfile(os.path.join(dataset_path, f)) and f.endswith(extension)]
    available_acquisitions.sort()
    return available_acquisitions

def is_this_a_mp4(acquisition_path: str) -> bool:
    """
    Checks if there is a mp4 video (.mp4 file, with any codec that OpenCV reads) for the given acquisition path.

    A file that exists but cannot be read (by OpenCV) is not a video: it is warned about, once.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    bool
    """
    return is_readable(acquisition_path, capture_mp4)

def capture_mp4(acquisition_path:str) -> cv2.VideoCapture:
    """
    Opens the mp4 video of an acquisition with OpenCV.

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
        If there is no mp4 video for this acquisition path.
    OSError
        If OpenCV cannot open it.
    """
    return open_video(video_path_for_type(acquisition_path, 'mp4'), 'mp4', codecs=None)

def get_number_of_available_frames_mp4(acquisition_path: str) -> int:
    """Returns the number of frames of a mp4 video."""
    video = capture_mp4(acquisition_path)
    try:
        return number_of_frames(video)
    finally:
        video.release()

def get_recording_settings_mp4(acquisition_path: str) -> Optional[Dict[str, str]]:
    """
    Recording settings written by Limrendir in the tags of the mp4 video (see reading_videotags), or None.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    dict or None
    """
    video_path = video_path_for_type(acquisition_path, 'mp4')
    if video_path is None:
        return None
    return get_recording_settings_of_file(video_path)

def get_acquisition_frequency_mp4(acquisition_path: str) -> float:
    """
    Returns the acquisition frequency of a mp4 video, in Hz (the capture frequency recorded in its tags, else its frame rate).

    Raises
    ------
    ValueError
        If the video does not give its frame rate.
    """
    # Videos recorded with Limrendir are played at a fixed frame rate, which is not the one of the acquisition:
    # the capture frame rate is in their tags
    capture_frequency = recorded_capture_frequency(get_recording_settings_mp4(acquisition_path))
    if capture_frequency is not None:
        return capture_frequency
    video = capture_mp4(acquisition_path)
    try:
        return frame_rate(video, acquisition_path)
    finally:
        video.release()

def get_frame_geometry_mp4(acquisition_path: str) -> tuple:
    """Returns the size (height, width) of the frames of a mp4 video."""
    video = capture_mp4(acquisition_path)
    try:
        return frame_geometry(video)
    finally:
        video.release()

def get_frames_mp4(acquisition_path:str, framenumbers:np.ndarray) -> np.ndarray:
    """
    Reads frames of a mp4 video, as uint8 (the first channel of each frame).

    Raises
    ------
    OSError
        If a frame cannot be read.
    """
    return read_frames(capture_mp4(acquisition_path), framenumbers, acquisition_path)
