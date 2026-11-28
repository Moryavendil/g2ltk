from typing import List
import numpy as np
import cv2 # to manipulate images and videos
import os # to navigate in the directories

from . import video_path_for_type
from ._opencv import open_video, is_readable, frame_geometry, number_of_frames, frame_rate, read_frames

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['find_available_avi', 'is_this_a_avi', 'capture_avi', 'get_number_of_available_frames_avi',
           'get_acquisition_frequency_avi', 'get_frame_geometry_avi', 'get_frames_avi']

###### COMPRESSED VIDEO (AVI) READING (e.g. written by save_frames_to_video, with the codec MJPG)

def find_available_avi(dataset_path: str) -> List[str]:
    """Lists the avi acquisitions of a dataset folder."""
    extension = '.avi'
    available_acquisitions = [f[:-len(extension)] for f in os.listdir(dataset_path)
                              if os.path.isfile(os.path.join(dataset_path, f)) and f.endswith(extension)]
    available_acquisitions.sort()
    return available_acquisitions

def is_this_a_avi(acquisition_path: str) -> bool:
    """
    Checks if there is an avi video (.avi file, with any codec that OpenCV reads) for the given acquisition path.

    A file that exists but cannot be read (by OpenCV) is not a video: it is warned about, once.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

    Returns
    -------
    bool
    """
    return is_readable(acquisition_path, capture_avi)

def capture_avi(acquisition_path: str) -> cv2.VideoCapture:
    """
    Opens the avi video of an acquisition with OpenCV.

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
        If there is no avi video for this acquisition path.
    OSError
        If OpenCV cannot open it.
    """
    return open_video(video_path_for_type(acquisition_path, 'avi'), 'avi', codecs=None)

def get_number_of_available_frames_avi(acquisition_path: str) -> int:
    """Returns the number of frames of an avi video."""
    video = capture_avi(acquisition_path)
    try:
        return number_of_frames(video)
    finally:
        video.release()

def get_acquisition_frequency_avi(acquisition_path: str) -> float:
    """
    Returns the acquisition frequency of an avi video, in Hz (its frame rate).

    Raises
    ------
    ValueError
        If the video does not give its frame rate.
    """
    video = capture_avi(acquisition_path)
    try:
        return frame_rate(video, acquisition_path)
    finally:
        video.release()

def get_frame_geometry_avi(acquisition_path: str) -> tuple:
    """Returns the size (height, width) of the frames of an avi video."""
    video = capture_avi(acquisition_path)
    try:
        return frame_geometry(video)
    finally:
        video.release()

def get_frames_avi(acquisition_path: str, framenumbers: np.ndarray) -> np.ndarray:
    """
    Reads frames of an avi video, as uint8 (the first channel of each frame).

    Raises
    ------
    OSError
        If a frame cannot be read.
    """
    return read_frames(capture_avi(acquisition_path), framenumbers, acquisition_path)
