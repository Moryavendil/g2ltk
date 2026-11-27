"""
Reading videos with OpenCV (cv2.VideoCapture): the part common to the mkv, mp4 and mov readers.
"""
from typing import Callable, Optional, Sequence, Set, Tuple
import os

import cv2
import numpy as np

from .. import customlog

# The video files that were found unreadable, and already warned about (once per file: the detection functions
# is_this_a_... are called often)
_warned_unreadable: Set[str] = set()


def codec_of(video: cv2.VideoCapture) -> str:
    """The codec of a video opened with OpenCV, as its four characters (e.g. 'avc1', 'FFV1')."""
    fourcc = int(video.get(cv2.CAP_PROP_FOURCC))
    return ''.join(chr((fourcc >> shift) & 0xff) for shift in (0, 8, 16, 24))


def open_video(video_path: Optional[str], videotype: str, codecs: Optional[Sequence[str]] = None) -> cv2.VideoCapture:
    """
    Opens a video file with OpenCV.

    Parameters
    ----------
    video_path : str or None
        The path of the video file (None if the acquisition path has the extension of another video type).
    videotype : str
        The type of video, for the error messages ('mkv', 'mp4', 'mov').
    codecs : sequence of str, optional
        The codecs accepted (compared in lower case). By default, any codec is accepted.

    Returns
    -------
    cv2.VideoCapture
        The opened video. Release it after use.

    Raises
    ------
    FileNotFoundError
        If there is no video file at video_path.
    OSError
        If OpenCV cannot open the file.
    ValueError
        If the codec of the video is not one of codecs.
    """
    if video_path is None or not os.path.isfile(video_path):
        raise FileNotFoundError(f'There is no {videotype} video at {video_path}')

    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        raise OSError(f'OpenCV cannot open the video file {video_path}')

    if codecs is not None:
        codec = codec_of(video)
        if codec.lower() not in [c.lower() for c in codecs]:
            video.release()
            raise ValueError(f'The video {video_path} has the codec {codec!r}: {videotype} videos are read only with '
                             f'the codec {" or ".join(repr(c) for c in codecs)}.')
    return video


def is_readable(acquisition_path: str, capture: Callable[[str], cv2.VideoCapture]) -> bool:
    """
    Whether capture(acquisition_path) opens a video. A file that exists but cannot be read is warned about, once.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition
    capture : callable
        The function opening the video of the acquisition (capture_mkv, capture_mp4, capture_mov).

    Returns
    -------
    bool
    """
    try:
        video = capture(acquisition_path)
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as error:
        if acquisition_path not in _warned_unreadable:
            _warned_unreadable.add(acquisition_path)
            customlog.log_warning(f'{error} It is not read as a video.')
        return False
    video.release()
    return True


def frame_geometry(video: cv2.VideoCapture) -> Tuple[int, int]:
    """The size (height, width) of the frames of a video opened with OpenCV."""
    return int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(video.get(cv2.CAP_PROP_FRAME_WIDTH))


def number_of_frames(video: cv2.VideoCapture) -> int:
    """The number of frames of a video opened with OpenCV."""
    return int(video.get(cv2.CAP_PROP_FRAME_COUNT))


def frame_rate(video: cv2.VideoCapture, video_path: str) -> float:
    """
    The frame rate of a video opened with OpenCV.

    Raises
    ------
    ValueError
        If the video file does not give its frame rate.
    """
    fps = video.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        raise ValueError(f'The video file {video_path} does not give its frame rate.')
    return float(fps)


def read_frames(video: cv2.VideoCapture, framenumbers: np.ndarray, acquisition_path: str) -> np.ndarray:
    """
    Reads frames of a video opened with OpenCV, and releases it.

    The frames are converted to grayscale by keeping their first channel.

    Parameters
    ----------
    video : cv2.VideoCapture
        the video, opened with OpenCV (see open_video)
    framenumbers : np.ndarray
        the numbers of the frames to read (valid ones, see format_framenumbers)
    acquisition_path : str
        for the error messages

    Returns
    -------
    np.ndarray
        the frames (uint8), shaped (len(framenumbers), height, width)

    Raises
    ------
    OSError
        If a frame cannot be read.
    """
    try:
        height, width = frame_geometry(video)
        frames = np.empty([len(framenumbers), height, width], np.uint8)

        # A video that was just opened reads frame 0 next. Seeking is slow (it decodes from an earlier keyframe),
        # and is done only when needed: reading the next frame of a compressed video is much faster
        current_framenumber: int = -1
        for i_frame, framenumber in enumerate(framenumbers):
            if framenumber != current_framenumber + 1:
                video.set(cv2.CAP_PROP_POS_FRAMES, int(framenumber))
            current_framenumber = framenumber

            ret, frame = video.read()
            if not ret:
                raise OSError(f'Could not read frame {framenumber} of the video {acquisition_path}.')
            frames[i_frame] = frame[:, :, 0]
    finally:
        video.release()
    return frames
