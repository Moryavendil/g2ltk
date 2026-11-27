from typing import Optional, Any, List
import numpy as np
import cv2 # to manipulate images and videos
import os # to navigate in the directories

from . import video_path_for_type

from .. import customlog

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['find_available_mov', 'is_this_a_mov', 'capture_mov',
           'get_number_of_available_frames_mov', 'get_acquisition_frequency_mov',
           'get_frame_geometry_mov', 'get_frames_mov']

###### LOSSY COMPRESSED VIDEO (mp4) READING

def find_available_mov(dataset_path: str) ->List[str]:
    """Lists the mov acquisitions of a dataset folder."""

    available_acquisitions = [f[:-4] for f in os.listdir(dataset_path) if os.path.isfile(os.path.join(dataset_path, f)) and f.endswith('.MOV')]
    available_acquisitions.sort()
    return available_acquisitions

def is_this_a_mov(acquisition_path: str) -> bool:
    """Checks if there is a mov video for the given acquisition path."""
    customlog.log_subtrace('func:is_this_a_mov')
    video:Optional[Any] = capture_mov(acquisition_path)
    if video is None:
        return False
    else:
        video.release()
        return True

def capture_mov(acquisition_path:str) -> Optional[Any]:
    """Opens the mov video of an acquisition with OpenCV (cv2.VideoCapture), or returns None."""
    customlog.log_subtrace('func:capture_mov')
    # This only captures LOSSY COMPRESSED VIDEOS WITH CODEC H264 AND FILETYPE MP4

    # Check for existence
    video_path = video_path_for_type(acquisition_path, 'mov')
    if video_path is None:
        return None  # the acquisition path has the extension of another video type

    if not os.path.isfile(video_path):
        customlog.log_trace(f'No mov video named {video_path}')
        return None

    # Open video
    video = cv2.VideoCapture(video_path)

    if video.isOpened()== False:
        customlog.log_error(f'Error opening video file {video_path}')
        return None

    #Check codec
    fourcc = int(video.get(cv2.CAP_PROP_FOURCC))
    codec = chr(fourcc&0xff) + chr((fourcc>>8)&0xff) + chr((fourcc>>16)&0xff) + chr((fourcc>>24)&0xff)

    # if codec != 'avc1':
    #     video.release()
    #     log_error(f"Codec is {codec}. Cannot read frames from video that is not lossy compressed with codec avc1")
    #     return None

    return video

def get_number_of_available_frames_mov(acquisition_path: str) -> Optional[int]:
    """Returns the number of frames of a mov video."""
    video = capture_mov(acquisition_path)
    if video is not None:
        n_framenumbers_tot:int = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.release()
        return n_framenumbers_tot
    return None

def get_acquisition_frequency_mov(acquisition_path, unit='Hz'):
    """Returns the frame rate of a mov video."""
    video = capture_mov(acquisition_path)
    if video is not None:
        fps = video.get(cv2.CAP_PROP_FPS)
        video.release()
        return fps
    return None

def get_frame_geometry_mov(acquisition_path):
    """Returns the size (height, width) of the frames of a mov video."""
    video = capture_mov(acquisition_path)
    if video is not None:
        height:int = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width:int = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        video.release()
        return height, width
    return None

def get_frames_mov(acquisition_path:str, framenumbers:np.ndarray) -> Optional[np.ndarray]:
    """Reads frames of a mov video."""

    # Capture the video
    video = capture_mov(acquisition_path)

    height:int = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width:int = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    length:int = len(framenumbers)

    frames = np.empty([length, height, width], np.uint8)

    # A video that was just opened reads frame 0 next. Seeking is slow (it decodes from an earlier keyframe), and is
    # done in the loop only when needed, so that the first frame is not seeked twice
    current_framenumber:int = -1
    for i_frame, framenumber in enumerate(framenumbers):
        # Since the mp4video is compressed, the reading without moving is optimized and faster
        # so for speed purposes we avoid moving if we don't have to
        if framenumber != current_framenumber + 1:
            video.set(cv2.CAP_PROP_POS_FRAMES, framenumber)

        current_framenumber = framenumber

        ret, frame = video.read()
        if ret == False:
            video.release()
            raise OSError(f'Could not read frame {framenumber} of the video {acquisition_path}.')
        else:
            frames[i_frame] = frame[:,:,0]

    video.release()

    return frames