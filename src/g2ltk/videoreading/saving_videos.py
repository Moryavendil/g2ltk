from typing import Optional
import numpy as np
import os
import shutil
import cv2 # to manipulate images and videos

from .. import force_print, throw_warning
from .. import customlog

from . import are_there_missing_frames, resize_frames, find_available_videos, get_frames, get_times, format_framenumbers
from . import generate_acquisition_path, split_acquisition_path, convert_frames_to_8_bits
from . import is_this_a_gcv, get_video_type
from .reading_tiffs import _tiff_images
from .reading_gcv import _TIFF_FIELD_PREFIX

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['save_frames_to_video', 'save_acquisition_to_video', 'save_all_gcv_videos',
           'convert_tiff_to_gcv']

# save videos for easyvisualisation

def save_frames_to_video(video_rawpath:str, frames:np.ndarray, fps:float = 25., filetype:str = 'mkv', codec:Optional[str] = None, resize_factor:int = 1):
    """
    Saves frames as a video file (mkv with the FFV1 codec by default), in grayscale.

    The videos written with the default codecs are read by g2ltk: mkv as losslessly compressed videos, mp4 and avi as
    compressed videos (with any codec that OpenCV reads).

    Parameters
    ----------
    video_rawpath : str
        The path of the video file, without its extension. Its folder must exist.
    frames : np.ndarray
        The frames, shaped (length, height, width), with values in [0, 255] (the videos are written in 8 bits).
    fps : float, optional
        The frame rate of the video. Default is 25.
    filetype : str, optional
        The extension of the video file: 'mkv' (default), 'avi' or 'mp4'.
    codec : str, optional
        The codec, as its four characters. The default depends on filetype: 'FFV1' (lossless) for mkv, 'MJPG' for avi,
        'mp4v' for mp4.
    resize_factor : int, optional
        The factor by which the frames are resized (see resize_frames). Default is 1.

    Raises
    ------
    ValueError
        If the frames have values outside [0, 255].
    FileNotFoundError
        If the folder of the video does not exist.
    OSError
        If OpenCV cannot write a video with this codec and file type.
    """
    # couple ok : codec FFV1, filetype mkv (LOSSLESS)
    # couple ok : codec MJPG or XVID, filetype avi (H264 cannot be written by the opencv-python packages)
    # couple ok : codec mp4v, filetype mp4
    if codec is None:
        if filetype == 'mkv':
            codec = 'FFV1'
        elif filetype == 'avi':
            codec = 'MJPG'
        elif filetype == 'mp4':
            codec = 'mp4v'
        else:
            throw_warning(f'Did not find appropriate codec for filetype {filetype}.')
            codec = 'XVID'

    # The videos are written in 8 bits: frames with values outside [0, 255] (e.g. 16-bit frames) would wrap around
    if frames.dtype != np.uint8:
        if frames.size > 0 and (np.min(frames) < 0 or np.max(frames) > 255):
            raise ValueError(f'save_frames_to_video writes 8-bit videos, but the frames ({frames.dtype}) have values '
                             f'outside [0, 255] ({np.min(frames)} to {np.max(frames)}): convert them to uint8 first, '
                             f'e.g. with convert_frames_to_8_bits.')
        frames = frames.astype(np.uint8)
    frames = resize_frames(frames, resize_factor=resize_factor)

    # frames doit être 3-dimensionnel [length, height, width]
    length, height, width = frames.shape

    video_path = video_rawpath + '.' + filetype
    video_folder = os.path.dirname(os.path.abspath(video_path))
    if not os.path.isdir(video_folder):
        raise FileNotFoundError(f'Cannot save the video {video_path}: the folder {video_folder} does not exist.')

    force_print(f'Saving video {video_path}...', end='\r')

    fourcc = cv2.VideoWriter_fourcc(*codec)
    # In grayscale: frames written in color (three equal channels) come back in color from the lossy codecs, their
    # chroma being subsampled (and the lossless mkv videos are a third larger)
    writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height), isColor=False)
    if not writer.isOpened():
        # OpenCV does not raise: without this check, nothing is written
        writer.release()
        raise OSError(f'OpenCV cannot write the video {video_path} with the codec {codec!r}: use another codec, or '
                      f'another filetype (mkv with FFV1, avi with MJPG, mp4 with mp4v).')

    for framenumber in range(length):
        writer.write(np.ascontiguousarray(frames[framenumber], dtype=np.uint8))

    writer.release()

    force_print(f'Video {video_path} saved', end='\n')

def save_acquisition_to_video(acquisition_path:str, do_timestamp:bool = True, fps:float = 25., filetype:str = 'mkv',
                              codec:Optional[str] = None, resize_factor:int = 1, bit_depth: Optional[int] = None):
    """
    Saves a gcv or t16 acquisition as a video file (mkv by default), next to it.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition
    do_timestamp : bool, optional
        Whether to write the time of each frame on it (if no frame is missing). Default is True.
    fps : float, optional
        The frame rate of the video file. Default is 25.
    filetype : str, optional
        The extension of the video file (see save_frames_to_video). Default is 'mkv'.
    codec : str, optional
        The codec (see save_frames_to_video). The default depends on filetype.
    resize_factor : int, optional
        The factor by which the frames are resized (see resize_frames). Default is 1.
    bit_depth : int, optional
        For t16 videos, the number of bits of their values (see convert_frames_to_8_bits): the video file is written
        in 8 bits. The default (None) is the number of bits of the largest value of the video.

    Raises
    ------
    ValueError
        If the acquisition is not a gcv or t16 video.
    """
    if get_video_type(acquisition_path) not in ('gcv', 't16'):
        raise ValueError(f'Only gcv and t16 acquisitions can be saved as videos: {acquisition_path} is not one.')

    frames = get_frames(acquisition_path, framenumbers = None, subregion=None)
    if frames.dtype == np.uint16:  # t16 videos: the video files are written in 8 bits
        frames = convert_frames_to_8_bits(frames, bit_depth=bit_depth)
    frames = np.copy(frames)
    length, height, width = frames.shape

    if do_timestamp and not(are_there_missing_frames(acquisition_path)):
        t = get_times(acquisition_path, framenumbers = None, unit='s')

        do_white_bckgnd = True

        text_offset = 10 if height >= 45 else 1

        thickness = 1 if height < 35 else 2

        antialiasing = height >= 20

        scale = 0.15 # this value can be from 0 to 1 (0,1] to change the size of the text relative to the image
        fontScale = max(min(width,height)/(25/scale), 0.8)

        for i_frame in range(length):
            text = f't = {"{:05.3f}".format(t[i_frame])} s'

            testSize = cv2.getTextSize(text,
                                       fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                                       fontScale=fontScale,
                                       thickness=thickness)[0][0]

            if do_white_bckgnd:
                cv2.putText(frames[i_frame], text,
                            (width - 1 - text_offset-testSize, height-1 - text_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, # font
                            fontScale, # font scale
                            255, # color
                            thickness*3, # writing thickness
                            cv2.LINE_AA if antialiasing else cv2.FILLED,
                            False # Use the bottom left as origin (invert image)
                            )

            cv2.putText(frames[i_frame], text,
                        (width - 1 - text_offset - testSize, height-1 - text_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, # font
                        fontScale, # font scale
                        0, # color
                        thickness, # writing thickness
                        cv2.LINE_AA if antialiasing else cv2.FILLED,
                        False # Use the bottom left as origin (invert image)
                        )

    # Save next to the acquisition, without its extension if it has one ('acq.gcv' -> 'acq.mkv')
    save_frames_to_video(split_acquisition_path(acquisition_path)[0], frames,
                         fps = fps, filetype=filetype, codec=codec, resize_factor=resize_factor)

def save_all_gcv_videos(dataset: str, root_path: Optional[str] = None, do_timestamp: bool = True, fps: float = 25.,
                        filetype: str = 'mkv', codec: Optional[str] = None, resize_factor: int = 1):
    """
    Saves every gcv acquisition of a dataset as a video file, next to it (see save_acquisition_to_video).

    Parameters
    ----------
    dataset : str
        name of the dataset
    root_path : str, optional
        folder containing the dataset. The default is g2ltk.settings.root_path.
    do_timestamp : bool, optional
        write the time of each frame on it. Default is True.
    fps : float, optional
        the frame rate of the videos. Default is 25.
    filetype : str, optional
        the type of the video files (see save_frames_to_video). Default is 'mkv'.
    codec : str, optional
        the codec (see save_frames_to_video). The default depends on filetype.
    resize_factor : int, optional
        the factor by which the frames are resized (see resize_frames). Default is 1.
    """
    customlog.log_info(f'Saving all the gcv acquisitions of the dataset {dataset}')

    available_acquisitions = find_available_videos(dataset=dataset, root_path=root_path, videotype='gcv')
    customlog.log_info(f'The following acquisitions will be saved: {available_acquisitions}')

    for acquisition in available_acquisitions:
        acquisition_path = generate_acquisition_path(acquisition, dataset=dataset, root_path=root_path)

        if is_this_a_gcv(acquisition_path):
            save_acquisition_to_video(acquisition_path, do_timestamp=do_timestamp, fps=fps, filetype=filetype, codec=codec, resize_factor=resize_factor)
        else:
            throw_warning(f'GCV acquisition {acquisition} is found but does not exist ?')


def _one_line(value) -> str:
    """The value of a tiff tag, as text on one line (for the meta file): its line breaks are written \\n"""
    return str(value).replace('\r\n', '\n').replace('\r', '\n').replace('\n', '\\n')


def convert_tiff_to_gcv(acquisition_path, acquisition_frequency, exposure_time, framenumbers=None, subregion=None,
                        bit_depth: Optional[int] = None):
    """
    Converts a tiff acquisition (t16 or t8) to a gcv video, saved next to it (acq -> acq_gcv.gcv).

    The meta file of the gcv video has its fields (geometry, captureFrequency, captureExposureTime...), and the tags
    of the first tiff image, with the prefix ``tiff:`` (``tiff:ImageWidth``, ``tiff:Model``...), each on one line
    (their line breaks written ``\\n``).

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition (the folder of tiff images)
    acquisition_frequency : float
        the acquisition frequency, in Hz, which tiff images do not store: the times of the frames are made from it
    exposure_time : float
        the exposure time, in us, written in the meta file
    framenumbers : array-like of int, optional
        the frames to convert. The default (None) is all the frames of the video.
    subregion : (start_x, start_y, end_x, end_y), optional
        the part of the frames to convert, (start_x, start_y, end_x, end_y) in pixels (each can be None). The default
        (None) is the whole frames.
    bit_depth : int, optional
        For t16 videos, the number of bits of their values (see convert_frames_to_8_bits): gcv videos are 8-bit. The
        default (None) is the number of bits of the largest value of the frames converted.

    Raises
    ------
    FileExistsError
        If the gcv video already exists.
    """
    gcv_path = split_acquisition_path(acquisition_path)[0] + '_gcv' + '.gcv'
    if os.path.exists(gcv_path):
        raise FileExistsError(f'Cannot convert {acquisition_path} to a gcv video: {gcv_path} already exists.')

    ### DATA
    # read first: the geometry of the gcv video is that of the frames converted (cropped to subregion)
    framenumbers = format_framenumbers(acquisition_path, framenumbers)
    frames = get_frames(acquisition_path, framenumbers=framenumbers, subregion=subregion)
    if frames.dtype == np.uint16:  # t16 videos: gcv videos are 8-bit
        customlog.log_info(f'The 16-bit frames of {acquisition_path} are converted to 8 bits for the gcv video')
        frames = convert_frames_to_8_bits(frames, bit_depth=bit_depth)
    length, height, width = frames.shape

    ### META FILE
    # The dictonary that will contain the info
    metainfo = {}

    # retreive the TIFF metadata: the tags of the first image, {name: value}
    from PIL import Image
    from PIL.TiffTags import TAGS

    all_images = _tiff_images(acquisition_path)
    with Image.open(os.path.join(acquisition_path, all_images[0])) as img_metaprobe:
        tiff_tags = {TAGS.get(key, str(key)): _one_line(img_metaprobe.tag[key][0]) for key in img_metaprobe.tag_v2}

    # The tags, which are not fields of gcv videos, are kept with the prefix tiff: (tiff:ImageWidth...)
    for name, value in tiff_tags.items():
        metainfo[_TIFF_FIELD_PREFIX + name] = value

    # the region of the images converted, in the format of the meta files (and of their legacy format, subRegion...)
    start_x, start_y = 0, 0
    if subregion is not None:
        start_x = slice(subregion[0], subregion[2]).indices(int(tiff_tags['ImageWidth']))[0]
        start_y = slice(subregion[1], subregion[3]).indices(int(tiff_tags['ImageLength']))[0]
    metainfo['usingROI'] = 'false'
    for prefix in ('cameraRegion', 'subRegion'):
        metainfo[prefix + 'X'] = str(start_x)
        metainfo[prefix + 'Y'] = str(start_y)
        metainfo[prefix + 'Width'] = str(width)
        metainfo[prefix + 'Height'] = str(height)
    metainfo['pixelFormat'] = '"Mono8"'
    # the camera model, if the camera wrote it in the tiff images
    camera_model = tiff_tags.get('UniqueCameraModel', tiff_tags.get('Model', 'unknown'))
    metainfo['captureCameraName'] = camera_model
    metainfo['captureFrequency'] = str(acquisition_frequency) # cahier de manip
    metainfo['captureExposureTime'] = str(exposure_time) # in us. RIGHT CLIC ON A .TIFF AND GO TO PROPERTIES -> IMAGE
    metainfo['captureProg'] = camera_model

    ### STAMPS
    # make up for the stamps data
    fn = framenumbers.astype(int)
    camera_time = np.rint(framenumbers / acquisition_frequency * 1e9).astype(np.int64) # mock camera time
    computer_time = np.rint(framenumbers / acquisition_frequency * 1e3).astype(np.int64) # mock computer time, in ms

    ### WRITING
    # a gcv video partly written (if writing fails) is removed, so that the conversion can be done again
    os.makedirs(gcv_path)
    try:
        with open(os.path.join(gcv_path, 'metainfo.meta'), 'w') as metafile:
            for key in metainfo:
                metafile.write(key+'='+metainfo[key]+'\n')
        with open(os.path.join(gcv_path, 'timestamps.stamps'), 'w') as stampsfile:
            for i_pt in range(len(fn)):
                stampsfile.write(str(fn[i_pt])+'\t'+str(camera_time[i_pt])+'\t'+str(computer_time[i_pt])+'\n')
        frames.flatten().tofile(os.path.join(gcv_path, 'rawvideo.raw'))
    except BaseException:
        shutil.rmtree(gcv_path, ignore_errors=True)
        raise
