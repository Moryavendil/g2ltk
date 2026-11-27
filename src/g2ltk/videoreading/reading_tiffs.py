from typing import Optional, List
import numpy as np
import os # to navigate in the directories

from .. import customlog
from . import split_acquisition_path, seconds_to

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['find_available_tiffs', 'find_available_t16', 'find_available_t8', 'is_this_a_tiff',
           'is_this_a_t16', 'is_this_a_t8', 'get_number_of_available_frames_t16',
           'get_number_of_available_frames_t8', 'get_frames_t16', 'get_frames_t16_conservequality',
           'get_frames_t8', 'get_acquisition_frequency_t16', 'get_acquisition_frequency_t8',
           'get_acquisition_duration_t16']

###### TIFF 16-BITS VIDEO (t16) READING
from PIL import Image
from PIL.TiffTags import TAGS

# The extensions of the tiff images (compared in lower case)
_TIFF_EXTENSIONS = ('.tiff', '.tif')

def _is_a_tiff_image(filename: str) -> bool:
    """Whether a file name has the extension of a tiff image (.tiff or .tif, in any case)."""
    return filename.lower().endswith(_TIFF_EXTENSIONS)

def _tiff_images(acquisition_path: str) -> List[str]:
    """The tiff images of a folder, sorted by name: the frames of the video, in order."""
    return sorted(f for f in os.listdir(acquisition_path) if _is_a_tiff_image(f))

def _tiff_metadata(image_path: str) -> dict:
    """The tags of a tiff image, by name (or by number for the tags that PIL does not name)."""
    with Image.open(image_path) as image:
        return {TAGS.get(key, str(key)): image.tag[key] for key in image.tag_v2}

def find_available_tiffs(dataset_path: str) ->List[str]:
    """Lists the folders of tiff images of a dataset folder."""
    available_acquisitions = [f for f in os.listdir(dataset_path) if is_this_a_tiff(os.path.join(dataset_path, f))]
    available_acquisitions.sort()
    return available_acquisitions

def find_available_t16(dataset_path: str) ->List[str]:
    """Lists the t16 acquisitions (folders of 16-bit tiff images) of a dataset folder."""
    available_acquisitions = [f for f in os.listdir(dataset_path) if is_this_a_t16(os.path.join(dataset_path, f))]
    available_acquisitions.sort()
    return available_acquisitions

def find_available_t8(dataset_path: str) ->List[str]:
    """Lists the t8 acquisitions (folders of 8-bit tiff images) of a dataset folder."""
    available_acquisitions = [f for f in os.listdir(dataset_path) if is_this_a_t8(os.path.join(dataset_path, f))]
    available_acquisitions.sort()
    return available_acquisitions

def is_this_a_tiff(acquisition_path: str) -> bool:
    """
    Checks if there is a folder of tiff images (a t16 or t8 video) for the given acquisition path.

    Parameters
    ----------
    acquisition_path : str

    Returns
    -------
    bool
    """
    if split_acquisition_path(acquisition_path)[1] is not None:
        # The acquisition path has the extension of another video type (e.g. a gcv folder)
        return False

    if not os.path.isdir(acquisition_path):
        # Not a directory
        return False

    if len(os.listdir(acquisition_path)) == 0:
        # Empty directory
        return False

    if not all(_is_a_tiff_image(tifffile) for tifffile in os.listdir(acquisition_path)):
        # There are non-tiff files in the folder
        return False
    return True

def is_this_a_t16(acquisition_path: str) -> bool:
    """
    Checks if there is a Tiff 16-bits video (t16) for the given acquisition path.

    Parameters
    ----------
    acquisition_path : str

    Returns
    -------
    bool
    """
    if not is_this_a_tiff(acquisition_path):
        # Not a tiif
        return False

    meta_dict = _tiff_metadata(os.path.join(acquisition_path, _tiff_images(acquisition_path)[0]))
    tiff_is_16_bits:bool = meta_dict['BitsPerSample'][0] == 16
    return tiff_is_16_bits

def is_this_a_t8(acquisition_path: str) -> bool:
    """
    Checks if there is a Tiff 8-bits video (t8) for the given acquisition path.

    Parameters
    ----------
    acquisition_path : str

    Returns
    -------
    bool
    """
    if not is_this_a_tiff(acquisition_path):
        # Not a tiif
        return False

    meta_dict = _tiff_metadata(os.path.join(acquisition_path, _tiff_images(acquisition_path)[0]))
    tiff_is_8_bits:bool = meta_dict['BitsPerSample'][0] == 8
    return tiff_is_8_bits

def get_number_of_available_frames_t16(acquisition_path: str) -> int:
    """Returns the number of frames of a t16 video (0 if it is not one)."""
    if is_this_a_t16(acquisition_path):
        return len(os.listdir(acquisition_path))
    else:
        return 0

def get_number_of_available_frames_t8(acquisition_path: str) -> int:
    """Returns the number of frames of a t8 video (0 if it is not one)."""
    if is_this_a_t8(acquisition_path):
        return len(os.listdir(acquisition_path))
    else:
        return 0

def _read_tiff_frames(acquisition_path: str, framenumbers: np.ndarray, dtype) -> np.ndarray:
    """
    Reads the frames of a t16 or t8 video: the tiff images of the acquisition folder, in the order of their names.

    imagecodecs.tiff_decode is the fastest reader (then cv2.imread with cv2.IMREAD_UNCHANGED, then PIL). It is called
    directly rather than through imagecodecs.imread, which renamed its codec argument imagecodec in recent versions
    of imagecodecs (e.g. 2026.11.11): with them, imread(path, codec='tiff') fails on every image.
    """
    from imagecodecs import tiff_decode

    all_images = _tiff_images(acquisition_path)

    meta_dict = _tiff_metadata(os.path.join(acquisition_path, all_images[0]))

    width:int = meta_dict['ImageWidth'][0]
    height:int = meta_dict['ImageLength'][0]

    frames = np.empty([len(framenumbers), height, width], dtype)
    for i_frame, framenumber in enumerate(framenumbers):
        with open(os.path.join(acquisition_path, all_images[framenumber]), 'rb') as image_file:
            frames[i_frame] = tiff_decode(image_file.read())

    return frames

def get_frames_t16(acquisition_path:str, framenumbers:np.ndarray) -> Optional[np.ndarray]:
    """Reads frames of a t16 video, degraded to 8 bits."""
    frames = _read_tiff_frames(acquisition_path, framenumbers, np.uint16)

    frames = (frames // 2**8).astype(np.uint8, copy=False)
    customlog.log_info('Quality was degraded from 16-bits to 8-bits depth')

    return frames

def get_frames_t16_conservequality(acquisition_path:str, framenumbers:np.ndarray) -> Optional[np.ndarray]:
    """Reads frames of a t16 video, in 16 bits."""
    return _read_tiff_frames(acquisition_path, framenumbers, np.uint16)

def get_frames_t8(acquisition_path:str, framenumbers:np.ndarray) -> Optional[np.ndarray]:
    """Reads frames of a t8 video."""
    return _read_tiff_frames(acquisition_path, framenumbers, np.uint8)

def get_acquisition_frequency_t16(acquisition_path: str, unit = None) -> float:
    """Returns the acquisition frequency of a t16 video (known for a few acquisitions, else 1)."""
    if '20230309_chronos_b' in acquisition_path:
        if 'f30tiff' in acquisition_path:
            return 1200
        if 'f40tiff' in acquisition_path:
            return 1600
        if 'f50tiff' in acquisition_path:
            return 2000
        if 'f60tiff' in acquisition_path:
            return 600
        if 'f80tiff' in acquisition_path:
            return 800
        if 'f100tiff' in acquisition_path:
            return 1000
        if 'f150tiff' in acquisition_path:
            return 1500
        if 'f250tiff' in acquisition_path:
            return 2500
        if 'f300tiff' in acquisition_path:
            return 3000
        if 'f400tiff' in acquisition_path:
            return 4000
        if 'f400stiff' in acquisition_path:
            return 4000
        if 'f600tiff' in acquisition_path:
            return 6000
        if 'f1000tiff' in acquisition_path:
            return 10000
        if 'f1500tiff' in acquisition_path:
            return 10000
    if '20230309_chronos_a' in acquisition_path:
        if 'f30tiff' in acquisition_path:
            return 1200
        if 'f40tiff' in acquisition_path:
            return 1600
        if 'f50tiff' in acquisition_path:
            return 2000
        if 'f60tiff' in acquisition_path:
            return 600
        if 'f80tiff' in acquisition_path:
            return 800
        if 'f100tiff' in acquisition_path:
            return 1000
        if 'f150tiff' in acquisition_path:
            return 1500
        if 'f250tiff' in acquisition_path:
            return 3000
        if 'f300tiff' in acquisition_path:
            return 3000
        if 'f400tiff' in acquisition_path:
            return 3000
        if 'f400breakuptiff' in acquisition_path:
            return 3000
    customlog.log_warning(f'Trying to get the acquisition frequency of a t16 acquisition ({acquisition_path}). Returning 1, which is probably false.')
    return 1.

def get_acquisition_frequency_t8(acquisition_path: str, unit = None) -> float:
    """Returns 1: the acquisition frequency of a t8 video is not known."""
    customlog.log_warning(f'Trying to get the acquisition frequency of a t8 acquisition ({acquisition_path}). Returning 1, which is probably false.')
    return 1.

def get_acquisition_duration_t16(acquisition_path: str, framenumbers:np.ndarray, unit = None) -> float:
    """Returns the duration spanned by `framenumbers` in a t16 video."""
    acqu_freq: float = get_acquisition_frequency_t16(acquisition_path, unit =  'Hz')
    acqu_frames: float = len(framenumbers)

    return (acqu_frames - 1) / acqu_freq * seconds_to(unit)
