from typing import Dict, Optional, List, Tuple
import numpy as np
import os # to navigate in the directories
import re

from .. import customlog
from . import split_acquisition_path

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['find_available_tiffs', 'find_available_t16', 'find_available_t8', 'is_this_a_tiff',
           'is_this_a_t16', 'is_this_a_t8', 'get_number_of_available_frames_t16',
           'get_number_of_available_frames_t8', 'get_frames_t16',
           'get_frames_t8', 'set_acquisition_frequency', 'get_acquisition_frequency_t16',
           'get_acquisition_frequency_t8']

###### TIFF 16-BITS VIDEO (t16) READING
from PIL import Image
from PIL.TiffTags import TAGS

# The extensions of the tiff images (compared in lower case)
_TIFF_EXTENSIONS = ('.tiff', '.tif')

def _is_a_tiff_image(filename: str) -> bool:
    """Whether a file name has the extension of a tiff image (.tiff or .tif, in any case)."""
    return filename.lower().endswith(_TIFF_EXTENSIONS)

_NUMBERS = re.compile(r'(\d+)')


def _natural_order(filename: str) -> Tuple[list, str]:
    """
    The key sorting file names with their numbers compared as numbers: 'img_2.tif' before 'img_10.tif' (in the
    alphabetical order, 'img_10.tif' is before 'img_2.tif'). The name itself breaks the ties ('img_01', 'img_1').
    """
    parts = _NUMBERS.split(filename)  # texts at even positions, numbers at odd positions
    return [int(part) if i_part % 2 else part for i_part, part in enumerate(parts)], filename


def _tiff_images(acquisition_path: str) -> List[str]:
    """
    The tiff images of a folder: the frames of the video, in order. They are sorted by name, with the numbers in the
    names compared as numbers, so that the frames numbered without leading zeros (img_2, img_10) are in order.
    """
    return sorted((f for f in os.listdir(acquisition_path) if _is_a_tiff_image(f)), key=_natural_order)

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
        path to the acquisition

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
        path to the acquisition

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
        path to the acquisition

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

def get_frames_t16(acquisition_path:str, framenumbers:np.ndarray) -> np.ndarray:
    """Reads frames of a t16 video, in 16 bits (uint16)."""
    return _read_tiff_frames(acquisition_path, framenumbers, np.uint16)

def get_frames_t8(acquisition_path:str, framenumbers:np.ndarray) -> np.ndarray:
    """Reads frames of a t8 video."""
    return _read_tiff_frames(acquisition_path, framenumbers, np.uint8)

# The acquisition frequencies of the tiff videos, which tiff images do not store: given with set_acquisition_frequency,
# by absolute path of the acquisition
_tiff_frequencies: Dict[str, float] = {}

def set_acquisition_frequency(acquisition_path: str, frequency: Optional[float]) -> None:
    """
    Sets the acquisition frequency of a tiff video (t16 or t8), which tiff images do not store.

    It is then used by get_acquisition_frequency, get_times, get_acquisition_duration... for this video, until the end
    of the Python session.

    Parameters
    ----------
    acquisition_path : str
        path to the folder of tiff images
    frequency : float or None
        the acquisition frequency, in Hz. None forgets the frequency set before.

    Raises
    ------
    ValueError
        If there is no tiff video at acquisition_path, or if the frequency is not positive.
    """
    if not is_this_a_tiff(acquisition_path):
        raise ValueError(f'There is no tiff video (folder of tiff images) at {acquisition_path}: only the acquisition '
                         f'frequency of tiff videos can be set.')
    key = os.path.abspath(acquisition_path)
    if frequency is None:
        _tiff_frequencies.pop(key, None)
        return
    if not frequency > 0:
        raise ValueError(f'The acquisition frequency must be positive, not {frequency}')
    _tiff_frequencies[key] = float(frequency)

def _tiff_frequency(acquisition_path: str, videotype: str) -> float:
    """The acquisition frequency of a tiff video, given with set_acquisition_frequency."""
    frequency = _tiff_frequencies.get(os.path.abspath(acquisition_path))
    if frequency is None:
        raise ValueError(f'The acquisition frequency of the {videotype} video {acquisition_path} is unknown, since tiff '
                         f'images do not store it: give it with set_acquisition_frequency({acquisition_path!r}, '
                         f'frequency_in_Hz).')
    return frequency

def get_acquisition_frequency_t16(acquisition_path: str) -> float:
    """
    Returns the acquisition frequency of a t16 video, in Hz, given with set_acquisition_frequency.

    Raises
    ------
    ValueError
        If it was not given.
    """
    return _tiff_frequency(acquisition_path, 't16')

def get_acquisition_frequency_t8(acquisition_path: str) -> float:
    """
    Returns the acquisition frequency of a t8 video, in Hz, given with set_acquisition_frequency.

    Raises
    ------
    ValueError
        If it was not given.
    """
    return _tiff_frequency(acquisition_path, 't8')
