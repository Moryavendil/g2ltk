"""
The names of the acquisitions, without their video extension.

Kept out of g2ltk.videoreading (which re-exports them), so that g2ltk.datasaving, which stores the acquisitions without
their video extension, works without the optional dependencies of g2ltk.videoreading.
"""
import os
from typing import Optional, Tuple

__all__ = ['VIDEO_EXTENSIONS', 'split_acquisition_path']

# Extension of each video type stored as a file or folder with an extension (tiffs are folders without extension)
VIDEO_EXTENSIONS = {'gcv': '.gcv', 'mkv': '.mkv', 'mp4': '.mp4', 'mov': '.MOV', 'avi': '.avi'}


def split_acquisition_path(acquisition_path: str) -> Tuple[str, Optional[str]]:
    """
    Splits an acquisition path into the path without the video extension and the video type the extension names.

    Acquisition paths are usually given without extension ('dataset/acq'), but can also include one ('dataset/acq.mp4').
    Only known video extensions are recognized (case-insensitively), so that acquisition names containing dots
    ('flow_1.5mlmin') are kept whole. A trailing separator ('dataset/acq.gcv/', from tab completion) is ignored.

    Parameters
    ----------
    acquisition_path : str
        path to the acquisition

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
