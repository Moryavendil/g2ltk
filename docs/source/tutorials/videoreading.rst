Video reading
=============

``g2ltk.videoreading`` reads videos of several formats with the same functions: GevCapture videos (gcv), mp4, mov and
avi videos, losslessly compressed mkv videos, and folders of 8-bit or 16-bit tiff images.

.. code-block:: python

    import numpy as np
    import g2ltk
    from g2ltk import videoreading as vr

    vr.set_verbose('info')  # to see what is read

The examples use the reference videos of the repository, in its ``test_data`` folder, from the root of the
repository.

Designating a video
-------------------

A video, termed *acquisition*, is designated by its path, without the extension of its format:

.. code-block:: python

    acquisition_path = 'test_data/test_gcv'   # the video test_data/test_gcv.gcv
    vr.is_this_a_video(acquisition_path)      # True

The videos can also be organised in *datasets*: a dataset is a folder of videos, in a *root path* folder.

.. code-block:: python

    g2ltk.settings.root_path = '.'           # the folder containing the datasets (see the settings)
    vr.describe_dataset(dataset='test_data')  # lists its acquisitions: test_gcv, test_mkv, test_mp4

    acquisition_path = vr.generate_acquisition_path('test_gcv', dataset='test_data')

Every reading function accepts either the path, or the dataset and the acquisition:
``vr.get_frames(acquisition='test_gcv', dataset='test_data')``.

Features of a video
-------------------

.. code-block:: python

    vr.describe_acquisition(acquisition_path)          # prints the type, frame rate, size and length of the video

    vr.get_number_of_available_frames(acquisition_path)      # 21
    vr.get_acquisition_frequency(acquisition_path, unit='Hz')  # 24.97
    length, height, width = vr.get_geometry(acquisition_path)  # 21, 256, 256

Frames, times and coordinates
-----------------------------

.. code-block:: python

    framenumbers = np.arange(10, 20)   # None for all the frames

    frames = vr.get_frames(acquisition_path, framenumbers=framenumbers)  # shape (10, 256, 256)
    t = vr.get_t_s(acquisition_path, framenumbers=framenumbers)           # the times of the frames, in s
    x = vr.get_x_px(acquisition_path)                                     # the horizontal coordinates, in px

A *subregion* ``(start_x, start_y, end_x, end_y)`` crops the frames when they are read:

.. code-block:: python

    frames = vr.get_frames(acquisition_path, framenumbers=framenumbers, subregion=(0, 0, 128, 64))  # (10, 64, 128)

See the :doc:`API reference <../api/videoreading>` for all the functions.
