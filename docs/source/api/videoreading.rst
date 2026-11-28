Video reading (``g2ltk.videoreading``)
======================================

.. currentmodule:: g2ltk.videoreading

The functions of ``g2ltk.videoreading``, used as ``from g2ltk import videoreading as vr`` (see the :doc:`tutorial
<../tutorials/videoreading>`).

Most functions designate a video (an *acquisition*) either by its path without extension (``acquisition_path``,
the first argument), or by the keywords ``dataset``, ``acquisition`` and ``root_path``.

Designating an acquisition
--------------------------

.. autofunction:: is_this_a_video
.. autofunction:: generate_acquisition_path
.. autofunction:: resolve_acquisition_path
.. autofunction:: split_acquisition_path
.. autofunction:: video_path_for_type
.. autofunction:: find_default_acquisition
.. autofunction:: warn_if_no_video

Root path and datasets
----------------------

A dataset is a folder of acquisitions, in the root path folder.

.. autofunction:: set_default_root_path
.. autofunction:: describe_root_path
.. autofunction:: is_this_a_dataset
.. autofunction:: find_available_datasets
.. autofunction:: find_default_dataset
.. autofunction:: find_dataset
.. autofunction:: generate_dataset_path
.. autofunction:: describe_dataset
.. autofunction:: find_available_videos

Features of an acquisition
--------------------------

.. autofunction:: describe_acquisition
.. autofunction:: get_video_type
.. autofunction:: get_number_of_available_frames
.. autofunction:: get_acquisition_frequency
.. autofunction:: get_acquisition_duration
.. autofunction:: get_geometry
.. autofunction:: get_recording_settings

Frame numbers and missing frames
--------------------------------

.. autofunction:: format_framenumbers
.. autofunction:: missing_frames
.. autofunction:: missing_frames_in_framenumbers
.. autofunction:: are_there_missing_frames

Times
-----

.. autofunction:: get_times
.. autofunction:: get_t_frames
.. autofunction:: get_t_s
.. autofunction:: get_t_ms
.. autofunction:: seconds_to

Space coordinates
-----------------

.. autofunction:: get_x_px
.. autofunction:: get_x_mm
.. autofunction:: get_x_m
.. autofunction:: get_x_um
.. autofunction:: get_z_px

Frames
------

.. autofunction:: get_frames
.. autofunction:: get_frame

Editing frames
--------------

Background removal, cropping and resizing of frames already read.

.. autofunction:: remove_background_from_frames
.. autofunction:: remove_background_from_frame
.. autofunction:: crop_frames
.. autofunction:: crop_frame
.. autofunction:: resize_frames
.. autofunction:: resize_frame
.. autofunction:: convert_frames_to_8_bits

Saving videos
-------------

.. autofunction:: save_frames_to_video
.. autofunction:: save_acquisition_to_video
.. autofunction:: save_all_gcv_videos
.. autofunction:: convert_tiff_to_gcv

Format-specific functions
-------------------------

The functions above call these ones, which read a single format.

GevCapture videos (gcv)
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: find_available_gcv
.. autofunction:: gcv_path_of
.. autofunction:: is_this_a_gcv
.. autofunction:: get_number_of_available_frames_gcv
.. autofunction:: get_acquisition_frequency_gcv
.. autofunction:: get_acquisition_duration_gcv
.. autofunction:: get_times_gcv
.. autofunction:: get_frames_gcv
.. autofunction:: clear_gcv_cache
.. autofunction:: retrieve_meta
.. autofunction:: get_frame_geometry_gcv
.. autofunction:: retrieve_stamps
.. autofunction:: get_number_of_available_frames_stamps
.. autofunction:: missing_framenumbers_gcv
.. autofunction:: camera_framenumbers_gcv
.. autofunction:: identify_missing_framenumbers
.. autofunction:: get_camera_timestamps
.. autofunction:: get_computer_timestamps
.. autofunction:: get_monotonic_timebound
.. autofunction:: get_regularly_spaced_stamps
.. autofunction:: get_number_of_available_frames_rawvideo
.. autofunction:: get_frames_rawvideo

Folders of tiff images (t16, t8)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: find_available_tiffs
.. autofunction:: find_available_t16
.. autofunction:: find_available_t8
.. autofunction:: is_this_a_tiff
.. autofunction:: is_this_a_t16
.. autofunction:: is_this_a_t8
.. autofunction:: get_number_of_available_frames_t16
.. autofunction:: get_number_of_available_frames_t8
.. autofunction:: get_frames_t16
.. autofunction:: get_frames_t8
.. autofunction:: get_acquisition_frequency_t16
.. autofunction:: get_acquisition_frequency_t8
.. autofunction:: set_acquisition_frequency

Losslessly compressed videos (mkv)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: find_available_mkv
.. autofunction:: is_this_a_mkv
.. autofunction:: capture_mkv
.. autofunction:: get_number_of_available_frames_mkv
.. autofunction:: get_recording_settings_mkv
.. autofunction:: get_acquisition_frequency_mkv
.. autofunction:: get_frame_geometry_mkv
.. autofunction:: get_frames_mkv

Compressed videos (mp4)
~~~~~~~~~~~~~~~~~~~~~~~

With any codec that OpenCV reads: H.264 for the videos recorded with Limrendir, mp4v for those written by
``save_frames_to_video``.

.. autofunction:: find_available_mp4
.. autofunction:: is_this_a_mp4
.. autofunction:: capture_mp4
.. autofunction:: get_number_of_available_frames_mp4
.. autofunction:: get_recording_settings_mp4
.. autofunction:: get_acquisition_frequency_mp4
.. autofunction:: get_frame_geometry_mp4
.. autofunction:: get_frames_mp4

Compressed videos (mov)
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: find_available_mov
.. autofunction:: is_this_a_mov
.. autofunction:: capture_mov
.. autofunction:: get_number_of_available_frames_mov
.. autofunction:: get_acquisition_frequency_mov
.. autofunction:: get_frame_geometry_mov
.. autofunction:: get_frames_mov

Compressed videos (avi)
~~~~~~~~~~~~~~~~~~~~~~~

With any codec that OpenCV reads, e.g. MJPG for the videos written by ``save_frames_to_video``.

.. autofunction:: find_available_avi
.. autofunction:: is_this_a_avi
.. autofunction:: capture_avi
.. autofunction:: get_number_of_available_frames_avi
.. autofunction:: get_acquisition_frequency_avi
.. autofunction:: get_frame_geometry_avi
.. autofunction:: get_frames_avi

Recording settings in the tags of the videos (mkv, mp4)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Limrendir writes its recording settings in the tags of the mkv and mp4 videos it records.

.. autofunction:: parse_recording_settings
.. autofunction:: recorded_capture_frequency
.. autofunction:: recorded_lost_frames
.. autofunction:: get_recording_settings_of_file
.. autofunction:: read_mkv_tag_strings
.. autofunction:: read_mp4_tag_strings
