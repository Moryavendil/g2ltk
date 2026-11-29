# Changelog

All notable changes to g2ltk are written here, starting with version 2.0.0. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [2.0.0] - Unreleased

2.0.0 breaks the API of 1.x: errors raise exceptions instead of returning placeholder values, names are standardized,
and the deprecated pieces and the code specific to one lab are removed. Each change of name is listed below, so that
updating code is a search and replace.

**g2ltk is distributed under the BSD 3-Clause license** from 2.0.0, instead of the GPL 3.0 of the versions 1.x (which
stay under it): programs and packages using g2ltk can have any license.

### Changed (breaking)

- **Errors raise exceptions** instead of being logged with a placeholder value returned (`None`, `-1.`, `1.`, `[]`),
  which hid them since g2ltk shows no log by default. Among others:
  - `FileNotFoundError`: no video at an acquisition path, no dataset or acquisition to auto-select, missing file of
    a gcv video.
  - `NotADirectoryError`: a dataset or default root path that is not a folder.
  - `IndexError`: frame numbers that are negative or beyond the last frame.
  - `TypeError`: frame numbers that are not integers, `nfft` or `zpf` of the wrong type, `get_frame` without
    `framenumber`, a `data_generating_fn` returning `None`.
  - `ValueError`: unknown units, video types, styles, peak categories or windowing styles; `step` of an array of less
    than 2 points; `x` and `y` not matching the 2-D array; a peak depth that is not positive; an unknown frame rate;
    wrong arguments of `fourier.ft` and `fourier.psd` (instead of `RuntimeError`); an unknown verbosity.
  - `OSError`: a video file that cannot be opened, a frame that cannot be read (it was left as uninitialized memory).
  - `NotImplementedError`: gcv videos in another pixel format than Mono8 (e.g. Mono12, Mono16), which were read as
    if they had one byte per pixel (wrong frames, and a wrong number of them); the video mode of `datasaving`, 2-D transforms of `ft` and `psd` along other axes than
    those of a 2-D array (they were ignored).
- **t16 videos are read in 16 bits**: `get_frames` and `get_frames_t16` return `uint16` frames, instead of frames
  divided by 256. Convert them to save them as videos (`save_acquisition_to_video` and `convert_tiff_to_gcv` do it).
- **16-bit frames are converted to 8 bits with the bit depth of the video**, when they are saved as videos
  (`save_acquisition_to_video`) or as gcv videos (`convert_tiff_to_gcv`): they are divided by 2**(bit_depth - 8),
  `bit_depth` being the number of bits of the largest value of the video, or the `bit_depth` given. They were divided
  by 256, which made the videos of 10-bit and 12-bit cameras (stored in 16 bits) almost black. Give `bit_depth=16` to
  get the former result.
- **The frame rate of tiff videos** (t16, t8), which tiff images do not store, is given with
  `videoreading.set_acquisition_frequency`. It was hard-coded for some acquisitions, and 1 Hz otherwise.
- **A new format for `datasaving`**: each entry is a `.npz` file, read without pickle, and a `.json` file of what
  identifies the data, named after a hash of it; there is no shared index any more. The index of 1.x was pickled
  (reading a cache could run code), rewritten at every reading, and could be corrupted by two processes saving at once.
  Convert the caches of 1.x with `datasaving.migrate_from_1x`. Also:
  - the data saved must be arrays, numbers, strings, None, or dicts, lists and tuples of them (`TypeError`
    otherwise, when saving); it is loaded back as it was saved;
  - data is fetched, and replaced when saving, only under exactly the same parameters; numbers equal in Python
    (`4` and `4.0`) are the same parameter, and `'verbose'` is no longer left out of the parameters;
  - `save_data` returns the saved entry, and `erase_items`, `erase_datatype` and `erase_all` the number of entries
    erased.
- `find_available_videos` and `describe_dataset` take the dataset as their first argument.
- **The warnings of g2ltk are Python warnings** (`G2LWarning`), instead of messages logged at the warning level. They
  point to the line of the code calling g2ltk (instead of a line of g2ltk), and are shown once for each of these
  lines. `set_verbose` and `verbosity` no longer hide them: use `warnings.filterwarnings('ignore',
  category=g2ltk.G2LWarning)`, or `warnings.catch_warnings()` for a block of code; `warnings.simplefilter('error',
  g2ltk.G2LWarning)` raises them instead. Their text no longer starts with `Warning: `. Among them,
  `get_regularly_spaced_stamps` warns about the frames requested that are missing (instead of every missing frame of
  the video), and the warning about several datasets or acquisitions names the one auto-selected; `nuke_all` keeping a
  save directory that has other files is no longer a warning (it is logged at the info level).
- `videoreading.describe_root_path`, `describe_dataset` and `describe_acquisition` print their description, instead
  of logging it at the info level, which is not shown unless the verbosity is set (`set_verbose('info')`).
  `describe_dataset` of a folder without videos prints that it has none, without warning that it "does not seem to be
  a valid dataset".
- `get_x_px`, `get_z_px` (and `get_x_mm`, `get_x_m`, `get_x_um`) with a `resize_factor` give the coordinates of the
  pixels of the frames resized by `resize_frames`, whose centers are aligned with those of the original pixels:
  `(np.arange(n * f) + 0.5) / f - 0.5` instead of `np.arange(n * f) / f`, which was off by (f - 1) / (2 f) pixel (a
  quarter of a pixel for f = 2). Without resizing, they are unchanged.
- `save_frames_to_video` raises `FileNotFoundError` if the folder of the video does not exist, and `OSError` if OpenCV
  cannot write the video with the codec: it printed that the video was saved, and wrote nothing. The default codec of
  avi videos is MJPG, instead of H264, which the opencv-python packages cannot write.
- `resize_frames` keeps the dtype of the frames (16-bit frames stay 16-bit); `save_frames_to_video` raises
  `ValueError` for values outside [0, 255] instead of wrapping them around.
- `plotting.fetch_styledict` raises `ValueError` for an unknown style, instead of using the default one.
- The screen resolution used by `plotting.configure_mpl` is the default of matplotlib, unless set with
  `g2ltk.settings.screen_dpi`.
- **The settings are in `g2ltk.settings`** (see Added), instead of variables of the modules: the default root path
  (`videoreading.__ROOT_PATH__`, still set by `set_default_root_path`), the folder of the saved data
  (`datasaving.save_directory`, `index_name`, `index_path`) and the screen resolution. The paths are absolute: e.g.
  `generate_acquisition_path('acq', dataset='ds')` gives `/path/of/the/current/folder/ds/acq` instead of `./ds/acq`.
- `fourier.rwelch1d` uses the default window of every function of `fourier`, `'boxcar'` (`DEFAULT_WINDOW`), instead
  of `'hann'`, like `welch1d` and `rpsd(..., welch_factor=...)`. Give `window='hann'` to get the former result.
- `arrtools.span(None)` (and `fourier.span(None)`) raises `TypeError`, instead of returning 1 with a warning.
- The maximum area of the contours of `fourier.peak_contour2d`, `peak_vicinity2d` and `power_near_peak2d`
  (`peak_max_area`, and the circularity) is measured in resolution cells, instead of pixels of the spectrum: a cell is
  the frequency resolution of the signal along x times the one along y, which zero padding does not change. They take
  the `zpf` given to `psd2d` (alias `zero_pad_factor`, 1 by default), so that the same limit applies whatever the zero
  padding (with `zpf=4`, a peak covers 16 times more pixels, and was rejected by the default limit of 100). Without zero
  padding, a cell is a pixel: nothing changes.
- `fourier.peak_contour2d`, `peak_vicinity2d` and `power_near_peak2d` take `DEFAULT_PEAK_MAX_AREA` and
  `DEFAULT_PEAK_MIN_CIRCULARITY` as default values of `peak_max_area` and `peak_min_circularity`, instead of None.
- `videoreading.get_regularly_spaced_stamps` numbers the frames (`start_framenumber`, `end_framenumber`, and the
  missing frames it warns about) by the camera from the first frame recorded (0), like `missing_frames` and
  `camera_framenumbers_gcv`, instead of with the camera numbers of the stamps file, which start at 1 or at any other
  number. For a video whose camera numbers start at 1, subtract 1 from the frame numbers given.
- `videoreading.save_all_gcv_videos` takes the root path of the dataset (`root_path`) as its second argument, like
  `find_available_videos` and `describe_dataset`: it could only save the videos of the default root path.
- `videoreading.convert_tiff_to_gcv` writes the tags of the tiff images in the meta file with the prefix `tiff:`
  (`tiff:ImageWidth`, `tiff:Model`...), apart from the fields of the gcv video, and each on one line (its line breaks
  written `\n`): a tag of several lines, such as the description written by ImageJ, gave fields of its own (`images=`,
  `mode=`...), and was warned about each time the meta file was read.
- **Decibels follow the convention of what they measure.** `arrtools.attenuate_power` (also `fourier.attenuate_power`)
  attenuates a power, 10 dB dividing it by 10: it divided by 10**(dB / 20), the convention of amplitudes, which is
  now that of `attenuate_amplitude` (see Added). The ranges and colorbar ticks of amplitudes in decibels
  (`fourier.log_amplitude_range`, `log_amplitude_cbticks`, `plotting.set_yaxis_log`) use `attenuate_amplitude`, and
  are unchanged.
- **The depth of the peaks of a PSD is in decibels of the PSD**, which is a power: `peak_depth_dB` of
  `fourier.peak_contour1d`, `peak_vicinity1d`, `power_near_peak1d`, `peak_contour2d`, `peak_vicinity2d` and
  `power_near_peak2d` takes the bounds of a peak where the PSD is 10**(-peak_depth_dB / 10) times its value at the
  peak (10 dB: a tenth). It was counted as for an amplitude, 10**(-peak_depth_dB / 20): a depth of 40 dB was 20 dB of
  the PSD. The default depth of the 1-D functions is 20 dB, which gives the bounds that the former default (40) gave;
  give half the depths given before to get the same bounds.

### Renamed

| 1.x | 2.0 |
|---|---|
| `fourier.estimatesignalfrequency(..., zero_pad_factor=)` | `fourier.estimate_signal_frequency(..., zpf=)` (alias `zero_pad_factor`) |
| `fourier.synchronous_enveloppe_detection` | `fourier.synchronous_envelope_detection` |
| `fourier.contour_containspoint` | `fourier.contour_contains_point` |
| `fourier.contour_containspoints` | `fourier.contour_contains_points` |
| `fourier.contours_containsanyofthepoints` | `fourier.contours_contain_any_point` |
| `fourier.window_factor2d(..., NxNy=)` | `fourier.window_factor2d(..., shape=)` |
| `arrtools.interp_unexplicit_roots` | `arrtools.interp_implicit_roots` |
| `g2ltk.log_criticalFailure` | `g2ltk.log_critical` |
| `g2ltk.throw_G2L_warning` | `g2ltk.throw_warning` |
| `videoreading.remove_bckgnd_from_frames(..., bckgnd=)` | `videoreading.remove_background_from_frames(..., background=)` |
| `videoreading.remove_bckgnd_from_frame(..., bckgnd=)` | `videoreading.remove_background_from_frame(..., background=)` |
| `videoreading.alert_me_if_there_is_no_video` | `videoreading.warn_if_no_video` |
| `videoreading.describe_dataset(..., makeitshort=)` | `videoreading.describe_dataset(..., short=)` |
| `plotting.save_graphe` | `plotting.save_figure` |
| `plotting.cb_magic_args` | `plotting.colorbar_kw_default` |
| `plotting.styling.get_screen_DPI` | `plotting.styling.get_screen_dpi` |
| `g2ltk.__DISPLAYSIZE__` | `g2ltk.DISPLAY_WIDTH` |
| `customlog.default_verbose` | `customlog.DEFAULT_VERBOSITY` |
| `fourier.default_window` | `fourier.DEFAULT_WINDOW` |
| `fourier.peak_max_area_default` | `fourier.DEFAULT_PEAK_MAX_AREA` |
| `fourier.peak_min_circularity_default` | `fourier.DEFAULT_PEAK_MIN_CIRCULARITY` |
| `plotting.in_per_mm`, `in_per_pt`, `in_per_pc` | `plotting.IN_PER_MM`, `IN_PER_PT`, `IN_PER_PC` |

### Removed

- `g2ltk.peakfinder` (deprecated): use `g2ltk.arrtools`.
- `g2ltk.display` (deprecated): use `g2ltk.force_print`. The unused `displaytype` argument of `force_print`.
- `datasaving.auto_data_generating_fn` (deprecated): give a `data_generating_fn`.
- The index of `datasaving` and its functions: `get_index`, `set_index`, `clean_index`, `get_items` (use
  `Cache.find`), `add_item_to_index`, `framenumbers_available`, `ensure_save_directory_exists`,
  `find_filename_without_duplicates`, `generate_appropriate_filename`, `index_name`, `index_path`.
- The `dataset_path` argument of `find_available_videos` and `describe_dataset` (deprecated).
- `videoreading.get_frames_t16_conservequality`: `get_frames_t16` reads in 16 bits.
- `videoreading.get_acquisition_duration_t16`: `get_acquisition_duration` computes the duration of t16 videos like
  that of the other videos.
- The plotting styles `'thesis'` and `'thezprez'`, `LATEX_STYLE_THESIS`, `thesis_latex_preamble`,
  `paper_specific_latex_preamble` (macros added to every LaTeX preamble) and `get_latex_preamble`: register a style
  of your own with `plotting.register_style`.
- The colors and colormaps of the rivulet experiments (`color_w`, `cmap_w`, `color_z`, `cmap_z`, `color_q`,
  `color_smallQ`, `color_bigQ`, `cmap_zonly`, `cmap_wonly`...): see `plotting.cmap_from_white`.
- `g2ltk.VIOLET` and `g2ltk.JAUNE`.
- `fourier.FFTHelp.next_fast_aligned_len` and `is_fast_len`.
- The workbooks (xlsx or ods files) describing the acquisitions of a dataset: `videoreading.generate_dataworkbook_path`,
  `obtain_metainfo`, `obtain_acquisition_titles`, `load_or_create_worksheet`, `overwrite_datasheet` and the names they
  looked for (`possible_acquisition_column_name`...). They assumed the layout of the workbooks of one lab (two lines of
  header in a sheet named metainfo), and `load_or_create_worksheet` rewrote the workbook it read. `pandas` and
  `openpyxl` are no longer installed by the extra `video`.
- The commands `pytojupy` and `jupytopy`, which converted the scripts of the rivulet analyses to Jupyter notebooks and
  back, and the dependency `nbformat` that `pytojupy` needed.

### Added

- `datasaving.Cache`, a cache of computed data in a folder: `save`, `load`, `contains`, `find`, `erase`, `clear`, and
  `memoize` (a decorator saving the results of a function). The data is identified by its datatype, its parameters,
  and optionally the function that computed it and a `version` (also an argument of `fetch_or_generate`), to change
  when the computation changes.
- `datasaving.default_cache`, the cache of the module functions, in `g2ltk.settings.cache_directory`.
- `datasaving.migrate_from_1x`, converting the caches of g2ltk 1.x.
- `videoreading.set_acquisition_frequency`, to give the frame rate of a tiff video.
- `arrtools.attenuate_amplitude` (also `fourier.attenuate_amplitude`): an amplitude attenuated by a number of decibels,
  20 dB dividing it by 10 (`attenuate_power` attenuates a power, 10 dB dividing it by 10).
- avi videos, with any codec that OpenCV reads (MJPG for those written by `save_frames_to_video`): the video type
  `'avi'`, read by the functions reading videos, and `videoreading.find_available_avi`, `is_this_a_avi`,
  `capture_avi`, `get_number_of_available_frames_avi`, `get_acquisition_frequency_avi`, `get_frame_geometry_avi` and
  `get_frames_avi`.
- `plotting.register_style`, to add a style (font sizes, figure widths, LaTeX preamble).
- **`g2ltk.settings`**, the settings of g2ltk in one object: `root_path` (the folder of the datasets),
  `cache_directory` (of the saved data), `figures_directory` (of the figures saved by `save_figure`) and `screen_dpi`
  (to display the figures at their real size). The paths are made absolute when they are set. Their defaults can be
  given by the environment variables `G2LTK_ROOT_PATH`, `G2LTK_CACHE_DIR`, `G2LTK_FIGURES_DIR` and
  `G2LTK_SCREEN_DPI`. **`g2ltk.using(root_path=...)`** changes them for a block of code, in the current thread only.
- The values that never change are constants in capitals, used as the default values of the arguments (see Renamed).
- `plotting.cmap_from_white`, the colormap from white to a color.
- `plotting.save_figure` and `plotting.saveif` take the folder of the files (`directory`, by default
  `g2ltk.settings.figures_directory`).
- `arrtools.attenuate_power`, moved from `fourier` (where it is still available), so that `g2ltk.plotting` does not
  import `g2ltk.fourier`.
- `arrtools.der` imports `findiff` when it needs it: importing `g2ltk.arrtools`, and so every subpackage, is 0.2 s
  faster.
- `g2ltk.plotting` is imported without importing IPython, which only its Voilà helpers need (they import it when they
  are used; it is still installed by the extra `plot`).
- `videoreading.get_frame_geometry_mkv`.
- `videoreading.convert_frames_to_8_bits`, to convert 16-bit frames to 8 bits with their bit depth.
- `videoreading.camera_framenumbers_gcv`, the camera numbers of the frames recorded in a gcv video.
- `.tif` images are read as tiff videos, like `.tiff` ones.
- The docstrings document every parameter, and the exceptions raised.
- `g2ltk`, `fourier`, `plotting`, `plotting.styling`, `videoreading` and `datasaving` list their public names in their
  `__all__`: the names documented in the API reference. `from g2ltk.videoreading import *` no longer imports `np`,
  `os`, `cv2`, `Optional`... The modules they use (`customlog`, `settings`...) are still attributes, but not part of
  their API.

### Fixed

- `psd1d`, `rpsd1d`, `psd2d` and `rpsd2d` without `x` (or `y`) were N times too large (N0·N1 in 2-D), and warned that
  the result was meaningless: they were divided by `span(None)`, 1, instead of the duration of the signal. Without
  coordinates, the spacing is 1, as documented.
- `find_global_peak` and `find_global_max` "refined" a peak to the closest extremum, wherever it was: a maximum at an
  edge of the array was moved to another, smaller peak (e.g. 2.1 instead of 10). The peak is refined only with an
  extremum between the neighbours of its point. `estimate_signal_frequency` (with `bounds`) used it.
- The frames of tiff videos numbered without leading zeros were read in the alphabetical order of their names
  (`img_0`, `img_1`, `img_10`, `img_11`, `img_2`...): the numbers in the names are now compared as numbers.
- `missing_frames_in_framenumbers` and `are_there_missing_frames` compared the missing frames of a gcv video, numbered
  by the camera, with the frame numbers given, which are positions among the frames recorded: frames read after a gap
  were said to be missing, and the missing frames whose camera number was beyond the number of frames recorded were
  not found. They now give the missing frames between the first and the last of the frames given.
- The meta and stamps files of gcv videos lost the last character of their last line when it had no end of line
  (`captureFrequency=100` was read as 10, the last computer time divided by 10). A line that cannot be parsed is
  warned about (with its number), instead of raising `AttributeError`.
- `datasaving.nuke_all` deleted every file of the save directory, not only the saved data: with `cache_directory` set to
  a folder of other files, they were lost. It now deletes the files written by g2ltk only, and the directory only if
  nothing else is in it.
- `get_computer_timestamps` gave wrong values in `'ns'` and `'us'` (divided by 10⁶ and 10³ instead of multiplied).
- `rpsd1d` doubled the one-sided spectrum along axis 0, whatever the axis of the transform (up to 50 % off for
  several signals transformed along their last axis).
- `welch1d` with `nfft='auto'` used another FFT length than `dual1d`, so that the PSD did not match its frequencies.
- `datasaving`: fetching data returned data saved with more parameters (e.g. another zero padding), and saving data
  erased the data saved with more parameters.
- `fetch_or_generate_data_from_parameters` modified the parameters it was given.
- `datasaving` needed the optional dependencies of `videoreading` (`g2ltk[video]`) as soon as the parameters had an
  acquisition.
- Reading frames of a gcv video read the raw file from its start (the whole file, for the last frames), and read
  non-consecutive frames as consecutive ones as soon as the largest step between them was 1 (`[3, 2, 3]` gave the
  frames 3, 4 and 5). Two raw files in a gcv video were not detected, and the raw file was left open.
- `peak_contour2d` raised `AttributeError` when `x` did not match `z` and `y` was not given.
- `hilbert` failed on integer signals.
- `convert_tiff_to_gcv` wrote the computer time in µs instead of ms, and failed on tiff images without the camera
  model tag. With a `subregion`, it wrote the size of the whole images in the meta file, and the cropped frames in the
  raw video, so that the gcv video could not be read. A conversion that fails no longer leaves a gcv video partly
  written, which prevented doing it again.
- `remove_bckgnd_from_frames` divided by zero for frames equal to the background.
- `find_available_datasets` was in the order of `os.listdir`, so that the auto-selected dataset could depend on the
  machine.
- `find_available_tiffs` listed empty folders; the tiff images probed were not closed.
- The style `'thezprez'` did not get its LaTeX preamble (misspelled `'thezpresz'`).
- `plotting.correct_extent` returned `None` for an unknown origin: it is now `arrtools.correct_extent`.
- g2ltk could not read the mp4 and avi videos written by `save_frames_to_video`: mp4 videos were read only with the
  codec H.264, which the opencv-python packages cannot write (they write mp4v), and avi videos not at all. mp4 videos
  are read with any codec that OpenCV reads, and avi videos are read (see Added). `save_frames_to_video` writes the
  frames in grayscale, instead of in color with three equal channels: they came back in color from the mp4 videos
  (warned about), whose codec subsamples the colors, and the lossless mkv videos are a third smaller.
- The Fourier transforms and the PSDs with `nfft` smaller than the signal (`ft1d`, `rft1d`, `psd1d`, `rpsd1d`, `ft2d`,
  `rft2d`, `psd2d`, `rpsd2d`, and `ft`, `rft`, `psd` and `rpsd`): the window was computed over the whole signal and
  then cut (half a Hann window, for nfft half the length of the signal), the mean removed was that of the whole signal,
  the PSD was divided by the duration of the whole signal (it was nfft / N times too small), and `nfft` was ignored
  when `nfft * zpf` was at least the length of the signal (the whole signal was transformed). The first `nfft` samples
  of the signal are transformed, as if it had only them.
- `welch1d` rounded the length of the segments averaged, nfft / welch_factor, down, and `rwelch1d` to the nearest
  integer: both round it to the nearest. A `welch_factor` below 1 raises `ValueError` (scipy failed with an error that
  did not name it), and so does one too large to leave any sample in the segments.
- `videoreading.get_number_of_available_frames_rawvideo` of a gcv video whose meta file gives no frame size raised
  `ZeroDivisionError`: it warns, and returns 0 (the number of frames is then that of the stamps). Reading the frames of
  such a video raises `ValueError`, instead of returning empty frames.
