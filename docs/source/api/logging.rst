Logging (``g2ltk.customlog``)
=============================

.. automodule:: g2ltk.customlog

``set_verbose`` and ``verbosity`` are also available in ``g2ltk`` and in each of its parts (``fourier.set_verbose``,
``videoreading.set_verbose``...), and the logging functions in ``g2ltk`` (``g2ltk.log_info``...).

Verbosity
---------

.. autofunction:: set_verbose
.. autofunction:: verbosity

Logging functions
-----------------

.. autofunction:: log_criticalFailure
.. autofunction:: log_error
.. autofunction:: log_warning
.. autofunction:: log_info
.. autofunction:: log_subinfo
.. autofunction:: log_debug
.. autofunction:: log_trace
.. autofunction:: log_subtrace

Warnings and messages (``g2ltk``)
---------------------------------

.. currentmodule:: g2ltk

.. autoclass:: G2LWarning
.. autofunction:: throw_G2L_warning
.. autofunction:: force_print
.. autofunction:: display
