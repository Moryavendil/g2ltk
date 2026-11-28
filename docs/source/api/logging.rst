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

.. autofunction:: log_critical
.. autofunction:: log_error
.. autofunction:: log_warning
.. autofunction:: log_info
.. autofunction:: log_subinfo
.. autofunction:: log_debug
.. autofunction:: log_trace
.. autofunction:: log_subtrace

Warnings and messages (``g2ltk``)
---------------------------------

The warnings of g2ltk are Python warnings of the category ``G2LWarning``, not logs: ``set_verbose`` does not hide
them. Each one points to the line of the code calling g2ltk, and is shown once for each of these lines. They are
handled with the ``warnings`` module of Python:

.. code-block:: python

    import warnings
    import g2ltk

    warnings.filterwarnings('ignore', category=g2ltk.G2LWarning)  # hide them
    warnings.simplefilter('error', g2ltk.G2LWarning)  # raise them, with a traceback to where they are issued

    with warnings.catch_warnings():  # for a block of code only
        warnings.simplefilter('ignore', g2ltk.G2LWarning)
        ...

.. currentmodule:: g2ltk

.. autoclass:: G2LWarning
.. autofunction:: throw_warning
.. autofunction:: force_print
