Saving data (``g2ltk.datasaving``)
==================================

.. currentmodule:: g2ltk.datasaving

The functions of ``g2ltk.datasaving``, used as ``from g2ltk import datasaving`` (see the :doc:`tutorial
<../tutorials/datasaving>`).

The data is saved in the folder ``datasaving.save_directory`` (``.datacache`` in the current folder), with an index
of the parameters of each file.

Fetching or generating data
---------------------------

.. autofunction:: fetch_or_generate
.. autofunction:: fetch_or_generate_data_from_parameters
.. autofunction:: auto_data_generating_fn

Saving and reading data
-----------------------

.. autofunction:: save_data
.. autofunction:: fetch_saved_data
.. autofunction:: framenumbers_available
.. autofunction:: cache_parameters

Index
-----

.. autofunction:: get_index
.. autofunction:: set_index
.. autofunction:: clean_index
.. autofunction:: get_items
.. autofunction:: add_item_to_index

Files
-----

.. autofunction:: ensure_save_directory_exists
.. autofunction:: find_filename_without_duplicates
.. autofunction:: generate_appropriate_filename

Erasing data
------------

.. autofunction:: erase_items
.. autofunction:: erase_datatype
.. autofunction:: erase_all
.. autofunction:: nuke_all
