Saving data (``g2ltk.datasaving``)
==================================

.. currentmodule:: g2ltk.datasaving

The cache of computed data of ``g2ltk.datasaving``, used as ``from g2ltk import datasaving`` (see the :doc:`tutorial
<../tutorials/datasaving>`).

Each entry of a cache is a ``.npz`` file (the data, read without pickle) and a ``.json`` file (what identifies the
data), named ``<datatype>-<key>``. The module functions use the default cache, in the folder
``g2ltk.settings.cache_directory``: by default ``.datacache`` in the current folder (see :doc:`settings`).

Caches
------

.. autoclass:: Cache
   :members: save, load, contains, find, erase, clear, memoize

.. autoclass:: Entry
   :members: load

.. autofunction:: default_cache
.. autofunction:: cache_parameters

Fetching or generating data
---------------------------

.. autofunction:: fetch_or_generate
.. autofunction:: fetch_or_generate_data_from_parameters

Saving and reading data
-----------------------

.. autofunction:: save_data
.. autofunction:: fetch_saved_data

Erasing data
------------

.. autofunction:: erase_items
.. autofunction:: erase_datatype
.. autofunction:: erase_all
.. autofunction:: nuke_all

Caches of g2ltk 1.x
-------------------

.. autofunction:: migrate_from_1x
