Saving data between computations
================================

``g2ltk.datasaving`` keeps the results of long computations on disk, with what produced them. The next time the same
computation is asked for, the result is read from the disk instead of being computed again.

.. code-block:: python

    import numpy as np
    from g2ltk import datasaving

    cache = datasaving.Cache('.datacache')

Memoize a function
------------------

Decorate the function with ``memoize``: calling it again with the same arguments reads its result.

.. code-block:: python

    @cache.memoize(version=1)
    def compute_psd(acquisition, window='hann', zpf=4):
        # a long computation
        return {'psd': psd, 'f': f}

    data = compute_psd('acq')            # computed and saved
    data = compute_psd('acq', zpf=4)     # read: the same arguments (zpf is 4 by default)
    data = compute_psd('acq', zpf=8)     # computed and saved: other arguments

The result is identified by the arguments, the name of the function and the ``version``. When you change what the
function computes, change its version: the results saved before are then not used any more. Arguments that do not
change the result are left out with ``ignore=['verbose']``.

Save and load
-------------

.. code-block:: python

    cache.save(psd, 'psd', acquisition='acq', window='hann')               # one array
    cache.save({'psd': psd, 'f': f}, 'psd', acquisition='acq', zpf=4)      # several, by name
    cache.save((x, y, z), 'profile', acquisition='acq')                    # a tuple

    data = cache.load('psd', acquisition='acq', zpf=4)                     # {'psd': ..., 'f': ...}
    cache.contains('psd', acquisition='acq', zpf=8)                        # False

The data can be an array, a number, a string, None, or a dict, list or tuple of them, nested as deep as needed; it is
loaded back as it was saved. Other objects raise ``TypeError`` when saving: convert them to arrays first.

``load`` finds only the data saved with exactly the same datatype and parameters (and function and version), else it
raises ``KeyError``. The acquisition is stored without its video extension: ``'acq'`` and ``'acq.mp4'`` are the same.

Find and erase
--------------

``find`` lists the entries that have some parameters (and maybe more), and ``erase`` erases them:

.. code-block:: python

    for entry in cache.find('psd', acquisition='acq'):
        print(entry.parameters, entry.saved)
        data = entry.load()

    cache.erase('psd', acquisition='acq')
    cache.clear()                                # every entry

Where the data is
-----------------

Each entry is two files in the folder of the cache: ``psd-1f3a...npz``, the data (a numpy npz file, which
``np.load`` reads), and ``psd-1f3a...json``, its datatype, parameters, function, version and date. Several processes
can use the same cache at once, and a computation interrupted while saving leaves no broken entry.

Without a folder, ``Cache()`` is in the folder of the setting ``g2ltk.settings.cache_directory``: by default
``.datacache`` in the current folder, or the folder of the environment variable ``G2LTK_CACHE_DIR`` (see
:doc:`../api/settings`).

Fetch or generate
-----------------

The functions of g2ltk 1.x still work, on this default cache. ``fetch_or_generate`` calls a function of a dictionary
of parameters only when its result is not saved:

.. code-block:: python

    def compute(parameters):
        # a long computation, using the parameters
        return np.arange(10) * parameters['factor']

    data = datasaving.fetch_or_generate('mydata', dataset='ds', acquisition='acq',
                                        parameters={'factor': 3}, data_generating_fn=compute)

The function receives the parameters, and also the datatype (``'mydata'``), the dataset and the acquisition.

The caches of g2ltk 1.x (an ``index.npz`` file) are converted with ``datasaving.migrate_from_1x('.datacache')``.

See the :doc:`API reference <../api/datasaving>` for all the functions.
