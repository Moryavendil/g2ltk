Saving data between computations
================================

``g2ltk.datasaving`` keeps the results of long computations on disk, with the parameters that produced them. The next
time the same computation is asked for, the result is read from the disk instead of being computed again.

.. code-block:: python

    import numpy as np
    from g2ltk import datasaving

Fetch or generate
-----------------

Write the computation as a function of a dictionary of parameters, and call it through ``fetch_or_generate``:

.. code-block:: python

    def compute(parameters):
        # a long computation, using the parameters
        return np.arange(10) * parameters['factor']

    data = datasaving.fetch_or_generate('mydata', dataset='ds', acquisition='acq',
                                        parameters={'factor': 3}, data_generating_fn=compute)

The first call computes the data and saves it. The next calls with the same parameters read it, without calling
``compute``. With other parameters (``{'factor': 4}``), the data is computed and saved again.

The function receives the parameters, and also the datatype (``'mydata'``), the dataset and the acquisition.

Where the data is
-----------------

The data is saved in the ``.datacache`` folder of the current folder (the setting
``g2ltk.settings.cache_directory``), as ``.npz`` files, with an index of their parameters. ``erase_items`` erases the saved data matching some parameters, and
``erase_all`` all the saved data:

.. code-block:: python

    datasaving.erase_items({'datatype': 'mydata', 'factor': 3})
    datasaving.erase_all()

See the :doc:`API reference <../api/datasaving>` for all the functions.
