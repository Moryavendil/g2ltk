Installation
============

You can install g2ltk and the dependencies of all its parts using ``pip``:

.. code-block:: console

    $ pip install "g2ltk[plot,video]"

If you only need some of the parts, see the installation options below.

Installation options
--------------------

Minimal (no option)
~~~~~~~~~~~~~~~~~~~

.. code-block:: console

    $ pip install g2ltk

This installs the parts that only need g2ltk's core dependencies (``numpy``, ``scipy``, ``scikit-image``,
``contourpy``, ``shapely``, ``findiff``): ``g2ltk.fourier``, ``g2ltk.arrtools`` and ``g2ltk.datasaving``.

Plotting
~~~~~~~~

.. code-block:: console

    $ pip install "g2ltk[plot]"

This also installs ``matplotlib``, needed by ``g2ltk.plotting``, and ``ipython``, needed by its helpers for presentations
with Voilà (and imported only when they are used).

Video reading
~~~~~~~~~~~~~

.. code-block:: console

    $ pip install "g2ltk[video]"

This also installs ``opencv-python-headless``, ``pillow``, ``pandas``, ``openpyxl`` and ``imagecodecs``, needed by
``g2ltk.videoreading``.

Importing a part without its dependencies fails with a message telling which option to install.

Development version
-------------------

To use the latest version from the source code, clone the repository and install it in editable mode:

.. code-block:: console

    $ git clone https://github.com/Moryavendil/g2ltk.git
    $ cd g2ltk
    $ pip install -e ".[plot,video]"
