Practical functions
===================

``g2ltk.arrtools`` gathers small functions on arrays, mostly 1-D arrays sampled on a coordinate. The other parts of
g2ltk use them, and they are useful on their own.

.. code-block:: python

    import numpy as np
    from g2ltk import arrtools

    x = np.linspace(0, 2, 201)
    y = np.sin(np.pi * x) * np.exp(-x)

Coordinates
-----------

.. code-block:: python

    arrtools.step(x)                 # 0.01, the spacing of x
    arrtools.span(x)                 # 2.01, the span of x for a Fourier transform: len(x) * step(x)
    arrtools.is_regularly_spaced(x)  # True
    arrtools.argval(x, 0.5)          # 50, the index of the point of x closest to 0.5

Roots, extrema and derivatives
------------------------------

.. code-block:: python

    arrtools.interp_roots(y, x)      # [0., 1.], the roots of y(x), by linear interpolation
    arrtools.find_global_max(y, x)   # 0.402, the position of the maximum, more precise than the step of x
    arrtools.der(y, x)               # dy/dx, by finite differences

See the :doc:`API reference <../api/arrtools>` for all the functions.
