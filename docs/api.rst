API reference
=============

The data types in the signatures (``DataFrame``, ``Series``, ``Column``, ``AxesArray``) are described in :doc:`data`.

Plotting
--------

.. autofunction:: kx.plot
.. autofunction:: kx.grid
.. autofunction:: kx.save
.. autofunction:: kx.overview

.. image:: _static/kinds/overview.png
   :alt: kx.overview(passengers, target='survived')
   :width: 100%

.. autofunction:: kx.evaluate
.. autofunction:: kx.embed
.. autofunction:: kx.cramers
.. autofunction:: kx.missing

Themes, palettes and colormaps
------------------------------

.. autofunction:: kx.use
.. autofunction:: kx.context
.. autofunction:: kx.register
.. autofunction:: kx.themes
.. autofunction:: kx.palettes
.. autofunction:: kx.palette
.. autofunction:: kx.cmaps
.. autofunction:: kx.show

Specs
-----

.. autofunction:: kx.parse
.. autoclass:: kx.Spec
   :members: slug

.. autoexception:: kx.SpecError
.. autoexception:: kx.KxDeprecationWarning

.. autofunction:: kx.grammar
.. autofunction:: kx.source

Metrics
-------

.. autofunction:: kx.roc_auc
.. autofunction:: kx.pr_ap

Demo data
---------

.. autofunction:: kx.load
.. autofunction:: kx.datasets
