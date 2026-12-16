Data input
==========

kx reads dataframes through `narwhals <https://narwhals-dev.github.io/narwhals/>`_, so a frame from any library
narwhals supports works where the docs say ``DataFrame``: pandas, polars, pyarrow, modin, cuDF and others. pandas
and polars are tested; the others should work and are worth an issue if they do not.

.. code-block:: python

   import polars as pl
   import kx

   df = pl.read_csv("passengers.csv")          # or kx.load("passengers", backend="polars")
   kx.plot(df, "age", "fare", "sex", spec="scatter")
   kx.plot(df, "fare", spec="box", by="pclass")
   kx.plot(df.select(pl.selectors.numeric()), "heat-corr")

Columns are named as for pandas, and ``by=`` and ``facet=`` can name a column or take a Series of their own.
polars ``Enum`` and ``Categorical`` columns keep their category order, as a pandas categorical does, and nulls
count as missing values.

What is not accepted
--------------------

- **Lazy frames** (a polars ``LazyFrame``, a DuckDB relation): kx draws data, it does not run queries. Call
  ``.collect()`` first, after selecting the columns you need.
- **Duplicate column names**: a plot names its columns, so each name must be unique.

Demo data
---------

kx ships small made-up datasets to try every kind on, with no download: ``kx.load(name)`` returns a table as a
pandas DataFrame, or a set of arrays as a dict, and ``kx.datasets()`` lists the names.

.. list-table::
   :header-rows: 1
   :widths: 1 4 2

   * - Name
     - What is in it
     - For
   * - ``waves``
     - 60 rows: ``x`` and two smooth curves ``y``, ``z``
     - line, step, area, band
   * - ``cloud``
     - 200 rows: ``x``, ``y`` and ``z``, correlated
     - scatter, hexbin, heat
   * - ``monthly``
     - 12 months: counts ``y2025`` and ``y2026``
     - bar, barh, lollipop, area
   * - ``dists``
     - 500 rows: a ``normal``, a ``skewed`` and a ``bimodal`` sample
     - hist, kde, box, violin, qq
   * - ``daily``
     - 730 days (2025 and 2026): ``date``, ``temp`` and ``sales``
     - acf, season, calendar, ``ci``
   * - ``passengers``
     - 500 passengers: numbers, categories and gaps; ``survived`` depends on sex, class and age
     - kx.overview, target, joint, missing, count, crosstab, mosaic
   * - ``embedding``
     - 600 rows in 5 groups: 2-D coordinates, a ``label`` and 10 features ``f0`` to ``f9``
     - embed, kx.embed, pair, cluster
   * - ``binary``
     - 1,000 rows: a 0/1 ``y`` and two models' scores, ``gbm`` (ranks better) and ``logreg`` (calibrated)
     - roc, pr, calib, proba, thresh, gain, lift
   * - ``multiclass``
     - 600 rows: ``y`` (cat, dog, bird), a probability column per class and the prediction ``pred``
     - cm, roc, proba
   * - ``regression``
     - 500 rows: ``actual``, ``predicted`` and a feature ``x`` the error grows with
     - pva, resid
   * - ``history``
     - 60 epochs of ``loss``, ``accuracy`` and their ``val_`` pairs, overfitting after epoch 35
     - loss
   * - ``importance``
     - 15 features with an ``importance`` and its ``std`` across folds
     - imp
   * - ``curves``
     - a learning curve: training ``size`` and 5 folds of ``train_`` and ``val_`` scores
     - lcurve
   * - ``cv``
     - 5 folds of AUC for ``gbm``, ``rf`` and ``logreg``; fold 3 is hard for every model
     - folds
   * - ``shap``
     - arrays: SHAP ``values`` and feature ``data`` (500 × 8) and the ``features`` names
     - shap
   * - ``shapes``
     - arrays: 210 images of 7 shapes (40 × 40 RGB) with ``labels``, ``masks``, a model's ``pred`` and
       ``proba``, and ``saliency`` maps
     - the image kinds

Demo data in another library
----------------------------

``kx.load(name, backend="polars")`` (or ``"pyarrow"``) returns a demo table in that library, with the gaps as
nulls. The library is installed separately; kx itself never imports polars or pyarrow.

Types in the signatures
-----------------------

.. automodule:: kx.typing
   :members: DataFrame, Series, Column, AxesArray

kx ships its types (``py.typed``), so mypy, pyright and Pyrefly check calls to it. ``kx.typing`` also has the names
kx ships as ``Literal`` types, which is how an editor completes them: ``KindName``, ``ThemeName``,
``PaletteName``, ``CmapName`` and ``DatasetName``.
