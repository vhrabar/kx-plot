# kx-plot

[![PyPI](https://img.shields.io/pypi/v/kx-plot?style=for-the-badge)](https://pypi.org/project/kx-plot/)
[![Python versions](https://img.shields.io/pypi/pyversions/kx-plot?style=for-the-badge)](https://pypi.org/project/kx-plot/)
[![Tests](https://img.shields.io/github/actions/workflow/status/vhrabar/kx-plot/tests.yml?branch=main&label=tests&style=for-the-badge)](https://github.com/vhrabar/kx-plot/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/readthedocs/kx-plot?style=for-the-badge)](https://kx-plot.readthedocs.io)
[![Gallery](https://img.shields.io/badge/gallery-vhrabar.github.io%2Fkx--plot-blue?style=for-the-badge)](https://vhrabar.github.io/kx-plot)
[![Kaggle](https://img.shields.io/badge/Kaggle-dataset-20BEFF?logo=kaggle&logoColor=white&style=for-the-badge)](https://www.kaggle.com/datasets/vhrabar/kx-plot)
[![License: MIT](https://img.shields.io/pypi/l/kx-plot?style=for-the-badge)](LICENSE)

One-line matplotlib plots and themes for notebooks and scripts.

`kx` is a small, plain-Python package with `.mplstyle` themes, palettes and colourmaps. It needs nothing beyond
matplotlib, narwhals, numpy and pandas and works offline, so it also runs in Kaggle competition notebooks. It takes
pandas, polars, pyarrow and the other dataframes [narwhals](https://narwhals-dev.github.io/narwhals/) reads.

![dark theme](https://vhrabar.github.io/kx-plot/previews/dark.png)

## Install

```bash
pip install kx-plot

# adds t-SNE and UMAP to kx.embed (PCA needs neither)
pip install 'kx-plot[embed]'
```

```python
import kx; kx.use('dark')
```

### Kaggle

Attach the dataset instead (**Add Input → Datasets → `vhrabar/kx-plot`**), then:

```python
import sys; sys.path.append('/kaggle/input/datasets/vhrabar/kx-plot')
import kx; kx.use('dark')
```

## Usage

```python
kx.use('light', palette='okabe', cmap='cividis')   # notebook default: theme, palette, colormap
kx.plot(x, y, z, 'scatter-grid-leg')               # spec: kind-theme-flag-...
kx.plot(x, y, 'bar-paper')                         # a theme in the spec applies to this plot only
with kx.context('paper'): ...                      # or to every plot in the block
kx.save('fig.png')                                 # to /kaggle/working on Kaggle, else the current folder
for ax, col in zip(kx.grid(3), df.columns):        # a figure of 3 panels, a flat array of axes
    kx.plot(df, col, spec='hist', ax=ax)
kx.plot(df, 'month', 'y2025', 'bar')               # DataFrame columns by name
kx.plot(x, y, 'line', linewidth=3)                 # other keywords go to matplotlib
kx.plot(df, 'value', spec='kde', by='group')       # one density curve per group
kx.plot(df.value, spec='box', by=df.group)         # one box per group (also ridge, violin, qq)
```

| Token | Values                                                                                        |
|-------|-----------------------------------------------------------------------------------------------|
| kind  | `line` `step` `area` `band` `scatter` `bar` `barh` `lollipop` `hist` `kde` `ridge` `ecdf`     |
|       | `box` `violin` `strip` `errbar` `qq` `count` `crosstab` `hexbin` `heat` `missing` `nullmap`   |
|       | `pie` `donut` `waffle` `radar` `parallel` `pair` `cluster` `mosaic` `treemap` `sunburst`      |
|       | `target` `joint`                                                                              |
|       | Time series: `acf` `season` `calendar`                                                        |
|       | ML: `cm` `roc` `pr` `calib` `proba` `thresh` `gain` `lift` `pva` `resid` `imp` `loss`         |
|       | `lcurve` `vcurve` `elbow` `embed` `folds` `shap`                                              |
|       | Images: `imgrid` `meanimg` `colorhist` `imhist` `segmask` `saliency` `miscls`                 |
| theme | `dark` `light` `minimal` `colorblind` `paper` `science` `talk` `poster` `thesis` `clear`      |
|       | `mono` `highcontrast` `greybg` `sollight` `soldark` `nord` `dracula` `gruvbox`                |
| flags | `grid` `leg` `legout` `tight` `rot` `wrap` `logx` `logy` `logxy` `symlogy` `zero` `eq` `pct`  |
|       | `si` `facet`; per kind: `stack` `norm` `cum` `date` `mk` `endlab` `ci` `sort` `ann` `mean`    |
|       | `median` `std` `nocb` `sym` `logc` `corr` `all` `diag` `fit` `best` `raw` `sig` `partial`     |
|       | `week` `sum` `paired`                                                                         |

`stack` works with `area`, `bar`, `barh` and `hist`. `norm` is a 100% stack for `area` and a
density (area 1) for `hist`. `cum` makes `hist` cumulative; `hist-norm-cum` is the CDF.
`hist` puts every series on the same bins, so the bars line up.
`diag` adds a dashed `y = x` line to `scatter` and `hexbin`; `fit` adds a least-squares line to `scatter`, with
its slope and R² in the legend (one line per group with a categorical `z`).

`sig` on `box` and `violin` writes the Kruskal-Wallis p and brackets the pairs that differ, with stars (`ann`: the
p-values), Holm-corrected.

### Any dataframe

A polars (or pyarrow, modin, cuDF, ...) frame goes wherever a pandas one does, read as it is, never copied to
pandas; polars `Enum` and `Categorical` columns keep their order.

```python
import polars as pl
df = pl.read_csv('titanic.csv')                     # or kx.load('passengers', backend='polars')
kx.plot(df, 'age', spec='box', by='pclass')
kx.evaluate(df['survived'], df['score'])
```

### Uncertainty and labels

`ci` draws the mean of the rows at each x with a bootstrap 95% interval: a band on `line` and `step`, error bars
on `bar` and `barh` (`n_boot=` resamples, 1000; `seed=`, 0). `errbar` is the mean and interval per series or
`by=` group, `std` for mean ± one standard deviation instead, `sig` for the tests as on `box`.
`endlab` writes each line's name at its right end instead of a legend, on `line`, `step`, `band` and `area`.
`lollipop` is a dot per category on a stem from 0, or with `z` a dumbbell from `y` to `z` (`sort` by the change).

```python
kx.plot(df, 'month', 'temp', 'line-ci-endlab')        # each month's mean, a 95% band, the name at the end
kx.plot(df, 'fare', spec='errbar-sig', by='pclass')   # mean and interval per class, with the tests
kx.plot(df, 'city', 'before', 'after', 'lollipop-sort')
```

`facet` draws a plot once per value of a column, `kx.plot(df, 'pclass', 'port', 'crosstab-facet', facet='sex')`,
with every category in every panel, shared axes, and one colour scale and colorbar for the colour kinds.

Unknown tokens raise an error instead of being guessed, with the closest valid tokens as a hint.
Everything is inspectable: `kx.grammar()`, `kx.grammar('area')`, `kx.parse('leg-scatter')`, `kx.show('dark')`,
`kx.source('scatter')`.

### A first look

```python
kx.overview(df)                                    # missing values, correlations and a panel per column
kx.overview(df, target='survived')                 # each column against the target instead
kx.plot(df, 'age', 'survived', 'target-ann')       # the share of survivors per age bin, with a 95% interval
kx.plot(df, 'age', 'fare', 'sex', 'joint')         # a scatter with a histogram on each margin
```

`kx.overview` titles the figure with the rows and the columns of each type, and names the columns it skipped
(constant, ids and free text, dates, past `top=` 12). `target` bins a numeric x at its quantiles; a numeric y
with many values is drawn as its mean per bin.

### Tables

`kx.load('passengers')` is a demo table with numbers, categories and NaNs to try these on.

```python
kx.missing(df)                                     # share of NaNs per column, the most missing on top
kx.plot(df, 'nullmap-sort')                        # where the NaNs are: one pixel row per table row
kx.plot(df, 'heat-corr-ann')                       # correlations of the numeric columns, -1 to 1
kx.plot(df, 'heat')                                # any numeric DataFrame or 2-D array as coloured cells
kx.cramers(df, cluster=True)                       # Cramér's V of the categorical columns, 0 to 1
kx.plot(df, 'cluster-corr')                        # correlations, similar columns side by side, with trees
kx.plot(df, 'pclass', spec='count', by='survived') # rows per category, split by a second column
kx.plot(df, 'pclass', 'port', 'crosstab-norm-ann') # how often each pair of categories occurs
kx.plot(df, 'port', 'sex', 'survived', spec='mosaic-ann')  # tiles sized by count, up to 3 categoricals
kx.plot(df, 'pclass', 'sex', spec='treemap-ann')  # a hierarchy of categories; 'sunburst' as rings
kx.plot(df, 'age', 'fare', 'hexbin-logc')          # points per hexagon; with a z, its mean per hexagon
kx.plot(df, 'port', 'donut-ann')                   # shares of a whole, the total in the hole
kx.plot(df[['age', 'fare', 'pclass', 'survived']], 'radar', by='survived')    # each group's profile
kx.plot(df[['age', 'fare', 'pclass', 'sex']], 'parallel-mean', by='sex')     # every row across columns
kx.plot(df, 'pair', by='sex')                      # every numeric column against every other
```

`heat`, `cluster`, `missing`, `nullmap`, `radar`, `parallel` and `pair` take the whole table and no column names
(`radar`, `parallel` and `pair` take `by=`, a column of groups); `kx.plot(df[cols], 'heat')` for some columns.
`wrap` breaks long tick labels onto several lines.

![kinds with several panels](https://vhrabar.github.io/kx-plot/previews/dark-panels.png)

### Images

Image kinds take an `(N, H, W)` or `(N, H, W, C)` array (channels first works too), or a list of arrays, PIL images
or file paths, with the labels as `y`. `kx.load('shapes')` is a small demo set.

```python
d = kx.load('shapes')
kx.plot(d['images'], d['labels'], 'imgrid')        # 6 random images per class, one row each
kx.plot(paths, labels, 'imgrid', idx=[3, 17, 42])  # chosen images, titled with their labels
kx.plot(d['images'], d['labels'], 'meanimg')       # the mean image of each class; -std: where pixels vary
kx.plot(d['images'], d['labels'], 'colorhist')     # pixel values per channel and class; -hsv, -map
kx.plot(d['images'], 'imhist', idx=[0, 1])         # images beside their own channel histograms
kx.plot(d['images'], d['masks'], pred, 'segmask')  # image, mask, outlines; a prediction adds its IoU
kx.plot(d['images'], d['saliency'], 'saliency')    # Grad-CAM or any map over its image, smoothed to fit
kx.plot(d['images'], d['labels'], d['proba'], 'miscls')  # the mistakes, the most confident first
```

![image kinds](https://vhrabar.github.io/kx-plot/previews/dark-img.png)

### Time series

The time-series kinds read dates themselves: a date column, or text such as `'2026-03-01'`. `kx.load('daily')`
is two years of daily `temp` and `sales`.

```python
kx.plot(df, 'date', 'temp', 'acf')                 # autocorrelation by lag, with a 95% band; -partial
kx.plot(df, 'date', 'sales', 'season-sum')         # one line per year across the months; -week for weekdays
kx.plot(df, 'date', 'temp', 'calendar')            # a heat map of the days, a panel per year
```

### Embeddings

```python
kx.embed(df, by='label')                           # PCA of the numeric columns, explained variance on the axes
kx.embed(images, by=labels, method='tsne')         # t-SNE or UMAP: pip install 'kx-plot[embed]'
kx.plot(xy, labels, 'embed-ann')                   # coordinates you already have, names at each group
```

`kx.embed` returns the axes, and the coordinates are `ax.embedding`.

### Machine learning

`kx.load('binary')`, `'multiclass'`, `'regression'`, `'history'`, `'importance'`, `'curves'`, `'cv'` and `'shap'`
are demo data for these kinds. Metrics are computed in numpy: no scikit-learn needed.

```python
kx.plot(y_true, score, 'roc')                      # ROC curve, AUC in the legend
kx.plot(y_true, gbm, logreg, 'pr')                 # a second model goes in z; AP and a random baseline
kx.plot(y_true, proba_df, 'roc')                   # a 2-D score: one curve per class, one-vs-rest
kx.plot(y_true, score, 'calib')                    # reliability diagram, Brier score in the legend
kx.plot(y_true, score, 'proba')                    # score histogram per true class
kx.plot(y_true, score, 'thresh-best')              # precision, recall and F1 against the threshold
kx.plot(y_true, score, 'gain')                     # also 'lift'
kx.plot(y_true, y_pred, 'cm-norm-ann')             # confusion matrix, each row the recall of a class
kx.plot(actual, predicted, 'pva')                  # predicted vs actual, R², RMSE and MAE
kx.plot(actual, predicted, feature, 'resid')       # residuals, coloured by a feature
kx.plot(df, 'feature', 'importance', 'std', 'imp') # feature importance with error bars, top= 20
kx.plot(model.fit(...), 'loss-best')               # training curves from a Keras History, dict or DataFrame
kx.plot(sizes, train_scores, val_scores, 'lcurve') # scikit-learn's learning_curve output; also 'vcurve'
kx.plot(ks, inertia, silhouette, 'elbow-best')     # choosing k, the knee marked
kx.plot(cv_scores, 'folds-paired')                 # a dot per fold and model, the same fold joined across models
kx.plot(explanation, 'shap')                       # SHAP beeswarm from a shap.Explanation, or values and data
kx.plot(y_true, score, 'roc', pos='died')          # pos= names the positive label
kx.roc_auc(y_true, score), kx.pr_ap(y_true, score) # the metrics as numbers
kx.evaluate(y_true, gbm, logreg)                   # a report: the panels picked from the data
```

The truth comes first, then the predictions. Binary labels are 0/1 or bool, with `1`/`True` the positive class;
with two other labels the later one in sorted order is positive, and `pos=` names another. For multiclass, pass a 2-D score with one column
per class: the class names are the DataFrame's columns, or else the sorted labels of `y_true`. `roc`, `pr`, `calib`,
`gain` and `lift` draw their legend without `leg`, because the metric in it is the point of the plot.

`kx.evaluate(y_true, *scores)` draws `roc`, `pr`, `calib` and `proba` for a binary task, `roc`, `cm` and
`proba` for a 2-D score, and `pva`, `resid` and a residual `hist` for a numeric `y` with many values. It returns
the flat array of axes, like `kx.grid`; `spec='dark-grid'` styles every panel.

![machine learning kinds](https://vhrabar.github.io/kx-plot/previews/dark-ml.png)

rcParams can be overridden in `kx.use` with `__` for dots: `kx.use('dark', figure__figsize=(8, 4))`.

Every kind, option, flag and config, with its output, is in the
[Example Usage notebook](https://github.com/vhrabar/kx-plot/blob/main/Example%20Usage.ipynb).

## Themes

A theme sets the background, text, colours and sizes. `kx.use(theme)` sets it for the session, `kx.context(theme)`
for one block, and a theme in the spec (`'line-paper'`) for one plot.

| Name                                            | For                                                    |
|-------------------------------------------------|--------------------------------------------------------|
| `dark` `light`                                  | notebooks                                              |
| `minimal`                                       | `light` without the box, a grid along the values       |
| `greybg`                                        | a grey panel with a white grid, as ggplot              |
| `colorblind`                                    | Okabe-Ito colours and a linestyle each, `cividis`      |
| `highcontrast`                                  | accessibility: black on white, thick lines, large type |
| `mono`                                          | black and greys with linestyles, sans serif            |
| `paper` `science` `thesis`                      | print: greyscale, one journal column, A4 thesis        |
| `talk` `poster`                                 | slides and posters: large type, thick lines            |
| `clear`                                         | slides on any background: transparent, grey text       |
| `sollight` `soldark` `nord` `dracula` `gruvbox` | the editor colour schemes                              |

`clear` saves a transparent PNG; its grey text reads on white and on black.

## Palettes

Palettes for `kx.use(theme, palette=...)`, they swap only the colours; a theme's
other cycled properties (such as `paper`'s linestyles) stay.

| Name                                | Source                  |
|-------------------------------------|-------------------------|
| `okabe`                             | Okabe & Ito (2008)      |
| `tolbright` `tolvibrant` `tollight` | Paul Tol                |
| `tolhc` `tolmc` `tolmuted`          | Paul Tol                |
| `petroff6` `petroff8` `petroff10`   | Petroff (2021)          |
| `tab10` `tab20` `tableaucb`         | Tableau                 |
| `set1` `set2` `dark2` `paired`      | ColorBrewer             |
| `ibm`                               | IBM Design Colors       |
| `kelly`                             | Kelly (1965)            |
| `glasbey`                           | Glasbey et al. (2007)   |
| `nord`                              | Nord                    |

`kelly` (20) and `glasbey` (32) are for many categories. `kx.palette('okabe')` returns the hex codes. A list of colours works too: `palette=['#264653', '#e9c46a']`.
`kx.register('brand', colors)` adds a named palette for the session, `cmap=True` a colourmap through the colours.

## Colourmaps

Colourmaps for `kx.use(theme, cmap=...)` colour continuous values, such as a numeric `z` in `scatter`.
Without `cmap`, the theme's own default applies.
Add `_r` to any name to reverse it, e.g. `cmap="thermal_r"`.

| Name                                           | Type                                |
|------------------------------------------------|-------------------------------------|
| `viridis` `magma` `plasma` `inferno` `cividis` | Sequential, perceptually uniform    |
| `turbo`                                        | Sequential, rainbow                 |
| `blues` `greys`                                | Sequential, ColorBrewer             |
| `coolwarm`                                     | Diverging                           |
| `rdbu`                                         | Diverging, ColorBrewer              |
| `berlin` `managua` `vanimo`                    | Diverging, dark centre              |
| `twilight`                                     | Cyclic, for angles and phases       |
| `thermal` `haline` `deep`                      | Sequential, cmocean (vendored)      |
| `ice` `dense`                                  | Sequential, cmocean (vendored)      |
| `balance` `curl` `delta`                       | Diverging, cmocean (vendored)       |
| `topo`                                         | Sea and land, cmocean (vendored)    |
| `rainbow4`                                     | Rainbow, even steps, CET (vendored) |
| `batlow` `lipari` `hawaii` `oslo` `davos`      | Sequential, Crameri (vendored)      |
| `vik` `roma` `bam` `cork`                      | Diverging, Crameri (vendored)       |
| `romaO`                                        | Cyclic, Crameri (vendored)          |

`kx.cmaps()` lists the ones that are available in the installed matplotlib as those implemented in matplotlib 3.10 or newer
are not vendored.


## License

Released under the MIT License. See [`LICENSE`](https://github.com/vhrabar/kx-plot/blob/main/LICENSE).

Vendored colours keep their own licences:

- themes: [`kx/styles/LICENCES.md`](https://github.com/vhrabar/kx-plot/blob/main/kx/styles/LICENCES.md)
- palettes: [`kx/styles/palettes/LICENCES.md`](https://github.com/vhrabar/kx-plot/blob/main/kx/styles/palettes/LICENCES.md)
- colourmaps: [`kx/styles/cmaps/LICENCES.md`](https://github.com/vhrabar/kx-plot/blob/main/kx/styles/cmaps/LICENCES.md)

Copyright © 2026 Vedran Hrabar
