# Vendored colourmaps

The colourmap files in this folder copy colour tables from the sources below. Each source's notice and licence is
kept here as its terms ask.

| Files | Source | Licence |
|---|---|---|
| `thermal`, `haline`, `deep`, `balance`, `ice`, `dense`, `curl`, `delta`, `topo` | cmocean, Kristen M. Thyng | MIT |
| `batlow`, `lipari`, `hawaii`, `oslo`, `davos`, `vik`, `roma`, `bam`, `cork`, `romaO` | Scientific colour maps 8.0, Fabio Crameri | MIT |
| `rainbow4` | CET colour maps, Peter Kovesi, via colorcet | CC BY 4.0 |

## cmocean: thermal, haline, deep, balance, ice, dense, curl, delta, topo

https://github.com/matplotlib/cmocean

```text
The MIT License (MIT)

Copyright (c) 2015 Kristen M. Thyng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Crameri: batlow, lipari, hawaii, oslo, davos, vik, roma, bam, cork, romaO

Scientific colour maps 8.0, https://doi.org/10.5281/zenodo.8035877.
Tables taken from cmcrameri 1.10, https://github.com/callumrollo/cmcrameri.

```text
MIT License

Colormaps in cmcrameri/cm/cmaps:
Copyright (c) 2020 Fabio Crameri

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## CET: rainbow4

CET-R4 from Peter Kovesi's CET perceptually uniform colour maps, https://colorcet.com/, as distributed by colorcet
(https://github.com/holoviz/colorcet). Kovesi, P. (2015), "Good Colour Maps: How to Design Them",
arXiv:1509.03700.

Licensed under the Creative Commons Attribution 4.0 International licence,
https://creativecommons.org/licenses/by/4.0/ (the full text is in `../palettes/LICENCES.md`, under IBM). Changes:
the 256 colours are written as hex, one per line; the values are unchanged.
