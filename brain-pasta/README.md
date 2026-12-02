# brain-pasta

`brain-pasta` provides a memory-efficient Python implementation of the
Parametric Spatial Test for Associations (PaSTA), including stationary,
nonstationary, and bilateral analyses.

## Installation

```bash
python -m pip install brain-pasta
```

## Usage

```python
import pasta

fit = pasta.pasta(x, y, coord)
bilateral_fit = pasta.pasta_bilateral(x, y, hemi, coord)
```

Both functions accept `max_nfev` to control the maximum number of function
evaluations used for variogram optimization. Its default is `10_000`.

```python
fit = pasta.pasta(x, y, coord, max_nfev=20_000)
```

The primary result fields are `pef`, `rX`, and `nef`. Bilateral results also
include `pef_hemi` and the complete hemisphere fits in `fit_hemi`.
