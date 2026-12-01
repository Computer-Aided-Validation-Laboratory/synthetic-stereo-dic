# Synthetic Stereo DIC Challenge

Synthetic stereo DIC challenge analysis scripts

## Generate and render the finite-star benchmarks

From the repository root, create a Python 3.13 environment with `uv` and install
the pinned dependencies.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r data/finitestar/requirements.txt
```

Generate the finite-star datasets, then render them with Riley.

```sh
python data/finitestar/generate_finite_stars_3d.py
python scripts_render_fs3d/render_finite_stars_3d.py
```

The generator writes each dataset to `data/finitestar/CASE/`. By default, the
renderer processes every generated case and writes images and stereo calibration
files to `out/CASE/`. To render a subset, pass one or more case folder names to
the renderer.
