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
python scripts_render/render_finite_stars_3d.py
```

The generator writes each dataset to `data/finitestar/CASE/`. By default, the
renderer processes every generated case and writes images and stereo calibration
files to `out/CASE/`. To render a subset, pass one or more case folder names to
the renderer.

## Run the conical frustum benchmark

From the repository root with the same environment active, generate the default
200 × 256 Quad9 mesh, render the five camera views, run stereo DIC, and plot the
radius residuals.

```sh
python data/conicalfrustrum/generate_conical_frustrum.py
python scripts_render/render_conica_frustrum.py
python scripts_dic/dic_stereo_all_conical.py
python scripts_dic/plot_conical_radius_residual.py
```

The stereo batch runs all four pairs with both affine and quadratic shape
functions using a 21 px subset and a 1 px step. To run one pair, set `CASE_TAG`,
`STEREO_PAIR`, and `SHAPE_FUNCTION` at the top of
`scripts_dic/dic_stereo_concical.py`, then run that script.

The mesh inputs go to `data/conicalfrustrum/CASE/`. Images, calibration files,
and DIC results go to `out/CASE/`. The radius plot and band statistics are in
`out/CASE/dic_radius_subset21_step1_affine_vs_quad/`.

For optional PyVista mesh and wrapped-texture previews, provide
`patterns/speckle_mono.bmp` and run the command below. The previews go to
`data/conicalfrustrum/vis/`.

```sh
python data/conicalfrustrum/analyse_conical_frustrum.py
```
