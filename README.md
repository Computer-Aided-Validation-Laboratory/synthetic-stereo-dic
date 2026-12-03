# Synthetic Stereo DIC Challenge

Synthetic stereo DIC challenge analysis scripts

## Generate and render the finite-star benchmarks

From the repository root, create a Python 3.13 environment with `uv` and install
the pinned dependencies.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

Generate the finite-star datasets, then render them with Riley.

```sh
python data/finitestar/generate_finite_stars_3d.py
python scripts_render/render_finite_stars_3d.py
```

The generator writes each dataset to `data/finitestar/CASE/`. By default, the
renderer processes every generated case. Each stereo pairing has its own
directory under `out/CASE/`, such as `render_faceon_left/`. Camera 0 is the
face-on view and camera 1 is the partner named in the directory. Pass case tags
to select datasets, or use `--pair left` to render just one pairing.

Run the four face-on stereo pairings with
`python scripts_dic/dic_stereo_all_finite_star_3d.py`. For the symmetric pair,
run these commands.

```sh
python scripts_render/render_symmetric_finite_stars_3d.py
python scripts_dic/dic_stereo_symmetric_finite_star_3d.py
```

The symmetric cameras are each 10° off-axis. Their images and calibration files
go to `out/CASE/render_symmetric/` and are indexed as camera 0 and camera 1.
Each finite-star batch command
accepts one or more case tags and defaults to all cases available for that setup.

## Run the conical frustum benchmark

From the repository root with the same environment active, generate the default
200 × 256 Quad9 mesh, render the five camera views, run stereo DIC, and plot the
radius residuals.

```sh
python data/conicalfrustrum/generate_conical_frustrum.py
python scripts_render/render_conical_frustrum.py
python scripts_dic/dic_stereo_all_conical.py
python scripts_render/render_symmetric_conical_frustum.py
python scripts_dic/dic_stereo_symmetric_conical.py
python scripts_dic/plot_conical_radius_residual.py
```

The face-on stereo batch runs four pairings, and the symmetric script runs the
left–right pair. Both use affine and quadratic shape functions with a 21 px
subset and a 1 px step. To run one face-on pair, set `CASE_TAG`,
`STEREO_PAIR`, and `SHAPE_FUNCTION` at the top of
`scripts_dic/dic_stereo_concical.py`, then run that script.

The mesh inputs go to `data/conicalfrustrum/CASE/`. Each stereo render has its
own `render_faceon_*` or `render_symmetric` directory under `out/CASE/`. DIC
results go to the `dic_*` directories there. The radius plot and band statistics are in
`out/CASE/dic_radius_subset21_step1_affine_vs_quad/`.

For optional PyVista mesh and wrapped-texture previews, provide
`patterns/speckle_mono.bmp` and run the command below. The previews go to
`data/conicalfrustrum/vis/`.

```sh
python data/conicalfrustrum/analyse_conical_frustrum.py
```
