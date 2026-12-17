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
python scripts_render/render_faceon_finite_stars_3d.py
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
python scripts_render/render_symm_finite_stars_3d.py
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
python scripts_render/render_faceon_conical_frustum.py
python scripts_dic/dic_stereo_all_conical.py
python scripts_render/render_symm_conical_frustum.py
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

## Render dot-target calibration sequences

Generate the benchmark renders first. The calibration scripts reuse those
camera poses and optics for the face-on left, face-on right, and symmetric
stereo pairs.

```sh
python scripts_render/render_caltarg_faceon_finite_stars_3d.py
python scripts_render/render_caltarg_symm_finite_stars_3d.py
python scripts_render/render_caltarg_faceon_conical_frustum.py
python scripts_render/render_caltarg_symm_conical_frustum.py
```

The defaults produce 60 poses per camera using the Correlated Solutions inverted
dot target at 4 mm pitch. Frame 000 is the centred, zero-motion reference.
The sampled poses span the shared stereo field of view, including visits to
both horizontal edges. Set shared constants in `targets_cal/cal_target_setup.py`
or pass `--pitch-mm`, `--oversampling`, or `--poses` to a renderer. Target artwork
and its nominal dimensions are listed in `targets_cal/cal_targets.json`.

The renderers generate the Quad4 and texture automatically. To generate those
assets separately, run `python data/calplate/generate_cal_target_quad4.py` and
`python targets_cal/generate_cal_target_textures.py`. The texture converter uses
Poppler's `pdftoppm` for PDF pages and Inkscape to convert SVG artwork to PDF.
Calibration images, metric displacements, and target metadata are saved under
`out/fs3d_render_calibration_CALTAG_CASETAG/` for finite-star setups and
`out/cf3d_render_calibration_CALTAG_CASETAG/` for the frustum. Cases with
identical cameras share a calibration sequence. Each sequence's metadata lists
the matching benchmark acquisitions.
