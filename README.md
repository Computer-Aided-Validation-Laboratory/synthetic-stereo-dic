# Synthetic Stereo DIC Challenge

Synthetic stereo DIC benchmark generators and Riley rendering scripts.

## Setup

From the repository root, create a Python 3.13 environment with `uv` and install
the pinned dependencies:

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

- All render scripts default to 8 threads (`--threads 8`).
- Calibration target renderers automatically generate Quad4 plate meshes under
  `data/calplate/<case>_caltarg_<maker>/` and rasterized textures under
  `targets_cal/generated/` (requires Poppler's `pdftoppm` for PDF artwork, and
  Inkscape for SVG artwork).
- Shared calibration target parameters live in `targets_cal/cal_target_setup.py`
  and `targets_cal/cal_targets.json`.
- `faceon` refers to the face-on (`cam0`) + 20° left (`cam1`) stereo pair;
  `symm` refers to the symmetric ±10° stereo pair.

## Star

Structured Quad9 finite-star chirp (`4000 × 500` ROI, `λ = 10..300 px`),
centred in a `4000 × 3001` (`3.45 µm`, `50 mm`) camera so row `1500` lies on
peak displacement (`y = 0`), `λ = 10 px` on column `0`, and `λ = 300 px` on
column `3999`. Uses `4.0 px` procedural disk speckles and a Gaussian PSF
(`σ = 0.5 px`).

By default `CASE_TAGS = ("inphase",)` in `scripts_render/render_star_faceon.py`
selects which pattern(s) to render.

```sh
python data/finitestar/generate_finite_stars_3d.py
python scripts_render/render_star_faceon.py
python scripts_render/render_star_symm.py
python scripts_render/render_star_caltarg_faceon.py
python scripts_render/render_star_caltarg_symm.py
```

Outputs under `out/star/`:
- `inphase_faceon/`, `inphase_symm/` — 8-bit TIFFs, stereo calibration CSVs,
  `acquisition.json`, and full benchmark `metadata.json`.
- `caltarg_corrsol_faceon/`, `caltarg_corrsol_symm/` — 60 Latin-hypercube poses
  of the Correlated Solutions inverted `14 × 10` target at `20 mm` pitch.

## Cone

Curved `200 × 256` Quad9 conical frustum (`R = 5..500 px`, `L = 4000 px`),
centred in the `4000 × 3001` (`3.45 µm`, `50 mm`) camera with row `1500` on the
cone axis and exact end-hoop radii (`5` and `500 px`) at columns `0` and `3999`.
Uses `4.0 px` procedural disk speckles and a Gaussian PSF (`σ = 0.5 px`).

```sh
python data/conicalfrustrum/generate_conical_frustrum.py
python scripts_render/render_cone_faceon.py
python scripts_render/render_cone_symm.py
python scripts_render/render_cone_caltarg_faceon.py
python scripts_render/render_cone_caltarg_symm.py
```

Outputs under `out/cone/`:
- `faceon/` — 8-bit TIFFs, stereo calibration CSVs, `face_on_hoop_radius.npz`,
  `face_on_centreline_hoops.csv`, `acquisition.json`, and `metadata.json`.
- `symm/` — 8-bit TIFFs, stereo calibration CSVs, `acquisition.json`, and
  `metadata.json`.
- `caltarg_corrsol_faceon/`, `caltarg_corrsol_symm/` — 60 Latin-hypercube poses
  at `20 mm` pitch.

## Bespoke

Bespoke O1 tensile specimen from an implicit quasistatic Sierra/SM Adagio FE
surface mesh (`quad4`, `9,045` nodes), downsampled 10× to 71 frames in
`data/fe_bespoke/O1_synthetic_surf_ds10.npz` (`coords`, `connect`,
`disp_{x,y,z}`, `time`, `load`, `extension`).

Uses a `2464 × 2056` (5 MPx, `3.45 µm`, `50 mm`) `faceon` stereo pair framed so
the final deformed specimen touches the top and bottom frame edges
(`FOV_SCALE = 1.0`), with `4.0 px` procedural disk speckles and a Gaussian PSF
(`σ = 0.5 px`). Displacement renders use the same face-on camera with no PSF.

```sh
# Optional: regenerate .npz from the local Sierra Exodus file
python data/fe_bespoke/export_surf_npz.py

python scripts_render/render_bespoke_speckle.py
python scripts_render/render_bespoke_disp.py
python scripts_render/render_bespoke_caltarg.py
```

Outputs under `out/bespoke/`:
- `speckle/` — 71 frames × 2 cameras (8-bit TIFFs), OpenGL/OpenCV stereo CSVs,
  and `metadata.json`.
- `disp/` — single face-on camera raw `float64` CSVs (`field{0,1,2}` =
  `disp_{x,y,z}`), per-component globally scaled 8-bit TIFFs, `cam0_opencv.csv`,
  and `metadata.json`.
- `caltarg_corrsol_faceon/` — 100 Latin-hypercube poses at `8 mm` pitch.
