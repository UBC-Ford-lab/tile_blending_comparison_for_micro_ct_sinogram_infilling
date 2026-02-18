# Tile Blending Comparison for CT Sinogram Inpainting

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18519787.svg)](https://doi.org/10.5281/zenodo.18519787)

Companion repository for the tile blending analysis in DeepFill v2-based CT sinogram inpainting. Compares **Gaussian weighted averaging** vs **nearest-neighbor (priority selection)** blending strategies for merging overlapping infilled tiles.

The central question: does Gaussian blending's noise-averaging in overlap regions meaningfully affect reconstruction quality, or does priority selection (no averaging) preserve the model's true noise characteristics without penalty?


## Repository Structure

```
tile-blending-paper/
├── config.py                  # Central path configuration
├── requirements.txt           # Python dependencies
├── scripts/
│   ├── test_nearest_merge.py                   # Unit test: validates nearest blend has no averaging
│   ├── blending_domain_comparison.py           # SSIM/PSNR metrics (sinogram + reconstruction)
│   ├── deepfill_blending_NPS_comparison.py     # NPS, MTF, NEQ comparison figure
│   └── visualize_blending_comparison.py        # 8-figure visualization suite
├── data/                      # Input data (git-ignored, see "Data Preparation" below)
├── results/                   # Output figures and metrics
│   └── old_results/           # Pre-computed reference results
└── mupiu_net/                 # Git submodule: muPIU-Net (CT utilities, TileMerger, metrics)
```


## Full Reproduction Workflow

Reproducing the results requires two phases: (A) generating the input data via the muPIU-Net pipeline, and (B) running the analysis scripts in this repository.

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for DeepFill inference and FDK reconstruction)
- Raw CT scan data (VFF projection files with `scan.xml` geometry)

The mCTP 610 phantom scan data and trained model weights are publicly available on Zenodo:

**[https://zenodo.org/records/18519787](https://zenodo.org/records/18519787)** (DOI: [10.5281/zenodo.18519787](https://doi.org/10.5281/zenodo.18519787))

### Phase A: Generate Input Data (muPIU-Net Pipeline)

All data generation runs from the `mupiu_net/` submodule. The pipeline produces sinograms, infilled tiles, merged sinograms, and reconstructed volumes.

#### A.0 — Clone and Install

```bash
git clone --recursive <repo-url>
cd tile-blending-paper

# Initialize all nested submodules (DeepFillv2, metric_calculators, reconstruction, etc.)
git submodule update --init --recursive

# Install dependencies
pip install -r requirements.txt
```

#### A.1 — Create Sinogram Dataset

Extract sinograms from raw CT projections and create masks for the missing projections.

```bash
cd mupiu_net

python base_models/shared/utils/create_sinogram_dataset.py \
    --scan_folder /path/to/scans/Scan_1681 \
    --output_dir base_models/shared/sinogram_dataset
```

**Output:**
```
base_models/shared/sinogram_dataset/
├── sinograms_gt/          # Ground truth sinograms (uint16 PNG)
├── sinograms_lama/        # Masked sinograms (missing projections zeroed)
├── masks/                 # Binary inpainting masks
└── metadata.json          # Per-sinogram normalization parameters (critical for reconstruction)
```

#### A.2 — Create Tiled Dataset

Split sinograms into overlapping 256x256 tiles for DeepFill v2 inference.

```bash
python base_models/shared/utils/create_tiles.py \
    --input_dir base_models/shared/sinogram_dataset \
    --output_dir base_models/shared/sinogram_tiles \
    --tile_size 256 \
    --overlap 32
```

**Output:**
```
base_models/shared/sinogram_tiles/
├── sinograms_gt/          # 256x256 GT tiles
├── sinograms_masked/      # 256x256 masked tiles (model input)
├── masks/                 # 256x256 mask tiles
└── tiling_metadata.json   # Tile positions and overlap info (needed for merging)
```

#### A.3 — Run DeepFill v2 Inference

Inpaint the masked tiles. This step only needs to run **once** — the same infilled tiles are used for both blending strategies.

```bash
python base_models/models/deepfill/scripts/run_inference.py \
    --tiles_dir base_models/shared/sinogram_tiles \
    --output_dir base_models/models/deepfill/data/tiles_infilled \
    --checkpoint base_models/models/deepfill/DeepFillv2/pretrained/states_tf_celebahq.pth
```

**Output:**
```
base_models/models/deepfill/data/tiles_infilled/
├── sino_0000_tile_00.png    # Infilled 256x256 tiles (uint16 PNG)
├── sino_0000_tile_01.png
└── ...
```

#### A.4 — Merge Tiles (Run Twice: Gaussian + Nearest)

Merge infilled tiles back to full sinogram resolution. Run this step **twice** with different blend modes, saving to separate output directories.

**Gaussian blending:**
```bash
python base_models/models/deepfill/scripts/merge_tiles.py \
    --tiles_dir base_models/models/deepfill/data/tiles_infilled \
    --metadata_path base_models/shared/sinogram_tiles/tiling_metadata.json \
    --output_dir base_models/models/deepfill/data/sinograms_infilled_gaussian \
    --blend_mode gaussian \
    --gaussian_sigma 8.0
```

**Nearest (priority selection) blending:**
```bash
python base_models/models/deepfill/scripts/merge_tiles.py \
    --tiles_dir base_models/models/deepfill/data/tiles_infilled \
    --metadata_path base_models/shared/sinogram_tiles/tiling_metadata.json \
    --output_dir base_models/models/deepfill/data/sinograms_infilled_nearest \
    --blend_mode nearest
```

**Output** (one directory per blend mode):
```
base_models/models/deepfill/data/sinograms_infilled_gaussian/
└── sino_0000.png ... sino_XXXX.png    # Merged sinograms (uint16 PNG, normalized)

base_models/models/deepfill/data/sinograms_infilled_nearest/
└── sino_0000.png ... sino_XXXX.png
```

#### A.5 — Reconstruct Volumes (Run Twice: Gaussian + Nearest)

Run FDK reconstruction on each merged sinogram set. Run **twice**, once per blend mode.

**Gaussian reconstruction:**
```bash
python base_models/models/deepfill/scripts/reconstruct.py \
    --sinogram_dir base_models/models/deepfill/data/sinograms_infilled_gaussian \
    --output_dir base_models/models/deepfill/results/reconstructed_volume_gaussian \
    --scan_folder /path/to/scans/Scan_1681 \
    --metadata_path base_models/shared/sinogram_dataset/metadata.json \
    --tiling_metadata_path base_models/shared/sinogram_tiles/tiling_metadata.json
```

**Nearest reconstruction:**
```bash
python base_models/models/deepfill/scripts/reconstruct.py \
    --sinogram_dir base_models/models/deepfill/data/sinograms_infilled_nearest \
    --output_dir base_models/models/deepfill/results/reconstructed_volume_nearest \
    --scan_folder /path/to/scans/Scan_1681 \
    --metadata_path base_models/shared/sinogram_dataset/metadata.json \
    --tiling_metadata_path base_models/shared/sinogram_tiles/tiling_metadata.json
```

**Output** (one VFF per blend mode):
```
base_models/models/deepfill/results/reconstructed_volume_gaussian.vff
base_models/models/deepfill/results/reconstructed_volume_nearest.vff
```

#### A.6 — Ground Truth Reconstruction

Reconstruct from the original (complete) scan projections to produce the ground truth reference volume.

```bash
python -m reconstruction.run_recon_on_vff_file /path/to/scans/Scan_1681
```

**Output:**
```
/path/to/scans/Scan_1681_recon.vff    # GT FDK reconstruction (calibrated HU)
```

Return to the repository root before proceeding:
```bash
cd ..
```

### Phase B: Link Data and Run Analysis

#### B.1 — Populate `data/` Directory

Create symlinks (or copy files) from the muPIU-Net outputs into this repository's `data/` directory. Adjust paths below to match your system.

```bash
MUPIU=mupiu_net
DEEPFILL=$MUPIU/base_models/models/deepfill
SHARED=$MUPIU/base_models/shared
SCAN_DIR=/path/to/scans

# Sinograms
ln -sf $(realpath $SHARED/sinogram_dataset/sinograms_gt) data/sinograms_gt
ln -sf $(realpath $DEEPFILL/data/sinograms_infilled_gaussian) data/sinograms_infilled_gaussian
ln -sf $(realpath $DEEPFILL/data/sinograms_infilled_nearest) data/sinograms_infilled_nearest

# Reconstructed volumes
ln -sf $(realpath $DEEPFILL/results/reconstructed_volume_gaussian.vff) data/reconstructed_volume_gaussian.vff
ln -sf $(realpath $DEEPFILL/results/reconstructed_volume_nearest.vff) data/reconstructed_volume_nearest.vff
ln -sf $(realpath $SCAN_DIR/Scan_1681_recon.vff) data/reconstructed_volume_gt.vff

# Tiles (for visualization script)
mkdir -p data/sinogram_tiles
ln -sf $(realpath $SHARED/sinogram_tiles/sinograms_gt) data/sinogram_tiles/sinograms_gt
ln -sf $(realpath $DEEPFILL/data/tiles_infilled) data/sinogram_tiles/tiles_infilled
```

Verify all symlinks resolve:
```bash
for f in data/sinograms_gt data/sinograms_infilled_gaussian data/sinograms_infilled_nearest \
         data/reconstructed_volume_gt.vff data/reconstructed_volume_gaussian.vff \
         data/reconstructed_volume_nearest.vff \
         data/sinogram_tiles/sinograms_gt data/sinogram_tiles/tiles_infilled; do
    if [ -e "$f" ]; then echo "OK: $f"; else echo "BROKEN: $f"; fi
done
```

Alternatively, override the data root without symlinks:
```bash
export BLENDING_DATA_ROOT=/path/to/your/data
```

#### B.2 — Run Unit Test (No Data Required)

```bash
python scripts/test_nearest_merge.py
```

Validates that the `nearest` blend mode in `TileMerger` performs no pixel averaging in overlap regions.

#### B.3 — Compute SSIM/PSNR Metrics

```bash
python scripts/blending_domain_comparison.py
```

**Requires:** sinogram directories + reconstruction VFF files (all 6 data paths).

**Produces:**
| Output | Description |
|--------|-------------|
| `results/blending_comparison_metrics.txt` | Summary statistics: mean, std, SEM, range |
| `results/blending_comparison_metrics.npz` | Raw per-slice metric arrays for further analysis |

Computes SSIM and PSNR comparing each blending method against ground truth in both sinogram domain (~2296 slices) and reconstruction domain (~1500 slices, filtered to PSNR < 26 dB).

#### B.4 — Generate NPS/MTF/NEQ Figure

```bash
python scripts/deepfill_blending_NPS_comparison.py
```

**Requires:** `reconstructed_volume_nearest.vff` and `reconstructed_volume_gaussian.vff`.

**Produces:**
| Output | Description |
|--------|-------------|
| `results/deepfill_blending_NPS_MTF_NEQ_comparison.png` | 2x2 comparison figure (300 DPI) |
| `results/deepfill_blending_NPS_MTF_NEQ_comparison.pdf` | Vector version |

Computes Noise Power Spectrum, Modulation Transfer Function, and Noise Equivalent Quanta from homogeneous and edge regions of the reconstructed volumes.

#### B.5 — Generate Visualization Suite (8 Figures)

```bash
python scripts/visualize_blending_comparison.py
```

**Requires:** tile directories (`sinogram_tiles/sinograms_gt/` and `sinogram_tiles/tiles_infilled/`).

**Produces** (all saved to `results/`, both PNG at 300 DPI and PDF):

| Output | Description |
|--------|-------------|
| `blending_comparison` | Main publication figure: tiles, weights, merged results, residual |
| `blending_comparison_paper` | Paper-optimized horizontal layout |
| `blending_comparison_variance_analysis` | Noise variance analysis in overlap region |
| `blending_comparison_variance_ratio` | Per-tile variance ratio with Gaussian mixing contribution |
| `blending_comparison_variance_verification` | Predicted vs observed blended variance (GT validation) |
| `blending_comparison_3d_evolution` | 3D surface: weight, variance, and FFT evolution across sigma |
| `blending_comparison_frequency_analysis` | Horizontal FFT residual in overlap region |
| `blending_comparison_summary_comparison` | Gaussian sigma=8 vs sigma=16 vs priority selection |

Steps B.3, B.4, and B.5 are independent and can run in parallel.


## Data Requirements Summary

| Data Path | Source | Used By |
|-----------|--------|---------|
| `data/sinograms_gt/` | Step A.1 | `blending_domain_comparison.py` |
| `data/sinograms_infilled_gaussian/` | Step A.4 (gaussian) | `blending_domain_comparison.py` |
| `data/sinograms_infilled_nearest/` | Step A.4 (nearest) | `blending_domain_comparison.py` |
| `data/reconstructed_volume_gt.vff` | Step A.6 | `blending_domain_comparison.py` |
| `data/reconstructed_volume_gaussian.vff` | Step A.5 (gaussian) | `blending_domain_comparison.py`, `deepfill_blending_NPS_comparison.py` |
| `data/reconstructed_volume_nearest.vff` | Step A.5 (nearest) | `blending_domain_comparison.py`, `deepfill_blending_NPS_comparison.py` |
| `data/sinogram_tiles/sinograms_gt/` | Step A.2 | `visualize_blending_comparison.py` |
| `data/sinogram_tiles/tiles_infilled/` | Step A.3 | `visualize_blending_comparison.py` |


## Configuration

All paths are defined in `config.py` and default to `data/` within this repository. Override the data root:

```bash
# Via environment variable
export BLENDING_DATA_ROOT=/path/to/your/data

# Or via command-line arguments (per-script)
python scripts/blending_domain_comparison.py \
    --gt_sinogram_folder /path/to/sinograms_gt \
    --gaussian_sinogram_folder /path/to/sinograms_infilled_gaussian \
    ...
```


## Pre-computed Results

Reference outputs from a previous run are stored in `results/old_results/` for comparison. These allow reviewing the expected figures without regenerating the data.


## Dependencies

- [muPIU-Net](https://github.com/UBC-Ford-lab/muPIU-Net-microCT-sinogram-infilling-network) (git submodule) — provides `ct_core` (VFF I/O), `metric_calculators` (NPS, MTF, NEQ), `TileMerger`, and the reconstruction pipeline
- PyTorch, torchmetrics, NumPy, SciPy, matplotlib, Pillow — see `requirements.txt`
