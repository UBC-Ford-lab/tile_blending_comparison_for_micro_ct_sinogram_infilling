"""
Central configuration for the tile-blending-paper repository.

This module:
1. Adds mupiu_net/ to sys.path so ct_core, metric_calculators, reconstruction are importable
2. Adds mupiu_net/base_models/models/deepfill/scripts/ to sys.path so merge_tiles.TileMerger is importable
3. Defines all data paths as constants (overridable via BLENDING_DATA_ROOT env var)
"""

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository root (directory containing this file)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# sys.path setup — makes submodule packages importable
# ---------------------------------------------------------------------------
_mupiu_root = str(REPO_ROOT / "mupiu_net")
_deepfill_scripts = str(REPO_ROOT / "mupiu_net" / "base_models" / "models" / "deepfill" / "scripts")

if _mupiu_root not in sys.path:
    sys.path.insert(0, _mupiu_root)
if _deepfill_scripts not in sys.path:
    sys.path.insert(0, _deepfill_scripts)

# ---------------------------------------------------------------------------
# Data paths — override the root via BLENDING_DATA_ROOT env var
# ---------------------------------------------------------------------------
DATA_ROOT = Path(os.environ.get("BLENDING_DATA_ROOT", REPO_ROOT / "data"))

# Sinogram directories (PNG files)
GT_SINOGRAM_DIR = DATA_ROOT / "sinograms_gt"
GAUSSIAN_SINOGRAM_DIR = DATA_ROOT / "sinograms_infilled_gaussian"
NEAREST_SINOGRAM_DIR = DATA_ROOT / "sinograms_infilled_nearest"

# Reconstruction VFF files
GT_RECON_FILE = DATA_ROOT / "reconstructed_volume_gt.vff"
GAUSSIAN_RECON_FILE = DATA_ROOT / "reconstructed_volume_gaussian.vff"
NEAREST_RECON_FILE = DATA_ROOT / "reconstructed_volume_nearest.vff"

# Tile directories (for visualization script)
GT_TILES_DIR = DATA_ROOT / "sinogram_tiles" / "sinograms_gt"
INFILLED_TILES_DIR = DATA_ROOT / "sinogram_tiles" / "tiles_infilled"

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results"
