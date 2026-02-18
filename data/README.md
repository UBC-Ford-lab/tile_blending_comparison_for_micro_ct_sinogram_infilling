# Data Directory

This directory is git-ignored. You must provide the following data files to run the analysis scripts.

See the main [README.md](../README.md) for the full workflow (Phase A) that generates all required data from raw CT projections.

## Required Data Structure

```
data/
├── sinograms_gt/                      # Ground truth sinogram PNGs (~2296 files)
│   ├── sino_0000.png                  #   Source: create_sinogram_dataset.py
│   ├── sino_0001.png
│   └── ...
├── sinograms_infilled_gaussian/       # Gaussian-blended merged sinograms
│   ├── sino_0000.png                  #   Source: merge_tiles.py --blend_mode gaussian
│   └── ...
├── sinograms_infilled_nearest/        # Nearest-blended merged sinograms
│   ├── sino_0000.png                  #   Source: merge_tiles.py --blend_mode nearest
│   └── ...
├── reconstructed_volume_gt.vff        # GT FDK reconstruction
│                                      #   Source: reconstruction.run_recon_on_vff_file on original scan
├── reconstructed_volume_gaussian.vff  # Reconstruction from Gaussian-blended sinograms
│                                      #   Source: reconstruct.py on sinograms_infilled_gaussian/
├── reconstructed_volume_nearest.vff   # Reconstruction from Nearest-blended sinograms
│                                      #   Source: reconstruct.py on sinograms_infilled_nearest/
└── sinogram_tiles/                    # For visualization script only
    ├── sinograms_gt/                  # GT tiles (256x256 PNGs)
    │   ├── sino_0000_tile_00.png      #   Source: create_tiles.py
    │   └── ...
    └── tiles_infilled/                # DeepFill v2 infilled tiles (256x256 PNGs)
        ├── sino_0000_tile_00.png      #   Source: run_inference.py
        └── ...
```

## Populating This Directory

The recommended approach is to symlink from the muPIU-Net pipeline outputs:

```bash
MUPIU=../mupiu_net
DEEPFILL=$MUPIU/base_models/models/deepfill
SHARED=$MUPIU/base_models/shared
SCAN_DIR=/path/to/scans

# Sinograms
ln -sf $(realpath $SHARED/sinogram_dataset/sinograms_gt) sinograms_gt
ln -sf $(realpath $DEEPFILL/data/sinograms_infilled_gaussian) sinograms_infilled_gaussian
ln -sf $(realpath $DEEPFILL/data/sinograms_infilled_nearest) sinograms_infilled_nearest

# Reconstructions
ln -sf $(realpath $DEEPFILL/results/reconstructed_volume_gaussian.vff) reconstructed_volume_gaussian.vff
ln -sf $(realpath $DEEPFILL/results/reconstructed_volume_nearest.vff) reconstructed_volume_nearest.vff
ln -sf $(realpath $SCAN_DIR/Scan_1681_recon.vff) reconstructed_volume_gt.vff

# Tiles
mkdir -p sinogram_tiles
ln -sf $(realpath $SHARED/sinogram_tiles/sinograms_gt) sinogram_tiles/sinograms_gt
ln -sf $(realpath $DEEPFILL/data/tiles_infilled) sinogram_tiles/tiles_infilled
```

Alternatively, set the `BLENDING_DATA_ROOT` environment variable to point to a directory with this structure elsewhere on your filesystem.

## Which Scripts Need Which Data

| Script | Sinograms | Reconstructions | Tiles |
|--------|-----------|-----------------|-------|
| `blending_domain_comparison.py` | All 3 dirs | All 3 VFF files | -- |
| `deepfill_blending_NPS_comparison.py` | -- | gaussian + nearest VFF | -- |
| `visualize_blending_comparison.py` | -- | -- | Both tile dirs |
| `test_nearest_merge.py` | -- | -- | -- |
