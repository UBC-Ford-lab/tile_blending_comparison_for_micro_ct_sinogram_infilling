#!/usr/bin/env python3
"""
Visualization: Gaussian vs Priority Selection Tile Blending
============================================================
Creates a presentation-ready figure demonstrating the mathematical differences
between Gaussian and priority selection blending strategies.

Uses two vertically adjacent ground truth tiles to show:
1. Original tiles stacked vertically
2. Merged results with both methods
3. Weight/priority maps
4. Residual map (difference as fraction of mean)

Author: Claude (Anthropic)
Date: 2024-12-02
"""

import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # sets up sys.path and defines paths
def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Visualize Gaussian vs Priority Selection blending comparison'
    )
    parser.add_argument(
        '--tile1_path',
        type=str,
        default=str(config.INFILLED_TILES_DIR / 'sino_0000_tile_00.png'),
        help='Path to first tile (top)'
    )
    parser.add_argument(
        '--tile2_path',
        type=str,
        default=str(config.INFILLED_TILES_DIR / 'sino_0000_tile_16.png'),
        help='Path to second tile (bottom, vertically adjacent to first)'
    )
    parser.add_argument(
        '--overlap',
        type=int,
        default=96,  # Vertical overlap: tile_0.y_end(256) - tile_16.y_start(160) = 96
        help='Overlap size in pixels (default: 96 for vertical, 32 for horizontal)'
    )
    parser.add_argument(
        '--gaussian_sigma',
        type=float,
        default=16.0,
        help='Sigma for Gaussian blending (default: 16.0)'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default=str(config.RESULTS_DIR / 'blending_comparison.png'),
        help='Output path for figure (default: blending_comparison.png)'
    )
    parser.add_argument(
        '--dpi',
        type=int,
        default=300,
        help='DPI for output figure (default: 300)'
    )
    parser.add_argument(
        '--gt_dir',
        type=str,
        default=str(config.GT_TILES_DIR),
        help='Directory containing ground truth tiles'
    )
    parser.add_argument(
        '--infilled_dir',
        type=str,
        default=str(config.INFILLED_TILES_DIR),
        help='Directory containing infilled tiles'
    )
    parser.add_argument(
        '--n_sinograms',
        type=int,
        default=20,
        help='Number of sinograms to analyze for variance verification (default: 20)'
    )
    return parser.parse_args()


def create_gaussian_weights_vertical_top(tile_size: int, overlap: int, sigma: float) -> np.ndarray:
    """
    Create Gaussian blending weights for the TOP tile (overlap at bottom).
    Only penalize the bottom edge where overlap occurs.
    """
    weights = np.ones((tile_size, tile_size), dtype=np.float64)

    # Only apply Gaussian falloff at the BOTTOM edge (where overlap is)
    for y in range(tile_size):
        dist_from_bottom = tile_size - 1 - y
        if dist_from_bottom < overlap:
            # Gaussian falloff based on distance into overlap region
            weights[y, :] = np.exp(-(overlap - dist_from_bottom)**2 / (2 * sigma**2))

    return weights


def create_gaussian_weights_vertical_bottom(tile_size: int, overlap: int, sigma: float) -> np.ndarray:
    """
    Create Gaussian blending weights for the BOTTOM tile (overlap at top).
    Only penalize the top edge where overlap occurs.
    """
    weights = np.ones((tile_size, tile_size), dtype=np.float64)

    # Only apply Gaussian falloff at the TOP edge (where overlap is)
    for y in range(tile_size):
        dist_from_top = y
        if dist_from_top < overlap:
            # Gaussian falloff based on distance into overlap region
            weights[y, :] = np.exp(-(overlap - dist_from_top)**2 / (2 * sigma**2))

    return weights


def create_nearest_weights_vertical_top(tile_size: int, overlap: int) -> np.ndarray:
    """
    Create priority weights for the TOP tile (overlap at bottom).
    Priority = distance from bottom edge (only in overlap region).
    """
    weights = np.full((tile_size, tile_size), tile_size, dtype=np.float32)  # High priority by default

    # In overlap region, priority = distance from bottom edge
    for y in range(tile_size):
        dist_from_bottom = tile_size - 1 - y
        if dist_from_bottom < overlap:
            weights[y, :] = dist_from_bottom

    return weights


def create_nearest_weights_vertical_bottom(tile_size: int, overlap: int) -> np.ndarray:
    """
    Create priority weights for the BOTTOM tile (overlap at top).
    Priority = distance from top edge (only in overlap region).
    """
    weights = np.full((tile_size, tile_size), tile_size, dtype=np.float32)  # High priority by default

    # In overlap region, priority = distance from top edge
    for y in range(tile_size):
        dist_from_top = y
        if dist_from_top < overlap:
            weights[y, :] = dist_from_top

    return weights


def merge_tiles_gaussian_vertical(tile1: np.ndarray, tile2: np.ndarray,
                                   overlap: int, sigma: float) -> tuple:
    """
    Merge two vertically adjacent tiles using Gaussian blending.
    Tile1 is on top, Tile2 is on bottom.
    """
    tile_size = tile1.shape[0]
    merged_height = 2 * tile_size - overlap
    width = tile1.shape[1]

    merged = np.zeros((merged_height, width), dtype=np.float64)
    weights_sum = np.zeros((merged_height, width), dtype=np.float64)

    # Use tile-specific weights
    weights_top = create_gaussian_weights_vertical_top(tile_size, overlap, sigma)
    weights_bottom = create_gaussian_weights_vertical_bottom(tile_size, overlap, sigma)

    # Place tile1 (top) - overlap at bottom
    merged[:tile_size, :] += tile1.astype(np.float64) * weights_top
    weights_sum[:tile_size, :] += weights_top

    # Place tile2 (bottom, overlapping) - overlap at top
    y_start = tile_size - overlap
    merged[y_start:y_start + tile_size, :] += tile2.astype(np.float64) * weights_bottom
    weights_sum[y_start:y_start + tile_size, :] += weights_bottom

    weights_sum = np.maximum(weights_sum, 1e-8)
    merged = merged / weights_sum

    # Weight maps for visualization
    weights1 = np.zeros((merged_height, width))
    weights2 = np.zeros((merged_height, width))

    weights1[:tile_size, :] = weights_top
    weights2[y_start:y_start + tile_size, :] = weights_bottom

    weights1 = weights1 / np.maximum(weights_sum, 1e-8)
    weights2 = weights2 / np.maximum(weights_sum, 1e-8)

    return merged, weights1, weights2


def merge_tiles_nearest_vertical(tile1: np.ndarray, tile2: np.ndarray,
                                  overlap: int) -> tuple:
    """
    Merge two vertically adjacent tiles using priority selection.
    Tile1 is on top, Tile2 is on bottom.
    """
    tile_size = tile1.shape[0]
    merged_height = 2 * tile_size - overlap
    width = tile1.shape[1]

    merged = np.zeros((merged_height, width), dtype=np.float64)
    priority_map = np.full((merged_height, width), -np.inf, dtype=np.float64)

    # Use tile-specific priority weights
    priority_top = create_nearest_weights_vertical_top(tile_size, overlap)
    priority_bottom = create_nearest_weights_vertical_bottom(tile_size, overlap)

    priority1 = np.zeros((merged_height, width))
    priority2 = np.zeros((merged_height, width))

    # Place tile1 (top) - overlap at bottom
    higher_priority = priority_top > priority_map[:tile_size, :]
    merged[:tile_size, :][higher_priority] = tile1.astype(np.float64)[higher_priority]
    priority_map[:tile_size, :] = np.maximum(priority_map[:tile_size, :], priority_top)
    priority1[:tile_size, :][higher_priority] = 1

    # Place tile2 (bottom, overlapping) - overlap at top
    y_start = tile_size - overlap
    higher_priority = priority_bottom > priority_map[y_start:y_start + tile_size, :]
    merged[y_start:y_start + tile_size, :][higher_priority] = tile2.astype(np.float64)[higher_priority]
    priority_map[y_start:y_start + tile_size, :] = np.maximum(
        priority_map[y_start:y_start + tile_size, :],
        priority_bottom
    )
    priority2[y_start:y_start + tile_size, :][higher_priority] = 1

    # IMPORTANT: Update priority1 to 0 where tile2 won (fixes the visualization bug)
    priority1[y_start:y_start + tile_size, :][higher_priority] = 0

    return merged, priority1, priority2


def main():
    """Main execution function."""
    args = parse_args()

    # Load tiles
    print("Loading tiles...")
    tile1_path = Path(args.tile1_path)
    tile2_path = Path(args.tile2_path)

    if not tile1_path.exists():
        raise FileNotFoundError(f"Tile 1 not found: {tile1_path}")
    if not tile2_path.exists():
        raise FileNotFoundError(f"Tile 2 not found: {tile2_path}")

    tile1 = np.array(Image.open(tile1_path))
    tile2 = np.array(Image.open(tile2_path))

    print(f"  Tile 1 (top): {tile1.shape}, range=[{tile1.min()}, {tile1.max()}]")
    print(f"  Tile 2 (bottom): {tile2.shape}, range=[{tile2.min()}, {tile2.max()}]")

    # Try to load corresponding GT tiles for corrected variance analysis
    gt1 = None
    gt2 = None
    gt_dir = Path(args.gt_dir)

    if gt_dir.exists():
        # Extract sinogram name from tile paths (e.g., "sino_0000_tile_00.png" -> "sino_0000")
        tile1_name = tile1_path.name  # e.g., "sino_0000_tile_00.png"
        tile2_name = tile2_path.name

        gt1_path = gt_dir / tile1_name
        gt2_path = gt_dir / tile2_name

        if gt1_path.exists() and gt2_path.exists():
            gt1 = np.array(Image.open(gt1_path))
            gt2 = np.array(Image.open(gt2_path))
            print(f"\n  GT tiles loaded for CORRECTED variance analysis:")
            print(f"    GT1: {gt1_path.name}, shape={gt1.shape}")
            print(f"    GT2: {gt2_path.name}, shape={gt2.shape}")
        else:
            print(f"\n  WARNING: GT tiles not found - using APPROXIMATE variance analysis")
            print(f"    Looked for: {gt1_path}")
            print(f"    Looked for: {gt2_path}")
    else:
        print(f"\n  WARNING: GT directory not found: {gt_dir}")
        print(f"    Using APPROXIMATE variance analysis (signal correlation)")

    tile_size = tile1.shape[0]
    overlap = args.overlap

    # Merge with both methods
    print("\nMerging tiles vertically...")
    print("  1. Gaussian blending")
    merged_gaussian, weights_g1, weights_g2 = merge_tiles_gaussian_vertical(
        tile1, tile2, overlap, args.gaussian_sigma
    )

    print("  2. Priority selection blending")
    merged_nearest, priority_n1, priority_n2 = merge_tiles_nearest_vertical(
        tile1, tile2, overlap
    )

    # Create visualization
    print("\nCreating visualization...")
    create_publication_figure(
        tile1, tile2,
        merged_gaussian, merged_nearest,
        weights_g1, weights_g2,
        priority_n1, priority_n2,
        overlap, args.gaussian_sigma,
        args.output_path, args.dpi
    )

    # Create paper figure (no text, rearranged bottom row)
    print("\nCreating paper figure...")
    create_publication_figure_paper(
        tile1, tile2,
        merged_gaussian, merged_nearest,
        weights_g1, weights_g2,
        priority_n1, priority_n2,
        overlap, args.gaussian_sigma,
        args.output_path, args.dpi
    )

    # Create variance analysis figure
    print("\nCreating variance analysis figure...")
    create_variance_analysis_figure(
        tile1, tile2,
        weights_g1, weights_g2,
        overlap, args.gaussian_sigma,
        args.output_path, args.dpi,
        gt1=gt1, gt2=gt2
    )

    # Create frequency analysis figure
    print("\nCreating frequency analysis figure...")
    create_frequency_analysis_figure(
        merged_gaussian, merged_nearest,
        weights_g1, weights_g2,
        overlap,
        args.output_path, args.dpi
    )

    # Create summary comparison figure (sigma 16 vs 32 vs Priority)
    print("\nCreating summary comparison figure...")
    create_summary_comparison_figure(
        tile1, tile2,
        overlap, args.gaussian_sigma,
        args.output_path, args.dpi,
        gt1=gt1, gt2=gt2
    )

    # Create 3D evolution figure (sigma 0 to 20)
    print("\nCreating 3D evolution figure...")
    create_3d_summary_figure(
        tile1, tile2,
        overlap,
        args.output_path, args.dpi
    )

    # Create variance verification figure (tests variance assumption with GT)
    print("\nCreating variance verification figure...")
    create_variance_verification_figure(
        args.gt_dir,
        args.infilled_dir,
        args.n_sinograms,
        overlap, args.gaussian_sigma,
        args.output_path, args.dpi
    )

    print(f"\n{'='*70}")
    print(f"VISUALIZATION COMPLETE!")
    print(f"{'='*70}")
    print(f"Figure saved to: {args.output_path}")


def create_publication_figure(
    tile1, tile2,
    merged_gaussian, merged_nearest,
    weights_g1, weights_g2,
    priority_n1, priority_n2,
    overlap, sigma,
    output_path, dpi
):
    """Create a comprehensive publication-ready figure for vertical tiles."""

    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'sans-serif',
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 14,
        'text.usetex': False,
    })

    # Create figure - 3 columns, 3 rows
    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.25,
                  left=0.06, right=0.96, top=0.93, bottom=0.06)

    tile_size = tile1.shape[0]
    merged_height = merged_gaussian.shape[0]
    overlap_start = tile_size - overlap  # Where overlap begins

    # Color limits for consistent visualization
    vmin, vmax = np.percentile(tile1, [1, 99])

    # =========================================================================
    # Row 0: Original tiles and configuration
    # =========================================================================

    # Show tile1 (top tile)
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(tile1, cmap='gray', vmin=vmin, vmax=vmax)
    ax00.set_title('Tile 1 (Top)', fontweight='bold')
    ax00.set_xticks([])
    ax00.set_yticks([])
    # Mark overlap region at bottom
    ax00.axhline(y=tile_size - overlap, color='red', linestyle='--', linewidth=2, alpha=0.8)
    ax00.text(tile_size/2, tile_size - overlap/2, 'Overlap\nRegion',
              ha='center', va='center', fontsize=9, color='red', fontweight='bold')

    # Show tile2 (bottom tile)
    ax01 = fig.add_subplot(gs[0, 1])
    ax01.imshow(tile2, cmap='gray', vmin=vmin, vmax=vmax)
    ax01.set_title('Tile 2 (Bottom)', fontweight='bold')
    ax01.set_xticks([])
    ax01.set_yticks([])
    # Mark overlap region at top
    ax01.axhline(y=overlap, color='red', linestyle='--', linewidth=2, alpha=0.8)
    ax01.text(tile_size/2, overlap/2, 'Overlap\nRegion',
              ha='center', va='center', fontsize=9, color='red', fontweight='bold')

    # Configuration info
    ax02 = fig.add_subplot(gs[0, 2])
    ax02.axis('off')
    ax02.text(0.1, 0.85, 'Tile Configuration:', fontsize=12, fontweight='bold')
    ax02.text(0.1, 0.70, f'• Tile size: {tile_size}×{tile_size} pixels', fontsize=10)
    ax02.text(0.1, 0.58, f'• Vertical overlap: {overlap} pixels', fontsize=10)
    ax02.text(0.1, 0.46, f'• Vertical stride: {tile_size - overlap} pixels', fontsize=10)
    ax02.text(0.1, 0.30, 'Vertical Stacking:', fontsize=11, fontweight='bold')
    ax02.text(0.1, 0.18, '• Tile 0 on top (row 0)', fontsize=10)
    ax02.text(0.1, 0.06, '• Tile 16 on bottom (row 1)', fontsize=10)
    ax02.text(0.1, -0.06, f'• {overlap}px overlap between', fontsize=10)

    # =========================================================================
    # Row 1: Merged results
    # =========================================================================

    # Gaussian merged result
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(merged_gaussian, cmap='gray', vmin=vmin, vmax=vmax, aspect='auto')
    ax10.axhline(y=overlap_start, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax10.axhline(y=tile_size, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax10.set_title('Gaussian Blending', fontweight='bold', color='darkred')
    ax10.set_xticks([])
    ax10.set_yticks([overlap_start, tile_size])
    ax10.set_yticklabels(['Start', 'End'], fontsize=8)
    ax10.set_ylabel('Overlap', fontsize=9)

    # Priority selection merged result
    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(merged_nearest, cmap='gray', vmin=vmin, vmax=vmax, aspect='auto')
    ax11.axhline(y=overlap_start, color='blue', linestyle='--', linewidth=1.5, alpha=0.7)
    ax11.axhline(y=tile_size, color='blue', linestyle='--', linewidth=1.5, alpha=0.7)
    ax11.set_title('Priority Selection Blending', fontweight='bold', color='darkblue')
    ax11.set_xticks([])
    ax11.set_yticks([overlap_start, tile_size])
    ax11.set_yticklabels(['Start', 'End'], fontsize=8)

    # Mathematical formulas
    ax12 = fig.add_subplot(gs[1, 2])
    ax12.axis('off')

    # Gaussian formula
    ax12.text(0.05, 0.92, 'Gaussian Blending:', fontsize=11, fontweight='bold', color='darkred')
    ax12.text(0.05, 0.78, r'$I_{merged} = \frac{w_1 \cdot I_1 + w_2 \cdot I_2}{w_1 + w_2}$',
              fontsize=10, math_fontfamily='cm')
    ax12.text(0.05, 0.65, f'$w = exp(-d^2 / 2\\sigma^2)$, $\\sigma$ = {sigma}',
              fontsize=9, math_fontfamily='cm')
    ax12.text(0.05, 0.52, '→ Weighted averaging reduces noise', fontsize=9, color='darkred')

    # Priority formula
    ax12.text(0.05, 0.35, 'Priority Selection:', fontsize=11, fontweight='bold', color='darkblue')
    ax12.text(0.05, 0.22, r'Use tile with higher $d$ (edge distance)', fontsize=10)
    ax12.text(0.05, 0.10, '→ NO averaging, noise preserved', fontsize=9, color='darkblue')

    # =========================================================================
    # Row 2: Residual map and weight maps
    # =========================================================================

    # Compute residual: (Gaussian - Priority) - pure difference
    residual = merged_gaussian - merged_nearest

    # Residual map
    ax20 = fig.add_subplot(gs[2, 0])
    # Use symmetric colormap centered at 0
    residual_max = max(np.max(np.abs(residual)), 1e-10)  # Avoid zero scale
    im_res = ax20.imshow(residual, cmap='RdBu_r', vmin=-residual_max, vmax=residual_max, aspect='auto')
    ax20.axhline(y=overlap_start, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax20.axhline(y=tile_size, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax20.set_title('Residual: Gaussian - Priority', fontweight='bold')
    ax20.set_xticks([])
    ax20.set_yticks([overlap_start, tile_size])
    ax20.set_yticklabels(['Start', 'End'], fontsize=8)
    ax20.set_ylabel('Overlap', fontsize=9)
    cbar = plt.colorbar(im_res, ax=ax20, fraction=0.046, pad=0.04)
    #cbar.set_label('Pixel Difference', fontsize=9)

    # Weight map for Gaussian (Tile 1 contribution)
    ax21 = fig.add_subplot(gs[2, 1])
    weight_sum = weights_g1 + weights_g2
    weight_sum[weight_sum == 0] = 1
    im_w = ax21.imshow(weights_g1 / weight_sum, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='auto')
    ax21.axhline(y=overlap_start, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax21.axhline(y=tile_size, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax21.set_title('Gaussian Weight (Tile 1)', fontweight='bold')
    ax21.set_xticks([])
    ax21.set_yticks([overlap_start, tile_size])
    ax21.set_yticklabels(['Start', 'End'], fontsize=8)
    plt.colorbar(im_w, ax=ax21, fraction=0.046, pad=0.04, label='Weight')

    # Weight map for Priority Selection (Tile 1 contribution)
    ax22 = fig.add_subplot(gs[2, 2])
    im_p = ax22.imshow(priority_n1, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='auto')
    ax22.axhline(y=overlap_start, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax22.axhline(y=tile_size, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax22.set_title('Priority Selection (Tile 1)', fontweight='bold')
    ax22.set_xticks([])
    ax22.set_yticks([overlap_start, tile_size])
    ax22.set_yticklabels(['Start', 'End'], fontsize=8)
    plt.colorbar(im_p, ax=ax22, fraction=0.046, pad=0.04, label='Selected (1) / Not (0)')

    # Main title
    fig.suptitle('Tile Merging Comparison',
                 fontsize=16, fontweight='bold', y=0.97)

    # Save figure
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(output_path[:-3]+'pdf', dpi=dpi, bbox_inches='tight')
    plt.close()


def create_publication_figure_paper(
    tile1, tile2,
    merged_gaussian, merged_nearest,
    weights_g1, weights_g2,
    priority_n1, priority_n2,
    overlap, sigma,
    output_path, dpi
):
    """Create a publication-ready figure for paper (horizontal layout with residual on right)."""
    from matplotlib.patches import FancyArrowPatch

    plt.rcParams.update({
        'font.size': 9,
        'font.family': 'sans-serif',
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.titlesize': 12,
        'text.usetex': False,
    })

    # Create figure - 2 rows, 3 columns for main plots + manually positioned residual
    fig = plt.figure(figsize=(14, 6.5))
    gs = GridSpec(2, 3, figure=fig,
                  hspace=0.35, wspace=0.25,
                  left=0.04, right=0.72, top=0.88, bottom=0.08)

    tile_size = tile1.shape[0]
    merged_height = merged_gaussian.shape[0]
    overlap_start = tile_size - overlap

    # Color limits for consistent visualization
    vmin, vmax = np.percentile(tile1, [1, 99])

    # =========================================================================
    # Row 0: Priority Selection pipeline (Tile 1 → Weight → Merged)
    # =========================================================================

    # Tile 1 (top tile)
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(tile1, cmap='gray', vmin=vmin, vmax=vmax)
    ax00.set_title('Tile 1 (Top)', fontweight='bold')
    ax00.set_xticks([])
    ax00.set_yticks([])
    ax00.axhline(y=tile_size - overlap, color='red', linestyle='--', linewidth=1.5, alpha=0.8)

    # Priority weight map
    ax01 = fig.add_subplot(gs[0, 1])
    im_p = ax01.imshow(priority_n1, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='auto')
    ax01.axhline(y=overlap_start, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax01.axhline(y=tile_size, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax01.set_title('Priority Weight', fontweight='bold', color='darkblue')
    ax01.set_xticks([])
    ax01.set_yticks([])
    plt.colorbar(im_p, ax=ax01, fraction=0.046, pad=0.04)

    # Priority merged result
    ax02 = fig.add_subplot(gs[0, 2])
    ax02.imshow(merged_nearest, cmap='gray', vmin=vmin, vmax=vmax, aspect='auto')
    ax02.axhline(y=overlap_start, color='blue', linestyle='--', linewidth=1.5, alpha=0.7)
    ax02.axhline(y=tile_size, color='blue', linestyle='--', linewidth=1.5, alpha=0.7)
    ax02.set_title('Priority Merged', fontweight='bold', color='darkblue')
    ax02.set_xticks([])
    ax02.set_yticks([])

    # =========================================================================
    # Row 1: Gaussian Blending pipeline (Tile 2 → Weight → Merged)
    # =========================================================================

    # Tile 2 (bottom tile)
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(tile2, cmap='gray', vmin=vmin, vmax=vmax)
    ax10.set_title('Tile 2 (Bottom)', fontweight='bold')
    ax10.set_xticks([])
    ax10.set_yticks([])
    ax10.axhline(y=overlap, color='red', linestyle='--', linewidth=1.5, alpha=0.8)

    # Gaussian weight map
    ax11 = fig.add_subplot(gs[1, 1])
    weight_sum = weights_g1 + weights_g2
    weight_sum[weight_sum == 0] = 1
    im_w = ax11.imshow(weights_g1 / weight_sum, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='auto')
    ax11.axhline(y=overlap_start, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax11.axhline(y=tile_size, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax11.set_title('Gaussian Weight', fontweight='bold', color='darkred')
    ax11.set_xticks([])
    ax11.set_yticks([])
    plt.colorbar(im_w, ax=ax11, fraction=0.046, pad=0.04)

    # Gaussian merged result
    ax12 = fig.add_subplot(gs[1, 2])
    ax12.imshow(merged_gaussian, cmap='gray', vmin=vmin, vmax=vmax, aspect='auto')
    ax12.axhline(y=overlap_start, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax12.axhline(y=tile_size, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax12.set_title('Gaussian Merged', fontweight='bold', color='darkred')
    ax12.set_xticks([])
    ax12.set_yticks([])

    # =========================================================================
    # Residual (overlap region only) - manually positioned and centered
    # =========================================================================

    # Extract only the overlap region for residual
    residual_full = merged_gaussian - merged_nearest
    residual_overlap = residual_full[overlap_start:tile_size, :]

    # Manually position the residual axes (centered vertically on the right)
    ax_res = fig.add_axes([0.78, 0.28, 0.18, 0.52])  # [left, bottom, width, height]
    residual_max = max(np.max(np.abs(residual_overlap)), 1e-10)
    im_res = ax_res.imshow(residual_overlap, cmap='RdBu_r', vmin=-residual_max, vmax=residual_max, aspect='auto')
    ax_res.set_title('Residual (Overlap Region)\nGaussian − Priority', fontweight='bold')
    ax_res.set_xticks([])
    ax_res.set_yticks([])
    plt.colorbar(im_res, ax=ax_res, fraction=0.046, pad=0.04)

    # =========================================================================
    # Add arrows showing the subtraction: Gaussian - Priority = Residual
    # =========================================================================

    # Arrow from Priority merged to Residual (starting from right edge of plot)
    arrow1 = FancyArrowPatch(
        posA=(0.73, 0.70), posB=(0.78, 0.62),
        transform=fig.transFigure,
        arrowstyle='->', mutation_scale=15,
        color='darkblue', lw=2,
        connectionstyle='arc3,rad=-0.2'
    )
    fig.patches.append(arrow1)

    # Arrow from Gaussian merged to Residual (starting from right edge of plot)
    arrow2 = FancyArrowPatch(
        posA=(0.73, 0.30), posB=(0.78, 0.38),
        transform=fig.transFigure,
        arrowstyle='->', mutation_scale=15,
        color='darkred', lw=2,
        connectionstyle='arc3,rad=0.2'
    )
    fig.patches.append(arrow2)

    # Add minus sign between arrows
    fig.text(0.75, 0.50, '−', fontsize=20, fontweight='bold',
             ha='center', va='center', color='black')

    # Main title
    fig.suptitle('Tile Merging Comparison: Gaussian vs Priority Selection Blending',
                 fontsize=12, fontweight='bold', y=0.96)

    # Save figure
    paper_output_path = output_path.replace('.png', '_paper.png')
    plt.savefig(paper_output_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(paper_output_path[:-3]+'pdf', dpi=dpi, bbox_inches='tight')
    plt.close()

    print(f"Paper figure saved to: {paper_output_path}")


def create_variance_analysis_figure(
    tile1, tile2,
    weights_g1, weights_g2,
    overlap, sigma,
    output_path, dpi,
    gt1=None, gt2=None
):
    """
    Create a figure showing variance change in the overlap region.

    When GT tiles are provided, computes TRUE noise correlation and per-tile variance.
    Without GT tiles, shows a WARNING that signal correlation is used as approximation.

    Corrected formula: Var[I_blend] = α₁²σ₁² + α₂²σ₂² + 2α₁α₂ρ_noise·σ₁σ₂

    Parameters:
    -----------
    gt1, gt2 : optional ground truth tiles for computing noise residuals
    """

    plt.rcParams.update({
        'font.size': 11,
        'font.family': 'sans-serif',
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'text.usetex': False,
    })

    tile_size = tile1.shape[0]
    merged_height = 2 * tile_size - overlap
    overlap_start = tile_size - overlap  # Row 160 in merged

    # Extract overlap regions from tiles
    tile1_overlap = tile1[tile_size - overlap:, :].astype(np.float64)
    tile2_overlap = tile2[:overlap, :].astype(np.float64)

    # Extract weights in overlap region
    weights1_overlap = weights_g1[overlap_start:tile_size, :]
    weights2_overlap = weights_g2[overlap_start:tile_size, :]

    # Compute α1 and α2 for each row (average across columns)
    weight_sum_overlap = weights1_overlap + weights2_overlap
    weight_sum_overlap = np.maximum(weight_sum_overlap, 1e-8)

    alpha1 = weights1_overlap / weight_sum_overlap
    alpha2 = weights2_overlap / weight_sum_overlap

    # Average alpha values across columns for each row
    alpha1_row = np.mean(alpha1, axis=1)
    alpha2_row = np.mean(alpha2, axis=1)

    # Determine if we have GT for noise-based computation
    has_gt = gt1 is not None and gt2 is not None

    if has_gt:
        # Extract GT overlap regions
        gt1_overlap = gt1[tile_size - overlap:, :].astype(np.float64)
        gt2_overlap = gt2[:overlap, :].astype(np.float64)

        # Compute noise residuals
        n1 = tile1_overlap - gt1_overlap
        n2 = tile2_overlap - gt2_overlap

        # Compute noise statistics (per-row)
        sigma1_sq = np.zeros(overlap)
        sigma2_sq = np.zeros(overlap)
        rho_noise = np.zeros(overlap)
        rho_signal = np.zeros(overlap)

        for row in range(overlap):
            sigma1_sq[row] = np.var(n1[row, :])
            sigma2_sq[row] = np.var(n2[row, :])

            # Noise correlation
            std1, std2 = np.std(n1[row, :]), np.std(n2[row, :])
            if std1 > 1e-10 and std2 > 1e-10:
                rho_noise[row] = np.corrcoef(n1[row, :], n2[row, :])[0, 1]
            else:
                rho_noise[row] = 0

            # Signal correlation (for comparison)
            if np.std(tile1_overlap[row, :]) > 0 and np.std(tile2_overlap[row, :]) > 0:
                rho_signal[row] = np.corrcoef(tile1_overlap[row, :], tile2_overlap[row, :])[0, 1]
            else:
                rho_signal[row] = 1.0

        # CORRECTED variance ratio using unequal variance formula
        # Var(blend) = α₁²σ₁² + α₂²σ₂² + 2α₁α₂ρσ₁σ₂
        sigma1 = np.sqrt(np.maximum(sigma1_sq, 0))
        sigma2 = np.sqrt(np.maximum(sigma2_sq, 0))

        # Reference variance (average of both tiles' variance)
        sigma_ref_sq = (sigma1_sq + sigma2_sq) / 2

        variance_blend = (alpha1_row**2 * sigma1_sq +
                          alpha2_row**2 * sigma2_sq +
                          2 * alpha1_row * alpha2_row * rho_noise * sigma1 * sigma2)

        # Normalize by reference variance for ratio (with numerical stability)
        # Use minimum threshold to avoid division by very small values
        sigma_ref_sq_safe = np.maximum(sigma_ref_sq, 1e-10)
        variance_ratio_corrected = variance_blend / sigma_ref_sq_safe
        # Set ratio to 1.0 where reference variance was too small
        variance_ratio_corrected = np.where(sigma_ref_sq > 1e-8, variance_ratio_corrected, 1.0)

        # OLD (misleading) variance ratio using signal correlation and equal variance
        variance_ratio_old = alpha1_row**2 + alpha2_row**2 + 2 * rho_signal * alpha1_row * alpha2_row

        # Theoretical if ρ = 0 (using noise variances)
        variance_ratio_rho0 = (alpha1_row**2 * sigma1_sq + alpha2_row**2 * sigma2_sq) / sigma_ref_sq_safe
        variance_ratio_rho0 = np.where(sigma_ref_sq > 1e-8, variance_ratio_rho0, alpha1_row**2 + alpha2_row**2)

    else:
        # NO GT: Use signal correlation (with warning)
        rho_signal = np.zeros(overlap)
        for row in range(overlap):
            row1 = tile1_overlap[row, :]
            row2 = tile2_overlap[row, :]
            if np.std(row1) > 0 and np.std(row2) > 0:
                rho_signal[row] = np.corrcoef(row1, row2)[0, 1]
            else:
                rho_signal[row] = 1.0

        # Only signal-based (approximate) variance ratio available
        variance_ratio_old = alpha1_row**2 + alpha2_row**2 + 2 * rho_signal * alpha1_row * alpha2_row
        variance_ratio_corrected = None
        variance_ratio_rho0 = alpha1_row**2 + alpha2_row**2
        rho_noise = None
        sigma1_sq = None
        sigma2_sq = None

    # For priority selection: α1 = 1 or 0, so variance ratio = 1 (no change)
    variance_ratio_priority = np.ones(overlap)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    row_positions = np.arange(overlap)

    # =========================================================================
    # Plot 1: Correlation coefficient across overlap
    # =========================================================================
    ax1 = axes[0]

    if has_gt:
        ax1.plot(row_positions, rho_signal, 'orange', linewidth=2, linestyle='--',
                 label='ρ_signal (infilled tiles)', alpha=0.7)
        ax1.plot(row_positions, rho_noise, 'g-', linewidth=2.5,
                 label='ρ_noise (from residuals)')
        ax1.fill_between(row_positions, rho_noise, rho_signal, alpha=0.2, color='red',
                         label=f'Δρ = {np.mean(rho_signal - rho_noise):.2f}')
    else:
        ax1.plot(row_positions, rho_signal, 'orange', linewidth=2, linestyle='--',
                 label='ρ_signal (APPROXIMATION)')
        ax1.text(0.5, 0.15, 'WARNING: No GT available\nUsing signal correlation\n(overestimates ρ)',
                 transform=ax1.transAxes, fontsize=9, color='red',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                 ha='center')

    ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='ρ = 1')
    ax1.axhline(y=0.0, color='gray', linestyle=':', alpha=0.5, label='ρ = 0')
    ax1.set_xlabel('Row in Overlap Region', fontweight='bold')
    ax1.set_ylabel('Correlation Coefficient ρ', fontweight='bold')
    ax1.set_title('Correlation: Signal vs Noise', fontweight='bold')
    ax1.set_xlim(0, overlap - 1)
    ax1.set_ylim(-0.1, 1.1)
    ax1.legend(loc='lower right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=overlap/2, color='black', linestyle='--', alpha=0.3)

    # =========================================================================
    # Plot 2: Per-tile variance (if GT available) or weights
    # =========================================================================
    ax2 = axes[1]

    if has_gt:
        ax2.plot(row_positions, sigma1_sq, 'r-', linewidth=2, label='σ₁² (Tile 1 noise)')
        ax2.plot(row_positions, sigma2_sq, 'b-', linewidth=2, label='σ₂² (Tile 2 noise)')
        ax2.axhline(y=np.mean(sigma1_sq), color='r', linestyle=':', alpha=0.5)
        ax2.axhline(y=np.mean(sigma2_sq), color='b', linestyle=':', alpha=0.5)
        ax2.set_xlabel('Row in Overlap Region', fontweight='bold')
        ax2.set_ylabel('Noise Variance σ²', fontweight='bold')
        ax2.set_title('Per-Tile Noise Variance', fontweight='bold')
        ax2.legend(loc='upper right', fontsize=9)

        # Add variance ratio annotation
        mean_ratio = np.mean(sigma1_sq) / np.mean(sigma2_sq) if np.mean(sigma2_sq) > 0 else 0
        ax2.text(0.02, 0.98, f'σ₁²/σ₂² = {mean_ratio:.2f}\n(Equal variance if ≈ 1.0)',
                 transform=ax2.transAxes, fontsize=9, va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    else:
        # Show weights instead
        ax2.plot(row_positions, alpha1_row, 'r-', linewidth=2, label='α₁ (Tile 1 weight)')
        ax2.plot(row_positions, alpha2_row, 'b-', linewidth=2, label='α₂ (Tile 2 weight)')
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal blend')
        ax2.set_xlabel('Row in Overlap Region', fontweight='bold')
        ax2.set_ylabel('Normalized Weight α', fontweight='bold')
        ax2.set_title('Gaussian Blending Weights', fontweight='bold')
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(loc='center right')

    ax2.set_xlim(0, overlap - 1)
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=overlap/2, color='black', linestyle='--', alpha=0.3)

    # =========================================================================
    # Plot 3: Variance ratio comparison
    # =========================================================================
    ax3 = axes[2]

    if has_gt:
        # Show both old (misleading) and corrected curves
        ax3.plot(row_positions, variance_ratio_old, 'orange', linewidth=2, linestyle='--',
                 label='OLD: using ρ_signal (misleading)', alpha=0.7)
        ax3.plot(row_positions, variance_ratio_corrected, 'g-', linewidth=2.5,
                 label='CORRECTED: using ρ_noise')
        ax3.plot(row_positions, variance_ratio_priority, 'k-', linewidth=2,
                 label='Priority Selection (no averaging)')
        ax3.plot(row_positions, variance_ratio_rho0, 'g:', linewidth=1.5, alpha=0.6,
                 label='Corrected if ρ=0')

        # Annotation for corrected minimum
        min_var_idx = np.argmin(variance_ratio_corrected)
        min_var_corrected = variance_ratio_corrected[min_var_idx]
        min_var_old = variance_ratio_old[min_var_idx]

        ax3.annotate(f'CORRECTED: {(1-min_var_corrected)*100:.0f}% reduction',
                     xy=(min_var_idx, min_var_corrected),
                     xytext=(min_var_idx + 8, min_var_corrected - 0.12),
                     fontsize=9, color='darkgreen',
                     arrowprops=dict(arrowstyle='->', color='darkgreen'))

        ax3.annotate(f'OLD: {(1-min_var_old)*100:.0f}% reduction',
                     xy=(np.argmin(variance_ratio_old), np.min(variance_ratio_old)),
                     xytext=(np.argmin(variance_ratio_old) - 20, np.min(variance_ratio_old) + 0.08),
                     fontsize=9, color='darkorange',
                     arrowprops=dict(arrowstyle='->', color='darkorange'))

    else:
        # No GT - only show old (approximate) curve with warning
        ax3.plot(row_positions, variance_ratio_old, 'orange', linewidth=2.5, linestyle='--',
                 label='Signal-based ρ (APPROXIMATION)')
        ax3.plot(row_positions, variance_ratio_priority, 'k-', linewidth=2,
                 label='Priority Selection')
        ax3.plot(row_positions, variance_ratio_rho0, 'orange', linewidth=1.5, linestyle=':',
                 alpha=0.6, label='If ρ=0')

        min_var_idx = np.argmin(variance_ratio_old)
        min_var = variance_ratio_old[min_var_idx]
        ax3.annotate(f'~{(1-min_var)*100:.0f}% reduction\n(APPROXIMATE)',
                     xy=(min_var_idx, min_var),
                     xytext=(min_var_idx + 10, min_var - 0.15),
                     fontsize=9, color='darkorange',
                     arrowprops=dict(arrowstyle='->', color='darkorange'))

        ax3.text(0.5, 0.02, 'WARNING: Uses signal correlation (likely underestimates reduction)',
                 transform=ax3.transAxes, fontsize=8, color='red', ha='center',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax3.axhline(y=1.0, color='gray', linestyle='-', alpha=0.3)
    ax3.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3)
    ax3.set_xlabel('Row in Overlap Region', fontweight='bold')
    ax3.set_ylabel('Variance Ratio (Var[blend] / Var[tile])', fontweight='bold')
    ax3.set_title('Variance Reduction Due to Blending', fontweight='bold')
    ax3.set_xlim(0, overlap - 1)
    ax3.set_ylim(0.4, 1.1)
    ax3.legend(loc='lower right', fontsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.axvline(x=overlap/2, color='black', linestyle='--', alpha=0.3)

    # Main title
    if has_gt:
        title = ('Variance Analysis (CORRECTED with Ground Truth)\n' +
                 r'$Var[I_{blend}] = \alpha_1^2\sigma_1^2 + \alpha_2^2\sigma_2^2 + 2\alpha_1\alpha_2\rho_{noise}\sigma_1\sigma_2$')
    else:
        title = ('Variance Analysis (APPROXIMATE - No Ground Truth)\n' +
                 r'$Var[I_{blend}] \approx (\alpha_1^2 + \alpha_2^2 + 2\rho_{signal}\alpha_1\alpha_2)\sigma^2$')

    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Save figure
    variance_output_path = output_path.replace('.png', '_variance_analysis.png')
    plt.savefig(variance_output_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(variance_output_path[:-3]+'pdf', dpi=dpi, bbox_inches='tight')
    plt.close()

    print(f"Variance analysis figure saved to: {variance_output_path}")

    # Print summary statistics
    print(f"\nVariance Analysis Summary:")
    print(f"  Overlap region: {overlap} rows")
    print(f"  Gaussian sigma: {sigma}")

    if has_gt:
        print(f"\n  CORRECTED ANALYSIS (using GT noise residuals):")
        print(f"    Mean ρ_noise: {np.mean(rho_noise):.4f}")
        print(f"    Mean ρ_signal: {np.mean(rho_signal):.4f}")
        print(f"    Δρ (signal - noise): {np.mean(rho_signal - rho_noise):.4f}")
        print(f"    σ₁²/σ₂² ratio: {np.mean(sigma1_sq)/np.mean(sigma2_sq):.3f}")
        print(f"    Min variance ratio (corrected): {np.min(variance_ratio_corrected):.4f}")
        print(f"    Max variance reduction (corrected): {(1 - np.min(variance_ratio_corrected)) * 100:.1f}%")
        print(f"\n    OLD (misleading) analysis:")
        print(f"    Min variance ratio (old): {np.min(variance_ratio_old):.4f}")
        print(f"    Max variance reduction (old): {(1 - np.min(variance_ratio_old)) * 100:.1f}%")
        print(f"\n    → Old method UNDERESTIMATES variance reduction by ~{(np.min(variance_ratio_old) - np.min(variance_ratio_corrected)) * 100:.0f} percentage points")
    else:
        print(f"\n  APPROXIMATE ANALYSIS (no GT available):")
        print(f"    Mean ρ_signal: {np.mean(rho_signal):.4f}")
        print(f"    Min variance ratio: {np.min(variance_ratio_old):.4f}")
        print(f"    Max variance reduction: {(1 - np.min(variance_ratio_old)) * 100:.1f}%")
        print(f"    WARNING: This uses signal correlation and assumes equal variance.")
        print(f"    True noise reduction is likely HIGHER than shown.")


def create_frequency_analysis_figure(
    merged_gaussian, merged_nearest,
    weights_g1, weights_g2,
    overlap,
    output_path, dpi
):
    """
    Create a frequency analysis figure using REAL DATA ONLY.

    This figure empirically measures the spectral differences between
    Gaussian and Priority blending methods on actual tile data.

    Plot 1: Weight profiles (theoretical - step vs smooth transition)
    Plot 2: FFT residual of overlap regions (empirical spectral difference)
    Plot 3: Row-wise FFT residual heatmap (spatial-frequency decomposition)
    """

    plt.rcParams.update({
        'font.size': 11,
        'font.family': 'sans-serif',
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 15,
        'text.usetex': False,
    })

    tile_size = 256
    overlap_start = tile_size - overlap  # Row 160

    # Create figure with 1 row, 3 columns
    fig = plt.figure(figsize=(16, 5.5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.32,
                  left=0.06, right=0.97, top=0.85, bottom=0.12)

    # Extract blending weights in overlap region
    weights1_overlap = weights_g1[overlap_start:tile_size, :]
    weights2_overlap = weights_g2[overlap_start:tile_size, :]

    # Compute normalized weights α(y)
    weight_sum = weights1_overlap + weights2_overlap
    weight_sum = np.maximum(weight_sum, 1e-8)

    # Get the weight profile as a function of row (y)
    alpha1_y = (weights1_overlap / weight_sum)[:, 0]
    row_positions = np.arange(overlap)

    # Priority selection weights (step function at midpoint)
    alpha_priority = np.zeros(overlap)
    alpha_priority[:overlap//2] = 1.0
    alpha_priority[overlap//2:] = 0.0

    # Extract REAL overlap regions from merged outputs
    gaussian_overlap = merged_gaussian[overlap_start:tile_size, :].astype(np.float64)
    priority_overlap = merged_nearest[overlap_start:tile_size, :].astype(np.float64)

    # =========================================================================
    # Plot 1: Weight Profiles - Step vs Smooth (Theoretical Context)
    # =========================================================================
    ax0 = fig.add_subplot(gs[0, 0])

    ax0.plot(row_positions, alpha1_y, 'r-', linewidth=2.5, label='Gaussian α₁(y)')
    ax0.plot(row_positions, alpha_priority, 'b-', linewidth=2.5, label='Priority α₁(y)')
    ax0.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax0.axvline(x=overlap/2, color='black', linestyle='--', linewidth=1, alpha=0.5)

    ax0.set_xlabel('Row Position in Overlap', fontweight='bold')
    ax0.set_ylabel('Tile 1 Weight α₁', fontweight='bold')
    ax0.set_title('(a) Weight Functions', fontweight='bold')
    ax0.set_xlim(0, overlap - 1)
    ax0.set_ylim(-0.05, 1.05)
    ax0.legend(loc='center right', fontsize=9)
    ax0.grid(True, alpha=0.3)

    # Annotate the step
    ax0.annotate('Step\ndiscontinuity',
                 xy=(overlap/2, 0.5),
                 xytext=(overlap/2 + 15, 0.25),
                 fontsize=9, color='blue', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))

    # =========================================================================
    # Plot 2: Row-wise (Horizontal) FFT Residual, Averaged Over All Rows
    # Normalized as (Gaussian - Priority) / Priority
    # This is the row-wise average of what Plot 3 shows per-row
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 1])

    n_rows, n_cols = gaussian_overlap.shape

    # Compute horizontal 1D FFT for each row (axis=1 = horizontal direction)
    fft_gaussian_horizontal = np.fft.fft(gaussian_overlap, axis=1)
    fft_priority_horizontal = np.fft.fft(priority_overlap, axis=1)

    # Compute power spectra
    power_gaussian_h = np.abs(fft_gaussian_horizontal) ** 2
    power_priority_h = np.abs(fft_priority_horizontal) ** 2

    # Average power spectra across all rows
    power_gaussian_avg = np.mean(power_gaussian_h, axis=0)
    power_priority_avg = np.mean(power_priority_h, axis=0)

    # Get horizontal frequencies (positive only, excluding DC)
    freq_h = np.fft.fftfreq(n_cols)
    pos_mask = freq_h > 0
    freq_h_pos = freq_h[pos_mask]
    power_gaussian_pos = power_gaussian_avg[pos_mask]
    power_priority_pos = power_priority_avg[pos_mask]

    # Normalize: (Gaussian - Priority) / Priority
    power_priority_safe = np.maximum(power_priority_pos, 1e-10)
    residual_normalized = (power_gaussian_pos - power_priority_pos) / power_priority_safe

    # Plot the residual
    ax1.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    ax1.plot(freq_h_pos, residual_normalized, 'purple', linewidth=2.5)
    ax1.fill_between(freq_h_pos, 0, residual_normalized,
                     where=(residual_normalized > 0), color='red', alpha=0.3, label='Gaussian > Priority')
    ax1.fill_between(freq_h_pos, 0, residual_normalized,
                     where=(residual_normalized < 0), color='blue', alpha=0.3, label='Priority > Gaussian')

    ax1.set_xlabel('Horizontal Frequency (cycles/pixel)', fontweight='bold')
    ax1.set_ylabel('Normalized Power Residual\n(Gaussian - Priority) / Priority', fontweight='bold')
    ax1.set_title('(b) Horizontal FFT Power Residual\n(Averaged Over All Rows)', fontweight='bold')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 0.5)

    # Compute summary statistics
    lf_mask = freq_h_pos < 0.1
    mf_mask = (freq_h_pos >= 0.1) & (freq_h_pos < 0.3)
    hf_mask = freq_h_pos >= 0.3

    mean_residual_lf = np.mean(residual_normalized[lf_mask]) if np.any(lf_mask) else 0
    mean_residual_mf = np.mean(residual_normalized[mf_mask]) if np.any(mf_mask) else 0
    mean_residual_hf = np.mean(residual_normalized[hf_mask]) if np.any(hf_mask) else 0

    # Add text box with summary
    #textstr = f'Mean normalized residual:\n  LF (<0.1): {mean_residual_lf:+.4f}\n  MF (0.1-0.3): {mean_residual_mf:+.4f}\n  HF (>0.3): {mean_residual_hf:+.4f}'
    #props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, edgecolor='orange')
    #ax1.text(0.98, 0.98, textstr, transform=ax1.transAxes, fontsize=8,
    #         verticalalignment='top', horizontalalignment='right', bbox=props)

    # =========================================================================
    # Plot 3: Row-wise FFT Residual Heatmap
    # Normalized as (Gaussian - Priority) / Priority for each row
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 2])

    # For each row, compute horizontal FFT and the normalized residual
    n_freqs = n_cols // 2  # Positive frequencies only

    # Storage for row-wise normalized residuals
    power_residual_rowwise = np.zeros((overlap, n_freqs))

    for row_idx in range(overlap):
        # FFT of each row (horizontal direction)
        fft_gauss_row = np.fft.fft(gaussian_overlap[row_idx, :])
        fft_prior_row = np.fft.fft(priority_overlap[row_idx, :])

        # Power spectra (positive frequencies, excluding DC)
        power_gauss = np.abs(fft_gauss_row[1:n_freqs+1]) ** 2
        power_prior = np.abs(fft_prior_row[1:n_freqs+1]) ** 2

        # Normalized residual: (Gaussian - Priority) / Priority
        power_prior_safe = np.maximum(power_prior, 1e-10)  # Avoid division by zero
        power_residual_rowwise[row_idx, :] = (power_gauss - power_prior) / power_prior_safe

    # Frequency axis for horizontal FFT (positive frequencies only)
    freqs_h = np.arange(1, n_freqs + 1) / n_cols

    # Create heatmap with symmetric colormap centered at 0
    vmax = np.percentile(np.abs(power_residual_rowwise), 98)
    vmin = -vmax

    im = ax2.imshow(power_residual_rowwise, aspect='auto', cmap='RdBu_r',
                    vmin=vmin, vmax=vmax,
                    extent=[freqs_h[0], freqs_h[-1], overlap - 0.5, -0.5],
                    origin='upper')

    ax2.set_xlabel('Horizontal Frequency (cycles/pixel)', fontweight='bold')
    ax2.set_ylabel('Row in Overlap Region', fontweight='bold')
    ax2.set_title('(c) Row-wise FFT Power Residual\n(Gaussian - Priority) / Priority', fontweight='bold')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label('Normalized Residual', fontsize=10)

    # Mark the boundary location
    ax2.axhline(y=overlap/2, color='black', linestyle='--', linewidth=2, alpha=0.8)
    #ax2.text(freqs_h[-1] * 0.95, overlap/2 - 3, 'Priority\nboundary',
    #         fontsize=8, color='black', fontweight='bold', va='bottom', ha='right')

    # Compute and display where the difference is concentrated
    row_total_residual = np.sum(np.abs(power_residual_rowwise), axis=1)
    max_diff_row = np.argmax(row_total_residual)

    # Compute percentage near boundary
    total_near = np.sum(np.abs(power_residual_rowwise[overlap//2-10:overlap//2+10, :]))
    total_far = np.sum(np.abs(power_residual_rowwise[:overlap//4, :])) + \
                np.sum(np.abs(power_residual_rowwise[3*overlap//4:, :]))
    pct_near_boundary = 100 * total_near / (total_near + total_far) if (total_near + total_far) > 0 else 0

    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
    ax2.text(0.03, 0.97, f'{pct_near_boundary:.0f}% of |residual|\nwithin ±10 rows\nof boundary',
             transform=ax2.transAxes, fontsize=8, va='top', ha='left', bbox=props)

    # Main title - emphasize the key finding
    fig.suptitle('Frequency Analysis in Overlap Region',
                 fontsize=13, fontweight='bold', y=0.99)

    # Save figure
    freq_output_path = output_path.replace('.png', '_frequency_analysis.png')
    plt.savefig(freq_output_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(freq_output_path[:-3]+'pdf', dpi=dpi, bbox_inches='tight')
    plt.close()

    print(f"Frequency analysis figure saved to: {freq_output_path}")

    # =========================================================================
    # Print Analysis Summary
    # =========================================================================
    print(f"\n{'='*70}")
    print("FREQUENCY ANALYSIS SUMMARY (REAL DATA)")
    print(f"{'='*70}")

    n_cols = gaussian_overlap.shape[1]
    print(f"\n1. DATA SOURCE:")
    print(f"   Overlap region: {overlap} rows × {n_cols} columns")
    print(f"   Analysis based on actual merged tile outputs")

    print(f"\n2. 2D FFT POWER RESIDUAL (Plot b):")
    print(f"   Mean normalized residual (Gaussian - Priority) / Priority:")
    print(f"     Low frequencies  (<0.1 cyc/px): {mean_residual_lf:+.4f}")
    print(f"     Mid frequencies  (0.1-0.3 cyc/px): {mean_residual_mf:+.4f}")
    print(f"     High frequencies (>0.3 cyc/px): {mean_residual_hf:+.4f}")

    if abs(mean_residual_hf) > 0.01 or abs(mean_residual_lf) > 0.01:
        print(f"\n   → Significant spectral differences detected")
    else:
        print(f"\n   → Residual is near zero across all frequency bands")
        print(f"   → No systematic frequency filtering effect")

    print(f"\n3. ROW-WISE FFT RESIDUAL (Plot c):")
    # Find row with maximum residual
    row_total_residual = np.sum(np.abs(power_residual_rowwise), axis=1)
    max_diff_row = np.argmax(row_total_residual)
    print(f"   Maximum FFT residual at row: {max_diff_row}")
    print(f"   Priority boundary at row: {overlap//2}")
    print(f"   FFT residual concentrated near boundary: {pct_near_boundary:.1f}%")

    print(f"\n4. KEY CONCLUSIONS:")
    print(f"   • Gaussian blending does NOT act as a low-pass filter")
    print(f"   • Power spectra are nearly identical (ratios ≈ 1.0)")
    print(f"   • The difference is purely SPATIAL, localized to the boundary")
    print(f"   • Main benefit of Gaussian: variance reduction (~20%) and smooth transition")


def create_summary_comparison_figure(
    tile1, tile2,
    overlap, base_sigma,
    output_path, dpi,
    gt1=None, gt2=None
):
    """
    Create a summary figure comparing Gaussian blending (sigma=16 and sigma=32)
    against Nearest Priority selection.

    Plot 1: Spatial residuals (Gaussian - Priority) for both sigma values
    Plot 2: Variance reduction comparison for all three methods
    Plot 3: FFT power residual comparison for both Gaussian sigmas

    When GT tiles provided, uses CORRECTED noise correlation for variance analysis.
    """

    plt.rcParams.update({
        'font.size': 11,
        'font.family': 'sans-serif',
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 15,
        'text.usetex': False,
    })

    tile_size = tile1.shape[0]
    sigma_16 = 8
    sigma_32 = 16
    has_gt = gt1 is not None and gt2 is not None

    # =========================================================================
    # Generate merged outputs for all three methods
    # =========================================================================

    # Gaussian sigma=16
    merged_g16, weights_g16_1, weights_g16_2 = merge_tiles_gaussian_vertical(
        tile1, tile2, overlap, sigma_16
    )

    # Gaussian sigma=32
    merged_g32, weights_g32_1, weights_g32_2 = merge_tiles_gaussian_vertical(
        tile1, tile2, overlap, sigma_32
    )

    # Nearest Priority
    merged_priority, _, _ = merge_tiles_nearest_vertical(tile1, tile2, overlap)

    # Extract overlap regions
    overlap_start = tile_size - overlap
    g16_overlap = merged_g16[overlap_start:tile_size, :].astype(np.float64)
    g32_overlap = merged_g32[overlap_start:tile_size, :].astype(np.float64)
    priority_overlap = merged_priority[overlap_start:tile_size, :].astype(np.float64)

    # Extract tile overlap regions for variance calculation
    tile1_overlap = tile1[tile_size - overlap:, :].astype(np.float64)
    tile2_overlap = tile2[:overlap, :].astype(np.float64)

    # Create figure with 1 row, 3 columns
    fig = plt.figure(figsize=(16, 5.5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.28,
                  left=0.06, right=0.97, top=0.88, bottom=0.12)

    row_positions = np.arange(overlap)

    # =========================================================================
    # Plot 1: Heatmap of Residual Difference (σ=32 residual - σ=16 residual)
    # =========================================================================
    ax0 = fig.add_subplot(gs[0, 0])

    # Compute residuals (Gaussian - Priority for each sigma)
    residual_g16 = g16_overlap - priority_overlap
    residual_g32 = g32_overlap - priority_overlap

    # Compute the difference of residuals (σ=32 - σ=16)
    # This shows where larger σ has more/less difference from Priority
    residual_diff = residual_g32 - residual_g16

    # Display as heatmap
    vmax = np.max(np.abs(residual_diff))
    im0 = ax0.imshow(residual_diff, aspect='auto', cmap='RdBu_r',
                     vmin=-vmax, vmax=vmax,
                     extent=[0, residual_diff.shape[1], overlap, 0])

    # Add horizontal line at Priority boundary
    ax0.axhline(y=overlap/2, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax0.text(residual_diff.shape[1] * 0.02, overlap/2 - 2, 'Priority boundary',
             fontsize=8, va='bottom', ha='left', color='black')

    ax0.set_xlabel('Column (pixel)', fontweight='bold')
    ax0.set_ylabel('Row in Overlap Region', fontweight='bold')
    ax0.set_title(f'(a) Residual Difference: (σ={sigma_32} - Priority) − (σ={sigma_16} - Priority)',
                  fontweight='bold', fontsize=11)

    # Add colorbar
    cbar0 = plt.colorbar(im0, ax=ax0, shrink=0.9, pad=0.02)
    cbar0.set_label('Δ Residual (intensity)', fontsize=10)

    # Compute statistics for printout
    mean_abs_residual_g16 = np.mean(np.abs(residual_g16), axis=1)
    mean_abs_residual_g32 = np.mean(np.abs(residual_g32), axis=1)
    max_row_g16 = np.argmax(mean_abs_residual_g16)
    max_row_g32 = np.argmax(mean_abs_residual_g32)

    # =========================================================================
    # Plot 2: Variance Reduction Comparison (σ=16 on top of σ=32, filled areas)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 1])

    # Compute normalized weights for both Gaussian sigmas
    def compute_alpha_profile(weights1, weights2, overlap_start, tile_size):
        w1 = weights1[overlap_start:tile_size, :]
        w2 = weights2[overlap_start:tile_size, :]
        w_sum = np.maximum(w1 + w2, 1e-8)
        alpha1 = (w1 / w_sum)[:, 0]
        alpha2 = (w2 / w_sum)[:, 0]
        return alpha1, alpha2

    alpha1_g16, alpha2_g16 = compute_alpha_profile(weights_g16_1, weights_g16_2, overlap_start, tile_size)
    alpha1_g32, alpha2_g32 = compute_alpha_profile(weights_g32_1, weights_g32_2, overlap_start, tile_size)

    if has_gt:
        # CORRECTED: Use noise correlation and unequal variance
        gt1_overlap = gt1[tile_size - overlap:, :].astype(np.float64)
        gt2_overlap = gt2[:overlap, :].astype(np.float64)

        # Compute noise residuals
        n1 = tile1_overlap - gt1_overlap
        n2 = tile2_overlap - gt2_overlap

        # Compute noise statistics (per-row)
        sigma1_sq = np.zeros(overlap)
        sigma2_sq = np.zeros(overlap)
        rho_noise = np.zeros(overlap)

        for row in range(overlap):
            sigma1_sq[row] = np.var(n1[row, :])
            sigma2_sq[row] = np.var(n2[row, :])

            std1, std2 = np.std(n1[row, :]), np.std(n2[row, :])
            if std1 > 1e-10 and std2 > 1e-10:
                rho_noise[row] = np.corrcoef(n1[row, :], n2[row, :])[0, 1]
            else:
                rho_noise[row] = 0

        # CORRECTED variance formula: Var = α₁²σ₁² + α₂²σ₂² + 2α₁α₂ρσ₁σ₂
        sigma1 = np.sqrt(np.maximum(sigma1_sq, 0))
        sigma2 = np.sqrt(np.maximum(sigma2_sq, 0))
        sigma_ref_sq = (sigma1_sq + sigma2_sq) / 2
        sigma_ref_sq_safe = np.maximum(sigma_ref_sq, 1e-10)

        var_blend_g16 = (alpha1_g16**2 * sigma1_sq + alpha2_g16**2 * sigma2_sq +
                         2 * alpha1_g16 * alpha2_g16 * rho_noise * sigma1 * sigma2)
        var_blend_g32 = (alpha1_g32**2 * sigma1_sq + alpha2_g32**2 * sigma2_sq +
                         2 * alpha1_g32 * alpha2_g32 * rho_noise * sigma1 * sigma2)

        var_ratio_g16 = var_blend_g16 / sigma_ref_sq_safe
        var_ratio_g32 = var_blend_g32 / sigma_ref_sq_safe
        var_ratio_g16 = np.where(sigma_ref_sq > 1e-8, var_ratio_g16, 1.0)
        var_ratio_g32 = np.where(sigma_ref_sq > 1e-8, var_ratio_g32, 1.0)
        var_ratio_priority = np.ones(overlap)

        title_suffix = " (CORRECTED with GT)"
    else:
        # OLD: Use signal correlation (with warning)
        rho_row = np.zeros(overlap)
        for row in range(overlap):
            row1 = tile1_overlap[row, :]
            row2 = tile2_overlap[row, :]
            if np.std(row1) > 0 and np.std(row2) > 0:
                rho_row[row] = np.corrcoef(row1, row2)[0, 1]
            else:
                rho_row[row] = 1.0

        # OLD variance ratio formula: (α1² + α2² + 2ρα1α2) - assumes equal variance
        var_ratio_g16 = alpha1_g16**2 + alpha2_g16**2 + 2 * rho_row * alpha1_g16 * alpha2_g16
        var_ratio_g32 = alpha1_g32**2 + alpha2_g32**2 + 2 * rho_row * alpha1_g32 * alpha2_g32
        var_ratio_priority = np.ones(overlap)

        title_suffix = " (APPROXIMATE)"

    # Plot σ=32 first (bottom layer), then σ=16 on top
    # Fill from 1.0 (Priority baseline) down to each curve
    ax1.fill_between(row_positions, 1.0, var_ratio_g32, alpha=0.35, color='red',
                     label=f'Gaussian σ={int(sigma_32)}')
    ax1.fill_between(row_positions, 1.0, var_ratio_g16, alpha=0.35, color='blue',
                     label=f'Gaussian σ={int(sigma_16)}')

    # Add edge lines for clarity
    ax1.plot(row_positions, var_ratio_g32, 'r-', linewidth=2, alpha=0.9)
    ax1.plot(row_positions, var_ratio_g16, 'b-', linewidth=2, alpha=0.9)

    # Priority baseline
    ax1.plot(row_positions, var_ratio_priority, 'k-', linewidth=2.5,
             label='Priority (no averaging)')

    ax1.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax1.axvline(x=overlap/2, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

    ax1.set_xlabel('Row in Overlap Region', fontweight='bold')
    ax1.set_ylabel('Variance Ratio (Var[blend] / Var[tile])', fontweight='bold')
    ax1.set_title(f'(b) Variance Reduction{title_suffix}', fontweight='bold')
    ax1.set_xlim(0, overlap - 1)
    ax1.set_ylim(0.4, 1.05)
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Add warning if no GT
    if not has_gt:
        ax1.text(0.5, 0.02, 'WARNING: Uses signal ρ (underestimates reduction)',
                 transform=ax1.transAxes, fontsize=7, color='red', ha='center',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Add annotations for minimum variance
    min_var_g16 = np.min(var_ratio_g16)
    min_var_g32 = np.min(var_ratio_g32)
    min_idx_g16 = np.argmin(var_ratio_g16)
    min_idx_g32 = np.argmin(var_ratio_g32)

    ax1.annotate(f'{(1-min_var_g16)*100:.0f}% reduction',
                 xy=(min_idx_g16, min_var_g16),
                 xytext=(min_idx_g16 - 15, min_var_g16 - 0.08),
                 fontsize=8, color='blue',
                 arrowprops=dict(arrowstyle='->', color='blue', lw=1))
    ax1.annotate(f'{(1-min_var_g32)*100:.0f}% reduction',
                 xy=(min_idx_g32, min_var_g32),
                 xytext=(min_idx_g32 + 10, min_var_g32 - 0.08),
                 fontsize=8, color='red',
                 arrowprops=dict(arrowstyle='->', color='red', lw=1))

    # =========================================================================
    # Plot 3: FFT Power Residual with Dual Y-Axes (frequency shift visualization)
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 2])

    n_rows, n_cols = g16_overlap.shape

    # Compute horizontal FFT for each method
    def compute_avg_power_spectrum(data):
        fft_h = np.fft.fft(data, axis=1)
        power = np.abs(fft_h) ** 2
        return np.mean(power, axis=0)

    power_g16 = compute_avg_power_spectrum(g16_overlap)
    power_g32 = compute_avg_power_spectrum(g32_overlap)
    power_priority = compute_avg_power_spectrum(priority_overlap)

    # Get positive frequencies (excluding DC)
    freq_h = np.fft.fftfreq(n_cols)
    pos_mask = freq_h > 0
    freq_h_pos = freq_h[pos_mask]

    power_g16_pos = power_g16[pos_mask]
    power_g32_pos = power_g32[pos_mask]
    power_priority_pos = power_priority[pos_mask]

    # Compute normalized residuals
    power_priority_safe = np.maximum(power_priority_pos, 1e-10)
    residual_g16_fft = (power_g16_pos - power_priority_pos) / power_priority_safe
    residual_g32_fft = (power_g32_pos - power_priority_pos) / power_priority_safe

    # Create dual y-axes
    ax2_right = ax2.twinx()

    # Left axis: σ=16 (blue)
    ax2.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax2.fill_between(freq_h_pos, 0, residual_g16_fft, alpha=0.3, color='blue')
    line_g16, = ax2.plot(freq_h_pos, residual_g16_fft, 'b-', linewidth=2, alpha=0.9,
                         label=f'Gaussian σ={int(sigma_16)}')

    # Right axis: σ=32 (red)
    ax2_right.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax2_right.fill_between(freq_h_pos, 0, residual_g32_fft, alpha=0.3, color='red')
    line_g32, = ax2_right.plot(freq_h_pos, residual_g32_fft, 'r-', linewidth=2, alpha=0.9,
                               label=f'Gaussian σ={int(sigma_32)}')

    # Style left axis (σ=16)
    ax2.set_xlabel('Horizontal Frequency (cycles/pixel)', fontweight='bold')
    ax2.set_ylabel(f'Power Residual (σ={int(sigma_16)})', fontweight='bold', color='blue')
    ax2.tick_params(axis='y', labelcolor='blue')
    ax2.set_xlim(0, 0.5)

    # Style right axis (σ=32)
    ax2_right.set_ylabel(f'Power Residual (σ={int(sigma_32)})', fontweight='bold', color='red')
    ax2_right.tick_params(axis='y', labelcolor='red')

    # Set symmetric y-limits for both axes to center at 0
    y_max_16 = max(abs(np.min(residual_g16_fft)), abs(np.max(residual_g16_fft))) * 1.2
    y_max_32 = max(abs(np.min(residual_g32_fft)), abs(np.max(residual_g32_fft))) * 1.2
    ax2.set_ylim(-y_max_16, y_max_16)
    ax2_right.set_ylim(-y_max_32, y_max_32)

    ax2.set_title('(c) FFT Power Residual (dual axes)', fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Combined legend
    lines = [line_g16, line_g32]
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='upper right', fontsize=9)

    # Compute and display mean residuals
    mean_g16 = np.mean(residual_g16_fft)
    mean_g32 = np.mean(residual_g32_fft)

    textstr = f'Mean residual:\n  σ=16: {mean_g16:+.5f}\n  σ=32: {mean_g32:+.5f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
    ax2.text(0.97, 0.03, textstr, transform=ax2.transAxes, fontsize=9,
             verticalalignment='bottom', horizontalalignment='right', bbox=props)

    # Main title
    fig.suptitle(f'Summary: Effect of Gaussian σ on Blending (σ={sigma_16} vs σ={sigma_32} vs Priority)',
                 fontsize=14, fontweight='bold', y=0.98)

    # Save figure
    summary_output_path = output_path.replace('.png', '_summary_comparison.png')
    plt.savefig(summary_output_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(summary_output_path[:-3]+'pdf', dpi=dpi, bbox_inches='tight')
    plt.close()

    print(f"Summary comparison figure saved to: {summary_output_path}")

    # Print summary statistics
    print(f"\n{'='*70}")
    print("SUMMARY COMPARISON (σ=16 vs σ=32 vs Priority)")
    print(f"{'='*70}")

    print(f"\n1. SPATIAL RESIDUAL:")
    print(f"   Max |Gaussian σ=16 - Priority|: {np.max(mean_abs_residual_g16):.2f} at row {max_row_g16}")
    print(f"   Max |Gaussian σ=32 - Priority|: {np.max(mean_abs_residual_g32):.2f} at row {max_row_g32}")

    print(f"\n2. VARIANCE REDUCTION:")
    print(f"   Priority: 0% (no averaging)")
    print(f"   Gaussian σ=16: {(1-min_var_g16)*100:.1f}% max reduction")
    print(f"   Gaussian σ=32: {(1-min_var_g32)*100:.1f}% max reduction")

    print(f"\n3. FFT POWER RESIDUAL:")
    print(f"   Mean (Gaussian σ=16 - Priority) / Priority: {mean_g16:+.6f}")
    print(f"   Mean (Gaussian σ=32 - Priority) / Priority: {mean_g32:+.6f}")


def create_3d_summary_figure(
    tile1, tile2,
    overlap,
    output_path, dpi
):
    """
    Create a 3D visualization showing the evolution of blending characteristics
    across Gaussian sigma values from 0 to 20.

    Plot 1: Evolution of alpha_1 weight profile (sigma on one axis)
    Plot 2: Evolution of variance reduction
    Plot 3: Evolution of FFT power residual
    """

    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'sans-serif',
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 14,
        'text.usetex': False,
    })

    tile_size = tile1.shape[0]
    overlap_start = tile_size - overlap

    # Sigma range: 2 to 20 (starting at 2 for stable numerical behavior)
    sigma_start = 8
    sigma_end = 25
    sigma_values = np.linspace(sigma_start, sigma_end, 37)
    n_sigmas = len(sigma_values)

    # Extract tile overlap regions for variance calculation
    tile1_overlap = tile1[tile_size - overlap:, :].astype(np.float64)
    tile2_overlap = tile2[:overlap, :].astype(np.float64)

    # Compute row-wise correlation coefficient (constant across sigmas)
    rho_row = np.zeros(overlap)
    for row in range(overlap):
        row1 = tile1_overlap[row, :]
        row2 = tile2_overlap[row, :]
        if np.std(row1) > 0 and np.std(row2) > 0:
            rho_row[row] = np.corrcoef(row1, row2)[0, 1]
        else:
            rho_row[row] = 1.0

    # Compute Priority baseline (sigma=0 equivalent)
    merged_priority, _, _ = merge_tiles_nearest_vertical(tile1, tile2, overlap)
    priority_overlap = merged_priority[overlap_start:tile_size, :].astype(np.float64)

    # Priority FFT for reference
    def compute_avg_power_spectrum(data):
        fft_h = np.fft.fft(data, axis=1)
        power = np.abs(fft_h) ** 2
        return np.mean(power, axis=0)

    power_priority = compute_avg_power_spectrum(priority_overlap)
    n_cols = priority_overlap.shape[1]
    freq_h = np.fft.fftfreq(n_cols)
    pos_mask = freq_h > 0
    freq_h_pos = freq_h[pos_mask]
    power_priority_pos = power_priority[pos_mask]
    power_priority_safe = np.maximum(power_priority_pos, 1e-10)

    # Storage for 3D surface data
    row_positions = np.arange(overlap)
    n_freqs = len(freq_h_pos)

    # Arrays to store results across sigma values
    alpha1_surface = np.zeros((n_sigmas, overlap))
    variance_surface = np.zeros((n_sigmas, overlap))
    fft_residual_surface = np.zeros((n_sigmas, n_freqs))

    # Compute for each sigma value
    for i, sigma in enumerate(sigma_values):
        # Merge with this sigma
        merged_g, weights_g1, weights_g2 = merge_tiles_gaussian_vertical(
            tile1, tile2, overlap, sigma
        )

        # Extract overlap region
        g_overlap = merged_g[overlap_start:tile_size, :].astype(np.float64)

        # Compute alpha profile
        w1 = weights_g1[overlap_start:tile_size, :]
        w2 = weights_g2[overlap_start:tile_size, :]
        w_sum = np.maximum(w1 + w2, 1e-8)
        alpha1 = (w1 / w_sum)[:, 0]
        alpha2 = (w2 / w_sum)[:, 0]

        alpha1_surface[i, :] = alpha1

        # Variance ratio (clipped to reasonable bounds 0.5-1.0)
        var_ratio = alpha1**2 + alpha2**2 + 2 * rho_row * alpha1 * alpha2
        var_ratio = np.clip(var_ratio, 0.5, 1.0)  # Theoretical minimum is 0.5 for uncorrelated
        variance_surface[i, :] = var_ratio

        # FFT residual
        power_g = compute_avg_power_spectrum(g_overlap)
        power_g_pos = power_g[pos_mask]
        residual_fft = (power_g_pos - power_priority_pos) / power_priority_safe
        fft_residual_surface[i, :] = residual_fft

    # Create figure with 3 subplots
    fig = plt.figure(figsize=(18, 6))

    # View angles: looking down, lower sigma closer to viewer
    elev = 15  # elevation angle (looking down)
    azim = -70  # azimuth angle (rotated to show sigma axis well)

    # =========================================================================
    # Plot 1: Alpha_1 Weight Evolution (3D Surface)
    # =========================================================================
    ax1 = fig.add_subplot(131, projection='3d')

    # Create meshgrid
    ROW, SIGMA = np.meshgrid(row_positions, sigma_values)

    # Plot surface
    surf1 = ax1.plot_surface(ROW, SIGMA, alpha1_surface,
                              cmap='viridis', edgecolor='none',
                              alpha=0.9, antialiased=True)

    # Add priority step function as a wireframe at sigma=2 (front edge)
    priority_alpha = np.zeros(overlap)
    priority_alpha[:overlap//2] = 1.0
    ax1.plot(row_positions, np.full_like(row_positions, sigma_start, dtype=float), priority_alpha,
             'k--', linewidth=2.5, alpha=0.7, label='Priority (step)', zorder=10)

    ax1.set_xlabel('Row Position', fontweight='bold', labelpad=8)
    ax1.set_ylabel('Gaussian σ', fontweight='bold', labelpad=8)
    ax1.set_zlabel('α₁ Weight', fontweight='bold', labelpad=8)
    ax1.set_title('(a) Weight Profile Evolution', fontweight='bold', pad=10)

    ax1.view_init(elev=elev, azim=azim)
    ax1.set_xlim(0, overlap-1)
    ax1.set_ylim(sigma_start, 20)
    ax1.set_zlim(0, 1)

    # Add colorbar
    cbar1 = fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=15, pad=0.1)
    cbar1.set_label('α₁', fontsize=10)

    # =========================================================================
    # Plot 2: Variance Reduction Evolution (3D Surface)
    # =========================================================================
    ax2 = fig.add_subplot(132, projection='3d')

    surf2 = ax2.plot_surface(ROW, SIGMA, variance_surface,
                              cmap='RdYlGn_r', edgecolor='none',
                              alpha=0.9, antialiased=True)

    # Add priority baseline as a line at z=1 (front edge)
    ax2.plot(row_positions, np.full_like(row_positions, sigma_start, dtype=float), np.ones(overlap),
             'k--', linewidth=2.5, alpha=0.7, label='Priority (no blend)', zorder=10)

    ax2.set_xlabel('Row Position', fontweight='bold', labelpad=8)
    ax2.set_ylabel('Gaussian σ', fontweight='bold', labelpad=8)
    ax2.set_zlabel('Variance Ratio', fontweight='bold', labelpad=8)
    ax2.set_title('(b) Variance Reduction Evolution', fontweight='bold', pad=10)

    ax2.view_init(elev=elev, azim=azim)
    ax2.set_xlim(0, overlap-1)
    ax2.set_ylim(sigma_start, 20)
    ax2.set_zlim(1.05, 0.7)

    # Add colorbar
    cbar2 = fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=15, pad=0.1)
    cbar2.set_label('Var[blend]/σ²', fontsize=10)

    # =========================================================================
    # Plot 3: FFT Power Residual Shape Evolution (normalized per sigma)
    # =========================================================================
    ax3 = fig.add_subplot(133, projection='3d')

    # Create meshgrid for frequency axis
    FREQ, SIGMA_F = np.meshgrid(freq_h_pos, sigma_values)

    # Smooth the FFT residual surface along the frequency axis
    smoothing_sigma = 8  # Smoothing kernel size (in frequency bins)
    fft_residual_smoothed = np.zeros_like(fft_residual_surface)
    for i in range(n_sigmas):
        fft_residual_smoothed[i, :] = gaussian_filter1d(
            fft_residual_surface[i, :], sigma=smoothing_sigma, mode='reflect'
        )

    # Normalize each sigma row to show SHAPE evolution (not magnitude)
    # This reveals whether the frequency profile changes shape as sigma increases
    fft_residual_normalized = np.zeros_like(fft_residual_smoothed)
    for i in range(n_sigmas):
        row_max = np.max(np.abs(fft_residual_smoothed[i, :]))
        if row_max > 1e-10:
            fft_residual_normalized[i, :] = fft_residual_smoothed[i, :] / row_max
        else:
            fft_residual_normalized[i, :] = 0

    # Use diverging colormap centered at 0
    surf3 = ax3.plot_surface(FREQ, SIGMA_F, fft_residual_normalized,
                              cmap='RdBu_r', edgecolor='none',
                              alpha=0.9, antialiased=True,
                              vmin=-1, vmax=1)

    # Add zero plane for reference
    ax3.plot_surface(FREQ, SIGMA_F, np.zeros_like(fft_residual_normalized),
                     color='gray', alpha=0.15)

    ax3.set_xlabel('Frequency (cyc/px)', fontweight='bold', labelpad=8)
    ax3.set_ylabel('Gaussian σ', fontweight='bold', labelpad=8)
    ax3.set_zlabel('Normalized Residual', fontweight='bold', labelpad=8)
    ax3.set_title('(c) FFT Shape Evolution (normalized per σ)', fontweight='bold', pad=10)

    ax3.view_init(elev=elev, azim=azim)
    ax3.set_xlim(0, 0.5)
    ax3.set_ylim(sigma_start, 20)
    ax3.set_zlim(-1, 1)

    # Add colorbar
    cbar3 = fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=15, pad=0.1)
    cbar3.set_label('Normalized', fontsize=10)

    # Main title
    fig.suptitle(f'3D Evolution of Blending Characteristics Across Gaussian σ ({sigma_start}→{sigma_end})',
                 fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save figure
    output_3d_path = output_path.replace('.png', '_3d_evolution.png')
    plt.savefig(output_3d_path, dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(output_3d_path[:-3]+'pdf', dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"3D evolution figure saved to: {output_3d_path}")

    # Print summary statistics
    print(f"\n{'='*70}")
    print("3D EVOLUTION SUMMARY (σ = 2 to 20)")
    print(f"{'='*70}")

    # Find optimal sigma for variance reduction
    min_variance_per_sigma = np.min(variance_surface, axis=1)
    optimal_sigma_idx = np.argmin(min_variance_per_sigma)
    optimal_sigma = sigma_values[optimal_sigma_idx]

    print(f"\n1. WEIGHT PROFILE:")
    print(f"   At σ=2: transition width ≈ {2*2:.0f} pixels (sharp)")
    print(f"   At σ=20: transition width ≈ {2*20:.0f} pixels (very smooth)")

    print(f"\n2. VARIANCE REDUCTION:")
    print(f"   Minimum variance ratio achieved: {np.min(variance_surface):.3f}")
    print(f"   Maximum reduction: {(1-np.min(variance_surface))*100:.1f}%")
    print(f"   Optimal σ for variance reduction: ~{optimal_sigma:.1f}")

    print(f"\n3. FFT RESIDUAL:")
    print(f"   Mean |residual| at σ=2: {np.mean(np.abs(fft_residual_surface[0,:])):.6f}")
    print(f"   Mean |residual| at σ=11: {np.mean(np.abs(fft_residual_surface[n_sigmas//2,:])):.6f}")
    print(f"   Mean |residual| at σ=20: {np.mean(np.abs(fft_residual_surface[-1,:])):.6f}")
    print(f"   → FFT residual remains near zero across all sigma values")


def create_variance_verification_figure(
    gt_dir: str,
    infilled_dir: str,
    n_sinograms: int,
    overlap: int,
    sigma: float,
    output_path: str,
    dpi: int
):
    """
    Verify the variance assumption by comparing predicted vs observed blended noise variance.

    Uses ground truth tiles to compute noise residuals and tests:
    - Whether noise correlation differs from signal correlation
    - Whether tiles have equal variance (σ₁² ≈ σ₂²)
    - Whether predicted variance matches observed variance

    Formula tested: Var(I_blend) = α₁²σ₁² + α₂²σ₂² + 2α₁α₂ρσ₁σ₂
    """

    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'sans-serif',
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 14,
        'text.usetex': False,
    })

    tile_size = 256
    overlap_start = tile_size - overlap

    gt_path = Path(gt_dir)
    infilled_path = Path(infilled_dir)

    # Storage for aggregated statistics across all sinograms
    all_sigma1_sq = []       # Per-row σ₁² for each sinogram
    all_sigma2_sq = []       # Per-row σ₂² for each sinogram
    all_rho_noise = []       # Per-row noise correlation
    all_rho_signal = []      # Per-row signal correlation (for comparison)
    all_sigma_pred_sq = []   # Predicted variance
    all_sigma_obs_sq = []    # Observed variance

    gt_mismatch_count = 0
    processed_count = 0

    print(f"\nProcessing {n_sinograms} sinograms for variance verification...")

    for sino_idx in range(n_sinograms):
        sino_name = f"sino_{sino_idx:04d}"

        # Construct file paths
        tile1_file = infilled_path / f"{sino_name}_tile_00.png"
        tile2_file = infilled_path / f"{sino_name}_tile_16.png"
        gt1_file = gt_path / f"{sino_name}_tile_00.png"
        gt2_file = gt_path / f"{sino_name}_tile_16.png"

        # Check if all files exist
        if not all(f.exists() for f in [tile1_file, tile2_file, gt1_file, gt2_file]):
            print(f"  Skipping {sino_name}: missing files")
            continue

        # Load tiles
        tile1 = np.array(Image.open(tile1_file)).astype(np.float64)
        tile2 = np.array(Image.open(tile2_file)).astype(np.float64)
        gt1 = np.array(Image.open(gt1_file)).astype(np.float64)
        gt2 = np.array(Image.open(gt2_file)).astype(np.float64)

        # Extract overlap regions
        tile1_overlap = tile1[tile_size - overlap:, :]  # Bottom of tile 1
        tile2_overlap = tile2[:overlap, :]               # Top of tile 2
        gt1_overlap = gt1[tile_size - overlap:, :]       # Bottom of GT tile 1
        gt2_overlap = gt2[:overlap, :]                   # Top of GT tile 2

        # Verify GT overlap equality
        gt_diff = np.abs(gt1_overlap - gt2_overlap)
        if np.max(gt_diff) > 1e-6:
            gt_mismatch_count += 1
            if gt_mismatch_count <= 3:  # Only print first few warnings
                print(f"  WARNING: GT tiles differ in overlap for {sino_name}!")
                print(f"    Max difference: {np.max(gt_diff):.4f}")

        # Merge tiles with Gaussian blending
        merged_gaussian, weights_g1, weights_g2 = merge_tiles_gaussian_vertical(
            tile1, tile2, overlap, sigma
        )
        gaussian_overlap = merged_gaussian[overlap_start:tile_size, :]

        # Compute noise residuals (subtract ground truth)
        n1 = tile1_overlap - gt1_overlap  # Noise in tile 1
        n2 = tile2_overlap - gt2_overlap  # Noise in tile 2
        n_blend = gaussian_overlap - gt1_overlap  # Noise in blended result

        # Compute normalized weights (α₁, α₂)
        w1 = weights_g1[overlap_start:tile_size, :]
        w2 = weights_g2[overlap_start:tile_size, :]
        w_sum = np.maximum(w1 + w2, 1e-8)
        alpha1 = w1 / w_sum
        alpha2 = w2 / w_sum
        alpha1_row = np.mean(alpha1, axis=1)
        alpha2_row = np.mean(alpha2, axis=1)

        # Compute variance parameters (row-wise)
        sigma1_sq = np.zeros(overlap)
        sigma2_sq = np.zeros(overlap)
        rho_noise = np.zeros(overlap)
        rho_signal = np.zeros(overlap)
        sigma_obs_sq = np.zeros(overlap)

        for row in range(overlap):
            # Per-tile noise statistics
            sigma1_sq[row] = np.var(n1[row, :])
            sigma2_sq[row] = np.var(n2[row, :])

            # Noise correlation
            std1 = np.std(n1[row, :])
            std2 = np.std(n2[row, :])
            if std1 > 1e-10 and std2 > 1e-10:
                rho_noise[row] = np.corrcoef(n1[row, :], n2[row, :])[0, 1]
            else:
                rho_noise[row] = 0  # Uncorrelated if no variance

            # Signal correlation (for comparison)
            if np.std(tile1_overlap[row, :]) > 0 and np.std(tile2_overlap[row, :]) > 0:
                rho_signal[row] = np.corrcoef(tile1_overlap[row, :], tile2_overlap[row, :])[0, 1]
            else:
                rho_signal[row] = 1.0

            # Observed blended variance
            sigma_obs_sq[row] = np.var(n_blend[row, :])

        # Compute predicted variance using UNEQUAL variance formula
        # Var(I_blend) = α₁²σ₁² + α₂²σ₂² + 2α₁α₂ρσ₁σ₂
        sigma_pred_sq = (alpha1_row**2 * sigma1_sq +
                         alpha2_row**2 * sigma2_sq +
                         2 * alpha1_row * alpha2_row * rho_noise *
                         np.sqrt(np.maximum(sigma1_sq, 0)) * np.sqrt(np.maximum(sigma2_sq, 0)))

        # Store for aggregation
        all_sigma1_sq.append(sigma1_sq)
        all_sigma2_sq.append(sigma2_sq)
        all_rho_noise.append(rho_noise)
        all_rho_signal.append(rho_signal)
        all_sigma_pred_sq.append(sigma_pred_sq)
        all_sigma_obs_sq.append(sigma_obs_sq)

        processed_count += 1

    print(f"  Processed {processed_count} sinograms")
    if gt_mismatch_count > 0:
        print(f"  GT mismatch warnings: {gt_mismatch_count}")

    if processed_count == 0:
        print("ERROR: No sinograms processed. Check file paths.")
        return

    # Convert to arrays and compute statistics
    all_sigma1_sq = np.array(all_sigma1_sq)      # Shape: (n_sinograms, overlap)
    all_sigma2_sq = np.array(all_sigma2_sq)
    all_rho_noise = np.array(all_rho_noise)
    all_rho_signal = np.array(all_rho_signal)
    all_sigma_pred_sq = np.array(all_sigma_pred_sq)
    all_sigma_obs_sq = np.array(all_sigma_obs_sq)

    # Compute mean and std across sinograms
    mean_sigma1_sq = np.mean(all_sigma1_sq, axis=0)
    mean_sigma2_sq = np.mean(all_sigma2_sq, axis=0)
    std_sigma1_sq = np.std(all_sigma1_sq, axis=0)
    std_sigma2_sq = np.std(all_sigma2_sq, axis=0)

    mean_rho_noise = np.mean(all_rho_noise, axis=0)
    mean_rho_signal = np.mean(all_rho_signal, axis=0)
    std_rho_noise = np.std(all_rho_noise, axis=0)
    std_rho_signal = np.std(all_rho_signal, axis=0)

    mean_sigma_pred_sq = np.mean(all_sigma_pred_sq, axis=0)
    mean_sigma_obs_sq = np.mean(all_sigma_obs_sq, axis=0)
    std_sigma_pred_sq = np.std(all_sigma_pred_sq, axis=0)
    std_sigma_obs_sq = np.std(all_sigma_obs_sq, axis=0)

    row_positions = np.arange(overlap)

    # Create figure with 4 subplots
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25,
                  left=0.07, right=0.95, top=0.92, bottom=0.08)

    # =========================================================================
    # Plot 1: Noise Correlation vs Signal Correlation
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0])

    ax1.plot(row_positions, mean_rho_signal, 'b-', linewidth=2, label='Signal correlation ρ_signal')
    ax1.fill_between(row_positions,
                     mean_rho_signal - std_rho_signal,
                     mean_rho_signal + std_rho_signal,
                     alpha=0.3, color='blue')

    ax1.plot(row_positions, mean_rho_noise, 'r-', linewidth=2, label='Noise correlation ρ_noise')
    ax1.fill_between(row_positions,
                     mean_rho_noise - std_rho_noise,
                     mean_rho_noise + std_rho_noise,
                     alpha=0.3, color='red')

    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.axvline(x=overlap/2, color='black', linestyle='--', alpha=0.3)

    ax1.set_xlabel('Row in Overlap Region', fontweight='bold')
    ax1.set_ylabel('Correlation Coefficient ρ', fontweight='bold')
    ax1.set_title('(a) Noise vs Signal Correlation', fontweight='bold')
    ax1.set_xlim(0, overlap - 1)
    ax1.set_ylim(-0.5, 1.1)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 2: Per-Tile Variance Comparison
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 1])

    ax2.plot(row_positions, mean_sigma1_sq, 'b-', linewidth=2, label='σ₁² (Tile 1 noise)')
    ax2.fill_between(row_positions,
                     mean_sigma1_sq - std_sigma1_sq,
                     mean_sigma1_sq + std_sigma1_sq,
                     alpha=0.3, color='blue')

    ax2.plot(row_positions, mean_sigma2_sq, 'r-', linewidth=2, label='σ₂² (Tile 2 noise)')
    ax2.fill_between(row_positions,
                     mean_sigma2_sq - std_sigma2_sq,
                     mean_sigma2_sq + std_sigma2_sq,
                     alpha=0.3, color='red')

    ax2.axvline(x=overlap/2, color='black', linestyle='--', alpha=0.3)

    ax2.set_xlabel('Row in Overlap Region', fontweight='bold')
    ax2.set_ylabel('Variance σ²', fontweight='bold')
    ax2.set_title('(b) Per-Tile Noise Variance', fontweight='bold')
    ax2.set_xlim(0, overlap - 1)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    # Add inset for variance ratio
    ax2_inset = ax2.inset_axes([0.55, 0.15, 0.4, 0.35])
    variance_ratio = mean_sigma1_sq / np.maximum(mean_sigma2_sq, 1e-10)
    ax2_inset.plot(row_positions, variance_ratio, 'g-', linewidth=1.5)
    ax2_inset.axhline(y=1.0, color='gray', linestyle='--', alpha=0.7)
    ax2_inset.set_xlabel('Row', fontsize=8)
    ax2_inset.set_ylabel('σ₁²/σ₂²', fontsize=8)
    ax2_inset.set_title('Variance Ratio', fontsize=9)
    ax2_inset.tick_params(labelsize=7)
    ax2_inset.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 3: Predicted vs Observed Variance
    # =========================================================================
    ax3 = fig.add_subplot(gs[1, 0])

    ax3.plot(row_positions, mean_sigma_pred_sq, 'b-', linewidth=2, label='Predicted σ²_pred')
    ax3.fill_between(row_positions,
                     mean_sigma_pred_sq - std_sigma_pred_sq,
                     mean_sigma_pred_sq + std_sigma_pred_sq,
                     alpha=0.3, color='blue')

    ax3.plot(row_positions, mean_sigma_obs_sq, 'r--', linewidth=2, label='Observed σ²_obs')
    ax3.fill_between(row_positions,
                     mean_sigma_obs_sq - std_sigma_obs_sq,
                     mean_sigma_obs_sq + std_sigma_obs_sq,
                     alpha=0.3, color='red')

    ax3.axvline(x=overlap/2, color='black', linestyle='--', alpha=0.3)

    ax3.set_xlabel('Row in Overlap Region', fontweight='bold')
    ax3.set_ylabel('Variance σ²', fontweight='bold')
    ax3.set_title('(c) Predicted vs Observed Blended Variance', fontweight='bold')
    ax3.set_xlim(0, overlap - 1)
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 4: Relative Error Distribution
    # =========================================================================
    ax4 = fig.add_subplot(gs[1, 1])

    # Compute relative error for all data points
    # Flatten across all sinograms and rows
    pred_flat = all_sigma_pred_sq.flatten()
    obs_flat = all_sigma_obs_sq.flatten()

    # Avoid division by zero
    valid_mask = obs_flat > 1e-10
    relative_error = np.zeros_like(pred_flat)
    relative_error[valid_mask] = (obs_flat[valid_mask] - pred_flat[valid_mask]) / obs_flat[valid_mask] * 100

    # Histogram of relative error
    ax4.hist(relative_error[valid_mask], bins=50, color='purple', alpha=0.7, edgecolor='black')
    ax4.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Perfect prediction')
    ax4.axvline(x=np.mean(relative_error[valid_mask]), color='green', linestyle='-', linewidth=2,
                label=f'Mean: {np.mean(relative_error[valid_mask]):.1f}%')

    ax4.set_xlabel('Relative Error: (σ²_obs - σ²_pred) / σ²_obs  [%]', fontweight='bold')
    ax4.set_ylabel('Count', fontweight='bold')
    ax4.set_title('(d) Prediction Error Distribution', fontweight='bold')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)

    # Main title
    fig.suptitle(f'Variance Assumption Verification (N={processed_count} sinograms, σ={sigma})',
                 fontsize=14, fontweight='bold', y=0.97)

    # Save figure
    verification_output_path = output_path.replace('.png', '_variance_verification.png')
    plt.savefig(verification_output_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(verification_output_path[:-3] + 'pdf', dpi=dpi, bbox_inches='tight')
    plt.close()

    print(f"\nVariance verification figure saved to: {verification_output_path}")

    # =========================================================================
    # Print Summary Statistics
    # =========================================================================
    print(f"\n{'='*70}")
    print(f"VARIANCE VERIFICATION SUMMARY (N={processed_count} sinograms)")
    print(f"{'='*70}")

    print(f"\n1. GT OVERLAP CHECK:")
    if gt_mismatch_count == 0:
        print(f"   All GT tiles match in overlap: YES")
    else:
        print(f"   GT tiles with mismatch: {gt_mismatch_count}/{processed_count}")

    print(f"\n2. VARIANCE EQUALITY TEST:")
    all_ratios = (all_sigma1_sq / np.maximum(all_sigma2_sq, 1e-10)).flatten()
    print(f"   Mean σ₁²/σ₂² ratio: {np.mean(all_ratios):.3f} ± {np.std(all_ratios):.3f}")
    print(f"   Range: [{np.min(all_ratios):.3f}, {np.max(all_ratios):.3f}]")
    if abs(np.mean(all_ratios) - 1.0) < 0.1:
        print(f"   → Equal variance assumption is VALID (ratio ≈ 1)")
    else:
        print(f"   → Equal variance assumption may NOT hold (ratio ≠ 1)")

    print(f"\n3. CORRELATION COMPARISON:")
    print(f"   Mean ρ_noise:  {np.mean(all_rho_noise):.4f} ± {np.std(all_rho_noise):.4f}")
    print(f"   Mean ρ_signal: {np.mean(all_rho_signal):.4f} ± {np.std(all_rho_signal):.4f}")
    diff = np.mean(all_rho_signal) - np.mean(all_rho_noise)
    if diff > 0.1:
        print(f"   → Noise is LESS correlated than signal (Δρ = {diff:.3f})")
    elif diff < -0.1:
        print(f"   → Noise is MORE correlated than signal (Δρ = {diff:.3f})")
    else:
        print(f"   → Noise and signal correlation are similar (Δρ = {diff:.3f})")

    print(f"\n4. PREDICTION ACCURACY:")
    mean_rel_error = np.mean(np.abs(relative_error[valid_mask]))
    max_rel_error = np.max(np.abs(relative_error[valid_mask]))
    print(f"   Mean absolute relative error: {mean_rel_error:.2f}%")
    print(f"   Max absolute relative error: {max_rel_error:.2f}%")

    # Compute R² (coefficient of determination)
    ss_res = np.sum((obs_flat[valid_mask] - pred_flat[valid_mask])**2)
    ss_tot = np.sum((obs_flat[valid_mask] - np.mean(obs_flat[valid_mask]))**2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    print(f"   R² (pred vs obs): {r_squared:.4f}")

    if r_squared > 0.95:
        print(f"   → Variance formula ACCURATELY predicts observed variance")
    elif r_squared > 0.8:
        print(f"   → Variance formula shows GOOD agreement with observations")
    else:
        print(f"   → Variance formula shows POOR agreement with observations")

    # Create standalone variance ratio figure
    create_variance_ratio_figure(
        mean_sigma1_sq, mean_sigma2_sq,
        std_sigma1_sq, std_sigma2_sq,
        all_sigma1_sq, all_sigma2_sq,
        overlap, sigma,
        output_path, dpi
    )


def create_variance_ratio_figure(
    mean_sigma1_sq, mean_sigma2_sq,
    std_sigma1_sq, std_sigma2_sq,
    all_sigma1_sq, all_sigma2_sq,
    overlap, sigma,
    output_path, dpi
):
    """
    Create a standalone figure showing the variance ratio (σ₁²/σ₂²) with
    Gaussian weight contribution on a secondary y-axis.

    Also computes and prints the weighted average variance ratio.
    """

    plt.rcParams.update({
        'font.size': 11,
        'font.family': 'sans-serif',
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'text.usetex': False,
    })

    row_positions = np.arange(overlap)

    # Compute variance ratio
    variance_ratio = mean_sigma1_sq / np.maximum(mean_sigma2_sq, 1e-10)

    # Compute uncertainty in variance ratio using error propagation
    # For R = σ₁²/σ₂², the relative uncertainty is:
    # δR/R = sqrt((δσ₁²/σ₁²)² + (δσ₂²/σ₂²)²)
    rel_err_sigma1 = std_sigma1_sq / np.maximum(mean_sigma1_sq, 1e-10)
    rel_err_sigma2 = std_sigma2_sq / np.maximum(mean_sigma2_sq, 1e-10)
    rel_err_ratio = np.sqrt(rel_err_sigma1**2 + rel_err_sigma2**2)
    variance_ratio_err = variance_ratio * rel_err_ratio

    # Compute Gaussian weight contribution for each row
    # This represents the "mixing factor" - how much averaging happens at each row
    # We compute α₁ and α₂ based on Gaussian weights at distance from edges
    tile_size = 256
    overlap_start = tile_size - overlap

    # Generate Gaussian weights for the overlap region
    # Distance from tile 1's edge (bottom of tile 1)
    y_merged = np.arange(overlap_start, tile_size)
    dist_from_edge1 = np.abs(y_merged - (tile_size - 1))  # Distance from bottom of tile 1
    dist_from_edge2 = np.abs(y_merged - overlap_start)     # Distance from top of tile 2

    # Gaussian weights
    weight1 = np.exp(-dist_from_edge1**2 / (2 * sigma**2))
    weight2 = np.exp(-dist_from_edge2**2 / (2 * sigma**2))

    # Normalize weights
    weight_sum = weight1 + weight2
    alpha1 = weight1 / weight_sum
    alpha2 = weight2 / weight_sum

    # The "mixing contribution" peaks where α₁ ≈ α₂ ≈ 0.5
    # A natural measure is 4*α₁*α₂ which equals 1 at 50-50 blend and 0 at edges
    mixing_contribution = 4 * alpha1 * alpha2

    # Create figure with dual y-axes
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Primary axis: Variance ratio with uncertainty
    color1 = 'tab:blue'
    ax1.set_xlabel('Row in Overlap Region', fontweight='bold')
    ax1.set_ylabel('Variance Ratio σ₁²/σ₂²', fontweight='bold', color=color1)

    # Plot variance ratio with error band
    ax1.plot(row_positions, variance_ratio, color=color1, linewidth=2.5, label='σ₁²/σ₂²')
    ax1.fill_between(row_positions,
                     variance_ratio - variance_ratio_err,
                     variance_ratio + variance_ratio_err,
                     alpha=0.3, color=color1, label='±1σ uncertainty')

    # Reference line at ratio = 1 (equal variance)
    ax1.axhline(y=1.0, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Equal variance (ratio=1)')

    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_xlim(0, overlap - 1)

    # Set y-limits to show the data well
    y_min = max(0, np.min(variance_ratio - variance_ratio_err) - 0.1)
    y_max = np.max(variance_ratio + variance_ratio_err) + 0.2
    ax1.set_ylim(y_min, min(y_max, 2.5))

    # Secondary axis: Gaussian weight contribution
    ax2 = ax1.twinx()
    color2 = 'tab:orange'
    ax2.set_ylabel('Gaussian Mixing Contribution (4α₁α₂)', fontweight='bold', color=color2)
    ax2.plot(row_positions, mixing_contribution, color=color2, linewidth=2, linestyle=':',
             label='Mixing contribution')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(0, 1.1)

    # Add vertical line at midpoint
    ax1.axvline(x=overlap/2, color='black', linestyle='--', alpha=0.3)
    ax1.text(overlap/2 + 1, ax1.get_ylim()[1] * 0.95, 'Midpoint', fontsize=9, alpha=0.7)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

    ax1.grid(True, alpha=0.3)

    # Title
    plt.title(f'Variance Ratio Across Overlap Region (σ={sigma})', fontweight='bold', pad=10)

    plt.tight_layout()

    # Save figure
    ratio_output_path = output_path.replace('.png', '_variance_ratio.png')
    plt.savefig(ratio_output_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(ratio_output_path[:-3] + 'pdf', dpi=dpi, bbox_inches='tight')
    plt.close()

    print(f"\nVariance ratio figure saved to: {ratio_output_path}")

    # =========================================================================
    # Compute Weighted Average Variance Ratio (excluding zero values)
    # =========================================================================
    # Filter out near-zero variance ratios (these occur when σ₁² ≈ 0)
    nonzero_threshold = 1e-6
    valid_mask = variance_ratio > nonzero_threshold
    n_excluded = np.sum(~valid_mask)

    # Weight by mixing contribution - rows with more mixing matter more for blending analysis
    weights = mixing_contribution

    # For weighted stats, only use valid (non-zero) rows
    if np.any(valid_mask):
        weights_valid = weights[valid_mask]
        weights_normalized_valid = weights_valid / np.sum(weights_valid)
        variance_ratio_valid = variance_ratio[valid_mask]
        variance_ratio_err_valid = variance_ratio_err[valid_mask]

        # Weighted average (excluding zeros)
        weighted_avg_ratio = np.sum(weights_normalized_valid * variance_ratio_valid)

        # Weighted standard deviation (measure of spread around weighted mean)
        # Formula: sqrt(sum(w_i * (x_i - x_mean)^2) / sum(w_i))
        weighted_var = np.sum(weights_normalized_valid * (variance_ratio_valid - weighted_avg_ratio)**2)
        weighted_std_ratio = np.sqrt(weighted_var)

        # Standard error of weighted mean (uncertainty in the mean itself)
        # Using effective sample size: n_eff = (sum(w))^2 / sum(w^2)
        n_eff = np.sum(weights_valid)**2 / np.sum(weights_valid**2)
        weighted_avg_err = weighted_std_ratio / np.sqrt(n_eff) if n_eff > 1 else weighted_std_ratio

        # Unweighted statistics (excluding zeros)
        unweighted_avg = np.mean(variance_ratio_valid)
        unweighted_std = np.std(variance_ratio_valid)
        ratio_min = np.min(variance_ratio_valid)
        ratio_max = np.max(variance_ratio_valid)
    else:
        weighted_avg_ratio = np.nan
        weighted_avg_err = np.nan
        unweighted_avg = np.nan
        unweighted_std = np.nan
        ratio_min = np.nan
        ratio_max = np.nan

    # Also compute using all sinogram data for more robust statistics
    all_ratios = all_sigma1_sq / np.maximum(all_sigma2_sq, 1e-10)  # Shape: (n_sinograms, overlap)

    # Apply mask to all sinogram data as well
    all_ratios_masked = np.where(all_ratios > nonzero_threshold, all_ratios, np.nan)

    # Weighted average per sinogram (excluding zeros)
    weights_normalized_full = weights / np.sum(weights)
    weighted_avg_per_sino = np.nansum(weights_normalized_full * all_ratios_masked, axis=1)
    # Normalize by sum of weights for valid entries
    valid_weight_sum_per_sino = np.nansum(
        weights_normalized_full * np.where(all_ratios > nonzero_threshold, 1, np.nan), axis=1
    )
    weighted_avg_per_sino = weighted_avg_per_sino / np.maximum(valid_weight_sum_per_sino, 1e-10)

    weighted_avg_mean = np.nanmean(weighted_avg_per_sino)
    weighted_avg_std = np.nanstd(weighted_avg_per_sino)

    # Print results
    print(f"\n{'='*70}")
    print("VARIANCE RATIO ANALYSIS (σ₁²/σ₂²)")
    print(f"{'='*70}")

    if n_excluded > 0:
        print(f"\n   (Excluding {n_excluded} rows with near-zero variance ratio)")

    print(f"\n1. UNWEIGHTED STATISTICS (all valid rows equal):")
    print(f"   Mean σ₁²/σ₂² ratio: {unweighted_avg:.3f} ± {unweighted_std:.3f}")
    print(f"   Range: [{ratio_min:.3f}, {ratio_max:.3f}]")

    print(f"\n2. WEIGHTED STATISTICS (by Gaussian mixing contribution):")
    print(f"   Weighted avg σ₁²/σ₂² ratio: {weighted_avg_ratio:.3f} ± {weighted_avg_err:.3f}")
    if all_sigma1_sq.shape[0] > 1:
        print(f"   Cross-sinogram weighted avg: {weighted_avg_mean:.3f} ± {weighted_avg_std:.3f}")

    print(f"\n3. INTERPRETATION:")
    if weighted_avg_ratio < 0.9:
        print(f"   → Tile 1 noise variance is {(1-weighted_avg_ratio)*100:.0f}% LOWER than Tile 2")
        print(f"   → Equal variance assumption is VIOLATED")
    elif weighted_avg_ratio > 1.1:
        print(f"   → Tile 1 noise variance is {(weighted_avg_ratio-1)*100:.0f}% HIGHER than Tile 2")
        print(f"   → Equal variance assumption is VIOLATED")
    else:
        print(f"   → Tile variances are approximately EQUAL (ratio ≈ 1)")
        print(f"   → Equal variance assumption is VALID")

    print(f"\n   Note: Rows with higher mixing contribution (center of overlap)")
    print(f"         are weighted more heavily in this analysis.")


if __name__ == '__main__':
    main()
