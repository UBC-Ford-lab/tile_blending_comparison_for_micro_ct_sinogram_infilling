#!/usr/bin/env python3
"""
Quick validation test for the 'nearest' blend mode implementation.
This verifies that NO averaging occurs in overlap regions.
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # sets up sys.path and defines paths

# Import the TileMerger class
from merge_tiles import TileMerger


def test_nearest_mode():
    """Test that nearest mode does NOT average pixels."""

    print("="*70)
    print("Testing 'nearest' blend mode - NO averaging validation")
    print("="*70)

    # Create test tiles with distinct values
    tile_size = 256
    overlap = 32

    # Tile 1: all pixels = 100
    tile1 = np.full((tile_size, tile_size), 100.0)

    # Tile 2: all pixels = 200
    tile2 = np.full((tile_size, tile_size), 200.0)

    # Test overlap region (tiles at [0:256] and [224:480])
    output_shape = (256, 480)

    tile_info = {
        'tile_size': tile_size,
        'overlap': overlap,
        'tiles': [
            {'y_start': 0, 'y_end': 256, 'x_start': 0, 'x_end': 256},
            {'y_start': 0, 'y_end': 256, 'x_start': 224, 'x_end': 480}
        ]
    }

    tiles = [tile1, tile2]

    # Test 'nearest' mode
    print("\n1. Testing NEAREST mode (should have NO averaging)...")
    merger_nearest = TileMerger(blend_mode='nearest')
    result_nearest = merger_nearest.merge_tiles(tiles, tile_info, output_shape)

    # Check overlap region [224:256]
    overlap_region = result_nearest[:, 224:256]
    unique_values = np.unique(overlap_region)

    print(f"   Overlap region unique values: {unique_values}")
    print(f"   Expected: [100, 200] (NO intermediate values)")

    # Verify NO averaging (should only have 100 or 200, not values in between)
    has_averaging = np.any((unique_values > 100) & (unique_values < 200))

    if has_averaging:
        print("   FAILED: Found averaged values (blending detected)!")
        return False
    else:
        print("   PASSED: No averaging detected (pure tile selection)")

    # Test 'gaussian' mode for comparison
    print("\n2. Testing GAUSSIAN mode (should have averaging)...")
    merger_gaussian = TileMerger(blend_mode='gaussian', gaussian_sigma=8.0)
    result_gaussian = merger_gaussian.merge_tiles(tiles, tile_info, output_shape)

    overlap_region_gaussian = result_gaussian[:, 224:256]
    unique_values_gaussian = np.unique(overlap_region_gaussian)

    print(f"   Overlap region value range: [{overlap_region_gaussian.min():.1f}, {overlap_region_gaussian.max():.1f}]")
    print(f"   Expected: values between 100 and 200 (due to blending)")

    has_blending = np.any((overlap_region_gaussian > 100) & (overlap_region_gaussian < 200))

    if not has_blending:
        print("   WARNING: Gaussian mode not blending as expected")
    else:
        print("   PASSED: Gaussian blending detected as expected")

    # Test 'linear' mode
    print("\n3. Testing LINEAR mode (should have some averaging)...")
    merger_linear = TileMerger(blend_mode='linear')
    result_linear = merger_linear.merge_tiles(tiles, tile_info, output_shape)

    overlap_region_linear = result_linear[:, 224:256]

    print(f"   Overlap region value range: [{overlap_region_linear.min():.1f}, {overlap_region_linear.max():.1f}]")
    print(f"   Expected: values between 100 and 200 (linear ramp)")

    has_linear_blend = np.any((overlap_region_linear > 100) & (overlap_region_linear < 200))

    if not has_linear_blend:
        print("   WARNING: Linear mode not blending as expected")
    else:
        print("   PASSED: Linear blending detected as expected")

    # Compare noise reduction
    print("\n4. Quantitative comparison:")
    print(f"   NEAREST mode - std dev in overlap: {np.std(overlap_region):.2f}")
    print(f"   LINEAR mode  - std dev in overlap: {np.std(overlap_region_linear):.2f}")
    print(f"   GAUSSIAN mode - std dev in overlap: {np.std(overlap_region_gaussian):.2f}")

    print("\n" + "="*70)
    if not has_averaging:
        print("VALIDATION SUCCESSFUL: 'nearest' mode works correctly!")
        print("   No averaging detected - preserves true model output")
        print("="*70)
        return True
    else:
        print("VALIDATION FAILED: 'nearest' mode is averaging!")
        print("="*70)
        return False


if __name__ == '__main__':
    success = test_nearest_mode()
    sys.exit(0 if success else 1)
