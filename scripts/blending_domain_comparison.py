#!/usr/bin/env python3
"""
DeepFill v2 Blending Method Domain Comparison Script
=====================================================

This script computes SSIM and PSNR metrics to compare two blending methods
(Gaussian and Nearest-neighbor) used for merging DeepFill v2 infilled tiles.

Compares across two domains:
1. Sinogram domain - Individual sinogram slices (2D images)
2. Reconstruction domain - 3D CT reconstruction volumes

For each domain, both blending methods are compared against:
- Ground truth (GT) data

Outputs include:
- Mean, std, min, max statistics with uncertainty quantification
- Per-slice metric arrays for detailed analysis
- Summary text file with all results

Author: Claude (Anthropic)
Date: 2025-12-12
"""

import argparse
import os
import re
import numpy as np
import torch
from torchmetrics.functional.image.ssim import structural_similarity_index_measure
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # sets up sys.path and defines paths

from ct_core import vff_io

# Try to import PIL for PNG loading
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("Warning: PIL not available, will use matplotlib for image loading")
    import matplotlib.pyplot as plt


def parse_args():
    """Parse command line arguments with sensible defaults for blending comparison."""
    p = argparse.ArgumentParser(
        description="Compare SSIM and PSNR between Gaussian and Nearest blending methods for DeepFill v2"
    )

    # Ground truth paths
    p.add_argument(
        '--gt_sinogram_folder',
        type=str,
        default=str(config.GT_SINOGRAM_DIR),
        help='Folder containing ground truth sinograms (PNG files)'
    )
    p.add_argument(
        '--gt_recon_file',
        type=str,
        default=str(config.GT_RECON_FILE),
        help='Ground truth reconstruction VFF file'
    )

    # Gaussian blending paths
    p.add_argument(
        '--gaussian_sinogram_folder',
        type=str,
        default=str(config.GAUSSIAN_SINOGRAM_DIR),
        help='Folder containing Gaussian-blended infilled sinograms (PNG files)'
    )
    p.add_argument(
        '--gaussian_recon_file',
        type=str,
        default=str(config.GAUSSIAN_RECON_FILE),
        help='Gaussian-blended reconstruction VFF file'
    )

    # Nearest blending paths
    p.add_argument(
        '--nearest_sinogram_folder',
        type=str,
        default=str(config.NEAREST_SINOGRAM_DIR),
        help='Folder containing Nearest-blended infilled sinograms (PNG files)'
    )
    p.add_argument(
        '--nearest_recon_file',
        type=str,
        default=str(config.NEAREST_RECON_FILE),
        help='Nearest-blended reconstruction VFF file'
    )

    # Output settings
    p.add_argument(
        '--output_dir',
        type=str,
        default=str(config.RESULTS_DIR),
        help='Directory to save output results'
    )
    p.add_argument(
        '--device',
        type=str,
        default='cuda:0' if torch.cuda.is_available() else 'cpu',
        help='Device to use for computations'
    )

    return p.parse_args()


def compute_ssim(gt: torch.Tensor, pred: torch.Tensor) -> float:
    """
    Compute SSIM between gt and pred tensors.

    Args:
        gt: Ground truth tensor
        pred: Predicted tensor

    Returns:
        SSIM value as float
    """
    gt = gt.float()
    pred = pred.float()

    # Check for invalid values
    if torch.any(torch.isnan(gt)) or torch.any(torch.isnan(pred)):
        print("Warning: NaN values detected in input tensors")
        return 0.0

    if torch.any(torch.isinf(gt)) or torch.any(torch.isinf(pred)):
        print("Warning: Inf values detected in input tensors")
        return 0.0

    # Add batch and channel dimensions if needed
    if gt.ndim == 2:
        gt = gt.unsqueeze(0).unsqueeze(0)
        pred = pred.unsqueeze(0).unsqueeze(0)
    elif gt.ndim == 3:
        gt = gt.unsqueeze(0)
        pred = pred.unsqueeze(0)

    # Compute data range from both tensors
    combined_min = torch.min(torch.min(gt), torch.min(pred))
    combined_max = torch.max(torch.max(gt), torch.max(pred))
    data_range = float(combined_max - combined_min)

    # Handle edge case where data_range is 0
    if data_range == 0:
        if torch.allclose(gt, pred, atol=1e-8):
            return 1.0
        else:
            return 0.0

    data_range = max(data_range, 1e-8)

    try:
        ssim_vals = structural_similarity_index_measure(pred, gt, data_range=data_range)

        if torch.isnan(ssim_vals) or torch.isinf(ssim_vals):
            print(f"Warning: SSIM computation returned {ssim_vals}")
            return 0.0

        return ssim_vals.mean().item()
    except Exception as e:
        print(f"Error in SSIM computation: {e}")
        return 0.0


def compute_psnr(gt: torch.Tensor, pred: torch.Tensor, max_val=None) -> float:
    """
    Compute PSNR between gt and pred tensors.

    Args:
        gt: Ground truth tensor
        pred: Predicted tensor
        max_val: Optional maximum value for PSNR computation

    Returns:
        PSNR value in dB as float
    """
    gt = gt.float()
    pred = pred.float()

    # Check for invalid values
    if torch.any(torch.isnan(gt)) or torch.any(torch.isnan(pred)):
        print("Warning: NaN values detected in input tensors")
        return 0.0

    if torch.any(torch.isinf(gt)) or torch.any(torch.isinf(pred)):
        print("Warning: Inf values detected in input tensors")
        return 0.0

    # Compute MSE
    mse = torch.mean((gt - pred) ** 2)

    epsilon = 1e-10
    if mse < epsilon:
        return 100.0  # Cap PSNR at 100 dB for near-perfect reconstruction

    if max_val is None:
        max_val = torch.max(torch.max(gt), torch.max(pred))

    if max_val == 0:
        if mse == 0:
            return 100.0
        else:
            return 0.0

    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))

    if torch.isnan(psnr):
        print(f"Warning: PSNR computation returned NaN")
        return 0.0

    if torch.isinf(psnr) or psnr > 100.0:
        return 100.0

    return psnr.item()


def natural_sort_key(text):
    """Natural sorting key to handle numerical sequences in filenames"""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', text)]


def load_image(path: str) -> np.ndarray:
    """Load image from path as numpy array."""
    if HAS_PIL:
        img = Image.open(path)
        return np.array(img, dtype=np.float32)
    else:
        img = plt.imread(path)
        if img.dtype == np.uint8:
            return img.astype(np.float32)
        elif img.dtype == np.uint16:
            return img.astype(np.float32)
        else:
            return img.astype(np.float32) * 255.0


class BlendingSinogramDataset(Dataset):
    """Dataset for loading sinogram triplets (GT, Gaussian, Nearest)"""

    def __init__(self, gt_folder: str, gaussian_folder: str, nearest_folder: str):
        """
        Initialize sinogram dataset for blending comparison.

        Args:
            gt_folder: Path to ground truth sinogram folder
            gaussian_folder: Path to Gaussian-blended sinogram folder
            nearest_folder: Path to Nearest-blended sinogram folder
        """
        # Validate folders exist
        for name, folder in [('GT', gt_folder), ('Gaussian', gaussian_folder), ('Nearest', nearest_folder)]:
            if not os.path.exists(folder):
                raise ValueError(f"{name} sinogram folder does not exist: {folder}")

        # Get common files across all three folders
        gt_files = set(f for f in os.listdir(gt_folder) if f.endswith('.png'))
        gaussian_files = set(f for f in os.listdir(gaussian_folder) if f.endswith('.png'))
        nearest_files = set(f for f in os.listdir(nearest_folder) if f.endswith('.png'))

        common_files = gt_files & gaussian_files & nearest_files
        self.files = sorted(list(common_files), key=natural_sort_key)

        self.gt_folder = gt_folder
        self.gaussian_folder = gaussian_folder
        self.nearest_folder = nearest_folder

        # Check shapes
        if len(self.files) > 0:
            gt_sample = load_image(os.path.join(gt_folder, self.files[0]))
            gauss_sample = load_image(os.path.join(gaussian_folder, self.files[0]))
            near_sample = load_image(os.path.join(nearest_folder, self.files[0]))

            print(f"  GT shape: {gt_sample.shape}")
            print(f"  Gaussian shape: {gauss_sample.shape}")
            print(f"  Nearest shape: {near_sample.shape}")

            if gt_sample.shape != gauss_sample.shape or gt_sample.shape != near_sample.shape:
                print(f"  Note: Shape mismatch detected. GT will be center-cropped to match.")

        print(f"  Found {len(self.files)} common sinogram files")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        Get a sinogram triplet.

        Returns:
            Tuple of (filename, gt_sinogram, gaussian_sinogram, nearest_sinogram)
        """
        fname = self.files[idx]

        gt = load_image(os.path.join(self.gt_folder, fname))
        gaussian = load_image(os.path.join(self.gaussian_folder, fname))
        nearest = load_image(os.path.join(self.nearest_folder, fname))

        # Handle shape mismatch: center-crop GT to match infilled dimensions
        if gt.shape != gaussian.shape:
            gt_h, gt_w = gt.shape[:2]
            target_h, target_w = gaussian.shape[:2]

            h_offset = (gt_h - target_h) // 2
            w_offset = (gt_w - target_w) // 2

            if gt_h >= target_h and gt_w >= target_w:
                gt = gt[h_offset:h_offset + target_h, w_offset:w_offset + target_w]
            else:
                raise ValueError(
                    f"Unexpected shape mismatch for {fname}: GT {gt.shape} vs Target {gaussian.shape}"
                )

        return fname, gt, gaussian, nearest


def compute_sinogram_domain_metrics(gt_folder: str, gaussian_folder: str, nearest_folder: str) -> dict:
    """
    Compute SSIM and PSNR in the sinogram domain for both blending methods.

    Args:
        gt_folder: Path to ground truth sinogram folder
        gaussian_folder: Path to Gaussian-blended sinogram folder
        nearest_folder: Path to Nearest-blended sinogram folder

    Returns:
        Dictionary with metric arrays for both methods
    """
    print("\n" + "=" * 80)
    print("SINOGRAM DOMAIN METRICS")
    print("=" * 80)
    print(f"  GT folder: {gt_folder}")
    print(f"  Gaussian folder: {gaussian_folder}")
    print(f"  Nearest folder: {nearest_folder}")

    results = {
        'gaussian_ssim': [],
        'gaussian_psnr': [],
        'nearest_ssim': [],
        'nearest_psnr': []
    }

    try:
        ds = BlendingSinogramDataset(gt_folder, gaussian_folder, nearest_folder)
        dl = DataLoader(ds, batch_size=None, num_workers=4, pin_memory=True)

        for fname, gt, gaussian, nearest in tqdm(dl, total=len(ds), desc="  Computing sinogram metrics"):
            if isinstance(gt, np.ndarray):
                gt_tensor = torch.from_numpy(gt)
            else:
                gt_tensor = gt

            if isinstance(gaussian, np.ndarray):
                gaussian_tensor = torch.from_numpy(gaussian)
            else:
                gaussian_tensor = gaussian

            if isinstance(nearest, np.ndarray):
                nearest_tensor = torch.from_numpy(nearest)
            else:
                nearest_tensor = nearest

            # Gaussian vs GT
            results['gaussian_ssim'].append(compute_ssim(gt_tensor, gaussian_tensor))
            results['gaussian_psnr'].append(compute_psnr(gt_tensor, gaussian_tensor))

            # Nearest vs GT
            results['nearest_ssim'].append(compute_ssim(gt_tensor, nearest_tensor))
            results['nearest_psnr'].append(compute_psnr(gt_tensor, nearest_tensor))

    except Exception as e:
        print(f"  Error during sinogram metric computation: {e}")
        raise

    # Convert to numpy arrays
    for key in results:
        results[key] = np.array(results[key])

    return results


def compute_reconstruction_domain_metrics(
    gt_recon_file: str,
    gaussian_recon_file: str,
    nearest_recon_file: str
) -> dict:
    """
    Compute SSIM and PSNR in the reconstruction domain for both blending methods.

    Args:
        gt_recon_file: Path to ground truth reconstruction VFF file
        gaussian_recon_file: Path to Gaussian-blended reconstruction VFF file
        nearest_recon_file: Path to Nearest-blended reconstruction VFF file

    Returns:
        Dictionary with metric arrays for both methods
    """
    print("\n" + "=" * 80)
    print("RECONSTRUCTION DOMAIN METRICS")
    print("=" * 80)

    results = {}

    # Validate GT file exists
    if not os.path.exists(gt_recon_file):
        raise FileNotFoundError(f"GT reconstruction file not found: {gt_recon_file}")

    # Load GT reconstruction
    print("  Loading ground truth reconstruction...")
    try:
        _, gt_recon = vff_io.read_vff(gt_recon_file, verbose=False)
        gt_recon = gt_recon.byteswap().view(gt_recon.dtype.newbyteorder()).astype(np.float32)
        print(f"  GT reconstruction shape: {gt_recon.shape}")
    except Exception as e:
        print(f"  Error loading GT reconstruction: {e}")
        raise

    # Load and compute metrics for Gaussian reconstruction
    if os.path.exists(gaussian_recon_file):
        print("  Loading Gaussian-blended reconstruction...")
        try:
            _, gaussian_recon = vff_io.read_vff(gaussian_recon_file, verbose=False)
            gaussian_recon = gaussian_recon.byteswap().view(gaussian_recon.dtype.newbyteorder()).astype(np.float32)
            print(f"  Gaussian reconstruction shape: {gaussian_recon.shape}")

            if gt_recon.shape == gaussian_recon.shape:
                print(f"  Computing Gaussian metrics for {gt_recon.shape[0]} slices...")
                gaussian_ssim_values = []
                gaussian_psnr_values = []

                for slice_idx in tqdm(range(gt_recon.shape[0]), desc="  Gaussian metrics"):
                    gt_slice = torch.from_numpy(gt_recon[slice_idx])
                    gaussian_slice = torch.from_numpy(gaussian_recon[slice_idx])

                    gaussian_ssim_values.append(compute_ssim(gt_slice, gaussian_slice))
                    gaussian_psnr_values.append(compute_psnr(gt_slice, gaussian_slice))

                results['gaussian_ssim'] = np.array(gaussian_ssim_values)
                results['gaussian_psnr'] = np.array(gaussian_psnr_values)
            else:
                print(f"  Warning: Shape mismatch - GT: {gt_recon.shape}, Gaussian: {gaussian_recon.shape}")
        except Exception as e:
            print(f"  Error processing Gaussian reconstruction: {e}")
    else:
        print(f"  Warning: Gaussian reconstruction file not found: {gaussian_recon_file}")

    # Load and compute metrics for Nearest reconstruction
    if os.path.exists(nearest_recon_file):
        print("  Loading Nearest-blended reconstruction...")
        try:
            _, nearest_recon = vff_io.read_vff(nearest_recon_file, verbose=False)
            nearest_recon = nearest_recon.byteswap().view(nearest_recon.dtype.newbyteorder()).astype(np.float32)
            print(f"  Nearest reconstruction shape: {nearest_recon.shape}")

            if gt_recon.shape == nearest_recon.shape:
                print(f"  Computing Nearest metrics for {gt_recon.shape[0]} slices...")
                nearest_ssim_values = []
                nearest_psnr_values = []

                for slice_idx in tqdm(range(gt_recon.shape[0]), desc="  Nearest metrics"):
                    gt_slice = torch.from_numpy(gt_recon[slice_idx])
                    nearest_slice = torch.from_numpy(nearest_recon[slice_idx])

                    nearest_ssim_values.append(compute_ssim(gt_slice, nearest_slice))
                    nearest_psnr_values.append(compute_psnr(gt_slice, nearest_slice))

                results['nearest_ssim'] = np.array(nearest_ssim_values)
                results['nearest_psnr'] = np.array(nearest_psnr_values)
            else:
                print(f"  Warning: Shape mismatch - GT: {gt_recon.shape}, Nearest: {nearest_recon.shape}")
        except Exception as e:
            print(f"  Error processing Nearest reconstruction: {e}")
    else:
        print(f"  Warning: Nearest reconstruction file not found: {nearest_recon_file}")

    return results


def format_metric_stats(values: np.ndarray, metric_type: str = "SSIM") -> str:
    """
    Format metric statistics as a string with mean +/- std and range.

    Args:
        values: Array of metric values
        metric_type: Type of metric (SSIM or PSNR)

    Returns:
        Formatted string with statistics
    """
    if len(values) == 0:
        return "No values computed"

    mean_val = values.mean()
    std_val = values.std()
    min_val = values.min()
    max_val = values.max()
    n = len(values)

    # Standard error of the mean
    sem = std_val / np.sqrt(n)

    if metric_type == "PSNR":
        return (f"{mean_val:.2f} +/- {std_val:.2f} dB "
                f"(SEM: {sem:.3f}, range: [{min_val:.2f}, {max_val:.2f}], n={n})")
    else:
        return (f"{mean_val:.4f} +/- {std_val:.4f} "
                f"(SEM: {sem:.5f}, range: [{min_val:.4f}, {max_val:.4f}], n={n})")


def print_comparison_table(sino_metrics: dict, recon_metrics: dict):
    """Print a formatted comparison table of metrics."""
    print("\n" + "=" * 100)
    print("BLENDING METHOD COMPARISON SUMMARY")
    print("=" * 100)

    # Sinogram Domain
    print("\nSINOGRAM DOMAIN (vs GT):")
    print("-" * 100)
    print(f"{'Method':<15} {'SSIM':<50} {'PSNR':<50}")
    print("-" * 100)

    if 'gaussian_ssim' in sino_metrics and len(sino_metrics['gaussian_ssim']) > 0:
        print(f"{'Gaussian':<15} "
              f"{format_metric_stats(sino_metrics['gaussian_ssim'], 'SSIM'):<50} "
              f"{format_metric_stats(sino_metrics['gaussian_psnr'], 'PSNR'):<50}")

    if 'nearest_ssim' in sino_metrics and len(sino_metrics['nearest_ssim']) > 0:
        print(f"{'Nearest':<15} "
              f"{format_metric_stats(sino_metrics['nearest_ssim'], 'SSIM'):<50} "
              f"{format_metric_stats(sino_metrics['nearest_psnr'], 'PSNR'):<50}")

    # Reconstruction Domain
    print("\nRECONSTRUCTION DOMAIN (vs GT):")
    print("-" * 100)
    print(f"{'Method':<15} {'SSIM':<50} {'PSNR':<50}")
    print("-" * 100)

    if 'gaussian_ssim' in recon_metrics and len(recon_metrics['gaussian_ssim']) > 0:
        print(f"{'Gaussian':<15} "
              f"{format_metric_stats(recon_metrics['gaussian_ssim'], 'SSIM'):<50} "
              f"{format_metric_stats(recon_metrics['gaussian_psnr'], 'PSNR'):<50}")

    if 'nearest_ssim' in recon_metrics and len(recon_metrics['nearest_ssim']) > 0:
        print(f"{'Nearest':<15} "
              f"{format_metric_stats(recon_metrics['nearest_ssim'], 'SSIM'):<50} "
              f"{format_metric_stats(recon_metrics['nearest_psnr'], 'PSNR'):<50}")

    # Compute and print differences
    print("\n" + "-" * 100)
    print("DIFFERENCE (Gaussian - Nearest):")
    print("-" * 100)

    if ('gaussian_ssim' in sino_metrics and 'nearest_ssim' in sino_metrics and
        len(sino_metrics['gaussian_ssim']) > 0 and len(sino_metrics['nearest_ssim']) > 0):
        ssim_diff = sino_metrics['gaussian_ssim'].mean() - sino_metrics['nearest_ssim'].mean()
        psnr_diff = sino_metrics['gaussian_psnr'].mean() - sino_metrics['nearest_psnr'].mean()
        print(f"{'Sinogram':<15} SSIM diff: {ssim_diff:+.4f}, PSNR diff: {psnr_diff:+.2f} dB")

    if ('gaussian_ssim' in recon_metrics and 'nearest_ssim' in recon_metrics and
        len(recon_metrics['gaussian_ssim']) > 0 and len(recon_metrics['nearest_ssim']) > 0):
        ssim_diff = recon_metrics['gaussian_ssim'].mean() - recon_metrics['nearest_ssim'].mean()
        psnr_diff = recon_metrics['gaussian_psnr'].mean() - recon_metrics['nearest_psnr'].mean()
        print(f"{'Reconstruction':<15} SSIM diff: {ssim_diff:+.4f}, PSNR diff: {psnr_diff:+.2f} dB")

    print("=" * 100)


def save_results(sino_metrics: dict, recon_metrics: dict, output_dir: str):
    """
    Save results to text file and numpy arrays.

    Args:
        sino_metrics: Dictionary of sinogram domain metrics
        recon_metrics: Dictionary of reconstruction domain metrics
        output_dir: Output directory path
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save summary text file
    output_file = os.path.join(output_dir, 'blending_comparison_metrics.txt')

    with open(output_file, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("DEEPFILL v2 BLENDING METHOD COMPARISON RESULTS\n")
        f.write("Comparing Gaussian vs Nearest blending against Ground Truth\n")
        f.write("=" * 100 + "\n\n")

        # Sinogram Domain
        f.write("SINOGRAM DOMAIN METRICS\n")
        f.write("-" * 100 + "\n")

        if 'gaussian_ssim' in sino_metrics and len(sino_metrics['gaussian_ssim']) > 0:
            f.write(f"Gaussian SSIM: {format_metric_stats(sino_metrics['gaussian_ssim'], 'SSIM')}\n")
            f.write(f"Gaussian PSNR: {format_metric_stats(sino_metrics['gaussian_psnr'], 'PSNR')}\n")

        if 'nearest_ssim' in sino_metrics and len(sino_metrics['nearest_ssim']) > 0:
            f.write(f"Nearest SSIM:  {format_metric_stats(sino_metrics['nearest_ssim'], 'SSIM')}\n")
            f.write(f"Nearest PSNR:  {format_metric_stats(sino_metrics['nearest_psnr'], 'PSNR')}\n")

        f.write("\n")

        # Reconstruction Domain
        f.write("RECONSTRUCTION DOMAIN METRICS\n")
        f.write("-" * 100 + "\n")
        f.write("NOTE: Reconstruction metrics filtered to include only slices with PSNR < 26 dB\n")
        f.write("(Removes uninformative slices with near-perfect reconstruction)\n")
        f.write("-" * 100 + "\n")

        if 'gaussian_ssim' in recon_metrics and len(recon_metrics['gaussian_ssim']) > 0:
            f.write(f"Gaussian SSIM: {format_metric_stats(recon_metrics['gaussian_ssim'], 'SSIM')}\n")
            f.write(f"Gaussian PSNR: {format_metric_stats(recon_metrics['gaussian_psnr'], 'PSNR')}\n")

        if 'nearest_ssim' in recon_metrics and len(recon_metrics['nearest_ssim']) > 0:
            f.write(f"Nearest SSIM:  {format_metric_stats(recon_metrics['nearest_ssim'], 'SSIM')}\n")
            f.write(f"Nearest PSNR:  {format_metric_stats(recon_metrics['nearest_psnr'], 'PSNR')}\n")

        f.write("\n")

        # Differences
        f.write("DIFFERENCE (Gaussian - Nearest)\n")
        f.write("-" * 100 + "\n")

        if ('gaussian_ssim' in sino_metrics and 'nearest_ssim' in sino_metrics and
            len(sino_metrics['gaussian_ssim']) > 0 and len(sino_metrics['nearest_ssim']) > 0):
            ssim_diff = sino_metrics['gaussian_ssim'].mean() - sino_metrics['nearest_ssim'].mean()
            psnr_diff = sino_metrics['gaussian_psnr'].mean() - sino_metrics['nearest_psnr'].mean()
            f.write(f"Sinogram:       SSIM diff = {ssim_diff:+.4f}, PSNR diff = {psnr_diff:+.2f} dB\n")

        if ('gaussian_ssim' in recon_metrics and 'nearest_ssim' in recon_metrics and
            len(recon_metrics['gaussian_ssim']) > 0 and len(recon_metrics['nearest_ssim']) > 0):
            ssim_diff = recon_metrics['gaussian_ssim'].mean() - recon_metrics['nearest_ssim'].mean()
            psnr_diff = recon_metrics['gaussian_psnr'].mean() - recon_metrics['nearest_psnr'].mean()
            f.write(f"Reconstruction: SSIM diff = {ssim_diff:+.4f}, PSNR diff = {psnr_diff:+.2f} dB\n")

        f.write("\n" + "=" * 100 + "\n")

    print(f"\nResults saved to: {output_file}")

    # Save numpy arrays for further analysis
    np_file = os.path.join(output_dir, 'blending_comparison_metrics.npz')
    save_dict = {}

    for key, values in sino_metrics.items():
        save_dict[f'sino_{key}'] = values

    for key, values in recon_metrics.items():
        save_dict[f'recon_{key}'] = values

    np.savez(np_file, **save_dict)
    print(f"Numpy arrays saved to: {np_file}")


def main():
    """Main execution function."""
    args = parse_args()

    print("=" * 100)
    print("DEEPFILL v2 BLENDING METHOD DOMAIN COMPARISON")
    print("Comparing Gaussian vs Nearest blending against Ground Truth")
    print("=" * 100)
    print(f"Device: {args.device}")
    print(f"Output directory: {args.output_dir}")

    # Validate input paths
    print("\nValidating input paths...")

    missing_paths = []
    if not os.path.exists(args.gt_sinogram_folder):
        missing_paths.append(f"GT sinogram folder: {args.gt_sinogram_folder}")
    if not os.path.exists(args.gaussian_sinogram_folder):
        missing_paths.append(f"Gaussian sinogram folder: {args.gaussian_sinogram_folder}")
    if not os.path.exists(args.nearest_sinogram_folder):
        missing_paths.append(f"Nearest sinogram folder: {args.nearest_sinogram_folder}")
    if not os.path.exists(args.gt_recon_file):
        missing_paths.append(f"GT reconstruction file: {args.gt_recon_file}")
    if not os.path.exists(args.gaussian_recon_file):
        missing_paths.append(f"Gaussian reconstruction file: {args.gaussian_recon_file}")
    if not os.path.exists(args.nearest_recon_file):
        missing_paths.append(f"Nearest reconstruction file: {args.nearest_recon_file}")

    if missing_paths:
        print("WARNING: The following paths are missing:")
        for path in missing_paths:
            print(f"  - {path}")
        print("\nProceeding with available data...")

    # Compute sinogram domain metrics
    sino_metrics = {}
    if (os.path.exists(args.gt_sinogram_folder) and
        os.path.exists(args.gaussian_sinogram_folder) and
        os.path.exists(args.nearest_sinogram_folder)):
        sino_metrics = compute_sinogram_domain_metrics(
            args.gt_sinogram_folder,
            args.gaussian_sinogram_folder,
            args.nearest_sinogram_folder
        )
    else:
        print("\nSkipping sinogram domain metrics (missing folders)")

    # Compute reconstruction domain metrics
    recon_metrics = {}
    if os.path.exists(args.gt_recon_file):
        recon_metrics = compute_reconstruction_domain_metrics(
            args.gt_recon_file,
            args.gaussian_recon_file,
            args.nearest_recon_file
        )
    else:
        print("\nSkipping reconstruction domain metrics (missing GT file)")

    # Apply PSNR filtering to reconstruction domain (matching other domain_comparison.py scripts)
    # Filter out slices with PSNR >= 26 dB (uninformative "too good to be true" slices)
    if recon_metrics:
        print("\nApplying reconstruction domain filtering...")
        # Use whichever PSNR metric is available as the filter basis
        if 'gaussian_psnr' in recon_metrics and len(recon_metrics['gaussian_psnr']) > 0:
            original_count = len(recon_metrics['gaussian_psnr'])
            filter_mask = recon_metrics['gaussian_psnr'] < 26
            n_kept = filter_mask.sum()
            n_removed = original_count - n_kept

            print(f"  Filter: PSNR < 26 dB (using Gaussian PSNR)")
            print(f"  Slices kept: {n_kept}/{original_count} ({100*n_kept/original_count:.1f}%)")
            print(f"  Slices removed: {n_removed}/{original_count} ({100*n_removed/original_count:.1f}%)")

            # Apply filter to all reconstruction metrics
            for key in list(recon_metrics.keys()):
                if len(recon_metrics[key]) == original_count:
                    recon_metrics[key] = recon_metrics[key][filter_mask]
        elif 'nearest_psnr' in recon_metrics and len(recon_metrics['nearest_psnr']) > 0:
            # Fallback: use nearest PSNR if gaussian not available
            original_count = len(recon_metrics['nearest_psnr'])
            filter_mask = recon_metrics['nearest_psnr'] < 26
            n_kept = filter_mask.sum()
            n_removed = original_count - n_kept

            print(f"  Filter: PSNR < 26 dB (using Nearest PSNR)")
            print(f"  Slices kept: {n_kept}/{original_count} ({100*n_kept/original_count:.1f}%)")
            print(f"  Slices removed: {n_removed}/{original_count} ({100*n_removed/original_count:.1f}%)")

            # Apply filter to all reconstruction metrics
            for key in list(recon_metrics.keys()):
                if len(recon_metrics[key]) == original_count:
                    recon_metrics[key] = recon_metrics[key][filter_mask]
        else:
            print("  Warning: No PSNR metrics found, skipping filter")

    # Print comparison table
    print_comparison_table(sino_metrics, recon_metrics)

    # Save results
    save_results(sino_metrics, recon_metrics, args.output_dir)

    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETE")
    print("=" * 100)


if __name__ == '__main__':
    main()
