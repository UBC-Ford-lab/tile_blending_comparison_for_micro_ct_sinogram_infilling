# Description: This script compares the NPS, MTF, and NEQ of DeepFill v2 reconstructions
# using Nearest Priority blending vs Gaussian blending for tile merging.
# Written by Falk Wiegmann at the University of British Columbia in December 2024.

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # sets up sys.path and defines paths

from ct_core import vff_io as vff
from metric_calculators import nps_calculator as NPS_calculator
from metric_calculators import mtf_calculator as MTF_calculator
from metric_calculators import neq_calculator as NEQ_calculator


def create_blending_comparison():
    """
    Creates a publication-ready 2x2 comparison figure for DeepFill v2 reconstructions
    using different tile blending strategies (Nearest Priority vs Gaussian).

    Layout:
        (a) NPS comparison (log scale)    (b) NPS residual
        (c) MTF residual                  (d) NEQ residual

    Returns:
        fig: matplotlib figure object
    """
    from matplotlib.ticker import LogLocator, LogFormatterSciNotation

    # Define the VFF files to compare
    vff_files = [
        str(config.NEAREST_RECON_FILE),
        str(config.GAUSSIAN_RECON_FILE),
    ]

    # Define descriptive names for the blending methods
    dataset_names = [
        "Nearest Priority Blending",
        "Gaussian Blending",
    ]

    # Define colors with good contrast for publication
    colors = ['#2E86C1', '#E74C3C']  # Blue, Red

    # Common parameters
    pixel_size = 0.085  # mm

    # NPS calculation parameters
    nps_slice_range = np.concatenate((np.arange(204, 208), np.arange(216, 226)))  # homogeneous region slices

    # Define the ROIs over which to compute the NPS (y1, y2, x1, x2) in pixel coordinates
    # These are in homogeneous regions of the phantom
    ROI_bounds_NPS = np.array([
        [178, 294, 510, 626],
        [258, 374, 750, 866],
        [310, 426, 328, 444],
        [432, 548, 830, 946],
        [488, 604, 248, 364],
        [580, 696, 730, 846],
        [624, 740, 414, 530],
        [724, 840, 598, 714]
    ])

    # MTF calculation parameters
    crop_indices_MTF = [270, 664, 522, 640]  # [y1, y2, x1, x2]
    edge_angle = 5.4  # degrees
    mtf_slice_range = [228, 229]

    # Storage for results
    nps_freq_results = []
    nps_results = []
    mtf_freq_results = []
    mtf_results = []
    mtf_max_values = []
    neq_freq_results = []
    neq_results = []

    # Process each VFF file
    for i, vff_file in enumerate(vff_files):
        print(f"Processing {dataset_names[i]}...")

        # Load the VFF data
        header, image_data = vff.read_vff(vff_file, verbose=False)

        # ---- NPS ----
        image_data_nps = image_data[nps_slice_range, :, :]
        nps_freq, nps = NPS_calculator.get_NPS(
            image_data_nps,
            ROI_bounds_NPS,
            pixel_size=pixel_size,
            target_directory=os.getcwd(),
            plot_results=False,
            filter_low_freq=False
        )
        nps_freq_results.append(nps_freq)
        nps_results.append(nps)

        # ---- MTF ----
        image_data_mtf = image_data[mtf_slice_range[0]:mtf_slice_range[1], :, :]
        mtf_freq, mtf, erf = MTF_calculator.get_MTF(
            image_data_mtf,
            crop_indices_MTF.copy(),
            find_absolute_MTF=True,
            pixel_size=pixel_size,
            target_directory=os.getcwd(),
            plot_results=False,
            edge_angle=edge_angle,
            high_to_low=True,
            process_LSF=True,
            return_ERF=True,
            normalize_MTF=False
        )
        mtf_freq_results.append(mtf_freq)
        mtf_results.append(mtf)
        mtf_max_values.append(mtf.max())

        # ---- NEQ ----
        neq_freq, neq = NEQ_calculator.get_NEQ(
            image_data_mtf,
            image_data_nps,
            crop_indices_MTF.copy(),
            ROI_bounds_NPS,
            pixel_size=pixel_size,
            target_directory=os.getcwd(),
            plot_results=False,
            high_to_low_MTF=True
        )
        neq_freq_results.append(neq_freq)
        neq_results.append(neq)

    # ---- Compute residuals ----

    # NPS residual
    common_freq = nps_freq_results[0]
    nps_nearest = nps_results[0]
    nps_gaussian = np.interp(common_freq, nps_freq_results[1], nps_results[1])
    nps_residual = nps_gaussian - nps_nearest

    # MTF: normalize by global maximum, use positive frequencies only
    global_mtf_max = max(mtf_max_values)
    mtf_results = [mtf / global_mtf_max for mtf in mtf_results]

    mtf_positive_mask_0 = mtf_freq_results[0] >= 0
    mtf_positive_mask_1 = mtf_freq_results[1] >= 0
    common_mtf_freq = mtf_freq_results[0][mtf_positive_mask_0]
    mtf_nearest = mtf_results[0][mtf_positive_mask_0]
    mtf_gaussian = np.interp(common_mtf_freq, mtf_freq_results[1][mtf_positive_mask_1],
                              mtf_results[1][mtf_positive_mask_1])
    mtf_residual = mtf_gaussian - mtf_nearest

    # NEQ residual
    common_neq_freq = neq_freq_results[0]
    neq_nearest = neq_results[0]
    neq_gaussian = np.interp(common_neq_freq, neq_freq_results[1], neq_results[1])
    neq_residual = neq_gaussian - neq_nearest

    # ---- Create figure ----

    # Configure plot style
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax_nps, ax_nps_res = axes[0]
    ax_mtf_res, ax_neq_res = axes[1]

    # -------------------------------------------------------------------------
    # (a) NPS comparison (log scale)
    # -------------------------------------------------------------------------
    for i, (nps_freq, nps, name, color) in enumerate(zip(nps_freq_results, nps_results, dataset_names, colors)):
        nps_log_safe = np.maximum(nps, np.max(nps) * 1e-6)
        ax_nps.semilogy(nps_freq, nps_log_safe, color=color, linewidth=2, label=name, alpha=0.9)

    ax_nps.set_xlabel('Spatial Frequency (lp/mm)')
    ax_nps.set_ylabel(r'NPS (HU$^2$ mm$^2$)')
    ax_nps.set_title('(a) Noise Power Spectrum Comparison')
    ax_nps.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
    ax_nps.set_xlim([0, np.max(common_freq)])
    ax_nps.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, which='both')

    # More y-tick labels on log scale
    ax_nps.yaxis.set_major_locator(LogLocator(base=10, numticks=15))
    ax_nps.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=15))
    ax_nps.yaxis.set_minor_formatter(LogFormatterSciNotation(minor_thresholds=(2, 0.5)))

    # Noise variance annotations
    y_text_start = 0.70
    for i, (nps_freq, nps, name, color) in enumerate(zip(nps_freq_results, nps_results, dataset_names, colors)):
        noise_variance = np.trapz(nps, nps_freq)
        ax_nps.text(0.97, y_text_start - i * 0.12,
                    f'{name}:\n' + r'$\sigma^2$ = ' + f'{noise_variance:.1f} HU$^2$',
                    transform=ax_nps.transAxes, fontsize=9, color=color,
                    verticalalignment='top', horizontalalignment='right', fontweight='medium',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

    # -------------------------------------------------------------------------
    # (b) NPS Residual
    # -------------------------------------------------------------------------
    ax_nps_res.plot(common_freq, nps_residual, color='#8E44AD', linewidth=2, alpha=0.9)
    ax_nps_res.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax_nps_res.fill_between(common_freq, 0, nps_residual,
                            where=(nps_residual > 0), color='#E74C3C', alpha=0.3,
                            label='Gaussian > Nearest')
    ax_nps_res.fill_between(common_freq, 0, nps_residual,
                            where=(nps_residual < 0), color='#2E86C1', alpha=0.3,
                            label='Nearest > Gaussian')

    ax_nps_res.set_xlabel('Spatial Frequency (lp/mm)')
    ax_nps_res.set_ylabel(r'$\Delta$NPS (HU$^2$ mm$^2$)')
    ax_nps_res.set_title('(b) NPS Residual (Gaussian $-$ Nearest)')
    ax_nps_res.legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
    ax_nps_res.set_xlim([0, np.max(common_freq)])
    ax_nps_res.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    # NPS residual statistics
    max_abs_idx = np.argmax(np.abs(nps_residual))
    max_abs_residual_freq = common_freq[max_abs_idx]
    max_abs_residual = nps_residual[max_abs_idx]

    with np.errstate(divide='ignore', invalid='ignore'):
        percentage_change = (nps_residual / nps_nearest) * 100
        percentage_change = np.where(np.isfinite(percentage_change), percentage_change, 0)

    weighted_mean_percentage_change = np.sum(percentage_change * nps_nearest) / np.sum(nps_nearest)
    peak_percentage_change = percentage_change[max_abs_idx]

    residual_text = (f'Peak freq: {max_abs_residual_freq:.2f} lp/mm\n'
                     f'Mean $\Delta$NPS: {weighted_mean_percentage_change:+.1f}%\n'
                     f'Peak $\Delta$NPS: {peak_percentage_change:+.1f}%')
    ax_nps_res.text(0.97, 0.32, residual_text, transform=ax_nps_res.transAxes, fontsize=9,
                    verticalalignment='top', horizontalalignment='right', fontweight='medium',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='black'))

    # -------------------------------------------------------------------------
    # (c) MTF Residual
    # -------------------------------------------------------------------------
    ax_mtf_res.plot(common_mtf_freq, mtf_residual, color='#8E44AD', linewidth=2, alpha=0.9)
    ax_mtf_res.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax_mtf_res.fill_between(common_mtf_freq, 0, mtf_residual,
                            where=(mtf_residual > 0), color='#E74C3C', alpha=0.3,
                            label='Gaussian > Nearest')
    ax_mtf_res.fill_between(common_mtf_freq, 0, mtf_residual,
                            where=(mtf_residual < 0), color='#2E86C1', alpha=0.3,
                            label='Nearest > Gaussian')

    ax_mtf_res.set_xlabel('Spatial Frequency (lp/mm)')
    ax_mtf_res.set_ylabel(r'$\Delta$MTF')
    ax_mtf_res.set_title('(c) MTF Residual (Gaussian $-$ Nearest)')
    ax_mtf_res.legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
    ax_mtf_res.set_xlim([0, np.max(common_mtf_freq)])
    ax_mtf_res.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    # MTF statistics
    mtf_max_abs_idx = np.argmax(np.abs(mtf_residual))
    mtf_max_abs_residual_freq = common_mtf_freq[mtf_max_abs_idx]

    with np.errstate(divide='ignore', invalid='ignore'):
        mtf_percentage_change = (mtf_residual / mtf_nearest) * 100
        mtf_percentage_change = np.where(np.isfinite(mtf_percentage_change), mtf_percentage_change, 0)

    mtf_weighted_mean_pct_change = np.sum(mtf_percentage_change * mtf_nearest) / np.sum(mtf_nearest)
    mtf_peak_pct_change = mtf_percentage_change[mtf_max_abs_idx]

    mtf_text = (f'Peak freq: {mtf_max_abs_residual_freq:.2f} lp/mm\n'
                f'Mean $\Delta$MTF: {mtf_weighted_mean_pct_change:+.1f}%\n'
                f'Peak $\Delta$MTF: {mtf_peak_pct_change:+.1f}%')
    ax_mtf_res.text(0.97, 0.97, mtf_text, transform=ax_mtf_res.transAxes, fontsize=9,
                    verticalalignment='top', horizontalalignment='right', fontweight='medium',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='black'))

    # -------------------------------------------------------------------------
    # (d) NEQ Residual
    # -------------------------------------------------------------------------
    valid_mask = np.isfinite(neq_residual) & np.isfinite(neq_nearest) & np.isfinite(neq_gaussian)
    neq_freq_clean = common_neq_freq[valid_mask]
    neq_residual_clean = neq_residual[valid_mask]
    neq_nearest_clean = neq_nearest[valid_mask]

    ax_neq_res.plot(neq_freq_clean, neq_residual_clean, color='#8E44AD', linewidth=2, alpha=0.9)
    ax_neq_res.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax_neq_res.fill_between(neq_freq_clean, 0, neq_residual_clean,
                            where=(neq_residual_clean > 0), color='#E74C3C', alpha=0.3,
                            label='Gaussian > Nearest')
    ax_neq_res.fill_between(neq_freq_clean, 0, neq_residual_clean,
                            where=(neq_residual_clean < 0), color='#2E86C1', alpha=0.3,
                            label='Nearest > Gaussian')

    ax_neq_res.set_xlabel('Spatial Frequency (lp/mm)')
    ax_neq_res.set_ylabel(r'$\Delta$NEQ (mm$^{-2}$)')
    ax_neq_res.set_title('(d) NEQ Residual (Gaussian $-$ Nearest)')
    ax_neq_res.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
    ax_neq_res.set_xlim([0, np.max(neq_freq_clean)])
    ax_neq_res.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    # NEQ statistics
    neq_max_abs_idx = np.argmax(np.abs(neq_residual_clean))
    neq_max_abs_residual_freq = neq_freq_clean[neq_max_abs_idx]

    with np.errstate(divide='ignore', invalid='ignore'):
        neq_percentage_change = (neq_residual_clean / neq_nearest_clean) * 100
        neq_percentage_change = np.where(np.isfinite(neq_percentage_change), neq_percentage_change, 0)

    neq_weighted_mean_pct_change = np.sum(neq_percentage_change * neq_nearest_clean) / np.sum(neq_nearest_clean)
    neq_peak_pct_change = neq_percentage_change[neq_max_abs_idx]

    neq_text = (f'Peak freq: {neq_max_abs_residual_freq:.2f} lp/mm\n'
                f'Mean $\Delta$NEQ: {neq_weighted_mean_pct_change:+.1f}%\n'
                f'Peak $\Delta$NEQ: {neq_peak_pct_change:+.1f}%')
    ax_neq_res.text(0.97, 0.78, neq_text, transform=ax_neq_res.transAxes, fontsize=9,
                    verticalalignment='top', horizontalalignment='right', fontweight='medium',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='black'))

    # ---- Save figure ----
    plt.tight_layout()

    output_base = str(config.RESULTS_DIR / 'deepfill_blending_NPS_MTF_NEQ_comparison')
    plt.savefig(f'{output_base}.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(f'{output_base}.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"\nFigure saved as:")
    print(f"  {output_base}.png")
    print(f"  {output_base}.pdf")

    # ---- Print summary statistics ----
    print("\n" + "=" * 60)
    print("NPS BLENDING COMPARISON SUMMARY")
    print("=" * 60)

    for i, (nps_freq, nps, name) in enumerate(zip(nps_freq_results, nps_results, dataset_names)):
        noise_variance = np.trapz(nps, nps_freq)
        peak_freq = nps_freq[np.argmax(nps)]
        peak_nps = np.max(nps)

        print(f"\n{name}:")
        print(f"  Noise variance (sigma^2): {noise_variance:.2f} HU^2")
        print(f"  Peak NPS frequency:       {peak_freq:.3f} lp/mm")
        print(f"  Peak NPS value:           {peak_nps:.4f} HU^2 mm^2")

    print(f"\nResidual Statistics (Gaussian - Nearest Priority):")
    print(f"  Peak residual freq:       {max_abs_residual_freq:.3f} lp/mm")
    print(f"  Max absolute residual:    {max_abs_residual:.4f} HU^2 mm^2")
    print(f"  Weighted mean % change:   {weighted_mean_percentage_change:+.2f}%")
    print(f"  Peak percentage change:   {peak_percentage_change:+.2f}%")
    print(f"  RMS residual:             {np.sqrt(np.mean(nps_residual**2)):.4f} HU^2 mm^2")

    variance_nearest = np.trapz(nps_nearest, common_freq)
    variance_gaussian = np.trapz(nps_gaussian, common_freq)
    relative_diff = (variance_gaussian - variance_nearest) / variance_nearest * 100
    print(f"\nNoise Variance Comparison:")
    print(f"  Nearest Priority:         {variance_nearest:.2f} HU^2")
    print(f"  Gaussian Blending:        {variance_gaussian:.2f} HU^2")
    print(f"  Relative difference:      {relative_diff:+.2f}%")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("MTF AND NEQ BLENDING COMPARISON SUMMARY")
    print("=" * 60)

    print("\nMTF Residual Statistics (Gaussian - Nearest Priority):")
    print(f"  Peak residual freq:       {mtf_max_abs_residual_freq:.3f} lp/mm")
    print(f"  Weighted mean % change:   {mtf_weighted_mean_pct_change:+.2f}%")
    print(f"  Peak percentage change:   {mtf_peak_pct_change:+.2f}%")
    print(f"  RMS residual:             {np.sqrt(np.mean(mtf_residual**2)):.6f}")

    print("\nNEQ Residual Statistics (Gaussian - Nearest Priority):")
    print(f"  Peak residual freq:       {neq_max_abs_residual_freq:.3f} lp/mm")
    print(f"  Weighted mean % change:   {neq_weighted_mean_pct_change:+.2f}%")
    print(f"  Peak percentage change:   {neq_peak_pct_change:+.2f}%")
    print(f"  RMS residual:             {np.sqrt(np.mean(neq_residual_clean**2)):.4f} mm^-2")

    integrated_neq_nearest = np.trapz(neq_nearest_clean, neq_freq_clean)
    integrated_neq_gaussian = np.trapz(neq_gaussian[valid_mask], neq_freq_clean)
    neq_relative_diff = (integrated_neq_gaussian - integrated_neq_nearest) / integrated_neq_nearest * 100

    print(f"\nIntegrated NEQ Comparison:")
    print(f"  Nearest Priority:         {integrated_neq_nearest:.2f} mm^-1")
    print(f"  Gaussian Blending:        {integrated_neq_gaussian:.2f} mm^-1")
    print(f"  Relative difference:      {neq_relative_diff:+.2f}%")
    print("=" * 60)

    return fig


if __name__ == '__main__':
    fig = create_blending_comparison()
    plt.show()
