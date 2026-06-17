"""Unit tests for merge_close_peaks and pad_partial_row_grid."""

import pytest

from chlamy_impi.well_segmentation_preprocessing.segmentation import (
    merge_close_peaks,
    pad_partial_row_grid,
)


def test_no_op_when_peaks_well_spaced():
    peaks = [10, 30, 50, 70, 90]
    assert merge_close_peaks(peaks, median_spacing=20) == [10, 30, 50, 70, 90]


def test_merges_single_tight_pair():
    # The 70/74 pair (gap=4) is below 0.5*20=10 and should merge to mean=72
    peaks = [10, 30, 50, 70, 74, 90]
    assert merge_close_peaks(peaks, median_spacing=20) == [10, 30, 50, 72, 90]


def test_merges_multiple_tight_pairs():
    # Reproduces the 36V1-M2 pattern: two close pairs surrounded by valid spacing
    peaks = [62, 83, 105, 126, 131, 148, 213, 218, 239]
    out = merge_close_peaks(peaks, median_spacing=21)
    assert out == [62, 83, 105, 128, 148, 215, 239]


def test_merges_three_in_a_row():
    # Cluster of 3 close peaks merged to mean
    peaks = [10, 30, 31, 32, 50]
    assert merge_close_peaks(peaks, median_spacing=20) == [10, 31, 50]


def test_handles_empty_and_single():
    assert merge_close_peaks([], median_spacing=20) == []
    assert merge_close_peaks([42], median_spacing=20) == [42]


def test_threshold_boundary_not_merged():
    # Gap of exactly 0.5*median is NOT merged (strict <)
    peaks = [10, 20, 40]  # gap=10, median=20, threshold=10 -> not merged
    assert merge_close_peaks(peaks, median_spacing=20, min_ratio=0.5) == [10, 20, 40]


def test_custom_min_ratio():
    peaks = [10, 25, 50]  # gap=15, median=20, threshold=0.8*20=16 -> merged
    assert merge_close_peaks(peaks, median_spacing=20, min_ratio=0.8) == [17, 50]


def test_pad_no_op_when_full():
    peaks = list(range(60, 60 + 16 * 22, 22))  # 16 peaks
    assert pad_partial_row_grid(peaks, median_spacing=22, target_n=16, image_extent=480) == peaks


def test_pad_extends_37v1_pattern():
    # Mirrors 37v1-M1: 11 peaks at 57..275, target 16, image height 480
    peaks = [57, 79, 100, 122, 144, 166, 188, 210, 231, 253, 275]
    out = pad_partial_row_grid(peaks, median_spacing=22, target_n=16, image_extent=480)
    assert len(out) == 16
    assert out[:11] == peaks
    assert out[11:] == [297, 319, 341, 363, 385]


def test_pad_extends_37v1_m6_pattern():
    # M6 finds only 10 peaks (one missed by blob jitter); pad adds 6
    peaks = [59, 81, 102, 124, 145, 169, 188, 213, 234, 254]
    out = pad_partial_row_grid(peaks, median_spacing=21, target_n=16, image_extent=480)
    assert len(out) == 16
    assert out[10:] == [275, 296, 317, 338, 359, 380]


def test_pad_raises_when_extrapolation_exceeds_image():
    # Last peak too close to bottom: extrapolated peaks would fall outside
    peaks = [200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400]
    with pytest.raises(ValueError, match="Cannot pad grid"):
        pad_partial_row_grid(peaks, median_spacing=22, target_n=16, image_extent=480)
