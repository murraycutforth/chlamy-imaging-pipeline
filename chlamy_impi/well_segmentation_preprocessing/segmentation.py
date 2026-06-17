"""Wrapper around segment-multiwell-plate that adds a peak-deduplication step.

The library's `_filter_spurious_peaks` only removes a peak when BOTH of its
neighbouring intervals are outliers. A tight pair (gap << median spacing)
sandwiched between two normal-sized intervals slips through, producing extra
grid rows/columns. We saw this on plate 36V1-M2.

This wrapper replicates the library pipeline and adds `merge_close_peaks`
between the library's filter and the grid-fitting step. On well-spaced peaks
(the case for ~all plates) it is a no-op.
"""

import logging

import numpy as np
from segment_multiwell_plate import find_well_centres
from segment_multiwell_plate.segment_multiwell_plate import (
    _filter_spurious_peaks,
    _find_cell_edges,
    _find_histogram_peaks,
    _fit_grid_parameters,
    _grid_crop,
    correct_image_rotation,
)

logger = logging.getLogger(__name__)


def merge_close_peaks(peaks: list, median_spacing: float, min_ratio: float = 0.5) -> list:
    """Merge consecutive peaks closer than `min_ratio * median_spacing` into one.

    Each cluster of close peaks is replaced by the integer mean of its members.
    No-op when all gaps already exceed the threshold.
    """
    if len(peaks) < 2:
        return list(peaks)

    threshold = min_ratio * median_spacing
    merged = []
    cluster = [peaks[0]]
    for p in peaks[1:]:
        if p - cluster[-1] < threshold:
            cluster.append(p)
        else:
            merged.append(int(np.mean(cluster)))
            cluster = [p]
    merged.append(int(np.mean(cluster)))
    return merged


def pad_partial_row_grid(peaks: list, median_spacing: float, target_n: int, image_extent: int) -> list:
    """Extrapolate `peaks` downward to reach `target_n` entries.

    Used for plates where wells are stamped only in the top N rows of the
    physical grid (e.g. plate 37v1, top 11 of 16). Appends synthetic peaks at
    `last + k * median_spacing` for k = 1..(target_n - len(peaks)).

    Asserts the extrapolated peaks fit inside `image_extent` (with a 1-px
    margin) so we never produce edges past the image bounds.
    """
    peaks = list(peaks)
    if len(peaks) >= target_n:
        return peaks
    n_missing = target_n - len(peaks)
    last = peaks[-1]
    new_peaks = [int(last + (k + 1) * median_spacing) for k in range(n_missing)]
    if new_peaks[-1] >= image_extent:
        raise ValueError(
            f"Cannot pad grid to {target_n}: extrapolated peak "
            f"{new_peaks[-1]} >= image extent {image_extent}"
        )
    return peaks + new_peaks


# Plates whose top-N-rows-only physical layout requires padding the i-axis
# grid up to 16 rows. Mapping: plate_num -> target row count.
PARTIAL_ROW_PLATES = {"37v1": 16}


def segment_with_dedup(
    image: np.ndarray,
    peak_finder_kwargs: dict,
    blob_log_kwargs: dict,
    plate_num: str = None,
):
    """Segment a multiwell plate image with peak deduplication.

    Mirrors `segment_multiwell_plate(..., output_full=True)` but injects
    `merge_close_peaks` between `_filter_spurious_peaks` and grid fitting.
    For plates listed in `PARTIAL_ROW_PLATES`, also extrapolates the i-axis
    grid downward so the output always has the standard (16, 24, ...) shape.
    """
    image, _ = correct_image_rotation(
        image,
        well_coords=find_well_centres(image, **blob_log_kwargs),
        blob_log_kwargs=blob_log_kwargs,
    )
    well_coords = find_well_centres(image, **blob_log_kwargs)

    peaks_i, peaks_j = _find_histogram_peaks(
        well_coords,
        image_shape=(image.shape[-2], image.shape[-1]),
        prominence=peak_finder_kwargs["peak_prominence"],
        width=peak_finder_kwargs["width"],
    )

    filter_threshold = peak_finder_kwargs.get("filter_threshold", 0.2)
    peaks_i, median_di = _filter_spurious_peaks(peaks_i, threshold=filter_threshold)
    peaks_j, median_dj = _filter_spurious_peaks(peaks_j, threshold=filter_threshold)

    n_before_i, n_before_j = len(peaks_i), len(peaks_j)
    peaks_i = merge_close_peaks(peaks_i, median_di)
    peaks_j = merge_close_peaks(peaks_j, median_dj)
    if len(peaks_i) != n_before_i or len(peaks_j) != n_before_j:
        logger.info(
            f"merge_close_peaks merged tight pairs: "
            f"i {n_before_i}->{len(peaks_i)}, j {n_before_j}->{len(peaks_j)}"
        )

    if plate_num in PARTIAL_ROW_PLATES:
        target_n = PARTIAL_ROW_PLATES[plate_num]
        if len(peaks_i) < target_n:
            n_before = len(peaks_i)
            peaks_i = pad_partial_row_grid(
                peaks_i, median_di, target_n, image_extent=image.shape[-2]
            )
            logger.info(
                f"pad_partial_row_grid extended i-axis for plate {plate_num}: "
                f"{n_before}->{len(peaks_i)}"
            )

    i0, di = _fit_grid_parameters(peaks_i)
    j0, dj = _fit_grid_parameters(peaks_j)

    if abs(di - dj) / di > 0.1:
        logger.warning(f"Unequal well spacing found. di={di:.2f}, dj={dj:.2f}")

    i_vals = _find_cell_edges(i0, di, len(peaks_i))
    j_vals = _find_cell_edges(j0, dj, len(peaks_j))

    img_array = _grid_crop(image, i_vals, j_vals, subcell_resolution=None, resampling_order=1)

    return img_array, well_coords, i_vals, j_vals
