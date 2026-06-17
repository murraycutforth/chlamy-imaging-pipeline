# Data quality issues — plates 34v2, 34v3, 35

Discovered 2026-04-28 while investigating why plates `34v3` and `35` were dropped during the identity merge in Stage 2b. Two unrelated problems: spreadsheet data entry, and duplicated/misnamed raw data files.

## 1. Identity spreadsheet — missing well IDs

**Spreadsheet:** `Finalized Identities Phase I plates.xlsx`

For two plates the concatenated well-ID column (`New Location.4`, expected format `<row letter><2-digit column>`, e.g. `B02`) is empty for almost every row:

| Plate      | Total rows | Rows with blank `New Location.4` |
|------------|-----------:|---------------------------------:|
| Plate 34v2 |        379 |                              376 |
| Plate 34v3 |        376 |                              376 |

The information is recoverable: `New Location.3` holds the row letter (`A`–`P`) and `New Location.1` holds the column number (1–24). Every other plate in the workbook has `New Location.4` populated correctly. Please fill in `New Location.4` for these two plates (or regenerate it from `New Location.3` + `New Location.1`).

The pipeline now performs this reconstruction as a fallback (see `chlamy_impi/database_creation/construct_identity_df.py`), but the source data should still be fixed for clarity and to avoid silently masking other defects.

## 2. Raw data — duplicated and misnamed TIF/CSV pairs

Three pairs of byte-identical (same MD5) TIF/CSV files were uploaded with two filenames each. We've removed the misnamed copies locally; flagging here so the same naming mistake does not recur in future uploads.

| Plate | Kept                                  | Deleted (byte-identical duplicate)      | Why the kept name is correct                                                                                  |
|-------|---------------------------------------|-----------------------------------------|---------------------------------------------------------------------------------------------------------------|
| 35    | `20251102_35v1-M1_1min-1min`          | `20251102_35-M1_1min-1min`              | Identity sheet only lists `Plate 35v1/v2/v3`; unversioned `35` has no identity entry.                         |
| 34v2  | `20251202_34v2-M2_20h_HL`             | `20251202_34v2-M6_20h_HL`               | `M6` was already taken by `20251206_34v2-M6_10min-10min`; M2 fits the (1min-1min, 20h_HL, 20h_ML, …) sequence. |
| 34v2  | `20251204_34v2-M4_2h-2h`              | `20251204_34v2-M3_2h-2h`                | `M3` was already taken by `20251203_34v2-M3_20h_ML`; M4 fits the (…, 20h_ML, 2h-2h, 30s-30s, …) sequence.      |

**Naming convention reminder:** files should be `YYYYMMDD_<plateID><version>-M<n>_<regime>.{tif,csv}` where `<plateID><version>` matches an entry in the identity spreadsheet (e.g. `34v2`, not `34`), and the M-number is unique within a given plate.

## 3. Possibly missing measurement runs (informational, no action required by us)

For comparison, the per-plate measurement sequence in the recently rearranged plates 34v1/2/3:

| Plate | M1        | M2        | M3      | M4      | M5      | M6         | M7        | M8        | M9        |
|-------|-----------|-----------|---------|---------|---------|------------|-----------|-----------|-----------|
| 34v1  | 1min-1min | 1min-1min | 20h_HL  | 20h_ML  | 2h-2h   | 30s-30s    | 10min-10min | 1min-5min | 5min-5min |
| 34v2  | 1min-1min | 20h_HL    | 20h_ML  | 2h-2h   | 30s-30s | 10min-10min | 1min-5min | 5min-5min  | —         |
| 34v3  | 1min-1min | 20h_HL    | 20h_ML  | 2h-2h   | —       | 10min-10min | 1min-5min | 5min-5min  | —         |

- 34v1 has a duplicated `1min-1min` (M1 and M2); 34v2 and 34v3 have only one `1min-1min`.
- 34v3 has no `30s-30s` measurement (the slot that was M5 on 34v2 / M6 on 34v1).

These may be intentional, but flagging them in case any are missing uploads.
