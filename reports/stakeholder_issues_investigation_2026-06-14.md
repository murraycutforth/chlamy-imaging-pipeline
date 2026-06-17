# Investigation: date-labelling, 34v2 M4/M5 mix-up, and 34v1 WT identity

Investigated 2026-06-14 in response to the stakeholder email reporting (a) plates run on
different dates appearing under the same date, (b) the conditions of `34v2-M5` and
`34v2-M4` looking mixed, and (c) "weird" WT results on the newest plates, with a specific
question about whether plate `34v1` assigns the right coordinates to the right mutant ID.

**Bottom line:** two independent data-entry problems, not a code bug in the coordinate
mapping. The coordinate→mutant_ID mapping is correct (verified). Issues (a) and (b) are the
*same* root cause — one mislabelled duplicate raw file. Issue (c) is a missing block of
WT entries in the identity spreadsheet for plate `34v1`.

---

## 1. `34v2` — `M4`/`M5` "mixed", and two conditions under one date  (issues a + b)

### Root cause: a byte-identical duplicate raw file with the wrong date prefix

| File | TIF md5 | CSV md5 |
|------|---------|---------|
| `20251204_34v2-M5_30s-30s` | `1136763d…` | `6882459a…` |
| `20251205_34v2-M5_30s-30s` | `1136763d…` | `6882459a…` |

The two `34v2-M5` files are **byte-identical** (same md5 for both TIF and CSV). They are
the *same* acquisition uploaded twice under two different date prefixes.

`start_date` in the database is taken purely from the filename date prefix
(`parse_name`, `utils.py:111`). The acquisition's *true* start date is inside the CSV:

| File | Internal CSV dates (first → last row) | Filename date | Correct? |
|------|----------------------------------------|---------------|----------|
| `20251204_34v2-M4_2h-2h`   | 04.12.25 09:02 → 05.12.25 05:18 | 2025-12-04 | ✅ |
| `20251205_34v2-M5_30s-30s` | 05.12.25 08:51 → 06.12.25 05:16 | 2025-12-05 | ✅ |
| `20251204_34v2-M5_30s-30s` | 05.12.25 08:51 → 06.12.25 05:16 | 2025-12-04 | ❌ data is from Dec 5 |

So `M5` (30s-30s) actually started **Dec 5**. The `20251204_34v2-M5` copy is mis-dated.

### Effect in the database

- `34v2-M5` appears **twice** — once on `start_date 2025-12-04` (spurious) and once on
  `2025-12-05` (correct) — with identical values.
- Because the spurious copy is dated Dec 4, the database has **two different conditions
  on the same date** for plate 34v2: `M4` = `2h-2h` *and* `M5` = `30s-30s`, both
  `start_date 2025-12-04`. This is exactly the "M4/M5 mixed / different runs labelled with
  the same date" the stakeholder observed. (Confirmed: 34v2 is the *only* plate in the whole
  database where two distinct measurements share a single date.)

### Fix

Delete the mis-dated duplicate and its cached derivatives, then re-run from Stage 1:

```
data/20251204_34v2-M5_30s-30s.tif
data/20251204_34v2-M5_30s-30s.csv
output/cleaned_raw_data/20251204_34v2-M5_30s-30s.{tif,csv}
output/well_segmentation_cache/20251204_34v2-M5_30s-30s{,.npy}
output/image_processing/plate_cache/20251204_34v2-M5_30s-30s_{plate,wells,ts}.parquet
```

Keep `20251205_34v2-M5_30s-30s` (filename date matches the data). This is the same class of
mislabel/dedup already documented in `identity_and_raw_data_issues_2026-04-28.md`; the lab
should be reminded that the filename date must match the acquisition date in the CSV.

> Note: genuine re-runs (different md5, weeks apart) also share a measurement label across
> dates and are **correct**, e.g. `34v1-M9` (2025-11-19 vs 2026-01-27) and
> `34v3-M2` (2026-01-20 vs 2026-01-29). These are not duplicates — leave them.

---

## 2. `34v1` — "weird WT results"  (issue c)

### The coordinate→mutant_ID mapping is correct

- WT Fv/Fm is healthy and consistent across *every* plate (~0.61–0.67), including
  `34v1` (0.636), `34v2` (0.627), `34v3` (0.625). A flipped/transposed mapping would not
  produce healthy WT values at the labelled WT wells.
- For `34v1`, the WT wells the spreadsheet *does* list — `C03`, `C12`, `C22` — all carry
  healthy algae signal (mask area 16–22) and WT-range Fv/Fm. So the mapping
  (image `(i,j)` → `well_id` → spreadsheet identity) is sound for 34v1.

### The real problem: missing WT entries in the identity spreadsheet for 34v1

The identity spreadsheet lays out WT controls in **two rows, C and N**, at columns 3/12/22:

| Plate | WT wells listed in spreadsheet |
|-------|--------------------------------|
| 34v2  | C03 C12 C22 **N03 N12 N22** (6) |
| 34v3  | C03 C12 C22 **N03 N12 N22** (6) |
| **34v1** | C03 C12 C22 only (3) — **N-row missing** |

In the imaging data, `34v1` wells `N03`, `N12`, `N22` **have healthy algae signal** — i.e.
the WT controls are physically present — but they are **absent from the identity sheet**.
`merge_identity_and_experimental_dfs` (main_v2.py:120–133) drops any well with signal but no
identity entry, so these 3 WT controls are **silently removed from the database**.

Result: plate `34v1` ends up with only **3 WT reference wells (all in row C)** instead of the
usual 6. Any normalization that uses the per-plate WT wells as a reference is therefore based
on half the controls, all from one region of the plate → noisier and potentially biased WT
behaviour. This is the most likely source of the "weird WT results."

### Secondary: other unlisted wells with signal are also dropped

The same silent-drop affects a handful of non-WT wells with signal but no identity entry on
each new plate (≈7–10 per plate). Notably `H12` is missing-but-has-signal on **all three** of
34v1/v2/v3. These are dropped rather than mis-assigned, but they shrink the usable dataset.

### Fix

1. **Spreadsheet (lab):** add the missing WT rows for `34v1` (`N03`, `N12`, `N22`) and the
   other unlisted wells with signal. This is the actual fix; identity entries are the source
   of truth.
2. **Pipeline (optional, defensive):** the merge already logs dropped `(plate, well)` combos,
   but it is easy to miss. Consider promoting a per-plate summary (e.g. "34v1: 10 wells with
   signal dropped for lack of identity, including N03/N12/N22") to a warning or to the
   regression report, so missing-identity blocks surface automatically on future runs.

---

## Summary of actions

| # | Finding | Type | Action | Owner |
|---|---------|------|--------|-------|
| 1 | `20251204_34v2-M5` is a mis-dated byte-identical duplicate of `…1205…` (true date Dec 5) | raw-data | delete the 1204 copy + caches, re-run from Stage 1 | us |
| 2 | 34v1 missing WT controls N03/N12/N22 (present in image, absent in sheet) → dropped | spreadsheet | add WT rows for 34v1 (+ other unlisted wells) | lab |
| 3 | ~7–10 wells/plate with signal but no identity silently dropped on 34v1/v2/v3 (incl. H12) | spreadsheet | complete identity entries | lab |
| 4 | Coordinate→mutant_ID mapping | verified correct | none | — |

---

## Post-fix confirmation (pipeline re-run 2026-06-17)

The mis-dated duplicate and its caches were deleted and the full pipeline re-run.

- **34v2 is clean:** M4 on 2025-12-04, M5 on 2025-12-05, one measurement per day. No
  plate in the database now has two measurements sharing a date.
- **Regression diff is surgical:** −377 rows (the removed duplicate M5 only), no schema or
  plate changes, and *no* retained well exceeded the parameter-diff thresholds — i.e. every
  other value is unchanged. (`comparison_2026-05-05_to_2026-06-17.md`.)
- **Defensive logging added** (`merge_identity_and_experimental_dfs` →
  `_warn_dropped_wells_with_signal`): the run flagged **122 wells across 13 plates** with
  algae signal but no identity entry. Refined findings vs. the initial estimate:
  - **34v1**: only **3** signal-bearing wells dropped — exactly the WT controls
    **N03/N12/N22** (the other unlisted 34v1 wells turned out to be empty).
  - The **same N03/N12/N22 WT gap also affects 37v1, 37v2, 37v3** — a systematic
    identity-sheet omission across the N-row controls, not a one-off for 34v1.
  - **34v2** has *no* signal-bearing dropped wells (its C+N WT layout is complete); 34v3
    drops 5 (incl. H12).
- The stale `test_database_content.py` exclusion set (`{"34v3","35"}`) was updated to empty,
  reflecting that 34v3's identity is now recovered and bare "35" no longer exists.
