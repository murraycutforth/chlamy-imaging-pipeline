Subject: Re: database date-labelling and 34v1 WT issues — investigated

Hi Adrien,

Thanks for the detailed report — I dug into all three points. Good news first: the
script is assigning coordinates to mutant IDs correctly. The problems are two separate
data-entry issues (a mislabelled raw file and an incomplete identity sheet), and both are
fixable. Details below.

1. "Different dates under the same date" + 34v2 M4/M5 mixed
These are the same root cause. The file 20251204_34v2-M5_30s-30s is a byte-for-byte
duplicate of 20251205_34v2-M5_30s-30s — the same acquisition uploaded twice with two
different date prefixes. The dates recorded inside the CSVs show the M5 (30s-30s) run
actually started Dec 5, so the "Dec 4" copy is simply mis-named. Because the database
takes the date from the filename, that mis-named copy lands on Dec 4 alongside the real
M4 (2h-2h, genuinely Dec 4) — which is why you see two conditions sharing one date and
M4/M5 looking mixed. 34v2 is in fact the only plate in the whole database where two
different measurements share a date, so this is isolated.

Fix on our side: delete the mis-dated duplicate and re-run that plate.

One thing to flag for future uploads: please make sure the date in the filename matches
the acquisition date inside the CSV. (Genuine repeat runs weeks apart — e.g. 34v1-M9 and
34v3-M2 — are fine and correctly kept; only exact duplicates with a wrong date are the
problem.)

2. The WT results on 34v1
The coordinate-to-mutant mapping is correct — I verified it specifically for 34v1. WT
Fv/Fm is healthy and consistent across every plate (~0.61–0.67, including 34v1), and
34v1's listed WT wells (C03/C12/C22) sit on healthy cultures with WT-range values. A
flipped or shifted mapping could not produce that.

The actual issue is the identity spreadsheet. On 34v2 and 34v3 the WT controls are laid
out in two rows — C and N (columns 3/12/22), so 6 WT wells. On 34v1 the sheet lists only
the C row (3 wells); the N-row entries (N03/N12/N22) are missing. Those wells do contain
healthy algae in the images — the WT controls are physically there — but with no identity
entry the pipeline drops them. So 34v1 ends up with only 3 WT references, all in one row,
which is very likely why WT-based normalization looks off for that plate.

Could you add the missing 34v1 WT rows (N03/N12/N22) to the identity sheet? After
re-running the pipeline I added a check that prints a per-plate warning whenever a well
with real algae signal is dropped for lack of an identity entry — and it shows this same
N-row WT gap (N03/N12/N22 missing) also affects 37v1, 37v2 and 37v3, so it's worth fixing
across all of those plates at once. 34v2 and 34v3 already have the full C+N WT layout and
are fine.

More broadly, the check flagged 122 wells across 13 plates that have algae in the image
but no identity entry and are therefore dropped (full list in the run log). Filling those
in would recover that data too. This warning now runs on every pipeline build, so gaps
like this surface automatically instead of going unnoticed.

Happy to walk through any of this. I'll re-run the affected plates once the duplicate is
removed and the sheet is updated.

Best,
Murray
