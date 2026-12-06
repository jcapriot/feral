# rayon-nd phase 3: balance-aware separator refinement (plan)

**Spec:** `dev/plans/2026-12-05-rayon-nd-metis-parity.md` (phase 3)
**Diagnosis:** `dev/research/rayon-nd-parity-diagnosis-2026-12.md`
**Branch:** `rayon-nd`

## What the diagnosis says to fix

feral's node separators are as small as METIS's (within 1-4% at every depth), but its splits sit at the 20% imbalance limit (balance about 1.5) where METIS's are near even. Tightening `max_imbalance` alone gets FDEM to about 1.02x but leaves dc_100 at 1.12x and the 3D grid at 1.22x. So the refinement should prefer even splits, not just be allowed less slack.

Where the imbalance comes from, in `fm_refine.rs::refine_separator_fm`:

- Each pass moves separator vertices into one side (`to`), alternating A, B, A, ... by pass number, regardless of which side is lighter. A pass only stops at `max_side`, so it can push one side right up to the limit.
- A pass keeps the prefix with the smallest separator weight (`sep < best_sep`), with no regard for balance. An equal-separator state that is better balanced is never preferred.

## Variants (from the literature, measured as a black box against METIS)

Selected by a new `MetisOptions::sep_balance` so `nd-probe parity --fork-opt` can sweep them without rebuilding:

- `0`, current behavior: alternate direction, keep the smallest separator.
- `1`, lighter side first: each pass moves into the currently lighter side (the natural one-sided FM direction rule in Karypis & Kumar 1998), and stops alternating.
- `2`, `1` plus balance tie-break: a pass's best prefix is the smallest separator, and among equal separator weights the best balanced one.
- `3`, Ashcraft & Liu cost: the best prefix minimizes `|S| * (1 + alpha * max(|A|,|B|) / min(|A|,|B|))` (Ashcraft & Liu 1998, "Robust ordering of sparse matrices using multisection"), with `alpha` as `MetisOptions::sep_balance_alpha` (default 1.0), still with lighter-side direction.

`refine_separator_fm` keeps its signature and current behavior for feral-scotch and feral-kahip. A new `refine_separator_fm_with(.., mode, alpha)` carries the variants, and feral-metis's `bisect` calls it with the options.

## Procedure

1. Tests first:
   - `sep_balance = 0` is bit-identical to today (the serial-hash test in `tests/threads.rs` stays green).
   - Every variant returns a valid separator (no A-B edge).
   - On a 60x60 grid, variants 1-3 give a top-level balance no worse than variant 0, at a separator weight at most 10% larger.
2. Implement the variants.
3. On bigbox, run `nd-probe parity` over the 17-matrix set for each variant (and alpha 0.5, 1, 2 for variant 3), plus `seps --depth 3` on dc_100 for the best one, to confirm balance moves toward METIS's.
4. Make the best variant the default if it improves the geometric mean without making any matrix worse than the per-matrix cap. Record all variants, kept or not, in the diagnosis note, and in `dev/tried-and-rejected.md` for the ones not kept.
5. Re-run the feral, feral-metis, feral-scotch and feral-kahip suites and the rivrs bench for dc_100 and fdem_70 with the new default.

If no variant closes most of the gap on the 3D meshes, the next candidate from the diagnosis is the separator halo (measure first, in `seps`). That gets its own short plan, and I'd check in before starting it.
