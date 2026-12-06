# rayon-nd: where feral-metis loses to METIS (phase 1 diagnosis)

**Date:** 2026-12-05
**Machine:** bigbox (i9-14900K), C METIS 5 through `metis-sys` 0.3 as a black box
**Tools:** `dev/nd-probe` (`parity`, `seps`), feral-metis at c81e760 (defaults, `node_refine = true`)
**Plan:** `dev/plans/2026-12-05-rayon-nd-metis-parity-impl.md`, Task 5

Factor cost is the multiply-adds of L from exact column counts (rivrs-sparse symbolic analysis), the same function for both orderings. Medians are over seeds 1..=5 for both METIS and feral.

## Baseline parity

| matrix | n | METIS median | feral median | ratio |
|---|---|---|---|---|
| dc_40 | 64,000 | 7.90e9 | 1.07e10 | 1.35 |
| dc_70 | 343,000 | 2.91e11 | 3.54e11 | 1.21 |
| dc_100 (strict) | 1,000,000 | 2.69e12 | 3.17e12 | 1.18 |
| fdem_30 | 75,690 | 2.01e10 | 2.04e10 | 1.01 |
| fdem_50 | 360,150 | 4.78e11 | 5.17e11 | 1.08 |
| fdem_70 (strict) | 999,810 | 3.86e12 | 4.37e12 | 1.13 |
| grid3d_60 (7-point) | 216,000 | 1.06e11 | 1.37e11 | 1.30 |
| bloweybq | 10,001 | 1.41e5 | 1.41e5 | 1.00 |
| linverse | 11,999 | 3.72e5 | 3.73e5 | 1.00 |
| SiNa | 5,743 | 2.89e9 | 3.97e9 | 1.37 |
| t2dal | 4,257 | 2.33e6 | 2.58e6 | 1.11 |
| vibrobox | 12,328 | 4.92e8 | 6.97e8 | 1.42 |
| aug3dcqp | 35,543 | 1.38e8 | 1.47e8 | 1.06 |
| blockqp1 | 60,012 | 5.14e6 | 1.82e6 | 0.35 |
| bratu3d | 27,792 | 2.20e9 | 2.63e9 | 1.19 |
| cvxqp3 | 17,500 | 6.03e8 | 8.11e8 | 1.35 |
| ncvxqp1 | 12,111 | 2.68e8 | 3.38e8 | 1.26 |

Verdict: FAIL. The non-strict geometric mean is 1.093, and 10 matrices fail.

## Finding 1: separator sizes match METIS, so cut size isn't the problem

`nd-probe seps --depth 3` bisects the same subgraphs with both, for every subproblem down to depth 3 (15 subproblems per matrix):

| matrix | depth 0 | depth 1 | depth 2 | depth 3 (total separator weight, feral / METIS) |
|---|---|---|---|---|
| dc_100 | 1.002 | 0.996 | 1.008 | 1.015 |
| fdem_70 | 1.014 | 1.019 | 0.997 | 0.999 |
| grid3d_60 | 1.001 | 1.018 | 1.026 | 1.036 |

Coarsening looks healthy too: 10-14 levels down to a coarsest graph of 60-120 vertices, similar for every subproblem. On the 60^3 grid, both find the 3600-vertex plane at the top.

## Finding 2: feral's splits sit at the imbalance limit, METIS's are even

| matrix | feral balance (larger / smaller side) | METIS balance |
|---|---|---|
| dc_100 | 1.31-1.55, typically 1.51 | 1.00 everywhere |
| fdem_70 | 1.25-1.58, typically 1.54 | 1.01-1.21 |
| grid3d_60 | 1.24-1.60, typically 1.5 | 1.00 (one subproblem 1.50) |

A balance of 1.5 is a 60/40 split, exactly what `max_imbalance = 0.20` allows. feral's FM spends the whole tolerance to shave a few separator vertices, while METIS returns a near-even split with a separator of the same size. The larger child then carries more of the subtree's fill.

## Finding 3: tightening the cap alone helps FDEM but not DC or the grid

`--fork-opt max_imbalance=X`, same seeds:

| matrix | 0.20 (default) | 0.10 | 0.05 | 0.02 |
|---|---|---|---|---|
| dc_100 | 1.178 | 1.133 | 1.120 | 1.129 |
| fdem_70 | 1.133 | 1.040 | 1.024 | 1.028 |
| fdem_50 | 1.081 | 1.028 | 1.005 | 1.024 |
| grid3d_60 | 1.295 | 1.234 | 1.224 | 1.200 |
| SiNa | 1.375 | 1.202 | 1.053 | 1.058 |
| vibrobox | 1.417 | 2.442 | 1.652 | 2.220 |
| geomean (non-strict) | 1.093 | 1.088 | 1.044 | 1.069 |

FDEM nearly closes at 0.05 (fdem_70 at 1.024 is just above METIS's worst seed). DC and the grid keep a 12-22% gap, and vibrobox gets erratic. So imbalance explains part of the gap, but not the 3D-mesh part.

## Finding 4: the remaining loss shows up as wide columns below the top separator

Column-count histograms of L at seed 1:

- On grid3d_60, feral has 5,604 columns with 4096-8192 entries (45% of the work), against METIS's 3,148 (31%). The top separator alone is 3,600 columns either way.
- dc_100 shows the same pattern one bucket up: 41,810 columns with 4096-8192 entries against 35,443, and 33,451 with 8192-16384 against 30,917.

Separators at depths 1-3 are within 2-4% of METIS's in size, but their columns of L are longer. That means a child's separator is adjacent to more of its ancestors' separator vertices. In other words, the separators are about as small as METIS's but positioned or shaped worse relative to the boundary they inherit. Phase 1 didn't measure this directly.

## Ranked phase 3 candidates

1. **Balance-aware separator refinement.** Prefer the more even split among moves of equal separator weight, and stop spending the imbalance tolerance on one-vertex gains, rather than only capping the imbalance. Evidence: findings 2 and 3. A tighter cap already brings FDEM to about 1.02, and a refinement that targets balance shouldn't hurt the separator size (METIS gets both).
2. **Measure and reduce the separator halo.** Add to `seps` the number of ancestor-separator vertices adjacent to each subproblem's separator (its contribution to the front width), for both feral and METIS. If feral's halo is larger at equal separator size, the fix is in how the separator is placed within the subgraph, for example tie-breaking FM moves away from the inherited boundary. Evidence: finding 4.
3. **Multiple bisections per step (`nseps`).** Already planned for phase 2. Taking the best of several separators by weight (plus balance, if candidate 1 lands) should narrow the seed spread, which is also visible in feral's wider min-max ranges (SiNa 3.6e9 to 6.5e9).
4. **Leaf ordering (`nd_to_amd_switch`, AMD on the leaves).** The columns under 512 entries are under 0.5% of the work on the big matrices, so this is low priority for the 3D meshes, and possibly relevant for the small CI matrices only.
5. **Coarsening.** No evidence against it: the level counts and coarsest sizes look reasonable, and the separators come out the same size.

Nothing here calls for a fundamentally different algorithm. The gap is in balance and in separator placement, not in coarsening or cut size. blockqp1 is a case where feral is much better (0.35x) and should stay that way.

Logs on bigbox: `~/bench/feral-diag/{parity_base,parity_imb0.10,parity_imb0.05,parity_imb0.02,seps_dc_100,seps_fdem_70,seps_grid3d_60}.log`.

## Phase 2 (rayon nested dissection), measured 2026-12-05

feral-metis at fc0b3ee (per-subproblem seeds, positional output, `nseps`, rayon over halves, components and `nseps` runs). Ordering call only, minimum of 3 runs, pinned to P-cores, `RAYON_NUM_THREADS` set:

| matrix | C METIS nseps 1 | feral nseps 1, 1 thread | feral nseps 1, 8 threads | C METIS nseps 3 | feral nseps 3, 1 thread | feral nseps 3, 8 threads |
|---|---|---|---|---|---|---|
| dc_100 | 4.71 s | 5.38 s | **1.28 s** | 10.99 s | 14.96 s | **2.81 s** |
| fdem_70 | 6.29 s | 7.20 s | **1.89 s** | 14.59 s | 19.99 s | **3.73 s** |

At 8 threads the fork orders 3.7x (dc_100) and 3.3x (fdem_70) faster than C METIS, so goal 3 holds. The speedup over feral's own serial run is 4.2x and 3.8x. The top bisections still run serially, which likely caps it (not measured separately). That only matters if more speed is wanted later. Every run gave the same permutation (the same multiply-add count) at 1 and 8 threads.

Parity on the full set at 8 threads:

- **nseps 1:** the same numbers as the serial run of Task 6, as expected. Geometric mean 1.090, FAIL.
- **nseps 3, against METIS also at nseps 3:** geometric mean 1.055, FAIL. vibrobox improves (1.40 to 1.02), SiNa goes 1.27 to 1.19, and fdem_30/50 improve. dc_100 (1.24) and the grid (1.34) get relatively worse, because METIS gains more from its extra separators there than feral does.

That fits finding 1: picking the smallest of several separators doesn't help when separator size isn't what's wrong. This is the baseline for phase 3, whose first candidate is still balance-aware refinement.

## Phase 3, step 1: balance-aware separator refinement (2026-12-05)

Plan: `dev/plans/2026-12-05-rayon-nd-phase3-balance.md`. `MetisOptions::sep_balance` picks how `refine_separator_fm_with` weighs balance. Parity over the same 17 matrices (5 seeds, fork/METIS median multiply-add ratio, METIS at nseps 1 unless noted):

| variant | dc_100 | fdem_70 | grid3d_60 | dc_40 | SiNa | vibrobox | cvxqp3 | geomean (non-strict) |
|---|---|---|---|---|---|---|---|---|
| 0: alternate sides, lightest separator (old default) | 1.205 | 1.075 | 1.229 | 1.361 | 1.269 | 1.396 | 1.414 | 1.090 |
| 1: toward the lighter side | 1.113 | 1.009 | 1.155 | 1.226 | 1.235 | 1.246 | 1.325 | 1.034 |
| **2: 1 + ties to the better balance (new default)** | **1.075** | **1.032** | **1.129** | **1.108** | 1.253 | 1.302 | **1.051** | **0.981** |
| 2 with max_imbalance 0.10 | 1.091 | 1.009 | 1.142 | 1.201 | 1.205 | 2.189 | 1.177 | 1.032 |
| 2 with max_imbalance 0.15 | 1.067 | 1.005 | 1.147 | 1.167 | 1.338 | 2.184 | 1.055 | 1.026 |
| 2 with niparts 14 | 1.075 | 1.030 | 1.117 | 1.112 | 1.246 | 1.350 | 1.027 | 0.981 |
| 2 with nseps 3 (METIS also nseps 3) | 1.101 | 1.008 | 1.177 | 1.131 | 1.042 | 0.933 | 1.033 | **0.956** |
| 3: Ashcraft-Liu cost, alpha 1 | 1.122 | 1.044 | 1.214 | 1.318 | 4.73 | 131.5 | 342.8 | 3.078 |

Verdicts:

- **Mode 2:** FAIL. dc_100 and fdem_70 are outside METIS's seed spread, and SiNa and vibrobox are above the 1.10x cap.
- **Mode 2 with nseps 3:** FAIL, but only dc_100 (1.10x) and the grid (1.18x) fail. Against METIS's default nseps 1, the fork's nseps 3 run is at 1.04x on dc_100 and 0.97x on fdem_70.

Mode 2 is now the default. Mode 3 is rejected (see `dev/tried-and-rejected.md`): it trades huge separators for balance on some KKT matrices. Mode 1 stays available for experiments.

What's left:

- **The structured 3D meshes** (DC 7-point FV, the 7-point grid), at 1.07-1.13x. The separator halo (finding 4) is the next candidate for those.
- **SiNa and vibrobox**, still at 1.25-1.30x at nseps 1, though both are at or below METIS with nseps 3.

End to end in rivrs-sparse (`rust-ordering` feature, `Metis` ordering, 8 threads on bigbox, two runs), with mode 2 as the default:

| | C METIS analyze / factor | fork analyze / factor | analyze + factor, C / fork |
|---|---|---|---|
| dc_100 | 5.0 / 14.8 s | 1.8 / 15.6-15.9 s | 19.8 / 17.4-17.7 s |
| fdem_70 | 6.7 / 68.5 s | 2.5 / 68.1-68.8 s | 75.2 / 70.6-71.3 s |

Backward errors are 0.7-1.7e-15 with no delayed pivots. The FDEM factor is now level with C METIS's. The DC factor is still about 6% slower, but the 3.2 s saved in analysis more than covers it.

## Phase 3, step 2: separator halo (2026-12-05), not the cause

`nd-probe halo --depth 4` bisects each of feral's subproblems with feral (mode 2 default) and with METIS_ComputeVertexSeparator, then counts in the original graph how many outside vertices (inherited halo) and separator vertices each side touches. Totals per depth, feral / METIS:

| matrix | depth | separator | inherited halo | separator touched |
|---|---|---|---|---|
| dc_100 | 2 | 9628 / 9462 (1.018) | 39631 / 39654 (0.999) | 19256 / 18924 |
| dc_100 | 3 | 18106 / 17735 (1.021) | 58956 / 59022 (0.999) | 36212 / 35470 |
| dc_100 | 4 | 17438 / 16837 (1.036) | 96133 / 96280 (0.998) | 34876 / 33674 |
| fdem_70 | 3 | 19803 / 19606 (1.010) | 64495 / 64536 (0.999) | 39606 / 39212 |
| fdem_70 | 4 | 19669 / 19709 (0.998) | 104327 / 104378 (1.000) | 39338 / 39418 |
| grid3d_60 | 2 | 3375 / 3275 (1.031) | 14301 / 14337 (0.997) | 6750 / 6550 |
| grid3d_60 | 3 | 6266 / 5705 (1.098) | 21216 / 21303 (0.996) | 12532 / 11410 |
| grid3d_60 | 4 | 5235 / 5142 (1.018) | 33565 / 33572 (1.000) | 10470 / 10284 |

The inherited halo is the same within 0.4% everywhere, so separator placement relative to the parent's halo isn't what's left (finding 4's longer columns come from somewhere else). What does differ is separator size below the top: feral's are 2-4% larger on dc_100 at depths 2-4 and up to 10% larger on the grid at depth 3, while fdem_70 is level. That matches where the gap remains (dc and the grid behind, FDEM close), and it compounds over the roughly 12 levels of the recursion.

So the next candidate is bisection quality on the mid-size subgraphs (10k-600k vertices). feral's node refinement is one-sided: each pass moves separator vertices into one side only. A two-sided node FM (Karypis & Kumar 1998 describe node-based FM where a separator vertex can move to either side, taking the better gain) is the most direct thing to try next.

## Phase 3, step 3: METIS manual defaults (2026-12-05)

The METIS 5.1 manual (Apache-2.0, documentation only, no source read) lists these `ndmetis` defaults: one-sided node refinement (`-rtype=1sided`), imbalance 1.03 (`-ufactor=30`), random matching (`-ctype=rm`), compression of identical rows on, 10 refinement iterations, one separator per level. feral already refines one-sided, so two-sided node FM is not what METIS does by default and was set aside. The other three differ from feral (imbalance 1.20, sorted heavy-edge matching, no compression).

feral's SHEM breaks ties between equally heavy neighbors by lowest id. At the finest level of a regular mesh every edge weight is 1, so the matching runs along one axis (54 horizontal vs 135 vertical pairs on a 20x20 grid). `MetisOptions::matching` (default 0, unchanged) adds random matching (1) and SHEM with random ties (2).

Parity, fork/METIS median multiply-add ratio, mode 2 balance:

| variant | dc_100 | fdem_70 | grid3d_60 | dc_40 | SiNa | vibrobox | geomean |
|---|---|---|---|---|---|---|---|
| default (control rerun) | 1.075 | 1.032 | 1.129 | 1.108 | 1.253 | 1.302 | 0.981 |
| max_imbalance 0.03 | 1.114 | 1.015 | 1.188 | | 1.055 | 1.463 | 1.009 |
| random matching | 1.071 | 1.068 | 1.103 | 1.095 | 2.677 | 1.839 | 1.068 |
| random matching, nseps 3 | 1.083 | 0.983 | 1.077 | 0.983 | 4.414 | 0.833 | 1.019 |
| SHEM random ties | 1.065 | 1.025 | 1.102 | 1.131 | 2.138 | 1.174 | 1.017 |
| SHEM random ties, nseps 3 | 1.108 | 0.985 | 1.087 | 1.073 | 1.029 | 0.900 | **0.944** |
| SHEM lowest-id ties, nseps 3 (step 1) | 1.101 | 1.008 | 1.177 | 1.131 | 1.042 | 0.933 | 0.956 |

- The 1.03 imbalance makes the meshes worse, as in finding 3.
- Random ties fix the grid (1.18 to 1.09 at nseps 3) without the damage random matching does on SiNa. SiNa's single-separator results swing a lot by seed under either random variant, and nseps 3 settles them.
- SHEM random ties with nseps 3 fails only dc_100 (1.108) and fdem_70, and fdem_70 fails by being below METIS's best seed (0.985). The strict rule should probably only reject medians above METIS's max.
- dc_100 sits at 1.07-1.11 in every variant tried so far, so its gap has another cause.

## Phase 3, step 4: two-sided node FM (2026-12-05)

`sep_balance = 4` runs `refine_separator_fm_two_sided`: every separator vertex has a gain for each side, one queue per side, and each step takes the better feasible top (gain ties go to the lighter side). States are ranked as in mode 2. The METIS manual lists this as `-rtype=2sided`, not the `ndmetis` default.

| variant | dc_100 | fdem_70 | grid3d_60 | dc_70 | fdem_50 | t2dal | vibrobox | geomean |
|---|---|---|---|---|---|---|---|---|
| mode 2 (default, step 3 control) | 1.075 | 1.032 | 1.129 | 1.082 | 0.992 | 1.039 | 1.302 | 0.981 |
| two-sided | 0.903 | 1.126 | 1.034 | 0.916 | 1.099 | 1.393 | 3.595 | 1.079 |
| two-sided, nseps 3 | 0.871 | 1.115 | 0.998 | 0.940 | 1.076 | 1.142 | 2.421 | 1.031 |
| two-sided, random ties | 0.891 | 1.079 | 0.996 | 0.970 | 1.075 | 1.265 | 3.839 | 1.077 |
| two-sided, random ties, nseps 3 | **0.687** | 1.113 | **0.866** | 0.924 | 1.076 | 1.078 | 2.080 | 1.002 |

(nseps 3 rows compare against METIS at nseps 3.)

- Two-sided refinement is the first change that closes the regular-mesh gap. dc_100 drops below METIS in every variant, down to 0.69x with random ties and nseps 3 (wide seed spread, 1.67e12 to 2.40e12 multiply-adds).
- It costs 7-13% on FDEM (the unstructured tetrahedral meshes) and a lot on vibrobox and t2dal. So one refinement isn't right for both kinds of graph.
- The obvious next test is to run both refinements on each bisection and keep the better state, which costs about twice the refinement time.

## Phase 3, step 5: both refinements per bisection (2026-12-05)

Two ways to combine one-sided (mode 2) and two-sided (mode 4) refinement:

- `sep_balance = 5` refines with both at every uncoarsening level, from the same projected state, and keeps the better state (separator weight, then balance).
- `sep_balance = 6` runs the whole separator uncoarsening twice, once per refinement, and keeps the better final separator.

| variant | dc_100 | fdem_70 | grid3d_60 | dc_70 | SiNa | vibrobox | cvxqp3 | geomean |
|---|---|---|---|---|---|---|---|---|
| mode 2 (default) | 1.075 | 1.032 | 1.129 | 1.082 | 1.253 | 1.302 | 1.051 | 0.981 |
| mode 5 | 1.039 | 0.992 | 1.137 | 1.094 | 1.133 | 1.185 | 1.070 | 0.971 |
| mode 6 | 0.901 | 1.018 | 0.975 | 0.899 | 1.032 | 1.126 | 1.067 | 0.932 |
| mode 5, random ties, nseps 3 | 1.086 | 0.983 | 1.096 | 1.048 | 1.008 | 0.874 | 1.044 | 0.930 |
| mode 6, random ties, nseps 3 | **0.669** | **0.987** | **0.816** | 0.899 | 1.027 | 0.897 | 1.060 | **0.902** |

- Choosing level by level (mode 5) mostly follows one-sided, and loses most of the two-sided gain on the meshes. The better refinement only shows up over the whole chain.
- Mode 6 with random ties and nseps 3 has no matrix above 1.06x METIS. Its only parity failures are the two strict matrices landing below METIS's best seed.

Ordering time at 8 threads (P-cores), seed 1, 3 reps, against single-threaded C METIS:

| | dc_100 order (s) | dc_100 multiply-adds | fdem_70 order (s) | fdem_70 multiply-adds |
|---|---|---|---|---|
| C METIS, nseps 1 | 4.71 | 2.65e12 | 6.28 | 3.87e12 |
| C METIS, nseps 3 | 10.9 | 2.55e12 | 14.6 | 3.78e12 |
| feral default | 1.53 | 2.89e12 | 2.12 | 3.98e12 |
| feral mode 6 | 1.95 | 2.59e12 | 2.71 | 3.89e12 |
| feral mode 6, random ties, nseps 3 | 5.1 | 1.70e12 | 6.3-7.4 | 3.63e12 |

Mode 6 alone costs about 0.4-0.6 s and lands at METIS's factor cost. With random ties and nseps 3, ordering takes about as long as single-threaded METIS, and dc_100 needs 36% fewer multiply-adds than METIS (6% fewer on fdem_70).

## Phase 3, step 6: new defaults, end to end in rivrs (2026-12-05)

The defaults are now `sep_balance = 6`, `matching = 2` and `nseps = 3`. rivrs passes its own `nseps` (default 1) to feral-metis, so both values were run through the rivrs-sparse `rust-ordering` build (`rustbench-c`, 8 P-cores, `metis` ordering, 2 reps, the spread between reps was under 3%). Times are rep 1, in seconds.

| | dc_100 analyze | dc_100 factor | dc_100 total | dc_100 multiply-adds | fdem_70 analyze | fdem_70 factor | fdem_70 total | fdem_70 multiply-adds |
|---|---|---|---|---|---|---|---|---|
| C METIS, nseps 1 | 4.95 | 14.77 | 19.72 | 2.71e12 | 6.64 | 68.05 | 74.68 | 3.92e12 |
| C METIS, nseps 3 | 11.07 | 14.49 | 25.56 | 2.62e12 | 14.86 | 65.85 | 80.71 | 3.71e12 |
| feral, nseps 1 | 2.33 | 12.45 | 14.77 | 2.24e12 | 3.55 | 67.22 | 70.77 | 3.82e12 |
| feral, nseps 3 | 5.12 | 10.06 | 15.17 | 1.71e12 | 7.49 | 63.11 | 70.60 | 3.65e12 |

- At rivrs's default nseps 1, analyze plus factor is 25% faster than C METIS on dc_100 and 5% faster on fdem_70, and peak memory is lower on both (8.2 vs 9.1 GB, 22.7 vs 23.0 GB).
- nseps 3 buys a further 20% off the dc_100 factorization but spends it back in ordering time, so the totals match nseps 1. It would win when one analysis is reused for several factorizations.
- The earlier rust-ordering runs (mode 2, lowest-id ties) were 2-3 s slower than C METIS on dc_100. That gap is gone.

## Phase 3, step 7: compression and data reduction (2026-12-05)

Following Ashcraft (1995) and Ost, Schulz & Strash (2021), `nd-probe reduce` counts, independently of feral-scotch and feral-kahip, how far each reduction alone would shrink each graph: closed twins (the compression METIS applies by default), open twins, the degree-1 cascade, and degree-2 vertices left after it.

| matrix | closed twins (classes / n) | open twins | degree-1 removed | degree-2 left |
|---|---|---|---|---|
| dc_*, fdem_*, grid3d_60 | 1.000 | 1.000 | 0 | 0 |
| bloweybq, SiNa, t2dal | 1.000 | 1.000 | 0 | 0 |
| linverse, vibrobox | 0.9997 | 1.000 | 0 | 0 |
| aug3dcqp | 1.000 | 0.926 | 0.135 | 0.642 |
| blockqp1 | 0.667 | 0.9999 | 0 | 0 |
| bratu3d | 1.000 | 0.990 | 0.114 | 0 |
| cvxqp3 | 1.000 | 0.9999 | 0 | 0.0002 |
| ncvxqp1 | 1.000 | 1.000 | 0.009 | 0.037 |

- The matrices where feral still trails METIS (cvxqp3 1.06, t2dal 1.03, SiNa 1.03, ncvxqp1 1.01) have nothing to reduce, so neither compression nor the reductions explain that gap.
- Only blockqp1 compresses, and there METIS gives the same factor (5.14e6 multiply-adds) with compression on or off (`macs --metis-compress false`). Compression only halves METIS's ordering time there, and feral is already at 0.35x METIS's cost on it.
- aug3dcqp and bratu3d have real degree-1 and degree-2 structure, which would cut ordering time, but feral is already at or below METIS on both.

The next candidates for the remaining irregular matrices are the leaf orderings with boundary knowledge (multisection, Ashcraft & Liu 1998, and halo minimum degree, Hendrickson & Rothberg 1998, Pellegrini), and picking among the minimum vertex covers with the Dulmage-Mendelsohn decomposition (Pothen & Fan 1990).

## Phase 3, step 8: separator cover choice and halo leaves (2026-12-06)

Two options, both off by default, run on top of the new defaults (mode 6, random ties, nseps 3), 17 matrices, 5 seeds, 4 threads each:

- `sep_cover = 1` builds both extreme minimum vertex covers of the crossing-edge graph at the coarsest level (Konig from the A side and from the B side, the two ends of the Dulmage-Mendelsohn decomposition, Pothen & Fan 1990) and keeps the one with the lower (separator weight, imbalance).
- `leaf_order = 1` orders each leaf by exact minimum degree on the leaf plus its halo (its neighbors in the original graph, all in ancestor separators), eliminating only leaf vertices (Hendrickson & Rothberg 1998, Pellegrini, Roman & Amestoy 2000). The default orders each leaf with AMD on its own.

| matrix | default | `sep_cover = 1` | `leaf_order = 1` | both |
|---|---|---|---|---|
| dc_100 | 0.669 | 0.768 | 0.669 | 0.768 |
| fdem_70 | 0.987 | 0.985 | 0.987 | 0.985 |
| grid3d_60 | 0.816 | 0.816 | 0.816 | 0.816 |
| bloweybq | 0.997 | 0.997 | 0.983 | 0.983 |
| linverse | 1.001 | 1.001 | 1.050 | 1.050 |
| SiNa | 1.027 | 1.027 | 1.023 | 1.023 |
| t2dal | 1.033 | 1.032 | **0.960** | 0.961 |
| vibrobox | 0.897 | 0.899 | 0.889 | 0.890 |
| cvxqp3 | 1.060 | 1.058 | 1.055 | 1.053 |
| ncvxqp1 | 1.013 | 1.014 | 1.009 | 1.010 |
| geomean | 0.902 | 0.903 | **0.898** | 0.899 |

- The cover choice is noise on everything except dc_100, where it moves the median from 0.67 to 0.77 (the seeds land on different separators). Not worth keeping on.
- Halo leaves don't change the meshes (leaves are under 0.5% of their work) and help the small irregular matrices a little, t2dal most (7%). linverse gets 5% worse (exact minimum degree with lowest-index ties against AMD on a 3.7e5 multiply-add matrix). They add about 0.3 s (7%) to dc_100's ordering at 8 threads.

Multisection (Ashcraft & Liu 1998) replaces the bottom of the dissection with minimum degree, so it helps where minimum degree beats nested dissection. On the matrices still behind METIS it doesn't (seed 1, multiply-adds against METIS's):

| matrix | AMD alone | feral, nseps 3 |
|---|---|---|
| cvxqp3 | 4.21x | 1.02x |
| ncvxqp1 | 4.11x | 0.96x |
| SiNa | 2.59x | 0.96x |
| t2dal | 1.20x | 1.03x |
| vibrobox | 1.17x | 1.06x |
| linverse | **0.37x** | 1.00x |

That pointed away from multisection, but step 9 tries it anyway rather than assuming. The one matrix where minimum degree wins, linverse, wins by 2.7x over both METIS and feral.

## Parity rule is one-sided (2026-12-06)

Beating METIS is a win, so the strict rule now only fails when feral's median is above METIS's worst seed (it used to fail medians below METIS's best seed too). Under it the current defaults pass: dc_100 1.71e12 against METIS's worst 2.66e12, fdem_70 3.67e12 against 3.79e12, geomean 0.90, and no matrix above 1.10x METIS's worst seed. The "FAIL" verdicts on dc_100 and fdem_70 in steps 5 and 8 were all from beating METIS.

## Phase 3, step 9: trying multisection, AMD choice and Hopcroft-Karp (2026-12-06)

Step 8 argued these three away from other measurements. This step runs them.

**Choosing the cheaper of nested dissection and AMD** (`parity --choose-amd`: per seed, the lower of the fork's multiply-adds and AMD's on the whole graph, which is what a choice by predicted factor cost would pick). Same defaults, 17 matrices, 5 seeds:

| matrix | ND only | cheaper of ND and AMD | AMD time (s) |
|---|---|---|---|
| linverse | 1.001 | **0.371** | 0.002 |
| bloweybq | 0.997 | **0.638** | 0.002 |
| all others | | unchanged (ND cheaper) | |
| dc_100 | 0.669 | 0.669 | 1.28 |
| fdem_70 | 0.987 | 0.987 | 0.84 |
| geomean | 0.902 | **0.819** | |

AMD costs 1.3 s on dc_100 and 0.8 s on fdem_70 (serial), against about 5 s and 7 s for the 8-thread dissection, so running it alongside the dissection would hide most of it. The verdict passes.

**Multisection** (`multisection = 1`, `2` with AMD's dense-row deferral off): domains first, then the whole multisector by AMD on the graph left after eliminating the domains (`multisect::reorder`). Parity with 200-vertex halo domains:

| matrix | ND | multisection |
|---|---|---|
| dc_100 | 0.669 | 2.02 |
| fdem_70 | 0.987 | 5.91 |
| grid3d_60 | 0.816 | 1.73 |
| cvxqp3 | 1.060 | 1.86 |
| SiNa | 1.027 | 2.20 |
| t2dal | 1.033 | **0.897** |
| geomean | 0.902 | 1.40 |

Turning off dense-row deferral fixes SiNa (6.2e9 to 3.7e9 multiply-adds, seed 1) and helps vibrobox a little, nothing else. Larger domains (AMD on each, seed 1, multiply-adds against plain ND):

| matrix | 1000 | 4000 | 16000 |
|---|---|---|---|
| dc_40 | 1.17 | 1.13 | 1.69 |
| fdem_30 | 1.94 | 1.41 | 1.66 |
| grid3d_60 | 1.44 | 1.23 | 1.30 |
| cvxqp3 | 1.15 | 1.44 | 2.52 |
| SiNa | 1.15 | 1.91 | 2.69 |
| ncvxqp1 | 1.21 | 1.57 | 4.28 |
| linverse | 1.00 | 1.00 | 0.37 |

Multisection is worse at every domain size on everything except t2dal (and linverse at 16000, which is AMD on the whole matrix). Minimum degree on the multisector loses the top-down order nested dissection gives the separators. It stays as an option, off by default.

**Hopcroft-Karp** replaces Kuhn's matching in `construct_separator`. The orderings are identical (the Konig covers come from the Dulmage-Mendelsohn decomposition, which doesn't depend on the matching, and the thread-test hashes didn't move). Ordering time at 8 P-cores, 3 reps, Kuhn against Hopcroft-Karp: dc_100 4.92-5.01 s against 4.82-5.29 s, fdem_70 6.94-7.21 s against 6.81-7.42 s, grid3d_60 0.81-1.00 s against 0.82-0.94 s. No measurable difference, since the matching only runs on the coarsest graph. It stays, being no slower and `O(E sqrt(V))` instead of `O(VE)`.

The one change worth making is the AMD choice. It needs a cheap factor cost estimate for both orderings (etree and column counts, which rivrs already computes in its analysis).
