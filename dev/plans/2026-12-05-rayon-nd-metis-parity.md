# feral-metis: rayon nested dissection and factor-cost parity with METIS

**Date:** 2026-12-05
**Fork:** `jcapriot/feral`, branch `rayon-nd`
**Consumer:** `rivrs-sparse` (jcapriot/rivrs-linalg, branch `proto/split-front`)

## Intent

`rivrs-sparse` (a multifrontal LDL^T solver in Rust) orders with C METIS through `metis-sys` (`METIS_NodeND`). We want to drop that C dependency and use a pure-Rust nested dissection instead. `feral-metis` is the closest existing crate (MIT, `forbid(unsafe_code)`, no build script), so we fork it and bring it up to what rivrs needs.

The hard requirement is **factor cost on par with METIS**. A faster ordering that makes the factorization more expensive is a loss, since the factor is 3-10x the cost of the ordering on our problems. Speed and threading come second.

## Where things stand

Measured on bigbox (i9-14900K, 8 P-cores pinned), feral-metis 0.4.0 with default options, fed to rivrs as a user-supplied ordering, against rivrs's C METIS 5 ordering (one run each):

| matrix | n | ordering time feral / METIS | multiply-adds feral / METIS | factor time feral / METIS |
|---|---|---|---|---|
| dc_100 (3D DC resistivity FV, real SPD) | 1.0M | 5.08 / ~4.6 s | 3.29e12 / 2.71e12 (+21%) | 17.9 / 14.7 s |
| fdem_70 (3D FDEM edge FEM, complex symmetric) | 1.0M | 6.81 / ~6.2 s | 4.39e12 / 3.92e12 (+12%) | 74.7 / 68.5 s |

feral's own research note (`dev/research/feral-metis-node-separator-fm-2026-09-17.md`) found the same kind of gap on grid Laplacians after `node_refine` landed: grid2d 300x300 and grid3d 40^3 are still about 1.3x behind real METIS in `sum (c_j - 1)^2`. It ruled out option tuning (a sweep moves results at most 10%), graph compression on its KKT matrices, and the top-level separator on the KKT case. Its stated next suspects are coarsening (SHEM matching quality) and METIS's coarsening schedule for node bisection. Our matrices are 3D meshes, so they behave like the grid case.

The crate is entirely serial. In `src/node_nd.rs`, `recurse` orders side A then side B of each bisection one after the other, `multilevel_node_bisection` runs its `niparts` trials in a loop, and a single `&mut SplitMix` RNG and `&mut MetisStats` thread through everything.

## Goals

1. **Factor-cost parity.** Across 5 seeds each, the median multiply-add count of rivrs's factorization with the fork's ordering is within the seed-to-seed spread (min to max) of C METIS's on the evaluation set below. METIS's seed alone moves fdem_70 by about 5%, which is why a single run can't decide this.
2. **Thread-count-independent output.** For a fixed seed and options, the permutation is bit-identical at 1, 2, 8 and 32 threads.
3. **Faster than C METIS at 8 threads** on dc_100 and fdem_70 (ordering call only).
4. **Drop-in for rivrs.** A cargo feature in rivrs-sparse switches `metis-sys` for the fork, covering `Metis`, `MatchOrderMetis` (METIS on the condensed graph) and `MetisOptions { nseps }`, and the full rivrs test suite passes with it.

**Pass rule for Goal 1 (builder's call, owner can override):** the strict median-within-spread rule must hold on dc_100 and fdem_70. On the rest of the set, the geometric mean of fork/METIS median multiply-adds must be at most 1.02, and no single matrix may have a median more than 10% above METIS's maximum over its seeds. The anti-goal "worse on the rest" means a regression beyond these bounds, not any regression.

**Reference METIS setup (builder's call):** the baseline is rivrs's plain `Metis` path at `nseps = 1`, on the same full symmetric off-diagonal pattern that the fork receives. On dc_100 and fdem_70, `Metis` and `MatchOrderMetis` produce identical orderings (MC64 matches every column to its own diagonal), so the table above holds for both. The fork may spend extra work by default (multiple coarsenings, compression) to reach parity, as long as Goal 3 still holds. `nseps > 1` is checked as a secondary comparison at matched settings.

**Evaluation set:** dc_100 and fdem_70 (on bigbox in `~/bench/sparse-rust/mats`), the smaller dc_40/dc_70/fdem_30/fdem_50, and the rivrs SuiteSparse CI matrices large enough to reach the multilevel path (n > 200 after compression, so nested dissection actually runs). Factor multiply-adds come from rivrs's symbolic analysis, so no numeric factorization is needed for the parity check; wall-clock factor runs are only for a final confirmation on the two big matrices.

## Non-goals

- Bit-for-bit reproduction of METIS's orderings.
- Parallelizing inside a single bisection (parallel coarsening, matching or FM, as mt-metis does). Only if, after the rayon recursion, the serial top-level bisections dominate the ordering time.
- Reworking feral's own solver (`Auto` routing, AMF) or the SCOTCH/KaHIP crates. Work happens in `feral-metis` and what it needs from `feral-ordering-core`. **Changing their behavior through shared code is fine (decided by the owner):** `feral-scotch` and `feral-kahip` call `feral_metis::internals` (`coarsen`, `refine_bisection`, `refine_separator_fm`, `initial_bisect_*`, `construct_separator`, `Graph`, `SplitMix`), and Phase 2 reseeding and Phase 3 fixes go straight into those shared paths and defaults. Sibling crates must still build and pass their tests; tests that pin exact orderings or fill numbers may be updated, with the change and its measured effect noted in the commit body.
- Vertex weights in the public API. rivrs passes none today.

## Anti-goals

- Parity reached by tuning to dc_100 and fdem_70 while getting worse on the rest of the evaluation set.
- Output that depends on thread count or scheduling, or a fast path that is only deterministic at one thread.
- Breaking feral's existing guarantees: its tests apart from pinned orderings or fill numbers, which may be updated (including `tests/interrupt_threads.rs`, which checks that interrupt polls are forwarded correctly), the `metis_order` / `metis_order_full` / `metis_order_interruptible` API, and its seed determinism contract.

## Constraints

- **License and provenance.** The fork stays MIT. rivrs is Apache-2.0 and its clean-room rules allow METIS (Apache-2.0), SPRAL and faer source, papers, and permissive code, and forbid GPL, LGPL and HSL source. feral-metis describes itself as implemented from the METIS papers without reading the METIS C code. **Decided by the owner (first attempt):** this work does not read the METIS 5 source, even though rivrs's rules would allow it (Apache-2.0). That keeps the fork MIT-only with no Apache attribution and consistent with feral's clean-room claim. If Phase 1 and Phase 3 stall short of parity, revisit this with the owner rather than pushing on blind. Work from the papers (Karypis & Kumar 1998 SISC "A fast and high quality multilevel scheme", Karypis & Kumar 1998 JPDC on k-way, Hendrickson & Leland 1995, Fiduccia & Mattheyses 1982) and from measurement against METIS as a black box.
- **Black-box oracle.** C METIS is available through `metis-sys` (already a rivrs dependency): `METIS_NodeND` for whole orderings and `METIS_ComputeVertexSeparator` for single separators on a given graph.
- **feral conventions** (from its `CLAUDE.md`): research note in `dev/research/` before implementation, plan in `dev/plans/`, tests first, commits with a body (what, why, evidence), `cargo fmt` and `cargo clippy -- -D warnings` via pre-commit, results logged in `dev/tried-and-rejected.md` when something doesn't pan out.
- **bigbox** for all timing: check load first, pin to the 8 P-cores (`taskset -c 0,2,...,14`), run long jobs in tmux with logs.

## Approaches considered

1. **Rayon first, then quality.** Parallel recursion and per-branch seeds first, then close the quality gap measured under the new random streams.
2. **Quality first, then rayon.** Tells us sooner whether parity is reachable, but the seeding change afterwards shifts every ordering and the tuning has to be rechecked.
3. **Also parallelize inside each bisection.** Much larger; deferred (see Non-goals).

**Chosen (by the owner): a diagnose-first variant of 1.** A short diagnostic phase runs first, because parity is the hard requirement and if the gap needs something fundamental we want to know before investing in threading. Then rayon, then the quality work, then the rivrs integration.

## The design, by phase

### Phase 1: diagnose the quality gap (about a day)

Build a small diagnostic binary (in the fork's `dev/` or a bench crate outside it) that, for a given matrix pattern:

- runs feral's `multilevel_node_bisection` and `METIS_ComputeVertexSeparator` on the same graph and compares separator size and balance, at the top level and on the subgraphs a few levels down (extract the subgraphs feral's recursion produces and hand the same ones to METIS, so the comparison is per subproblem, not per whole ordering);
- for each, splits feral's bisection into its stages (coarsening depth and coarsest size, best initial cut over `niparts`, cut after uncoarsening, separator before and after refinement) so the stage that loses ground is visible;
- reports the column-count histogram of L for both full orderings (as the research note did) to see whether the loss is at the top or mid-tree.

Output is a research note `dev/research/rayon-nd-parity-diagnosis-2026-12.md` naming the stage(s) responsible and a ranked list of fixes. **Checkpoint with the owner** before Phase 3 if the diagnosis says parity needs a fundamentally different algorithm (for example METIS's multiple-coarsening node bisection, or graph compression for the multi-DOF FDEM mesh).

### Phase 2: rayon nested dissection

- Add `rayon` as a dependency of `feral-metis` (the workspace already pins `rayon = "1.10"`).
- Change the recursion to write `perm[offset + i] = orig` into contiguous ranges, so each half gets its own `&mut` slice via `split_at_mut`. Separator vertices are written by the parent before the split.
- Derive each child's RNG from the parent's (for example, the parent draws two `u64` seeds after its bisection, one per side, in a fixed order). The output then depends only on the seed and the graph, not on scheduling.
- Run the two recursive calls with `rayon::join` when the subproblem is above a size cutoff (start around a few thousand vertices; below it, recurse serially to avoid task overhead). Run the `niparts` trials in parallel with per-trial seeds, keeping the lowest cut and breaking ties by trial index.
- Merge `MetisStats` from children after each join (sums, plus max for any max-type field).
- Preserve the interrupt contract: whatever `feral_ordering_core::interrupt` relies on must reach rayon workers (the existing `interrupt_threads.rs` test is the guard; extend it to cover a multi-thread run).
- Connected components at each level can also be ordered in parallel, the same way as the two halves.

Tests: determinism across thread counts (1, 2, 8, 32 via a local `ThreadPool`) on graphs that reach several ND levels, valid permutation checks, and the existing suite. Benchmarks: ordering time at 1 and 8 threads on dc_100 and fdem_70.

Note that the new seeding changes orderings relative to 0.4.0, so Phase 2 also re-measures quality (expected to move within seed noise) and that becomes the baseline for Phase 3.

### Phase 3: close the quality gap

Driven by Phase 1. Candidates, in the order the existing research suggests: coarsening (matching quality, coarsening floor and schedule for node bisection), multiple independent coarsenings per bisection keeping the best separator (what `nseps` does in METIS, which also gives rivrs its `MetisOptions::nseps`), graph compression of identical-adjacency vertices, and refinement details. Each change is measured on the full evaluation set against Goal 1, never on the two big matrices alone. Changes that don't help go in `dev/tried-and-rejected.md` with their numbers.

`nseps` needs to exist in the fork either way, since rivrs exposes it.

### Phase 4: swap into rivrs-sparse

- In rivrs-sparse, add a cargo feature (name left to the builder, for example `rust-ordering`) that routes `metis_ordering_with` / `match_order_metis_with` through the fork (as a git dependency on `jcapriot/feral`, branch `rayon-nd`) instead of `metis-sys`, building the full symmetric pattern the fork's `CscPattern` expects (sorted rows, no diagonal).
- Run the rivrs test suite with and without the feature, and the bigbox dc_100 / fdem_70 benchmarks for analysis time, multiply-adds and factor time.
- The feature stays opt-in during the prototype. Making it the default (and removing `metis-sys`) is a separate decision once Goal 1 holds.

## Left to the builder

- The diagnostic tool's exact form and where it lives.
- The rayon size cutoff, seed-derivation scheme and stats-merge details, as long as Goal 2 holds.
- The order of Phase 3 candidates after the diagnosis, and the cargo feature name in rivrs.
- Commit granularity, following feral's commit-body convention.
