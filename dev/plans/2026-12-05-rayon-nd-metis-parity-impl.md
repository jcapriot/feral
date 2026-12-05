# feral-metis rayon ND and METIS parity: Implementation Plan (Phases 1, 2 and 4)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the measurement tools that say where feral-metis's separators lose to METIS, make feral-metis's nested dissection parallel with rayon and thread-count-independent, add `nseps`, and wire it into rivrs-sparse behind an opt-in feature.

**Architecture:** A standalone probe crate (`dev/nd-probe`, outside the feral workspace because it links C METIS through `metis-sys` and pulls rivrs-sparse) measures factor multiply-adds and per-subproblem separators against C METIS as a black box. feral-metis gets a hidden tracing entry point for the probe, a seed-per-subproblem scheme replacing the shared `&mut SplitMix`, positional permutation output so halves can be written independently, then `rayon::join` over halves, components, trials and `nseps` runs. rivrs-sparse gets a `rust-ordering` feature that routes its two METIS call sites through the fork.

**Tech Stack:** Rust 2024 (feral-metis `rust-version = "1.85"`), rayon 1.10 (already pinned in feral's workspace), metis-sys 0.3 and rivrs-sparse (probe only), faer 0.24 (via rivrs).

**Spec:** `dev/plans/2026-12-05-rayon-nd-metis-parity.md` (read it first; this plan argues from it).

**Scope:** Phase 3 (closing the quality gap) is deliberately not planned here. Its tasks depend on the diagnosis in Task 5, so it gets its own plan after the owner checkpoint at the end of Task 5.

## Global Constraints

- Fork `jcapriot/feral`, branch `rayon-nd`, local clone `/Users/jcapriot/codes/feral`. rivrs work on `jcapriot/rivrs-linalg` branch `proto/split-front`, clone `/Users/jcapriot/codes/rivrs-linalg`.
- **Do not read the METIS 5 source code.** Work from the papers (Karypis & Kumar 1998 SISC, Karypis & Kumar 1998 JPDC, Hendrickson & Leland 1995, Fiduccia & Mattheyses 1982) and from measuring C METIS as a black box through its public API.
- feral-metis stays MIT, `#![forbid(unsafe_code)]`, no build script, and no C dependency. `metis-sys` appears only in `dev/nd-probe` and in rivrs-sparse.
- For a fixed seed and options, the permutation must be bit-identical at 1, 2, 8 and 32 threads.
- Keep `metis_order`, `metis_order_full` and `metis_order_interruptible` signatures. Adding a field to `MetisOptions` (it has a `Default`) is allowed.
- Changing orderings produced through shared internals (`feral-scotch`, `feral-kahip`, feral's solver) is allowed. Sibling crates must build and pass their tests. Tests that pin exact orderings or fill numbers may be updated, with the measured effect in the commit body.
- Interrupt contract (`feral_ordering_core::interrupt` docs): parallel code must capture with `interrupt::current()` and re-install on each worker with `interrupt::scope_if`. `crates/feral-metis/tests/interrupt_threads.rs` must keep passing.
- feral commit rules (its `CLAUDE.md`): every commit has a body (what, why, evidence), `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` clean, `cargo test -p feral-metis` (and `-p feral-scotch -p feral-kahip` when shared internals change) before each code commit. Run `pre-commit install` once in the clone.
- rivrs commits use lowercase imperative subjects, no em dashes or semicolons, body not hard-wrapped, trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- All timing on bigbox: check load first (`uptime; free -g; tmux ls`), pin with `taskset -c 0,2,4,6,8,10,12,14`, long runs in tmux logging to a file. Matrices are in `~/bench/sparse-rust/mats/*.bin`.
- Goal 1 pass rule (spec): strict "median of 5 seeds within METIS's min..max over 5 seeds" on dc_100 and fdem_70. On the rest of the evaluation set, geometric mean of fork/METIS median multiply-adds at most 1.02, and no matrix with a median more than 10% above METIS's max.
- Reference METIS: `METIS_NodeND` with default options, numbering 0, `METIS_OPTION_SEED` set per seed, `nseps = 1`, on the full symmetric off-diagonal pattern.

## Review Focus

1. **Graphs that split into many components deep in the recursion** (FDEM meshes with boundary DOFs removed do this). Expect the same permutation at every thread count. Test in Task 7.
2. **Being called from inside a rayon pool** (rivrs runs analyses inside `par_iter`, feral's solver has its own pool). Expect no deadlock and the same output. Test in Task 7.
3. **A deadline that fires mid-run at 8 threads.** Expect `Err(OrderingError::Interrupted)` and never a partial or corrupted permutation. Test in Task 7.
4. **Tiny and degenerate inputs** (n = 0, 1, n <= `nd_to_amd_switch`, a complete graph where bisection degenerates to the AMD fallback). Expect valid permutations with no rayon tasks spawned below the cutoff. Test in Task 6 (serial) and Task 7 (8 threads).
5. **`nseps > 1` with the new seeding.** Expect the top-level separator to be no larger than with `nseps = 1` for the same seed, since run 0 of `nseps` is the `nseps = 1` run. Test in Task 6.

---

## Phase 1: measurement and diagnosis

### Task 1: probe crate with the factor-cost metric

**Files:**
- Create: `dev/nd-probe/Cargo.toml`, `dev/nd-probe/src/main.rs`, `dev/nd-probe/src/matrix.rs`, `dev/nd-probe/src/order.rs`, `dev/nd-probe/src/macs.rs`

**Interfaces:**
- Produces:
  - `matrix::Pattern { n: usize, col_ptr: Vec<i32>, row_idx: Vec<i32> }`: full symmetric, off-diagonal only, rows sorted, no duplicates (what both feral's `CscPattern` and METIS's `xadj/adjncy` take).
  - `matrix::load(path: &Path) -> anyhow::Result<Pattern>`: `.bin` (rivrs bench format: `i64 n, nnz, is_complex`, then `nnz` i64 rows, `nnz` i64 cols, values, rhs; read only the header and indices) and `.mtx` (Matrix Market coordinate, symmetric or general, pattern taken as `A + A^T`).
  - `order::metis(p: &Pattern, seed: i32, nseps: i32) -> Vec<i32>` (new-to-old, via `metis_sys::METIS_NodeND`) and `order::feral(p: &Pattern, opts: &feral_metis::MetisOptions) -> Vec<i32>` (via `metis_order_full`).
  - `macs::l_macs(p: &Pattern, perm_new_to_old: &[i32]) -> (f64, f64)` returning `(l_entries, l_macs)`. Build a faer `SymbolicSparseColMat` from the pattern plus the diagonal, call `rivrs_sparse::symmetric::AptpSymbolic::analyze` with `SymmetricOrdering::Custom`, and sum over supernodes with `m = (end - begin) + pattern.len()` and `ne = end - begin`: `l_entries += ne*(ne+1)/2 + ne*(m-ne)` and `l_macs += sum_{i<ne} r + r*(r+1)/2` with `r = m - i - 1` (the same formula as the rivrs bench harness). Both orderings go through the same function, so differences from post-factor amalgamation don't bias the comparison.
- Cargo: `[workspace]` (empty table, so it isn't part of feral's workspace), deps `feral-metis = { path = "../../crates/feral-metis" }`, `rivrs-sparse = { git = "https://github.com/jcapriot/rivrs-linalg", branch = "proto/split-front" }`, `metis-sys = "0.3"`, `faer = "0.24"`, `anyhow`, `clap` (derive).
- CLI: `nd-probe macs <matrix> --order metis|feral --seed <s>` prints one JSON line `{"matrix","order","seed","n","l_entries","l_macs","order_s"}`.

- [ ] **Step 1: Write the failing tests** in `src/macs.rs` / `src/matrix.rs`:
  - `grid_pattern_is_symmetric_offdiag`: a 10x10 5-point grid built in the test has `n = 100`, `col_ptr[100] == 360`, no diagonal entries, and every `(i, j)` has its `(j, i)`.
  - `identity_order_on_path_graph`: for a path graph of 5 vertices in natural order, `l_macs` equals the hand count for a tridiagonal LDL^T: `l_entries == 9.0` (5 diagonal + 4 subdiagonal) and `l_macs == 8.0` (each of the first 4 columns: `r = 1`, so `1 + 1 = 2`).
  - `metis_and_feral_give_permutations`: both orderings of a 40x40 grid are permutations of `0..1600`.
- [ ] **Step 2: Run them to verify they fail.** `cargo test --manifest-path dev/nd-probe/Cargo.toml`. Expected: compile errors for the missing functions.
- [ ] **Step 3: Implement** `matrix::load`, `order::metis`, `order::feral`, `macs::l_macs` and the `macs` subcommand as specified above.
- [ ] **Step 4: Run the tests.** Expected: all pass. Then sanity check on bigbox: `nd-probe macs ~/bench/sparse-rust/mats/dc_100.bin --order metis --seed 1` gives `l_macs` within a few percent of the rivrs bench's 2.713e12 (exact equality isn't expected, since this is pre-amalgamation and C METIS's seed path differs from rivrs's default call).
- [ ] **Step 5: Commit** (body: what the probe measures, why it's outside the workspace, and the dc_100 sanity number).

### Task 2: `parity` subcommand with the Goal 1 rule

**Files:**
- Create: `dev/nd-probe/src/parity.rs`
- Modify: `dev/nd-probe/src/main.rs`

**Interfaces:**
- Consumes: `matrix::load`, `order::metis`, `order::feral`, `macs::l_macs` (Task 1).
- Produces:
  - `parity::Row { matrix: String, metis: Vec<f64>, fork: Vec<f64> }` (l_macs per seed).
  - `parity::verdict(rows: &[Row], strict: &[&str]) -> Verdict`, where `Verdict { pass: bool, geomean_ratio: f64, worst: (String, f64), failures: Vec<String> }`. The ratio per matrix is `median(fork) / median(metis)`, the strict check is `min(metis) <= median(fork) <= max(metis)`, and the per-matrix cap is `median(fork) <= 1.10 * max(metis)`.
- CLI: `nd-probe parity <matrices...> --seeds 1..=5 [--strict dc_100,fdem_70] [--fork-opt key=value ...]` prints the table (one line per matrix: medians, ratio, min/max of each) and the verdict. `--fork-opt` sets `MetisOptions` fields by name for experiments.

- [ ] **Step 1: Write the failing tests** for `verdict`:
  - `strict_inside_spread_passes`: METIS `[100,102,104,106,108]`, fork `[101,103,105,107,109]` on a strict matrix gives `pass == true`.
  - `strict_outside_spread_fails`: the same METIS and fork `[109,110,111,112,113]` gives `pass == false`, with that matrix in `failures`.
  - `geomean_rule`: two non-strict matrices with ratios 1.00 and 1.05 give `geomean_ratio` about 1.0247 and `pass == false`. Ratios 1.00 and 1.03 give about 1.0149 and `pass == true`.
  - `cap_rule`: a non-strict matrix with `median(fork) = 1.11 * max(metis)` fails even when the geomean passes.
- [ ] **Step 2: Run them to verify they fail.**
- [ ] **Step 3: Implement** `verdict` and the subcommand.
- [ ] **Step 4: Run the tests to verify they pass.**
- [ ] **Step 5: Commit.**

### Task 3: hidden bisection trace in feral-metis

**Files:**
- Create: `crates/feral-metis/src/trace.rs`
- Modify: `crates/feral-metis/src/node_nd.rs` (factor the body of `multilevel_node_bisection` so the traced and untraced paths share one implementation), `crates/feral-metis/src/lib.rs` (add `pub use crate::trace;` inside `internals`)

**Interfaces:**
- Produces, in `feral_metis::internals::trace` (`#[doc(hidden)]`):
  - `BisectionTrace { n: usize, levels: usize, coarsest_n: usize, initial_cuts: Vec<i32>, best_initial: i32, sep_at_coarsest: usize, sep_per_level: Vec<usize>, final_sep: usize, part_a: usize, part_b: usize }`. Under `node_refine = true` (the default), `sep_per_level` holds the separator size after FM at each uncoarsening level. Under `false`, it holds the edge cut per level, and `sep_at_coarsest` is 0.
  - `traced_bisection(graph: &graph::Graph, opts: &MetisOptions, rng: &mut rng::SplitMix) -> (Vec<u8>, BisectionTrace)`
  - `nd_subproblems(pattern: &CscPattern, opts: &MetisOptions, max_depth: usize) -> Result<Vec<(usize, graph::Graph)>, OrderingError>`: replays the ND recursion with the same seed handling as `nd_order` and returns `(depth, subgraph)` for every subproblem that reaches multilevel bisection at depth `<= max_depth`.
- The trace must not change any ordering. Collecting it must cost nothing when not requested (pass `Option<&mut BisectionTrace>` through the shared implementation).

- [ ] **Step 1: Write the failing tests** in `trace.rs`:
  - `trace_labels_match_untraced`: on a 60x60 grid graph, `traced_bisection(...).0` equals what `multilevel_node_bisection` returns for the same options and seed.
  - `trace_is_consistent`: `trace.part_a + trace.part_b + trace.final_sep == trace.n`, and `best_initial == *initial_cuts.iter().min()`.
  - `subproblems_depth0_is_whole_graph`: `nd_subproblems(grid60, default, 0)` returns one entry with `nvtxs == 3600`.
- [ ] **Step 2: Run them to verify they fail.** `cargo test -p feral-metis trace`.
- [ ] **Step 3: Implement** the shared bisection with an optional trace, `traced_bisection` and `nd_subproblems`.
- [ ] **Step 4: Run** `cargo test -p feral-metis -p feral-scotch -p feral-kahip`. Expected: all pass, and the existing determinism tests are unchanged.
- [ ] **Step 5: Commit.**

### Task 4: `seps` subcommand (per-subproblem comparison)

**Files:**
- Create: `dev/nd-probe/src/seps.rs`
- Modify: `dev/nd-probe/src/main.rs`

**Interfaces:**
- Consumes: `trace::nd_subproblems`, `trace::traced_bisection` (Task 3), `matrix::load` (Task 1).
- Produces:
  - CLI `nd-probe seps <matrix> --depth 3 --seeds 1..=5`. For each subproblem, it prints:
    - feral's trace (median over seeds of each field);
    - C METIS's result on the same graph via `metis_sys::METIS_ComputeVertexSeparator` with `METIS_OPTION_SEED`: separator size and the two part sizes, median over seeds;
    - the ratio of feral to METIS separator size.
  - It also prints the column-count histogram of L (buckets as powers of 2 starting at 64, columns and share of multiply-adds per bucket) for the full feral and METIS orderings at seed 1, as in `dev/research/feral-metis-node-separator-fm-2026-09-17.md`.
  - `seps::graph_to_xadj(g: &graph::Graph) -> (Vec<i32>, Vec<i32>)` for the METIS call.

- [ ] **Step 1: Write the failing test** `metis_separator_is_valid`: on a 30x30 grid, the METIS separator from `ComputeVertexSeparator` leaves no edge between part 0 and part 1, and the three part sizes sum to 900.
- [ ] **Step 2: Run it to verify it fails.**
- [ ] **Step 3: Implement** the subcommand.
- [ ] **Step 4: Run the test to verify it passes.**
- [ ] **Step 5: Commit.**

### Task 5: run the diagnosis and checkpoint with the owner

**Files:**
- Create: `dev/research/rayon-nd-parity-diagnosis-2026-12.md`

- [ ] **Step 1: Baseline parity on bigbox.** Run `nd-probe parity` over dc_40, dc_70, dc_100, fdem_30, fdem_50, fdem_70 (`~/bench/sparse-rust/mats`) and the 10 matrices in rivrs `sparse/test-data/suitesparse-ci/{easy,hard}-indefinite/*.mtx`, with `--strict dc_100,fdem_70`. Keep the output in the note.
- [ ] **Step 2: Separator comparison.** Run `nd-probe seps --depth 3` on dc_100, fdem_70 and a 3D grid (generate a 60^3 7-point grid `.mtx` with a probe helper or a short script). Record per depth and stage where feral's separator falls behind METIS's.
- [ ] **Step 3: Write the note.** It covers:
  - which stage loses (coarsening depth and coarsest size, initial cut, refinement, or a depth-dependent pattern);
  - whether the loss is at the top level or mid-tree;
  - a ranked list of Phase 3 candidates with the evidence for each.
- [ ] **Step 4: Commit** the note (body: the headline numbers).
- [ ] **Step 5: Stop and report to the owner.** Give the verdict, the ranked candidates, and whether any candidate needs a fundamentally different algorithm. Phase 2 continues after the owner replies. Phase 3 gets its own plan.

## Phase 2: rayon nested dissection

### Task 6: seed-per-subproblem, positional output and `nseps` (still serial)

**Files:**
- Modify: `crates/feral-metis/src/node_nd.rs`, `crates/feral-metis/src/lib.rs` (`MetisOptions::nseps`), `crates/feral-metis/src/trace.rs` (follow the new seeding in `nd_subproblems`)

**Interfaces:**
- `MetisOptions` gains `pub nseps: u32` (default 1, doc comment: "independent multilevel node bisections per ND step, keeping the smallest separator; ties go to the lower run index"). `0` is treated as 1.
- Seeds: replace the shared `&mut SplitMix` in `recurse` with a `u64` seed per subproblem. Inside one bisection run, a local `SplitMix::new(run_seed)` drives coarsening, trials and FM as it does today. Derivation (this fixes the outputs, so use exactly this):

```rust
/// Seed for a child task, a pure function of the parent's seed and a tag.
fn child_seed(parent: u64, tag: u64) -> u64 {
    rng::SplitMix::new(parent ^ tag.wrapping_mul(0xD1B5_4A32_D192_ED03)).next_u64()
}
// tags: run k of nseps -> 0x100 + k, initial trial t -> 0x200 + t,
//       side A -> 1, side B -> 2, connected component c -> 0x1000 + c
// the top-level seed is opts.seed
```

- Initial trials: trial `t` uses `SplitMix::new(child_seed(run_seed, 0x200 + t))`. Keep the lowest post-FM cut, ties to the lower `t`.
- Output: `recurse` writes `perm_out[local_pos] = original_vertex` into its own `&mut [i32]` slice of length `subgraph.nvtxs`. Separator vertices take the last `ns` positions. Side A takes `[0, na)` and side B `[na, na + nb)`, carved with `split_at_mut`, and components are laid out in component order. `nd_order` returns the permutation directly, so `invert_iperm` is dropped.
- Stats: `recurse` returns its `MetisStats` (children merged by summing every field), with no `&mut MetisStats` threaded through.

- [ ] **Step 1: Write the failing tests** in `node_nd.rs`:
  - `nseps_default_is_one`: `MetisOptions::default().nseps == 1`.
  - `nseps_three_top_separator_not_larger`: on a 60x60 grid, the top-level `final_sep` from `nd_subproblems`/`traced_bisection` with `nseps = 3` is `<=` the one with `nseps = 1` for seeds 1..=5.
  - `child_seed_distinct`: `child_seed(s, 1) != child_seed(s, 2)` for 1000 values of `s`.
  - `positional_output_is_permutation`: graphs of 0, 1, 150 (below `nd_to_amd_switch`) and 3600 vertices, a complete graph `K_300`, and a 40x40 grid plus 50 isolated vertices all return valid permutations.
  - Keep `nd_order_deterministic` and the `node_refine` determinism tests.
- [ ] **Step 2: Run them to verify they fail.**
- [ ] **Step 3: Implement** the seeding, positional output, stats return and `nseps`.
- [ ] **Step 4: Run** `cargo test -p feral-metis -p feral-scotch -p feral-kahip` and `cargo test -p feral` (the solver uses feral-metis). Update only tests that pin exact orderings or fill numbers. Then run `nd-probe parity` on the Task 5 set and confirm the verdict and ratios moved by no more than seed noise from the Task 5 baseline.
- [ ] **Step 5: Commit** (body: the ordering change, the updated pinned tests with old and new values, and the parity before and after).

### Task 7: rayon over halves, components, trials and `nseps` runs

**Files:**
- Modify: `crates/feral-metis/Cargo.toml` (`rayon = { workspace = true }`, or `"1.10"` if the workspace doesn't export it), `crates/feral-metis/src/node_nd.rs`
- Create: `crates/feral-metis/tests/threads.rs`
- Modify: `crates/feral-metis/tests/interrupt_threads.rs`

**Interfaces:**
- `const PAR_CUTOFF: usize = 4096;` For a subproblem with `nvtxs >= PAR_CUTOFF`:
  - recurse on the two halves with `rayon::join`;
  - run the components with `par_iter` over the component list, each writing its own pre-split slice;
  - run the `niparts` trials and `nseps` runs with `par_iter` followed by a deterministic min-by-(value, index) reduce.
  
  Below the cutoff, the code is exactly the Task 6 serial path.
- Every spawned closure captures `let intr = interrupt::current();` before spawning and runs its body inside `interrupt::scope_if(intr.as_ref(), || ...)`. Errors from either side of a join propagate as `Err`, never a panic.

- [ ] **Step 1: Write the failing tests** in `tests/threads.rs`, using local pools (`rayon::ThreadPoolBuilder::new().num_threads(t).build()`):
  - `same_perm_any_thread_count`: for a 120x120 grid, a 30^3 7-point grid, and a 3D grid with every 7th vertex's edges removed (many components deep down), `metis_order_full` returns the same permutation at 1, 2, 8 and 32 threads, with default options and with `nseps = 3`.
  - `same_perm_as_serial_path`: the 8-thread result equals the Task 6 serial result for the same seed. Assert against a permutation hash recorded from Task 6's commit, stored in the test with a comment naming that commit.
  - `nested_in_pool`: calling `metis_order` from inside `pool.install(|| (0..4).into_par_iter().map(|_| metis_order(&p)).collect::<Vec<_>>())` on an 8-thread pool returns four identical permutations and doesn't deadlock.
  - `interrupt_at_8_threads`: `metis_order_interruptible` on the 30^3 grid with `Interrupt::at(Instant::now())`, inside an 8-thread pool, returns `Err(OrderingError::Interrupted)`.
  - `tiny_inputs_at_8_threads`: the Task 6 tiny and degenerate graphs return valid permutations inside an 8-thread pool.
  - In `interrupt_threads.rs`, add `every_poll_is_scoped_at_8_threads`. It is the existing test body run inside an 8-thread pool, asserting `counts.unscoped == 0`. Keep it in that binary with the existing test, with the census armed only around the ordering call.
- [ ] **Step 2: Run them to verify they fail** (the interrupt census test should fail once work moves to rayon without forwarding, so write it before the join).
- [ ] **Step 3: Implement** the parallel paths and interrupt forwarding.
- [ ] **Step 4: Run** `cargo test -p feral-metis -p feral-scotch -p feral-kahip -p feral` and clippy. Expected: all pass, with no permutation changes against Task 6.
- [ ] **Step 5: Commit.**

### Task 8: measure Phase 2 on bigbox

**Files:**
- Modify: `dev/research/rayon-nd-parity-diagnosis-2026-12.md` (append a Phase 2 section)

- [ ] **Step 1:** On bigbox, time the ordering call (`nd-probe macs ... --order feral`, `order_s`) on dc_100 and fdem_70 at 1 and 8 threads (`RAYON_NUM_THREADS`, pinned) with `nseps = 1` and `3`. Time C METIS at `nseps = 1` and `3` with the same command. Use 3 runs each and report the minimum.
- [ ] **Step 2:** Run `nd-probe parity` on the full Task 5 set with `nseps = 1` and `3`. This becomes the Phase 3 baseline.
- [ ] **Step 3:** Record speedup and parity in the note, and say whether the serial top-level bisections dominate at 8 threads (the trigger for the deferred intra-bisection work).
- [ ] **Step 4: Commit** the note.

## Phase 4: rivrs-sparse feature

### Task 9: `rust-ordering` feature in rivrs-sparse

**Files:**
- Modify: `/Users/jcapriot/codes/rivrs-linalg/sparse/Cargo.toml`, `/Users/jcapriot/codes/rivrs-linalg/sparse/src/ordering/metis.rs`

**Interfaces:**
- Cargo: `feral-metis = { git = "https://github.com/jcapriot/feral", branch = "rayon-nd", optional = true }`, with feature `rust-ordering = ["dep:feral-metis"]`. `metis-sys` stays a normal dependency for now (removing it is a later decision, per the spec).
- In `metis.rs`, keep the signature `call_metis_node_nd(n, xadj, adjncy, metis_options) -> Result<(Vec<i32>, Vec<i32>), SparseError>` and give it a `#[cfg(feature = "rust-ordering")]` body that:
  - builds `feral_metis::CscPattern::new(n, xadj, adjncy)` (the adjacency `mapped_adjacency` produces is already full symmetric, sorted, with no diagonal);
  - calls `metis_order_full` with `MetisOptions { nseps: metis_options.nseps.max(1) as u32, ..Default::default() }`;
  - maps `OrderingError` to `SparseError` the same way the C path maps METIS errors;
  - returns `(perm, iperm)`, skipping `METIS_LOCK` (feral-metis is thread-safe).
  
  The C body becomes `#[cfg(not(feature = "rust-ordering"))]`. Both `Metis` and `MatchOrderMetis` go through this one function, so no other call site changes.
- Tests that assert C-METIS-specific outputs (exact permutations, or `test_metis_nseps_reaches_metis`, if it asserts a METIS-specific difference) get `#[cfg(not(feature = "rust-ordering"))]`, plus a feature-on counterpart that asserts the property (a valid permutation, and `nseps = 3` accepted).

- [ ] **Step 1: Write the failing test** `rust_ordering_is_used` (`#[cfg(feature = "rust-ordering")]`): `metis_ordering_with` on a 40x40 grid with `nseps: 1` returns the same forward permutation as calling `feral_metis::metis_order_full` directly on the same adjacency.
- [ ] **Step 2: Run** `cargo test --features rust-ordering --lib ordering` and verify it fails.
- [ ] **Step 3: Implement** the cfg'd body.
- [ ] **Step 4: Run** `cargo test` and `cargo test --features rust-ordering`, plus `cargo clippy --all-targets --features rust-ordering`. Expected: both suites pass. Record any test that needed cfg-gating in the commit body.
- [ ] **Step 5: Benchmark** the analysis on bigbox for dc_100 and fdem_70 with and without the feature, using the existing `rustbench` harness rebuilt with the feature: analyze time, `l_macs`, factor time, 2 reps.
- [ ] **Step 6: Commit** in rivrs (voice-checked message with the benchmark numbers). Don't push unless the owner asks.
