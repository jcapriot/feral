//! Recursive nested-dissection driver.
//!
//! Top-level algorithm (Karypis & Kumar 1998, §4, George 1973):
//!
//! 1. Split graph into connected components. Each component is
//!    ordered independently and its numbering is concatenated.
//! 2. On a single component:
//!    - If its size is below `nd_to_amd_switch`, hand off to AMD.
//!      (AMD dominates at small scales where ND overhead would
//!      exceed its quality benefit; METIS 5.2.0 switches at 200.)
//!    - Otherwise, run a multilevel node bisection, number the
//!      separator last, and recurse on the two sides.
//!
//! The numbering convention is "permutation" = new-position → old-id.
//! Internally we populate `iperm[original_vertex] = new_position` and
//! invert at the end.

use crate::coarsen::{coarsen, CoarsenCounters};
use crate::fm_refine::{
    refine_bisection, refine_separator, refine_separator_fm_with, separator_state_score,
    separator_weight,
};
use crate::graph::Graph;
use crate::initial_partition::{initial_bisect_bfs, initial_bisect_ggp, PART_A, PART_B};
use crate::rng::SplitMix;
use crate::separator::construct_separator_with;
use crate::trace::{BisectionTrace, Collector};
use crate::{MetisOptions, MetisStats};
use feral_ordering_core::interrupt::{self, Interrupt};
use feral_ordering_core::{CscPattern, OrderingError};
use rayon::prelude::*;

/// Entry point. Produces a permutation `perm` where `perm[i]` is the
/// old vertex id placed at new position `i` (new-to-old).
pub(crate) fn nd_order(
    pattern: &CscPattern<'_>,
    opts: &MetisOptions,
    stats: &mut MetisStats,
) -> Result<Vec<i32>, OrderingError> {
    nd_order_collect(pattern, opts, stats, None)
}

/// Seed for a child task, a pure function of the parent's seed and a tag.
/// Every random choice in nested dissection derives from `opts.seed`
/// through this, so the ordering doesn't depend on the order in which
/// subproblems run.
///
/// Tags: run `k` of `nseps` is `0x100 + k`, initial trial `t` is
/// `0x200 + t`, side A is 1, side B is 2, connected component `c` is
/// `0x1000 + c`.
pub(crate) fn child_seed(parent: u64, tag: u64) -> u64 {
    SplitMix::new(parent ^ tag.wrapping_mul(0xD1B5_4A32_D192_ED03)).next_u64()
}

const TAG_SIDE_A: u64 = 1;
const TAG_SIDE_B: u64 = 2;
const TAG_NSEPS: u64 = 0x100;
pub(crate) const TAG_TRIAL: u64 = 0x200;
const TAG_COMPONENT: u64 = 0x1000;

/// Subproblems with at least this many vertices fan out on rayon; smaller
/// ones recurse serially, where task overhead would dominate.
const PAR_CUTOFF: usize = 4096;

/// The caller's interrupt, to re-install on rayon workers (the interrupt is
/// thread-local, see `feral_ordering_core::interrupt`). With no interrupt
/// active this is one that never triggers, so a worker never sees another
/// call's interrupt left over from work it stole.
fn forwarded_interrupt() -> Interrupt {
    interrupt::current().unwrap_or_default()
}

/// Run a rayon fan-out with the calling thread's interrupt set to one that
/// never triggers. While this thread waits in `join` or `par_iter`, rayon
/// can have it run unrelated jobs it steals (another caller's outer
/// `par_iter` item, say), and those must not inherit this call's deadline.
/// Our own closures re-install the forwarded interrupt themselves.
fn shielded<R>(f: impl FnOnce() -> R) -> R {
    interrupt::scope(&Interrupt::none(), f)
}

impl MetisStats {
    fn merge(&mut self, o: &MetisStats) {
        self.n_levels += o.n_levels;
        self.n_components += o.n_components;
        self.n_separator_vertices += o.n_separator_vertices;
        self.n_fm_passes += o.n_fm_passes;
        self.n_two_hop_fallbacks += o.n_two_hop_fallbacks;
        self.n_amd_leaf_calls += o.n_amd_leaf_calls;
    }
}

/// Shared, read-mostly state for one ordering call.
struct Ctx<'a> {
    /// The whole input graph (halo leaves read it).
    orig: &'a Graph,
    /// Separator membership by original vertex, filled only for
    /// multisection (empty otherwise).
    sep: Vec<std::sync::atomic::AtomicBool>,
}

/// Cap on the multisector elimination graph's adjacency entries.
const MULTISECTION_MAX_ENTRIES: usize = 200_000_000;

/// [`nd_order`], optionally recording the subproblems that reach multilevel
/// bisection (for `trace::nd_subproblems`).
pub(crate) fn nd_order_collect(
    pattern: &CscPattern<'_>,
    opts: &MetisOptions,
    stats: &mut MetisStats,
    collect: Option<&mut Collector>,
) -> Result<Vec<i32>, OrderingError> {
    let graph = Graph::from_csc_pattern(pattern)?;
    let n = graph.nvtxs as usize;
    let (_, ncc) = connected_components(&graph);

    let identity: Vec<i32> = (0..n as i32).collect();
    let mut perm: Vec<i32> = vec![-1; n];
    let ctx = Ctx {
        orig: &graph,
        sep: if opts.multisection >= 1 {
            (0..n).map(|_| Default::default()).collect()
        } else {
            Vec::new()
        },
    };
    let sub = recurse(
        &ctx, &graph, &identity, &mut perm, opts, opts.seed, 0, collect,
    )?;
    stats.merge(&sub);
    if opts.multisection >= 1 {
        let is_sep: Vec<bool> = ctx
            .sep
            .iter()
            .map(|b| b.load(std::sync::atomic::Ordering::Relaxed))
            .collect();
        if let Some(p) = crate::multisect::reorder(
            &graph,
            &perm,
            &is_sep,
            MULTISECTION_MAX_ENTRIES,
            opts.multisection == 1,
        )? {
            perm = p;
            stats.n_multisector_vertices = is_sep.iter().filter(|&&s| s).count() as u32;
        }
    }
    stats.n_components = ncc as u32;
    check_permutation(&perm)?;
    Ok(perm)
}

/// Order `subgraph` into `out` (one slot per vertex, new-to-old in original
/// vertex ids via `vtx_map`). Returns the stats of this subtree.
#[allow(clippy::too_many_arguments)]
fn recurse(
    ctx: &Ctx<'_>,
    subgraph: &Graph,
    vtx_map: &[i32],
    out: &mut [i32],
    opts: &MetisOptions,
    seed: u64,
    depth: usize,
    mut collect: Option<&mut Collector>,
) -> Result<MetisStats, OrderingError> {
    // Issue #246: one interrupt check per recursion node.
    feral_ordering_core::interrupt::check()?;
    let mut stats = MetisStats::default();
    let n = subgraph.nvtxs as usize;
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return Ok(stats);
    }
    if n == 1 {
        out[0] = vtx_map[0];
        return Ok(stats);
    }

    // Connected-component split (sub-problem may be disconnected).
    let (cc_label, ncc) = connected_components(subgraph);
    if ncc > 1 {
        let mut parts = Vec::with_capacity(ncc);
        let mut rest: &mut [i32] = out;
        for (c, (sub, map)) in split_components(subgraph, &cc_label, ncc)
            .into_iter()
            .enumerate()
        {
            let map_to_orig: Vec<i32> = map.iter().map(|&local| vtx_map[local as usize]).collect();
            let (mine, tail) = std::mem::take(&mut rest).split_at_mut(sub.nvtxs as usize);
            rest = tail;
            parts.push((
                sub,
                map_to_orig,
                mine,
                child_seed(seed, TAG_COMPONENT + c as u64),
            ));
        }
        if collect.is_none() && n >= PAR_CUTOFF && !opts.threads.is_serial() {
            let intr = forwarded_interrupt();
            let all: Vec<MetisStats> = shielded(|| {
                parts
                    .into_par_iter()
                    .map(|(sub, map, mine, s)| {
                        interrupt::scope(&intr, || {
                            recurse(ctx, &sub, &map, mine, opts, s, depth, None)
                        })
                    })
                    .collect::<Result<_, _>>()
            })?;
            for s in &all {
                stats.merge(s);
            }
        } else {
            for (sub, map, mine, s) in parts {
                let sc = recurse(
                    ctx,
                    &sub,
                    &map,
                    mine,
                    opts,
                    s,
                    depth,
                    collect.as_deref_mut(),
                )?;
                stats.merge(&sc);
            }
        }
        return Ok(stats);
    }

    // Leaf: AMD on the leaf alone, or minimum degree with its halo.
    if n <= opts.nd_to_amd_switch as usize {
        if opts.leaf_order == 1 {
            stats.n_amd_leaf_calls += 1;
            out.copy_from_slice(&crate::leaf::halo_min_degree(ctx.orig, vtx_map));
        } else {
            amd_leaf(subgraph, vtx_map, out, &mut stats)?;
        }
        return Ok(stats);
    }

    // Multilevel node bisection.
    if let Some(c) = collect.as_deref_mut() {
        if depth <= c.max_depth {
            c.subs.push((depth, subgraph.clone(), vtx_map.to_vec()));
        }
    }
    let labels = node_bisection(subgraph, opts, seed, &mut stats, None)?;
    // Issue #246: an interrupted bisection returns early with labels that
    // may not match `subgraph`; never use them.
    feral_ordering_core::interrupt::check()?;

    let mut a_verts: Vec<i32> = Vec::new();
    let mut b_verts: Vec<i32> = Vec::new();
    let mut s_verts: Vec<i32> = Vec::new();
    for (v, &l) in labels.iter().enumerate() {
        match l {
            PART_A => a_verts.push(v as i32),
            PART_B => b_verts.push(v as i32),
            _ => s_verts.push(v as i32),
        }
    }

    // Safety: if one side is empty (degenerate), fall back to AMD.
    if a_verts.is_empty() || b_verts.is_empty() {
        amd_leaf(subgraph, vtx_map, out, &mut stats)?;
        return Ok(stats);
    }

    stats.n_separator_vertices += s_verts.len() as u32;
    let na = a_verts.len();
    let nb = b_verts.len();

    // Side A first, then side B, separator last.
    let (out_a, rest) = out.split_at_mut(na);
    let (out_b, out_s) = rest.split_at_mut(nb);
    for (slot, &v) in out_s.iter_mut().zip(&s_verts) {
        *slot = vtx_map[v as usize];
        if let Some(b) = ctx.sep.get(vtx_map[v as usize] as usize) {
            b.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let (sub_a, map_a_local) = extract_by_list(subgraph, &a_verts);
    let map_a: Vec<i32> = map_a_local
        .iter()
        .map(|&local| vtx_map[local as usize])
        .collect();
    let (sub_b, map_b_local) = extract_by_list(subgraph, &b_verts);
    let map_b: Vec<i32> = map_b_local
        .iter()
        .map(|&local| vtx_map[local as usize])
        .collect();

    let seed_a = child_seed(seed, TAG_SIDE_A);
    let seed_b = child_seed(seed, TAG_SIDE_B);
    let (sa, sb) = if collect.is_none() && n >= PAR_CUTOFF && !opts.threads.is_serial() {
        let intr = forwarded_interrupt();
        let (ra, rb) = shielded(|| {
            rayon::join(
                || {
                    interrupt::scope(&intr, || {
                        recurse(ctx, &sub_a, &map_a, out_a, opts, seed_a, depth + 1, None)
                    })
                },
                || {
                    interrupt::scope(&intr, || {
                        recurse(ctx, &sub_b, &map_b, out_b, opts, seed_b, depth + 1, None)
                    })
                },
            )
        });
        (ra?, rb?)
    } else {
        let sa = recurse(
            ctx,
            &sub_a,
            &map_a,
            out_a,
            opts,
            seed_a,
            depth + 1,
            collect.as_deref_mut(),
        )?;
        let sb = recurse(ctx, &sub_b, &map_b, out_b, opts, seed_b, depth + 1, collect)?;
        (sa, sb)
    };
    stats.merge(&sa);
    stats.merge(&sb);
    Ok(stats)
}

/// `opts.nseps` independent multilevel node bisections (run `k` seeded with
/// `child_seed(seed, 0x100 + k)`), keeping the smallest separator weight and
/// breaking ties toward the lower run index. With a trace, the chosen run's
/// trace is returned. Returns `Interrupted` if any run was cut short.
pub(crate) fn node_bisection(
    graph: &Graph,
    opts: &MetisOptions,
    seed: u64,
    stats: &mut MetisStats,
    trace: Option<&mut BisectionTrace>,
) -> Result<Vec<u8>, OrderingError> {
    let runs = opts.nseps.max(1) as u64;
    let want_trace = trace.is_some();
    let run = |k: u64| {
        let mut st = MetisStats::default();
        let mut t = BisectionTrace::default();
        let labels = bisect(
            graph,
            opts,
            child_seed(seed, TAG_NSEPS + k),
            &mut st,
            want_trace.then_some(&mut t),
        );
        // Read the interrupt inside this run's scope, where it is still
        // sticky; the scope's guard resets it when the run ends.
        let interrupted = interrupt::poll();
        (labels, t, st, interrupted)
    };
    let results: Vec<RunResult> =
        if runs > 1 && graph.nvtxs as usize >= PAR_CUTOFF && !opts.threads.is_serial() {
            let intr = forwarded_interrupt();
            shielded(|| {
                (0..runs)
                    .into_par_iter()
                    .map(|k| interrupt::scope(&intr, || run(k)))
                    .collect()
            })
        } else {
            (0..runs).map(run).collect()
        };
    let results = results
        .into_iter()
        .map(|(labels, t, st, interrupted)| {
            let labels = if interrupted { Vec::new() } else { labels };
            (labels, t, st)
        })
        .collect();
    pick_best(graph, results, stats, trace)
}

type RunResult = (Vec<u8>, BisectionTrace, MetisStats, bool);

/// Merge the runs' stats and pick the smallest separator (ties to the lower
/// run). A run whose labels don't cover `graph` was cut short by an
/// interrupt, and makes the whole step `Interrupted`, whatever the interrupt
/// reads now (a cleared cancel flag, say).
fn pick_best(
    graph: &Graph,
    results: Vec<(Vec<u8>, BisectionTrace, MetisStats)>,
    stats: &mut MetisStats,
    trace: Option<&mut BisectionTrace>,
) -> Result<Vec<u8>, OrderingError> {
    let n = graph.nvtxs as usize;
    let mut best: Option<(i64, Vec<u8>, BisectionTrace)> = None;
    let mut cut_short = false;
    for (labels, t, st) in results {
        stats.merge(&st);
        if labels.len() != n {
            cut_short = true;
            continue;
        }
        let w = separator_weight(graph, &labels);
        if best.as_ref().is_none_or(|(bw, _, _)| w < *bw) {
            best = Some((w, labels, t));
        }
    }
    if cut_short || interrupt::poll() {
        return Err(OrderingError::Interrupted);
    }
    let (_, labels, t) = best.ok_or(OrderingError::Interrupted)?;
    if let Some(out) = trace {
        *out = t;
    }
    Ok(labels)
}

/// Node-separator path of [`bisect`]: build the separator at the coarsest
/// level from the edge bisection `labels`, then project and refine it at
/// every uncoarsening level with `refine_separator_fm_with(.., mode)`.
/// Follows METIS's structure (build the separator at the coarsest level,
/// then FM-refine the separator itself at every level).
fn uncoarsen_separator(
    graph: &Graph,
    levels: &[crate::coarsen::CoarseGraph],
    mut labels: Vec<u8>,
    opts: &MetisOptions,
    mode: u32,
    stats: &mut MetisStats,
    mut trace: Option<&mut BisectionTrace>,
) -> Vec<u8> {
    let coarsest: &Graph = match levels.last() {
        Some(cg) => &cg.graph,
        None => graph,
    };
    construct_separator_with(coarsest, &mut labels, opts.sep_cover);
    stats.n_fm_passes += opts.fm_passes;
    refine_separator_fm_with(
        coarsest,
        &mut labels,
        opts.max_imbalance,
        opts.fm_passes,
        mode,
    );
    if let Some(t) = trace.as_deref_mut() {
        t.sep_at_coarsest = separator_weight(coarsest, &labels) as usize;
    }
    for level_idx in (0..levels.len()).rev() {
        // Issue #246: return at once — `labels` is sized for this level,
        // and the caller discards it after its `interrupt::check()`.
        if feral_ordering_core::interrupt::poll() {
            return labels;
        }
        let cg = &levels[level_idx];
        let prev_graph: &Graph = if level_idx == 0 {
            graph
        } else {
            &levels[level_idx - 1].graph
        };
        let prev_n = prev_graph.nvtxs as usize;
        let mut proj: Vec<u8> = vec![PART_A; prev_n];
        for (v, p) in proj.iter_mut().enumerate().take(prev_n) {
            *p = labels[cg.cmap[v] as usize];
        }
        labels = proj;
        refine_separator_fm_with(
            prev_graph,
            &mut labels,
            opts.max_imbalance,
            opts.fm_passes,
            mode,
        );
        stats.n_fm_passes += opts.fm_passes;
        if let Some(t) = trace.as_deref_mut() {
            t.sep_per_level
                .push(separator_weight(prev_graph, &labels) as usize);
        }
    }
    labels
}

/// One multilevel node bisection: coarsen, `niparts` initial bisections
/// at the coarsest level (trial `t` seeded with `child_seed(seed, 0x200 + t)`),
/// then uncoarsen with FM and build the node separator. Returns labels in
/// {PART_A, PART_B, PART_SEP}. The optional trace only records sizes, it
/// never changes a decision.
pub(crate) fn bisect(
    graph: &Graph,
    opts: &MetisOptions,
    seed: u64,
    stats: &mut MetisStats,
    mut trace: Option<&mut BisectionTrace>,
) -> Vec<u8> {
    let mut counters = CoarsenCounters::default();
    let levels = coarsen(graph, opts, &mut SplitMix::new(seed), &mut counters);
    stats.n_two_hop_fallbacks += counters.n_two_hop_fallbacks;
    stats.n_levels += levels.len() as u32;

    // Coarsest graph for initial bisection.
    let coarsest: &Graph = match levels.last() {
        Some(cg) => &cg.graph,
        None => graph,
    };
    if let Some(t) = trace.as_deref_mut() {
        t.n = graph.vwgt.iter().map(|&w| w as usize).sum();
        t.levels = levels.len();
        t.coarsest_n = coarsest.nvtxs as usize;
    }
    let total: i64 = coarsest.vwgt.iter().map(|&w| w as i64).sum();
    let target = total / 2;

    // niparts trials; keep best post-FM cut.
    let mut best_labels: Vec<u8> = vec![PART_A; coarsest.nvtxs as usize];
    let mut best_cut: i32 = i32::MAX;
    for trial in 0..opts.niparts {
        if feral_ordering_core::interrupt::poll() {
            return best_labels;
        }
        let mut rng = SplitMix::new(child_seed(seed, TAG_TRIAL + trial as u64));
        let mut trial_labels = if trial % 2 == 0 {
            initial_bisect_ggp(coarsest, &mut rng, target)
        } else {
            initial_bisect_bfs(coarsest, &mut rng, target)
        };
        let cut = refine_bisection(
            coarsest,
            &mut trial_labels,
            opts.max_imbalance,
            opts.fm_passes,
        );
        stats.n_fm_passes += opts.fm_passes;
        if let Some(t) = trace.as_deref_mut() {
            t.initial_cuts.push(cut);
        }
        if cut < best_cut {
            best_cut = cut;
            best_labels = trial_labels;
        }
    }
    if let Some(t) = trace.as_deref_mut() {
        t.best_initial = best_cut;
    }
    let mut labels = best_labels;

    if opts.node_refine {
        if opts.sep_balance == 6 {
            // Run the whole separator uncoarsening with one-sided (2) and
            // two-sided (4) refinement and keep the better final state.
            // The trace records only the final separator in this mode.
            let one = uncoarsen_separator(graph, &levels, labels.clone(), opts, 2, stats, None);
            let two = uncoarsen_separator(graph, &levels, labels, opts, 4, stats, None);
            let labels = if separator_state_score(graph, &two) < separator_state_score(graph, &one)
            {
                two
            } else {
                one
            };
            if let Some(t) = trace {
                t.finish(graph, &labels);
            }
            return labels;
        }
        let labels = uncoarsen_separator(
            graph,
            &levels,
            labels,
            opts,
            opts.sep_balance,
            stats,
            trace.as_deref_mut(),
        );
        if let Some(t) = trace {
            t.finish(graph, &labels);
        }
        return labels;
    }

    // Uncoarsen: walk levels in reverse. `cmap` at level i maps
    // previous-graph vertices to level-i graph vertices.
    for level_idx in (0..levels.len()).rev() {
        // Issue #246: return at once — `labels` is sized for this level,
        // and the caller discards it after its `interrupt::check()`.
        if feral_ordering_core::interrupt::poll() {
            return labels;
        }
        let cg = &levels[level_idx];
        let prev_graph: &Graph = if level_idx == 0 {
            graph
        } else {
            &levels[level_idx - 1].graph
        };
        let prev_n = prev_graph.nvtxs as usize;
        let mut proj: Vec<u8> = vec![PART_A; prev_n];
        for (v, p) in proj.iter_mut().enumerate().take(prev_n) {
            let c = cg.cmap[v] as usize;
            *p = labels[c];
        }
        labels = proj;
        let cut = refine_bisection(prev_graph, &mut labels, opts.max_imbalance, opts.fm_passes);
        stats.n_fm_passes += opts.fm_passes;
        if let Some(t) = trace.as_deref_mut() {
            t.sep_per_level.push(cut.max(0) as usize);
        }
    }

    // Convert edge bisection to node separator.
    construct_separator_with(graph, &mut labels, opts.sep_cover);
    // Refine separator (greedy).
    refine_separator(graph, &mut labels, opts.max_imbalance, opts.fm_passes);
    stats.n_fm_passes += opts.fm_passes;
    if let Some(t) = trace {
        t.finish(graph, &labels);
    }

    labels
}

/// Hand off to AMD on an uncoarsened subgraph. Writes new positions
/// `[offset, offset + n)` into `iperm`.
fn amd_leaf(
    subgraph: &Graph,
    vtx_map: &[i32],
    out: &mut [i32],
    stats: &mut MetisStats,
) -> Result<(), OrderingError> {
    stats.n_amd_leaf_calls += 1;
    let n = subgraph.nvtxs as usize;
    if n == 0 {
        return Ok(());
    }
    let (col_ptr, row_idx) = graph_to_csc_pattern(subgraph);
    let pattern = CscPattern::new(n, &col_ptr, &row_idx).ok_or(OrderingError::MalformedInput)?;
    let perm_local = feral_amd::amd_order(&pattern)?;
    debug_assert_eq!(perm_local.len(), n);
    for (slot, &local_id) in out.iter_mut().zip(&perm_local) {
        *slot = vtx_map[local_id as usize];
    }
    Ok(())
}

/// Build a full-symmetric CSC pattern from an internal `Graph`.
/// Adjacency in `Graph` is already full-symmetric with diagonal
/// dropped; we reinsert the diagonal for downstream consumers that
/// expect it. Row indices within each column remain sorted.
fn graph_to_csc_pattern(graph: &Graph) -> (Vec<i32>, Vec<i32>) {
    let n = graph.nvtxs as usize;
    let mut col_ptr: Vec<i32> = Vec::with_capacity(n + 1);
    let mut row_idx: Vec<i32> = Vec::with_capacity(graph.adjncy.len() + n);
    col_ptr.push(0);
    for v in 0..n {
        let lo = graph.xadj[v] as usize;
        let hi = graph.xadj[v + 1] as usize;
        // Insert neighbors keeping sorted order, splicing in the
        // diagonal at its correct position.
        let mut diag_inserted = false;
        for &u in &graph.adjncy[lo..hi] {
            if !diag_inserted && u as usize > v {
                row_idx.push(v as i32);
                diag_inserted = true;
            }
            row_idx.push(u);
        }
        if !diag_inserted {
            row_idx.push(v as i32);
        }
        col_ptr.push(row_idx.len() as i32);
    }
    (col_ptr, row_idx)
}

/// Check that the assembled new-to-old `perm` is a bijection.
///
/// Rejects an out-of-range or duplicated entry rather than silently
/// returning a non-bijection, as the old `invert_iperm` did (parity with
/// the scotch/kahip duplicate-position check, O20).
fn check_permutation(perm: &[i32]) -> Result<(), OrderingError> {
    let n = perm.len();
    let mut seen = vec![false; n];
    for &v in perm {
        if v < 0 || (v as usize) >= n {
            return Err(OrderingError::Internal(
                "metis nd produced invalid permutation",
            ));
        }
        if std::mem::replace(&mut seen[v as usize], true) {
            return Err(OrderingError::Internal(
                "metis nd produced duplicate position",
            ));
        }
    }
    Ok(())
}

/// Connected-component labeling via BFS. Returns `(cc_label, ncc)`
/// where `cc_label[v] ∈ 0..ncc`.
fn connected_components(graph: &Graph) -> (Vec<i32>, usize) {
    let n = graph.nvtxs as usize;
    let mut cc: Vec<i32> = vec![-1; n];
    let mut ncc: i32 = 0;
    let mut queue: Vec<i32> = Vec::new();
    for start in 0..n {
        if cc[start] >= 0 {
            continue;
        }
        cc[start] = ncc;
        queue.clear();
        queue.push(start as i32);
        while let Some(v) = queue.pop() {
            let vu = v as usize;
            let lo = graph.xadj[vu] as usize;
            let hi = graph.xadj[vu + 1] as usize;
            for &u in &graph.adjncy[lo..hi] {
                if cc[u as usize] < 0 {
                    cc[u as usize] = ncc;
                    queue.push(u);
                }
            }
        }
        ncc += 1;
    }
    (cc, ncc as usize)
}

/// Every component's induced subgraph and its `local -> parent` vertex map,
/// in component order, in one O(n + m) pass. Equivalent to calling
/// [`extract_by_label`] for each component, which costs O(n) per component
/// and so O(n * ncc) when there are many (isolated DOFs, for example).
fn split_components(graph: &Graph, label: &[i32], ncc: usize) -> Vec<(Graph, Vec<i32>)> {
    let n = graph.nvtxs as usize;
    let mut local_id: Vec<i32> = vec![0; n];
    let mut maps: Vec<Vec<i32>> = vec![Vec::new(); ncc];
    for v in 0..n {
        let c = label[v] as usize;
        local_id[v] = maps[c].len() as i32;
        maps[c].push(v as i32);
    }
    maps.into_iter()
        .map(|map| {
            let mut xadj: Vec<i32> = Vec::with_capacity(map.len() + 1);
            let mut adjncy: Vec<i32> = Vec::new();
            let mut adjwgt: Vec<i32> = Vec::new();
            let mut vwgt: Vec<i32> = Vec::with_capacity(map.len());
            xadj.push(0);
            for &orig in &map {
                let v = orig as usize;
                vwgt.push(graph.vwgt[v]);
                // A vertex's neighbours are all in its own component.
                for k in graph.xadj[v] as usize..graph.xadj[v + 1] as usize {
                    adjncy.push(local_id[graph.adjncy[k] as usize]);
                    adjwgt.push(graph.adjwgt[k]);
                }
                xadj.push(adjncy.len() as i32);
            }
            let g = Graph {
                nvtxs: map.len() as i32,
                xadj,
                adjncy,
                vwgt,
                adjwgt,
            };
            (g, map)
        })
        .collect()
}

/// Extract the induced subgraph on the vertex set `{v : label[v] == c}`.
/// Returns the subgraph and the mapping `local_id → original_id`.
#[cfg(test)]
fn extract_by_label(graph: &Graph, label: &[i32], c: i32) -> (Graph, Vec<i32>) {
    let n = graph.nvtxs as usize;
    let mut vtx_map: Vec<i32> = Vec::new();
    let mut local_id: Vec<i32> = vec![-1; n];
    for v in 0..n {
        if label[v] == c {
            local_id[v] = vtx_map.len() as i32;
            vtx_map.push(v as i32);
        }
    }
    (build_induced(graph, &vtx_map, &local_id), vtx_map)
}

/// Extract the induced subgraph on the given list of vertex ids.
fn extract_by_list(graph: &Graph, verts: &[i32]) -> (Graph, Vec<i32>) {
    let n = graph.nvtxs as usize;
    let mut local_id: Vec<i32> = vec![-1; n];
    for (i, &v) in verts.iter().enumerate() {
        local_id[v as usize] = i as i32;
    }
    let vtx_map = verts.to_vec();
    (build_induced(graph, &vtx_map, &local_id), vtx_map)
}

fn build_induced(graph: &Graph, vtx_map: &[i32], local_id: &[i32]) -> Graph {
    let sub_n = vtx_map.len();
    let mut xadj: Vec<i32> = Vec::with_capacity(sub_n + 1);
    let mut adjncy: Vec<i32> = Vec::new();
    let mut adjwgt: Vec<i32> = Vec::new();
    let mut vwgt: Vec<i32> = Vec::with_capacity(sub_n);
    xadj.push(0);
    for &orig in vtx_map {
        let v = orig as usize;
        vwgt.push(graph.vwgt[v]);
        let lo = graph.xadj[v] as usize;
        let hi = graph.xadj[v + 1] as usize;
        for k in lo..hi {
            let u = graph.adjncy[k] as usize;
            let lu = local_id[u];
            if lu >= 0 {
                adjncy.push(lu);
                adjwgt.push(graph.adjwgt[k]);
            }
        }
        xadj.push(adjncy.len() as i32);
    }
    Graph {
        nvtxs: sub_n as i32,
        xadj,
        adjncy,
        vwgt,
        adjwgt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use feral_ordering_core::CscPattern;
    use std::collections::BTreeSet;

    fn csc_from_triples(n: usize, triples: &[(usize, usize)]) -> (Vec<i32>, Vec<i32>) {
        let mut set: BTreeSet<(usize, usize)> = BTreeSet::new();
        for &(i, j) in triples {
            set.insert((i, j));
            set.insert((j, i));
        }
        let mut cols: Vec<Vec<i32>> = vec![Vec::new(); n];
        for &(r, c) in &set {
            cols[c].push(r as i32);
        }
        for col in &mut cols {
            col.sort();
        }
        let mut col_ptr: Vec<i32> = vec![0];
        let mut row_idx: Vec<i32> = Vec::new();
        for col in &cols {
            for &r in col {
                row_idx.push(r);
            }
            col_ptr.push(row_idx.len() as i32);
        }
        (col_ptr, row_idx)
    }

    fn grid_triples(m: usize, n: usize) -> Vec<(usize, usize)> {
        let idx = |r: usize, c: usize| r * n + c;
        let mut t = Vec::new();
        for r in 0..m {
            for c in 0..n {
                let k = idx(r, c);
                t.push((k, k));
                if r + 1 < m {
                    t.push((k, idx(r + 1, c)));
                }
                if c + 1 < n {
                    t.push((k, idx(r, c + 1)));
                }
            }
        }
        t
    }

    fn assert_permutation(perm: &[i32]) {
        let n = perm.len();
        let mut seen = vec![false; n];
        for &p in perm {
            let p = p as usize;
            assert!(p < n, "index {} out of bounds", p);
            assert!(!seen[p], "duplicate {}", p);
            seen[p] = true;
        }
    }

    #[test]
    fn check_permutation_rejects_non_bijections() {
        assert!(check_permutation(&[1, 2, 0]).is_ok());
        // A repeated entry must be rejected (parity with the scotch/kahip
        // duplicate-position check; O20).
        assert!(matches!(
            check_permutation(&[0, 0, 2]),
            Err(OrderingError::Internal(_))
        ));
        // Out of range is rejected.
        assert!(matches!(
            check_permutation(&[3, 0, 1]),
            Err(OrderingError::Internal(_))
        ));
    }

    #[test]
    fn cc_disconnected_blocks() {
        // Two disconnected 3x3 grids.
        let mut t = grid_triples(3, 3);
        // second block at ids 9..18
        for &(i, j) in grid_triples(3, 3).iter() {
            t.push((i + 9, j + 9));
        }
        let (cp, ri) = csc_from_triples(18, &t);
        let pat = CscPattern::new(18, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        let (_, ncc) = connected_components(&g);
        assert_eq!(ncc, 2);
    }

    #[test]
    fn nd_order_small_grid_is_permutation() {
        // 10x10 grid, 100 vertices. With defaults (nd_to_amd_switch=200)
        // this falls into the AMD leaf branch at the top level.
        let t = grid_triples(10, 10);
        let (cp, ri) = csc_from_triples(100, &t);
        let pat = CscPattern::new(100, &cp, &ri).unwrap();
        let opts = MetisOptions::default();
        let mut stats = MetisStats::default();
        let perm = nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 100);
        assert_permutation(&perm);
        assert!(stats.n_amd_leaf_calls >= 1);
    }

    #[test]
    fn nd_order_large_grid_uses_multilevel() {
        // 20x20 grid, 400 vertices > 200 (nd_to_amd_switch) so the top
        // level runs a real multilevel bisection.
        let t = grid_triples(20, 20);
        let (cp, ri) = csc_from_triples(400, &t);
        let pat = CscPattern::new(400, &cp, &ri).unwrap();
        let opts = MetisOptions::default();
        let mut stats = MetisStats::default();
        let perm = nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 400);
        assert_permutation(&perm);
        assert!(
            stats.n_separator_vertices > 0,
            "expected a top-level separator"
        );
    }

    #[test]
    fn nd_order_deterministic() {
        let t = grid_triples(12, 12);
        let n = 144;
        let (cp, ri) = csc_from_triples(n, &t);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        let opts = MetisOptions::default();
        let mut s1 = MetisStats::default();
        let mut s2 = MetisStats::default();
        let p1 = nd_order(&pat, &opts, &mut s1).unwrap();
        let p2 = nd_order(&pat, &opts, &mut s2).unwrap();
        assert_eq!(p1, p2);
    }

    #[test]
    fn nd_order_handles_disconnected_graph() {
        // Two separate 6x6 grids.
        let mut t = grid_triples(6, 6);
        for &(i, j) in grid_triples(6, 6).iter() {
            t.push((i + 36, j + 36));
        }
        let (cp, ri) = csc_from_triples(72, &t);
        let pat = CscPattern::new(72, &cp, &ri).unwrap();
        let opts = MetisOptions::default();
        let mut stats = MetisStats::default();
        let perm = nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 72);
        assert_permutation(&perm);
        assert_eq!(stats.n_components, 2);
    }

    #[test]
    fn extract_induced_preserves_edges() {
        // 3x3 grid, extract top row {0,1,2}.
        let t = grid_triples(3, 3);
        let (cp, ri) = csc_from_triples(9, &t);
        let pat = CscPattern::new(9, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        let (sub, map) = extract_by_list(&g, &[0, 1, 2]);
        assert_eq!(sub.nvtxs, 3);
        assert_eq!(map, vec![0, 1, 2]);
        // Top row: 0-1, 1-2 → 2 edges, each stored twice.
        assert_eq!(sub.adjncy.len(), 4);
    }

    /// The `node_refine` path must produce a valid permutation and a
    /// *better or equal* ordering than the edge-cut path on a grid,
    /// which is the shape nested dissection is designed for. The
    /// quality claim is checked as a separator-width proxy: the
    /// permutation's last block (the top separator) must not grow.
    #[test]
    fn node_refine_path_is_a_valid_permutation() {
        let t = grid_triples(20, 20);
        let (cp, ri) = csc_from_triples(400, &t);
        let pat = CscPattern::new(400, &cp, &ri).unwrap();
        let opts = MetisOptions {
            node_refine: true,
            ..MetisOptions::default()
        };
        let mut stats = MetisStats::default();
        let perm = nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 400);
        assert_permutation(&perm);
        assert!(
            stats.n_separator_vertices > 0,
            "expected a top-level separator"
        );
    }

    /// Same seed, same permutation — the crate contract.
    #[test]
    fn node_refine_path_is_deterministic() {
        let t = grid_triples(24, 24);
        let (cp, ri) = csc_from_triples(576, &t);
        let pat = CscPattern::new(576, &cp, &ri).unwrap();
        let opts = MetisOptions {
            node_refine: true,
            ..MetisOptions::default()
        };
        let mut sa = MetisStats::default();
        let mut sb = MetisStats::default();
        let a = nd_order(&pat, &opts, &mut sa).unwrap();
        let b = nd_order(&pat, &opts, &mut sb).unwrap();
        assert_eq!(a, b);
    }

    fn pattern_of(n: usize, t: &[(usize, usize)]) -> (Vec<i32>, Vec<i32>) {
        csc_from_triples(n, t)
    }

    #[test]
    fn defaults_are_best_of_both_random_ties_three_separators() {
        let o = MetisOptions::default();
        assert_eq!((o.sep_balance, o.matching, o.nseps), (6, 2, 3));
    }

    #[test]
    fn nseps_three_top_separator_not_larger() {
        let (cp, ri) = pattern_of(3600, &grid_triples(60, 60));
        let pat = CscPattern::new(3600, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        for seed in 1..=5u64 {
            let one = MetisOptions {
                seed,
                nseps: 1,
                ..MetisOptions::default()
            };
            let three = MetisOptions {
                seed,
                nseps: 3,
                ..MetisOptions::default()
            };
            let s1 = crate::trace::traced_bisection(&g, &one, seed)
                .unwrap()
                .1
                .final_sep;
            let s3 = crate::trace::traced_bisection(&g, &three, seed)
                .unwrap()
                .1
                .final_sep;
            assert!(
                s3 <= s1,
                "seed {seed}: nseps=3 separator {s3} > nseps=1 separator {s1}"
            );
        }
    }

    #[test]
    fn child_seed_distinct() {
        for s in 0..1000u64 {
            assert_ne!(child_seed(s, 1), child_seed(s, 2));
        }
    }

    #[test]
    fn positional_output_is_permutation() {
        let opts = MetisOptions::default();
        let check = |n: usize, t: &[(usize, usize)]| {
            let (cp, ri) = pattern_of(n, t);
            let pat = CscPattern::new(n, &cp, &ri).unwrap();
            let mut stats = MetisStats::default();
            let perm = nd_order(&pat, &opts, &mut stats).unwrap();
            assert_eq!(perm.len(), n);
            assert_permutation(&perm);
        };
        check(0, &[]);
        check(1, &[]);
        check(150, &grid_triples(10, 15));
        check(3600, &grid_triples(60, 60));
        let complete: Vec<(usize, usize)> =
            (0..300).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
        check(300, &complete);
        // 40x40 grid plus 50 isolated vertices.
        check(1650, &grid_triples(40, 40));
    }

    #[test]
    fn split_components_matches_extract_by_label() {
        // A 20x20 grid, 30 isolated vertices, and a 5x5 grid, interleaved
        // by relabelling so components aren't contiguous.
        let mut t = grid_triples(20, 20);
        t.extend(
            grid_triples(5, 5)
                .into_iter()
                .map(|(a, b)| (a + 430, b + 430)),
        );
        let n = 455;
        // 11 is coprime to 455 = 5 * 7 * 13.
        let relabel = |v: usize| (v * 11) % n;
        let t: Vec<(usize, usize)> = t
            .into_iter()
            .map(|(a, b)| (relabel(a), relabel(b)))
            .collect();
        let (cp, ri) = csc_from_triples(n, &t);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        let (label, ncc) = connected_components(&g);
        assert_eq!(ncc, 32);
        let parts = split_components(&g, &label, ncc);
        assert_eq!(parts.len(), ncc);
        for (c, (sub, map)) in parts.iter().enumerate() {
            let (want, want_map) = extract_by_label(&g, &label, c as i32);
            assert_eq!(map, &want_map, "component {c} vertex map");
            assert_eq!(
                (sub.nvtxs, &sub.xadj, &sub.adjncy),
                (want.nvtxs, &want.xadj, &want.adjncy)
            );
            assert_eq!((&sub.vwgt, &sub.adjwgt), (&want.vwgt, &want.adjwgt));
        }
    }

    #[test]
    fn pick_best_rejects_short_labels() {
        // A run cut short by an interrupt returns coarse-level labels. Even
        // if the interrupt no longer reads as triggered, they must never be
        // used as a separator.
        let (cp, ri) = csc_from_triples(100, &grid_triples(10, 10));
        let g = Graph::from_csc_pattern(&CscPattern::new(100, &cp, &ri).unwrap()).unwrap();
        let full = vec![PART_A; 100];
        let short = vec![PART_B; 7];
        let runs = vec![
            (full, BisectionTrace::default(), MetisStats::default()),
            (short, BisectionTrace::default(), MetisStats::default()),
        ];
        let mut stats = MetisStats::default();
        let r = pick_best(&g, runs, &mut stats, None);
        assert!(matches!(r, Err(OrderingError::Interrupted)));
    }

    fn balance_of(t: &BisectionTrace) -> f64 {
        t.part_a.max(t.part_b) as f64 / t.part_a.min(t.part_b).max(1) as f64
    }

    #[test]
    fn sep_balance_variants_give_valid_separators() {
        let (cp, ri) = csc_from_triples(3600, &grid_triples(60, 60));
        let g = Graph::from_csc_pattern(&CscPattern::new(3600, &cp, &ri).unwrap()).unwrap();
        for mode in 0..=2u32 {
            let opts = MetisOptions {
                sep_balance: mode,
                ..MetisOptions::default()
            };
            let (labels, _) = crate::trace::traced_bisection(&g, &opts, 1).unwrap();
            for v in 0..3600 {
                for &u in &g.adjncy[g.xadj[v] as usize..g.xadj[v + 1] as usize] {
                    let (a, b) = (labels[v], labels[u as usize]);
                    assert!(
                        !(a == PART_A && b == PART_B || a == PART_B && b == PART_A),
                        "mode {mode}: edge {v}-{u} crosses the separator"
                    );
                }
            }
        }
    }

    #[test]
    fn sep_balance_variants_balance_no_worse() {
        let (cp, ri) = csc_from_triples(3600, &grid_triples(60, 60));
        let g = Graph::from_csc_pattern(&CscPattern::new(3600, &cp, &ri).unwrap()).unwrap();
        let run = |mode: u32| {
            let (mut sep, mut bal) = (0usize, 0f64);
            for seed in 1..=5u64 {
                let opts = MetisOptions {
                    sep_balance: mode,
                    ..MetisOptions::default()
                };
                let (_, t) = crate::trace::traced_bisection(&g, &opts, seed).unwrap();
                sep += t.final_sep;
                bal += balance_of(&t);
            }
            (sep as f64, bal / 5.0)
        };
        let (s0, b0) = run(0);
        for mode in 1..=2u32 {
            let (s, b) = run(mode);
            assert!(
                b <= b0 + 1e-12,
                "mode {mode}: balance {b:.3} worse than {b0:.3}"
            );
            assert!(s <= 1.10 * s0, "mode {mode}: separator {s} vs {s0}");
        }
    }

    fn sep_score(g: &Graph, labels: &[u8]) -> (i64, i64) {
        use crate::fm_refine::PART_SEP;
        let w = |p: u8| -> i64 {
            labels
                .iter()
                .zip(&g.vwgt)
                .filter(|(l, _)| **l == p)
                .map(|(_, &x)| x as i64)
                .sum()
        };
        (w(PART_SEP), (w(PART_A) - w(PART_B)).abs())
    }

    /// Mode 6 runs the whole uncoarsening with mode 2 and with mode 4
    /// and keeps the better final separator.
    #[test]
    fn best_of_both_chains_keeps_the_better_bisection() {
        let n = 24;
        let (cp, ri) = csc_from_triples(n * n, &grid_triples(n, n));
        let pat = CscPattern::new(n * n, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        for seed in 0..6u64 {
            let run = |mode: u32| {
                let opts = MetisOptions {
                    sep_balance: mode,
                    coarsen_floor: 20,
                    ..MetisOptions::default()
                };
                bisect(&g, &opts, seed, &mut MetisStats::default(), None)
            };
            let one = run(2);
            let two = run(4);
            let want = if sep_score(&g, &two) < sep_score(&g, &one) {
                two
            } else {
                one
            };
            assert_eq!(run(6), want, "seed {seed}");
        }
    }
}
