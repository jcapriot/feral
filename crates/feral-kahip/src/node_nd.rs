//! KaHIP Phase K6 — recursive nested-dissection driver.
//!
//! Walks connected components of the input graph; for each, recurses
//! with a contiguous numbering window. At each recursion level: if the
//! subgraph is small (≤ `amd_switch`), hand off to AMD; otherwise run
//! K5 to produce an edge bisection, K4 to lift it to a node separator,
//! number the separator last in the current window, and recurse on
//! the two sides.
//!
//! Mirrors `feral-scotch::node_nd`, swapping SCOTCH's halo FM + direct
//! vertex separator for KaHIP's flow refinement (K3) + boundary-
//! bipartite separator (K4). The numbering convention is
//! `perm[i] = old vertex id at new position i`. Each recursion node writes
//! its own window of the output, and every subproblem draws its randomness
//! from its own seed, so subproblems of at least 4096 vertices run on rayon
//! and the result doesn't depend on the thread count.

use feral_metis::internals::graph::Graph;
use feral_metis::internals::initial_partition::{PART_A, PART_B};
use feral_metis::internals::rng::SplitMix;
use feral_ordering_core::interrupt::{self, Interrupt};
use feral_ordering_core::{CscPattern, OrderingError};
use rayon::prelude::*;

use crate::cycle::{graph_to_undirected, multilevel_bisection, multilevel_node_separator};
use crate::data_reduction::{expand_permutation, reduce_graph, ReduceOptions};
use crate::node_separator::flow_node_separator;
use crate::{KahipMode, KahipOptions, KahipStats};

const PART_SEP: u8 = 2;

/// Entry point for KaHIP nested dissection.
///
/// Pipeline: K1 data reduction → K2-K6 nested dissection on the
/// reduced graph → expand the reduced-graph permutation back to
/// original indices. `stats` accumulates crate-specific diagnostics
/// across the recursion.
pub(crate) fn kahip_nd_order(
    pattern: &CscPattern<'_>,
    opts: &KahipOptions,
    stats: &mut KahipStats,
) -> Result<Vec<i32>, OrderingError> {
    // K1: Ost-Schulz-Strash data reduction. We apply only Rule 1
    // (degree-1 cascading) — Rules 2-4 hurt fill empirically on our
    // corpus even with a corrected expansion; see `ReduceOptions`.
    // Rule 1 alone cleanly strips the leaf-heavy parts of arrow-
    // structured KKTs before we hand the core to multilevel
    // partitioning, and its elimination order (leaves before their
    // owners) matches what AMD would do for the leaves anyway.
    if let Some(reduced) = reduce_graph(pattern, 0.99, ReduceOptions::conservative())? {
        if reduced.n < pattern.n {
            stats.reduced_n = reduced.n;
            let reduced_pat = CscPattern::new(reduced.n, &reduced.col_ptr, &reduced.row_idx)
                .ok_or(OrderingError::MalformedInput)?;
            let reduced_perm = kahip_nd_inner(&reduced_pat, opts, stats)?;
            return expand_permutation(&reduced, &reduced_perm, pattern.n);
        }
    }

    stats.reduced_n = pattern.n;
    kahip_nd_inner(pattern, opts, stats)
}

fn kahip_nd_inner(
    pattern: &CscPattern<'_>,
    opts: &KahipOptions,
    stats: &mut KahipStats,
) -> Result<Vec<i32>, OrderingError> {
    let graph = Graph::from_csc_pattern(pattern)?;
    let n = graph.nvtxs as usize;

    let mut perm: Vec<i32> = vec![-1; n];
    let (cc_label, ncc) = connected_components(&graph);
    stats.n_components = ncc as u32;
    let all: Vec<i32> = (0..graph.nvtxs).collect();
    let sc = order_components(&graph, &all, &cc_label, ncc, &mut perm, opts, opts.seed)?;
    merge(stats, &sc);
    check_permutation(&perm)?;
    Ok(perm)
}

fn amd_switch_for(mode: KahipMode) -> usize {
    match mode {
        KahipMode::Fast => 200,
        KahipMode::Eco => 120,
        KahipMode::Strong => 80,
    }
}

/// Seed for a child task, a pure function of the parent's seed and a tag
/// (the same derivation as feral-metis). Every random choice in the
/// recursion derives from `opts.seed` through this, so the ordering
/// doesn't depend on the order in which subproblems run.
fn child_seed(parent: u64, tag: u64) -> u64 {
    SplitMix::new(parent ^ tag.wrapping_mul(0xD1B5_4A32_D192_ED03)).next_u64()
}

const TAG_SIDE_A: u64 = 1;
const TAG_SIDE_B: u64 = 2;
const TAG_BISECT: u64 = 0x100;
const TAG_COMPONENT: u64 = 0x1000;

/// Subproblems with at least this many vertices fan out on rayon; smaller
/// ones recurse serially, where task overhead would dominate.
const PAR_CUTOFF: usize = 4096;

/// The caller's interrupt, to re-install on rayon workers (the interrupt is
/// thread-local). With no interrupt active this is one that never
/// triggers, so a worker never sees another call's leftover interrupt.
fn forwarded_interrupt() -> Interrupt {
    interrupt::current().unwrap_or_default()
}

/// Run a rayon fan-out with the calling thread's interrupt set to one that
/// never triggers. While this thread waits in `join` or `par_iter`, rayon
/// can have it run unrelated jobs it steals, and those must not inherit
/// this call's deadline. Our own closures re-install the forwarded
/// interrupt themselves.
fn shielded<R>(f: impl FnOnce() -> R) -> R {
    interrupt::scope(&Interrupt::none(), f)
}

/// Add the per-subproblem counters of `o` into `s`. The top-level fields
/// (`reduced_n`, `n_components`) are set once by the caller.
fn merge(s: &mut KahipStats, o: &KahipStats) {
    s.cycles = s.cycles.saturating_add(o.cycles);
    s.max_flow_vertices = s.max_flow_vertices.max(o.max_flow_vertices);
}

/// Order each connected component of `subgraph` into consecutive windows
/// of `out` (component `c` seeded with `child_seed(seed, 0x1000 + c)`),
/// on rayon when the subproblem is large.
#[allow(clippy::too_many_arguments)]
fn order_components(
    subgraph: &Graph,
    vtx_map: &[i32],
    cc_label: &[i32],
    ncc: usize,
    out: &mut [i32],
    opts: &KahipOptions,
    seed: u64,
) -> Result<KahipStats, OrderingError> {
    let mut parts = Vec::with_capacity(ncc);
    let mut rest: &mut [i32] = out;
    for c in 0..ncc {
        let (sub, map) = extract_by_label(subgraph, cc_label, c as i32);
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
    let mut stats = KahipStats::default();
    if subgraph.nvtxs as usize >= PAR_CUTOFF && !opts.threads.is_serial() {
        let intr = forwarded_interrupt();
        let all: Vec<KahipStats> = shielded(|| {
            parts
                .into_par_iter()
                .map(|(sub, map, mine, s)| {
                    interrupt::scope(&intr, || recurse(&sub, &map, mine, opts, s))
                })
                .collect::<Result<_, _>>()
        })?;
        for s in &all {
            merge(&mut stats, s);
        }
    } else {
        for (sub, map, mine, s) in parts {
            merge(&mut stats, &recurse(&sub, &map, mine, opts, s)?);
        }
    }
    Ok(stats)
}

/// Order `subgraph` into `out` (`out[i]` is the original vertex at
/// position `i` of this window): side A, then side B, separator last.
fn recurse(
    subgraph: &Graph,
    vtx_map: &[i32],
    out: &mut [i32],
    opts: &KahipOptions,
    seed: u64,
) -> Result<KahipStats, OrderingError> {
    // Issue #246: one interrupt check per recursion node. KaHIP polls only
    // here and after each bisection (not inside the multilevel/flow code),
    // so its overshoot past a deadline is bounded by one bisection.
    feral_ordering_core::interrupt::check()?;
    let mut stats = KahipStats::default();
    let n = subgraph.nvtxs as usize;
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return Ok(stats);
    }
    if n == 1 {
        out[0] = vtx_map[0];
        return Ok(stats);
    }

    let (cc_label, ncc) = connected_components(subgraph);
    if ncc > 1 {
        return order_components(subgraph, vtx_map, &cc_label, ncc, out, opts, seed);
    }

    let switch = amd_switch_for(opts.mode);
    if n <= switch {
        amd_leaf(subgraph, vtx_map, out)?;
        return Ok(stats);
    }

    // K5 + K4. With `node_refine` the separator is built at the
    // coarsest level and refined down the hierarchy; otherwise the
    // pre-2026-09-18 path refines the bisection and lifts once here.
    let mut rng = SplitMix::new(child_seed(seed, TAG_BISECT));
    let labels = if opts.node_refine {
        match multilevel_node_separator(subgraph, opts, &mut rng, &mut stats) {
            Some(l) => l,
            // Degenerate (no cross edges at the coarsest level): fall
            // back to the bisection path below.
            None => multilevel_bisection(subgraph, opts, &mut rng, &mut stats),
        }
    } else {
        let labels = multilevel_bisection(subgraph, opts, &mut rng, &mut stats);
        let ug = graph_to_undirected(subgraph);
        match flow_node_separator(&ug, &labels, None) {
            Some(sep) => sep.part,
            None => {
                // No cross edges → degenerate. Fall through with A/B
                // only, which means both sides are independent and we
                // can just recurse on the connected components.
                labels
            }
        }
    };

    feral_ordering_core::interrupt::check()?;

    let mut a_verts: Vec<i32> = Vec::new();
    let mut b_verts: Vec<i32> = Vec::new();
    let mut s_verts: Vec<i32> = Vec::new();
    for (v, &l) in labels.iter().enumerate() {
        match l {
            PART_A => a_verts.push(v as i32),
            PART_B => b_verts.push(v as i32),
            PART_SEP => s_verts.push(v as i32),
            _ => a_verts.push(v as i32),
        }
    }

    if a_verts.is_empty() || b_verts.is_empty() {
        amd_leaf(subgraph, vtx_map, out)?;
        return Ok(stats);
    }

    let na = a_verts.len();
    let nb = b_verts.len();

    // Side A first, then side B, separator last.
    let (out_a, rest) = out.split_at_mut(na);
    let (out_b, out_s) = rest.split_at_mut(nb);
    for (slot, &v) in out_s.iter_mut().zip(&s_verts) {
        *slot = vtx_map[v as usize];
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
    let (sa, sb) = if n >= PAR_CUTOFF && !opts.threads.is_serial() {
        let intr = forwarded_interrupt();
        let (ra, rb) = shielded(|| {
            rayon::join(
                || interrupt::scope(&intr, || recurse(&sub_a, &map_a, out_a, opts, seed_a)),
                || interrupt::scope(&intr, || recurse(&sub_b, &map_b, out_b, opts, seed_b)),
            )
        });
        (ra?, rb?)
    } else {
        (
            recurse(&sub_a, &map_a, out_a, opts, seed_a)?,
            recurse(&sub_b, &map_b, out_b, opts, seed_b)?,
        )
    };
    merge(&mut stats, &sa);
    merge(&mut stats, &sb);
    Ok(stats)
}

fn amd_leaf(subgraph: &Graph, vtx_map: &[i32], out: &mut [i32]) -> Result<(), OrderingError> {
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

fn graph_to_csc_pattern(graph: &Graph) -> (Vec<i32>, Vec<i32>) {
    let n = graph.nvtxs as usize;
    let mut col_ptr: Vec<i32> = Vec::with_capacity(n + 1);
    let mut row_idx: Vec<i32> = Vec::with_capacity(graph.adjncy.len() + n);
    col_ptr.push(0);
    for v in 0..n {
        let lo = graph.xadj[v] as usize;
        let hi = graph.xadj[v + 1] as usize;
        let mut neighbors: Vec<i32> = graph.adjncy[lo..hi].to_vec();
        neighbors.sort_unstable();
        let mut diag_inserted = false;
        for u in neighbors {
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

/// Check that `perm` (new -> old) is a bijection on `0..perm.len()`.
fn check_permutation(perm: &[i32]) -> Result<(), OrderingError> {
    let n = perm.len();
    let mut seen = vec![false; n];
    for &v in perm {
        if v < 0 || (v as usize) >= n {
            return Err(OrderingError::Internal(
                "kahip nd produced invalid permutation",
            ));
        }
        if std::mem::replace(&mut seen[v as usize], true) {
            return Err(OrderingError::Internal(
                "kahip nd produced duplicate position",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn sibling_components_order_independently() {
        // Two 40x40 grids side by side. Swapping the first for a different
        // graph of the same size must not change how the second is ordered.
        // Rayon runs siblings in any order, so neither may see state the
        // other leaves behind (a shared RNG, say). `kahip_nd_inner` skips
        // the data reduction, which works on the whole graph.
        let k = 40;
        let n1 = k * k;
        let second: Vec<(usize, usize)> = grid_triples(k, k)
            .iter()
            .map(|&(i, j)| (i + n1, j + n1))
            .collect();
        let mut plain = grid_triples(k, k);
        plain.extend(&second);
        let mut other = grid_triples(k, k);
        for r in 0..k - 1 {
            for c in 0..k - 1 {
                other.push((r * k + c, (r + 1) * k + c + 1));
            }
        }
        other.extend(&second);
        let opts = KahipOptions::default();
        let order = |t: &[(usize, usize)]| {
            let (cp, ri) = csc_from_triples(2 * n1, t);
            let pat = CscPattern::new(2 * n1, &cp, &ri).unwrap();
            kahip_nd_inner(&pat, &opts, &mut KahipStats::default()).unwrap()
        };
        let (a, b) = (order(&plain), order(&other));
        assert!(a[..n1] != b[..n1], "the first components should differ");
        assert!(a[n1..] == b[n1..], "the second component's order changed");
    }

    #[test]
    fn diagonal_pattern_yields_permutation() {
        let cp = vec![0, 1, 2, 3];
        let ri = vec![0, 1, 2];
        let pat = CscPattern::new(3, &cp, &ri).unwrap();
        let opts = KahipOptions::default();
        let mut stats = KahipStats::default();
        let perm = kahip_nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 3);
        assert_permutation(&perm);
    }

    #[test]
    fn small_grid_uses_amd_leaf() {
        let t = grid_triples(10, 10);
        let (cp, ri) = csc_from_triples(100, &t);
        let pat = CscPattern::new(100, &cp, &ri).unwrap();
        let opts = KahipOptions::default(); // Fast: amd_switch=200, so 100 ≤ switch
        let mut stats = KahipStats::default();
        let perm = kahip_nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 100);
        assert_permutation(&perm);
    }

    #[test]
    fn large_grid_runs_multilevel() {
        let t = grid_triples(16, 16);
        let (cp, ri) = csc_from_triples(256, &t);
        let pat = CscPattern::new(256, &cp, &ri).unwrap();
        let opts = KahipOptions::default(); // Fast: amd_switch=200 < 256
        let mut stats = KahipStats::default();
        let perm = kahip_nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 256);
        assert_permutation(&perm);
        assert!(stats.cycles > 0, "expected at least one K5 pass on 16x16");
    }

    #[test]
    fn deterministic_across_runs() {
        let t = grid_triples(14, 14);
        let n = 196;
        let (cp, ri) = csc_from_triples(n, &t);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        let opts = KahipOptions::default();
        let mut s1 = KahipStats::default();
        let mut s2 = KahipStats::default();
        let p1 = kahip_nd_order(&pat, &opts, &mut s1).unwrap();
        let p2 = kahip_nd_order(&pat, &opts, &mut s2).unwrap();
        assert_eq!(p1, p2, "KaHIP ND must be deterministic for fixed seed");
    }

    #[test]
    fn handles_disconnected_components() {
        let mut t = grid_triples(8, 8);
        for &(i, j) in grid_triples(8, 8).iter() {
            t.push((i + 64, j + 64));
        }
        let (cp, ri) = csc_from_triples(128, &t);
        let pat = CscPattern::new(128, &cp, &ri).unwrap();
        let opts = KahipOptions::default();
        let mut stats = KahipStats::default();
        let perm = kahip_nd_order(&pat, &opts, &mut stats).unwrap();
        assert_eq!(perm.len(), 128);
        assert_permutation(&perm);
        // Two disjoint 8×8 grids ⇒ exactly two top-level components.
        // Mirrors metis (`node_nd.rs` `nd_order_handles_disconnected_graph`)
        // and scotch, which assert the same on their stats (O18).
        assert_eq!(stats.n_components, 2);
    }

    #[test]
    fn fast_eco_strong_all_produce_valid_permutations() {
        let t = grid_triples(12, 12);
        let (cp, ri) = csc_from_triples(144, &t);
        let pat = CscPattern::new(144, &cp, &ri).unwrap();
        for mode in [KahipMode::Fast, KahipMode::Eco, KahipMode::Strong] {
            let opts = KahipOptions {
                seed: 3,
                mode,
                ..KahipOptions::default()
            };
            let mut stats = KahipStats::default();
            let perm = kahip_nd_order(&pat, &opts, &mut stats)
                .unwrap_or_else(|_| panic!("mode {:?} failed", mode));
            assert_eq!(perm.len(), 144);
            assert_permutation(&perm);
        }
    }

    #[test]
    fn empty_graph_returns_empty_permutation() {
        let cp = vec![0];
        let ri: Vec<i32> = Vec::new();
        let pat = CscPattern::new(0, &cp, &ri).unwrap();
        let opts = KahipOptions::default();
        let mut stats = KahipStats::default();
        let perm = kahip_nd_order(&pat, &opts, &mut stats).unwrap();
        assert!(perm.is_empty());
    }
}
