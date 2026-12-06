//! Convert an edge bisection to a node separator.
//!
//! Given `labels[v] ∈ {PART_A, PART_B}`, we compute a vertex set
//! `S ⊆ boundary(A) ∪ boundary(B)` such that removing `S` disconnects
//! the remaining A-vertices from the remaining B-vertices. The
//! minimum-weight such set is the minimum vertex cover of the
//! bipartite graph between A-boundary and B-boundary induced by
//! crossing edges (König's theorem).
//!
//! Algorithm:
//!
//! 1. Identify the A-boundary and B-boundary (vertices on each side
//!    incident to a crossing edge).
//! 2. Build the bipartite crossing-edge graph.
//! 3. Compute a maximum matching with Kuhn's augmenting-path
//!    algorithm (O(V·E); sufficient at our graph sizes).
//! 4. Use König's construction to extract the minimum vertex cover
//!    from the matching, and relabel those vertices as `PART_SEP`.
//!
//! References:
//! - Karypis & Kumar, *A Fast and High Quality Multilevel Scheme for
//!   Partitioning Irregular Graphs*, 1998 (§5).
//! - METIS 5.2.0 `libmetis/separator.c::ConstructMinCoverSeparator`.

use crate::fm_refine::{separator_state_score, PART_SEP};
use crate::graph::Graph;
use crate::initial_partition::{PART_A, PART_B};

/// Convert an edge bisection (labels ∈ {PART_A, PART_B}) to a node
/// separator (labels ∈ {PART_A, PART_B, PART_SEP}) in place.
///
/// Returns the number of separator vertices.
pub fn construct_separator(graph: &Graph, labels: &mut [u8]) -> usize {
    construct_separator_with(graph, labels, 0)
}

/// [`construct_separator`] with a choice of minimum vertex cover
/// (`MetisOptions::sep_cover`):
///
/// - `0`: Konig's construction from the unmatched A-boundary vertices,
///   which takes as many cover vertices from B as it can.
/// - `1`: also build the cover from the unmatched B-boundary vertices
///   (the other extreme of the Dulmage-Mendelsohn decomposition of the
///   crossing-edge graph, Pothen & Fan 1990) and keep whichever of the two
///   has the lower (separator weight, imbalance) by
///   [`crate::fm_refine::separator_state_score`]. Both have the same
///   number of vertices, but at the coarsest level their weights and the
///   balance they leave can differ.
pub fn construct_separator_with(graph: &Graph, labels: &mut [u8], cover: u32) -> usize {
    let n = graph.nvtxs as usize;
    debug_assert_eq!(labels.len(), n);

    // 1. Identify boundaries.
    let mut is_bnd_a: Vec<bool> = vec![false; n];
    let mut is_bnd_b: Vec<bool> = vec![false; n];
    for v in 0..n {
        let lv = labels[v];
        if lv != PART_A && lv != PART_B {
            continue;
        }
        let lo = graph.xadj[v] as usize;
        let hi = graph.xadj[v + 1] as usize;
        for u in graph.adjncy[lo..hi].iter().map(|&x| x as usize) {
            if labels[u] != lv && (labels[u] == PART_A || labels[u] == PART_B) {
                if lv == PART_A {
                    is_bnd_a[v] = true;
                } else {
                    is_bnd_b[v] = true;
                }
                break;
            }
        }
    }

    // 2. Collect A-boundary and B-boundary vertices and index them.
    //    a_idx[v] = slot in left bipartite side, or -1.
    //    b_idx[v] = slot in right bipartite side, or -1.
    let mut a_list: Vec<i32> = Vec::new();
    let mut b_list: Vec<i32> = Vec::new();
    let mut a_idx: Vec<i32> = vec![-1; n];
    let mut b_idx: Vec<i32> = vec![-1; n];
    for v in 0..n {
        if is_bnd_a[v] {
            a_idx[v] = a_list.len() as i32;
            a_list.push(v as i32);
        }
        if is_bnd_b[v] {
            b_idx[v] = b_list.len() as i32;
            b_list.push(v as i32);
        }
    }
    if a_list.is_empty() || b_list.is_empty() {
        return 0;
    }

    // 3. Build bipartite adjacency: for each A-boundary vertex, list its
    //    B-boundary neighbors (by slot).
    let na = a_list.len();
    let nb = b_list.len();
    let mut adj: Vec<Vec<i32>> = vec![Vec::new(); na];
    for (ai, &v) in a_list.iter().enumerate() {
        let vu = v as usize;
        let lo = graph.xadj[vu] as usize;
        let hi = graph.xadj[vu + 1] as usize;
        for u in graph.adjncy[lo..hi].iter().map(|&x| x as usize) {
            let bi = b_idx[u];
            if bi >= 0 {
                adj[ai].push(bi);
            }
        }
    }

    // 4. Maximum bipartite matching (Hopcroft & Karp 1973). The Konig
    //    covers below come from the Dulmage-Mendelsohn decomposition,
    //    which doesn't depend on which maximum matching is found.
    let (match_a, match_b) = hopcroft_karp(&adj, nb);

    // 5. König's construction. Starting from unmatched A-vertices,
    //    alternately walk unmatched edges (A→B) and matched edges (B→A).
    //    Let Z be the set of reachable vertices.
    //    Min vertex cover = (A \ Z) ∪ (B ∩ Z).
    let (in_z_a, in_z_b) = konig_reach(&adj, &match_a, &match_b, nb);
    let cover_a: Vec<i32> = a_list
        .iter()
        .zip(&in_z_a)
        .filter(|(_, z)| !**z)
        .map(|(&v, _)| v)
        .chain(
            b_list
                .iter()
                .zip(&in_z_b)
                .filter(|(_, z)| **z)
                .map(|(&v, _)| v),
        )
        .collect();
    if cover == 0 {
        return mark(labels, &cover_a);
    }

    // The mirror image from the unmatched B-vertices:
    // cover = (B \ Z') ∪ (A ∩ Z').
    let mut adj_b: Vec<Vec<i32>> = vec![Vec::new(); nb];
    for (ai, nbrs) in adj.iter().enumerate() {
        for &bi in nbrs {
            adj_b[bi as usize].push(ai as i32);
        }
    }
    let (in_zb_b, in_zb_a) = konig_reach(&adj_b, &match_b, &match_a, na);
    let cover_b: Vec<i32> = b_list
        .iter()
        .zip(&in_zb_b)
        .filter(|(_, z)| !**z)
        .map(|(&v, _)| v)
        .chain(
            a_list
                .iter()
                .zip(&in_zb_a)
                .filter(|(_, z)| **z)
                .map(|(&v, _)| v),
        )
        .collect();
    let mut with_b = labels.to_vec();
    mark(&mut with_b, &cover_b);
    let k = mark(labels, &cover_a);
    if separator_state_score(graph, &with_b) < separator_state_score(graph, labels) {
        labels.copy_from_slice(&with_b);
        return cover_b.len();
    }
    k
}

/// Relabel `cover` as separator and return its size.
fn mark(labels: &mut [u8], cover: &[i32]) -> usize {
    for &v in cover {
        labels[v as usize] = PART_SEP;
    }
    cover.len()
}

/// Vertices reachable from the unmatched left vertices by alternating
/// paths (unmatched edge left to right, matched edge right to left).
/// Returns (left reached, right reached).
fn konig_reach(
    adj: &[Vec<i32>],
    match_l: &[i32],
    match_r: &[i32],
    nr: usize,
) -> (Vec<bool>, Vec<bool>) {
    let nl = adj.len();
    let mut in_l = vec![false; nl];
    let mut in_r = vec![false; nr];
    let mut stack: Vec<i32> = Vec::new();
    for l in 0..nl {
        if match_l[l] < 0 {
            in_l[l] = true;
            stack.push(l as i32);
        }
    }
    while let Some(l) = stack.pop() {
        for &r in &adj[l as usize] {
            if !in_r[r as usize] {
                in_r[r as usize] = true;
                let m = match_r[r as usize];
                if m >= 0 && !in_l[m as usize] {
                    in_l[m as usize] = true;
                    stack.push(m);
                }
            }
        }
    }
    (in_l, in_r)
}

/// Maximum matching of a bipartite graph (left side `adj.len()`, right side
/// `nr`) by Hopcroft & Karp (1973): each phase finds a maximal set of
/// vertex-disjoint shortest augmenting paths with one BFS and one DFS, for
/// `O(E sqrt(V))` total. Returns (`match_l[l]` = right vertex or -1,
/// `match_r[r]` = left vertex or -1).
fn hopcroft_karp(adj: &[Vec<i32>], nr: usize) -> (Vec<i32>, Vec<i32>) {
    const INF: u32 = u32::MAX;
    let nl = adj.len();
    let mut match_l = vec![-1i32; nl];
    let mut match_r = vec![-1i32; nr];
    let mut dist = vec![INF; nl];
    let mut queue: Vec<usize> = Vec::with_capacity(nl);
    // Iterative DFS state: per left vertex, the next edge to try.
    let mut next_edge = vec![0usize; nl];
    let mut stack: Vec<usize> = Vec::new();
    loop {
        // BFS from free left vertices, layering by alternating distance.
        queue.clear();
        for l in 0..nl {
            if match_l[l] < 0 {
                dist[l] = 0;
                queue.push(l);
            } else {
                dist[l] = INF;
            }
        }
        let mut found = false;
        let mut head = 0;
        while head < queue.len() {
            let l = queue[head];
            head += 1;
            for &r in &adj[l] {
                let m = match_r[r as usize];
                if m < 0 {
                    found = true;
                } else if dist[m as usize] == INF {
                    dist[m as usize] = dist[l] + 1;
                    queue.push(m as usize);
                }
            }
        }
        if !found {
            break;
        }
        // DFS along the layers from each free left vertex.
        next_edge.iter_mut().for_each(|e| *e = 0);
        for root in 0..nl {
            if match_l[root] >= 0 {
                continue;
            }
            stack.clear();
            stack.push(root);
            while let Some(&l) = stack.last() {
                if next_edge[l] == adj[l].len() {
                    // Dead end: drop l from this phase.
                    dist[l] = INF;
                    stack.pop();
                    continue;
                }
                let r = adj[l][next_edge[l]] as usize;
                next_edge[l] += 1;
                let m = match_r[r];
                if m < 0 {
                    // Augment along the stack: each left vertex on it takes
                    // the right vertex its last tried edge points to.
                    for &u in stack.iter() {
                        let v = adj[u][next_edge[u] - 1];
                        match_l[u] = v;
                        match_r[v as usize] = u as i32;
                    }
                    break;
                } else if dist[m as usize] == dist[l] + 1 {
                    stack.push(m as usize);
                }
            }
        }
    }
    (match_l, match_r)
}

/// Kuhn's augmenting-path matching, kept as the test oracle for
/// [`hopcroft_karp`].
#[cfg(test)]
fn kuhn_matching(adj: &[Vec<i32>], nb: usize) -> (Vec<i32>, Vec<i32>) {
    let mut match_a = vec![-1i32; adj.len()];
    let mut match_b = vec![-1i32; nb];
    for ai in 0..adj.len() {
        let mut visited = vec![false; nb];
        try_augment(ai as i32, adj, &mut match_a, &mut match_b, &mut visited);
    }
    (match_a, match_b)
}

/// Iterative augmenting-path search used by Kuhn's algorithm.
#[cfg(test)]
fn try_augment(
    start: i32,
    adj: &[Vec<i32>],
    match_a: &mut [i32],
    match_b: &mut [i32],
    visited: &mut [bool],
) -> bool {
    // Recursive form is idiomatic here; recursion depth is bounded by
    // min(|A|, |B|) which is bounded by the boundary size at the
    // coarsest graph (small).
    fn dfs(
        u: i32,
        adj: &[Vec<i32>],
        match_a: &mut [i32],
        match_b: &mut [i32],
        visited: &mut [bool],
    ) -> bool {
        for &v in &adj[u as usize] {
            if visited[v as usize] {
                continue;
            }
            visited[v as usize] = true;
            if match_b[v as usize] < 0 || dfs(match_b[v as usize], adj, match_a, match_b, visited) {
                match_a[u as usize] = v;
                match_b[v as usize] = u;
                return true;
            }
        }
        false
    }
    dfs(start, adj, match_a, match_b, visited)
}

/// Verify that labels form a valid node separator: no edge connects a
/// PART_A vertex directly to a PART_B vertex.
#[cfg(test)]
pub fn is_valid_separator(graph: &Graph, labels: &[u8]) -> bool {
    for v in 0..graph.nvtxs as usize {
        let lv = labels[v];
        if lv != PART_A && lv != PART_B {
            continue;
        }
        let lo = graph.xadj[v] as usize;
        let hi = graph.xadj[v + 1] as usize;
        for u in graph.adjncy[lo..hi].iter().map(|&x| x as usize) {
            let lu = labels[u];
            if (lv == PART_A && lu == PART_B) || (lv == PART_B && lu == PART_A) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::initial_partition::{cut_size, initial_bisect_ggp, part_weight};
    use crate::rng::SplitMix;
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

    fn grid(m: usize, n: usize) -> Graph {
        let idx = |r: usize, c: usize| r * n + c;
        let total = m * n;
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
        let (cp, ri) = csc_from_triples(total, &t);
        let pat = CscPattern::new(total, &cp, &ri).unwrap();
        Graph::from_csc_pattern(&pat).unwrap()
    }

    #[test]
    fn separator_disconnects_parts_on_grid() {
        let g = grid(6, 6);
        let total: i64 = g.vwgt.iter().map(|&w| w as i64).sum();
        let mut rng = SplitMix::new(21);
        let mut labels = initial_bisect_ggp(&g, &mut rng, total / 2);
        let sep_count = construct_separator(&g, &mut labels);
        assert!(sep_count > 0, "expected non-trivial separator");
        assert!(is_valid_separator(&g, &labels));
    }

    fn path(n: usize) -> Graph {
        let t: Vec<(usize, usize)> = (0..n - 1).map(|i| (i, i + 1)).collect();
        let (cp, ri) = csc_from_triples(n, &t);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        Graph::from_csc_pattern(&pat).unwrap()
    }

    #[test]
    fn default_cover_takes_the_a_side() {
        // P_7 with A = {0, 1}, B = {2..6}: both covers have one vertex,
        // and Konig from the A side always takes vertex 1.
        let g = path(7);
        let mut labels: Vec<u8> = (0..7)
            .map(|v| if v < 2 { PART_A } else { PART_B })
            .collect();
        construct_separator_with(&g, &mut labels, 0);
        assert_eq!(labels[1], PART_SEP);
        assert_eq!(labels[2], PART_B);
    }

    #[test]
    fn best_cover_picks_the_better_balanced_side() {
        // Same cut: taking vertex 2 leaves 2 | 4 instead of 1 | 5.
        let g = path(7);
        let mut labels: Vec<u8> = (0..7)
            .map(|v| if v < 2 { PART_A } else { PART_B })
            .collect();
        let k = construct_separator_with(&g, &mut labels, 1);
        assert_eq!(k, 1);
        assert_eq!((labels[1], labels[2]), (PART_A, PART_SEP));
        assert!(is_valid_separator(&g, &labels));
    }

    #[test]
    fn best_cover_never_heavier_and_always_valid() {
        use crate::fm_refine::separator_state_score;
        let g = grid(12, 12);
        let total: i64 = g.vwgt.iter().map(|&w| w as i64).sum();
        for seed in 0..20u64 {
            let mut rng = SplitMix::new(seed);
            let init = initial_bisect_ggp(&g, &mut rng, total / 2);
            let mut zero = init.clone();
            construct_separator_with(&g, &mut zero, 0);
            let mut best = init.clone();
            construct_separator_with(&g, &mut best, 1);
            assert!(is_valid_separator(&g, &best), "seed {seed}");
            assert!(
                separator_state_score(&g, &best) <= separator_state_score(&g, &zero),
                "seed {seed}"
            );
        }
    }

    fn random_bipartite(seed: u64, na: usize, nb: usize, p: f64) -> Vec<Vec<i32>> {
        let mut rng = SplitMix::new(seed);
        (0..na)
            .map(|_| {
                (0..nb as i32)
                    .filter(|_| (rng.next_u64() as f64 / u64::MAX as f64) < p)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn hopcroft_karp_matches_kuhn_size() {
        for seed in 0..200u64 {
            let (na, nb) = (5 + (seed % 23) as usize, 3 + (seed % 17) as usize);
            let adj = random_bipartite(seed, na, nb, 0.15);
            let (ka, _) = kuhn_matching(&adj, nb);
            let (ha, hb) = hopcroft_karp(&adj, nb);
            let size = |m: &[i32]| m.iter().filter(|&&x| x >= 0).count();
            assert_eq!(size(&ha), size(&ka), "seed {seed}");
            for (a, &b) in ha.iter().enumerate() {
                if b >= 0 {
                    assert!(adj[a].contains(&b));
                    assert_eq!(hb[b as usize], a as i32);
                }
            }
        }
    }

    #[test]
    fn separator_empty_if_no_cut() {
        let g = grid(3, 3);
        // All on one side → no crossing edges → no separator.
        let mut labels: Vec<u8> = vec![PART_A; 9];
        let sep_count = construct_separator(&g, &mut labels);
        assert_eq!(sep_count, 0);
        assert!(is_valid_separator(&g, &labels));
    }

    #[test]
    fn separator_on_4x4_grid_balanced() {
        let g = grid(4, 4);
        // Hand-built balanced cut: left 2 cols = A, right 2 cols = B.
        let mut labels: Vec<u8> = (0..16u8)
            .map(|k| if (k % 4) < 2 { PART_A } else { PART_B })
            .collect();
        let cut = cut_size(&g, &labels);
        assert!(cut > 0);
        let sep_count = construct_separator(&g, &mut labels);
        assert!(sep_count > 0);
        assert!(is_valid_separator(&g, &labels));
        // Remaining A and B must both be non-empty (we have some
        // vertices left on each side after carving out the cover).
        let a = part_weight(&g, &labels, PART_A);
        let b = part_weight(&g, &labels, PART_B);
        assert!(a > 0 && b > 0);
    }

    #[test]
    fn min_cover_no_larger_than_lighter_boundary() {
        // Kőnig guarantees |cover| = |max matching| ≤ min(|bnd_a|, |bnd_b|).
        // So a trivial "take the lighter boundary" upper bound must hold.
        let g = grid(8, 8);
        let total: i64 = g.vwgt.iter().map(|&w| w as i64).sum();
        let mut rng = SplitMix::new(33);
        let labels_init = initial_bisect_ggp(&g, &mut rng, total / 2);
        // Count boundaries.
        let n = g.nvtxs as usize;
        let mut bnd_a = 0usize;
        let mut bnd_b = 0usize;
        for v in 0..n {
            let lv = labels_init[v];
            let lo = g.xadj[v] as usize;
            let hi = g.xadj[v + 1] as usize;
            let mut is_bnd = false;
            for k in lo..hi {
                if labels_init[g.adjncy[k] as usize] != lv {
                    is_bnd = true;
                    break;
                }
            }
            if is_bnd {
                if lv == PART_A {
                    bnd_a += 1;
                } else {
                    bnd_b += 1;
                }
            }
        }
        let mut labels = labels_init.clone();
        let sep_count = construct_separator(&g, &mut labels);
        assert!(sep_count <= bnd_a.min(bnd_b).max(1));
    }
}
