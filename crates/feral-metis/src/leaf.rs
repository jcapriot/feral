//! Leaf orderings for nested dissection that see the leaf's halo.
//!
//! A nested dissection leaf is ordered before every vertex around it (its
//! halo: the leaf's neighbors in the original graph, which all lie in
//! ancestor separators). Ordering the leaf as an isolated subgraph, as the
//! plain AMD leaf does, ignores that eliminating a vertex next to the halo
//! also creates fill in the halo rows. Hendrickson & Rothberg (1998,
//! "Improving the run time and quality of nested dissection ordering")
//! and Pellegrini, Roman & Amestoy (2000, halo approximate minimum
//! degree, used in Scotch) order the leaf with minimum degree on the leaf
//! plus its halo, eliminating only leaf vertices while halo vertices count
//! toward the degrees.
//!
//! Leaves are small (at most `MetisOptions::nd_to_amd_switch` vertices),
//! so [`halo_min_degree`] runs exact minimum degree on an explicit
//! elimination graph with one bitset row per leaf vertex.

use crate::graph::Graph;
use std::collections::HashMap;

/// Order the leaf `leaf` (original vertex ids) by exact minimum degree,
/// counting fill into the leaf's halo but never eliminating halo vertices.
/// Ties go to the lowest position in `leaf`. Returns the leaf's vertices in
/// elimination order.
pub fn halo_min_degree(orig: &Graph, leaf: &[i32]) -> Vec<i32> {
    let ni = leaf.len();
    let mut local: HashMap<i32, usize> = HashMap::with_capacity(ni * 4);
    for (i, &v) in leaf.iter().enumerate() {
        local.insert(v, i);
    }
    let mut nt = ni;
    for &v in leaf {
        for &u in orig.neighbors(v) {
            if let std::collections::hash_map::Entry::Vacant(e) = local.entry(u) {
                e.insert(nt);
                nt += 1;
            }
        }
    }
    let words = nt.div_ceil(64);
    let mut rows = vec![0u64; ni * words];
    for (i, &v) in leaf.iter().enumerate() {
        for &u in orig.neighbors(v) {
            let j = local[&u];
            if j != i {
                rows[i * words + j / 64] |= 1 << (j % 64);
            }
        }
    }
    let degree = |rows: &[u64], i: usize| -> u32 {
        rows[i * words..(i + 1) * words]
            .iter()
            .map(|w| w.count_ones())
            .sum()
    };
    let mut done = vec![false; ni];
    let mut order = Vec::with_capacity(ni);
    let mut row_v = vec![0u64; words];
    for _ in 0..ni {
        let v = (0..ni)
            .filter(|&i| !done[i])
            .min_by_key(|&i| (degree(&rows, i), i))
            .unwrap_or(0);
        done[v] = true;
        order.push(leaf[v]);
        row_v.copy_from_slice(&rows[v * words..(v + 1) * words]);
        // Every leaf neighbor of v gains v's neighbors (the new clique)
        // and loses v itself.
        for u in 0..ni {
            if done[u] || row_v[u / 64] & (1 << (u % 64)) == 0 {
                continue;
            }
            let r = &mut rows[u * words..(u + 1) * words];
            for (a, &b) in r.iter_mut().zip(&row_v) {
                *a |= b;
            }
            r[u / 64] &= !(1 << (u % 64));
            r[v / 64] &= !(1 << (v % 64));
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use feral_ordering_core::CscPattern;

    fn graph(n: usize, edges: &[(usize, usize)]) -> Graph {
        let mut cols: Vec<Vec<i32>> = vec![Vec::new(); n];
        for &(i, j) in edges {
            cols[i].push(j as i32);
            cols[j].push(i as i32);
        }
        let mut cp = vec![0i32];
        let mut ri = Vec::new();
        for (c, col) in cols.iter_mut().enumerate() {
            col.push(c as i32);
            col.sort_unstable();
            col.dedup();
            ri.extend_from_slice(col);
            cp.push(ri.len() as i32);
        }
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        Graph::from_csc_pattern(&pat).unwrap()
    }

    #[test]
    fn halo_pushes_the_boundary_end_later() {
        // Leaf is the path 0-1-2. Vertex 0 also touches halo vertices 3..7.
        // Isolated, 0 and 2 tie at degree 1 and 0 goes first. With the
        // halo, 0 has degree 6, so 2 goes first.
        let mut e = vec![(0, 1), (1, 2)];
        e.extend((3..8).map(|h| (0, h)));
        let g = graph(8, &e);
        let order = halo_min_degree(&g, &[0, 1, 2]);
        assert_eq!(order[0], 2);
        assert_eq!(*order.last().unwrap(), 0);
    }

    #[test]
    fn no_halo_is_plain_minimum_degree() {
        // A star with center 0 inside the leaf: three leaves go first, then
        // the center and the last leaf tie at degree 1 and the center (lower
        // position) goes.
        let g = graph(5, &[(0, 1), (0, 2), (0, 3), (0, 4)]);
        let order = halo_min_degree(&g, &[0, 1, 2, 3, 4]);
        assert_eq!(order, vec![1, 2, 3, 0, 4]);
    }

    #[test]
    fn returns_a_permutation_of_the_leaf() {
        let mut e = Vec::new();
        for r in 0..6 {
            for c in 0..6 {
                let k = r * 6 + c;
                if c + 1 < 6 {
                    e.push((k, k + 1));
                }
                if r + 1 < 6 {
                    e.push((k, k + 6));
                }
            }
        }
        let g = graph(36, &e);
        let leaf: Vec<i32> = (0..36).filter(|k| k % 6 < 3).collect();
        let mut order = halo_min_degree(&g, &leaf);
        order.sort_unstable();
        assert_eq!(order, leaf);
    }
}
