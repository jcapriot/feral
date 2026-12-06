//! How much the graph reductions in the ordering literature would shrink a
//! matrix's graph, counted independently of feral-scotch and feral-kahip.
//!
//! - closed twins, `N[u] = N[v]`: indistinguishable vertices, the
//!   compression METIS applies by default (Ashcraft 1995);
//! - open twins, `N(u) = N(v)` with `u`, `v` not adjacent (Ost, Schulz &
//!   Strash 2021);
//! - the degree-1 cascade (repeatedly removing leaves);
//! - vertices of degree 2 left after the cascade (path interiors, the
//!   degree-2 rule of Ost, Schulz & Strash).
//!
//! Each count is taken on the original graph on its own, not as a fixed
//! point of all rules together, so the counts are upper bounds that overlap.

use crate::matrix::Pattern;
use std::collections::HashSet;

#[derive(Debug, PartialEq, Eq)]
pub struct Counts {
    pub n: usize,
    /// Classes of closed twins (`n` minus this is what compression removes).
    pub closed_classes: usize,
    /// Classes of open twins.
    pub open_classes: usize,
    /// Vertices removed by the degree-1 cascade.
    pub deg1_removed: usize,
    /// Degree-2 vertices left after the cascade.
    pub deg2_after: usize,
}

fn classes(p: &Pattern, closed: bool) -> usize {
    let mut seen: HashSet<Vec<i32>> = HashSet::new();
    let mut isolated = 0;
    for v in 0..p.n {
        let nb = &p.row_idx[p.col_ptr[v] as usize..p.col_ptr[v + 1] as usize];
        if closed {
            let mut k = nb.to_vec();
            let at = k.partition_point(|&u| (u as usize) < v);
            k.insert(at, v as i32);
            seen.insert(k);
        } else if nb.is_empty() {
            isolated += 1;
        } else {
            // Vertices sharing N(v) are never adjacent (no self loops).
            seen.insert(nb.to_vec());
        }
    }
    seen.len() + isolated
}

/// Vertices removed by repeatedly deleting degree-1 vertices, and the
/// degrees left afterwards (`usize::MAX` for removed vertices).
fn deg1_cascade(p: &Pattern) -> (usize, Vec<usize>) {
    let mut deg: Vec<usize> = (0..p.n)
        .map(|v| (p.col_ptr[v + 1] - p.col_ptr[v]) as usize)
        .collect();
    let mut gone = vec![false; p.n];
    let mut stack: Vec<usize> = (0..p.n).filter(|&v| deg[v] == 1).collect();
    let mut removed = 0;
    while let Some(v) = stack.pop() {
        if gone[v] || deg[v] != 1 {
            continue;
        }
        gone[v] = true;
        removed += 1;
        for &u in &p.row_idx[p.col_ptr[v] as usize..p.col_ptr[v + 1] as usize] {
            let u = u as usize;
            if !gone[u] {
                deg[u] -= 1;
                if deg[u] == 1 {
                    stack.push(u);
                }
            }
        }
    }
    for (d, &g) in deg.iter_mut().zip(&gone) {
        if g {
            *d = usize::MAX;
        }
    }
    (removed, deg)
}

pub fn count(p: &Pattern) -> Counts {
    let (deg1_removed, deg) = deg1_cascade(p);
    Counts {
        n: p.n,
        closed_classes: classes(p, true),
        open_classes: classes(p, false),
        deg1_removed,
        deg2_after: deg.iter().filter(|&&d| d == 2).count(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn complete(n: usize) -> Pattern {
        let mut e = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                e.push((i, j));
            }
        }
        Pattern::from_edges(n, e)
    }

    #[test]
    fn clique_compresses_to_one_vertex() {
        let c = count(&complete(5));
        assert_eq!((c.closed_classes, c.open_classes), (1, 5));
        assert_eq!((c.deg1_removed, c.deg2_after), (0, 0));
    }

    #[test]
    fn star_leaves_are_open_twins_and_cascade_away() {
        let s = Pattern::from_edges(5, (1..5).map(|i| (0, i)).collect());
        let c = count(&s);
        assert_eq!((c.closed_classes, c.open_classes), (5, 2));
        // The four leaves go, then the center has degree 0 and stays.
        assert_eq!(c.deg1_removed, 4);
    }

    #[test]
    fn path_cascades_completely_and_cycle_is_all_degree_two() {
        let path = Pattern::from_edges(6, (0..5).map(|i| (i, i + 1)).collect());
        // Both ends peel inward and the last vertex is left at degree 0.
        assert_eq!(count(&path).deg1_removed, 5);
        let cycle = Pattern::from_edges(6, (0..6).map(|i| (i, (i + 1) % 6)).collect());
        let c = count(&cycle);
        assert_eq!((c.deg1_removed, c.deg2_after), (0, 6));
    }

    #[test]
    fn grid_has_no_closed_twins() {
        assert_eq!(count(&crate::matrix::grid2d(6)).closed_classes, 36);
    }
}
