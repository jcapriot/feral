//! Multisection ordering (Ashcraft & Liu 1998, "Robust ordering of sparse
//! matrices using multisection").
//!
//! Nested dissection leaves a set of separator vertices (the multisector)
//! and domains, the connected components of the graph without it.
//! Multisection keeps the domains first, each ordered on its own, and then
//! orders the whole multisector by minimum degree on the graph that is left
//! once every domain has been eliminated: the multisector's own edges plus
//! a clique on each domain's boundary. Nested dissection instead orders the
//! multisector level by level, separator by separator.

use crate::graph::Graph;
use feral_ordering_core::{CscPattern, OrderingError};

/// Reorder an ordering `perm` (new-to-old) whose multisector is
/// `is_sep`: domain vertices keep their relative order and come first, then
/// the multisector in AMD order on its elimination graph (`defer_dense`
/// keeps AMD's dense-row deferral). Returns `None`
/// when that graph would have more than `max_entries` adjacency entries
/// (the boundary cliques are explicit), leaving the caller's ordering as is.
pub fn reorder(
    graph: &Graph,
    perm: &[i32],
    is_sep: &[bool],
    max_entries: usize,
    defer_dense: bool,
) -> Result<Option<Vec<i32>>, OrderingError> {
    let n = graph.nvtxs as usize;
    // Multisector vertices, numbered 0..m.
    let mut mid = vec![-1i32; n];
    let mut msec: Vec<i32> = Vec::new();
    for v in 0..n {
        if is_sep[v] {
            mid[v] = msec.len() as i32;
            msec.push(v as i32);
        }
    }
    let m = msec.len();
    if m == 0 {
        return Ok(Some(perm.to_vec()));
    }
    // Domains: components of the non-separator vertices, and each one's
    // boundary in the multisector.
    let mut comp = vec![-1i32; n];
    let mut boundaries: Vec<Vec<i32>> = Vec::new();
    let mut stack: Vec<i32> = Vec::new();
    let mut seen_at = vec![usize::MAX; m];
    for s in 0..n {
        if is_sep[s] || comp[s] >= 0 {
            continue;
        }
        let c = boundaries.len();
        let mut bnd: Vec<i32> = Vec::new();
        comp[s] = c as i32;
        stack.push(s as i32);
        while let Some(v) = stack.pop() {
            for &u in graph.neighbors(v) {
                let uu = u as usize;
                if is_sep[uu] {
                    let k = mid[uu] as usize;
                    if seen_at[k] != c {
                        seen_at[k] = c;
                        bnd.push(k as i32);
                    }
                } else if comp[uu] < 0 {
                    comp[uu] = c as i32;
                    stack.push(u);
                }
            }
        }
        boundaries.push(bnd);
    }
    let entries: usize = boundaries.iter().map(|b| b.len() * b.len()).sum::<usize>()
        + msec
            .iter()
            .map(|&v| graph.neighbors(v).len())
            .sum::<usize>();
    if entries > max_entries {
        return Ok(None);
    }
    let mut adj: Vec<Vec<i32>> = vec![Vec::new(); m];
    for (k, &v) in msec.iter().enumerate() {
        adj[k].push(k as i32);
        adj[k].extend(graph.neighbors(v).iter().filter_map(|&u| {
            let j = mid[u as usize];
            (j >= 0).then_some(j)
        }));
    }
    for b in &boundaries {
        for &i in b {
            adj[i as usize].extend_from_slice(b);
        }
    }
    let mut col_ptr = Vec::with_capacity(m + 1);
    let mut row_idx: Vec<i32> = Vec::new();
    col_ptr.push(0i32);
    for a in &mut adj {
        a.sort_unstable();
        a.dedup();
        row_idx.extend_from_slice(a);
        col_ptr.push(row_idx.len() as i32);
    }
    let pat = CscPattern::new(m, &col_ptr, &row_idx).ok_or(OrderingError::MalformedInput)?;
    // The boundary cliques give many multisector vertices a high degree,
    // which AMD's dense-row rule would otherwise push to the end unordered.
    let amd_opts = feral_amd::AmdOptions {
        dense_alpha: if defer_dense { 10.0 } else { -1.0 },
        ..Default::default()
    };
    let (order, _) = feral_amd::amd_order_opts(&pat, &amd_opts)?;
    let mut out: Vec<i32> = perm
        .iter()
        .copied()
        .filter(|&v| !is_sep[v as usize])
        .collect();
    out.extend(order.iter().map(|&k| msec[k as usize]));
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(k: usize) -> Graph {
        let n = k * k;
        let mut cols: Vec<Vec<i32>> = vec![Vec::new(); n];
        for r in 0..k {
            for c in 0..k {
                let v = r * k + c;
                cols[v].push(v as i32);
                if c + 1 < k {
                    cols[v].push((v + 1) as i32);
                    cols[v + 1].push(v as i32);
                }
                if r + 1 < k {
                    cols[v].push((v + k) as i32);
                    cols[v + k].push(v as i32);
                }
            }
        }
        let mut cp = vec![0i32];
        let mut ri = Vec::new();
        for c in &mut cols {
            c.sort_unstable();
            ri.extend_from_slice(c);
            cp.push(ri.len() as i32);
        }
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        Graph::from_csc_pattern(&pat).unwrap()
    }

    /// A 9x9 grid cut by the middle row and middle column: four 4x4
    /// domains and a cross-shaped multisector.
    fn cross() -> (Graph, Vec<bool>) {
        let is_sep = (0..81).map(|v| v / 9 == 4 || v % 9 == 4).collect();
        (grid(9), is_sep)
    }

    #[test]
    fn domains_first_in_order_then_whole_multisector() {
        let (g, is_sep) = cross();
        let perm: Vec<i32> = (0..81).rev().collect();
        let out = reorder(&g, &perm, &is_sep, usize::MAX, true)
            .unwrap()
            .unwrap();
        let ndom = is_sep.iter().filter(|&&s| !s).count();
        let doms: Vec<i32> = perm
            .iter()
            .copied()
            .filter(|&v| !is_sep[v as usize])
            .collect();
        assert_eq!(out[..ndom], doms[..]);
        assert!(out[ndom..].iter().all(|&v| is_sep[v as usize]));
        let mut sorted = out.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..81).collect::<Vec<_>>());
    }

    #[test]
    fn too_many_entries_leaves_the_ordering_alone() {
        let (g, is_sep) = cross();
        let perm: Vec<i32> = (0..81).collect();
        assert!(reorder(&g, &perm, &is_sep, 10, true).unwrap().is_none());
    }

    #[test]
    fn no_multisector_is_the_identity() {
        let g = grid(4);
        let perm: Vec<i32> = (0..16).rev().collect();
        let out = reorder(&g, &perm, &[false; 16], usize::MAX, true)
            .unwrap()
            .unwrap();
        assert_eq!(out, perm);
    }
}
