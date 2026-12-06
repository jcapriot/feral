//! Separator halo: how much of the surrounding separators each side of a
//! bisection touches. In nested dissection the front of a subproblem's
//! separator holds the separator plus every outside vertex adjacent to the
//! subproblem, so a bisection that leaves each side touching less of the
//! parent's halo makes the children's fronts smaller.

use crate::matrix::Pattern;
use crate::parity::median;
use feral_metis::internals::trace::{nd_subproblems_with_maps, traced_bisection};

/// Halo of one bisection of a subproblem, counted in the original graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Halo {
    /// Separator size.
    pub sep: usize,
    /// Outside vertices adjacent to the subproblem (the parent's halo).
    pub outer: usize,
    /// Sum over both sides of the outside vertices each side touches.
    pub inherited: usize,
    /// Sum over both sides of the separator vertices each side touches.
    pub from_sep: usize,
}

/// `labels` (0 = A, 1 = B, 2 = separator) on the subproblem whose local
/// vertex `i` is original vertex `map[i]`.
pub fn side_halos(p: &Pattern, map: &[i32], labels: &[u8]) -> Halo {
    // where_[v]: 0/1/2 for subproblem vertices by label, 3 outside.
    let mut where_ = vec![3u8; p.n];
    for (i, &v) in map.iter().enumerate() {
        where_[v as usize] = labels[i];
    }
    let nbrs = |v: usize| &p.row_idx[p.col_ptr[v] as usize..p.col_ptr[v + 1] as usize];
    let mut seen = vec![u8::MAX; p.n];
    let mut outer = 0;
    for &v in map {
        for &u in nbrs(v as usize) {
            let u = u as usize;
            if where_[u] == 3 && seen[u] != 9 {
                seen[u] = 9;
                outer += 1;
            }
        }
    }
    let (mut inherited, mut from_sep) = (0, 0);
    for side in 0..2u8 {
        for &v in map {
            if where_[v as usize] != side {
                continue;
            }
            for &u in nbrs(v as usize) {
                let u = u as usize;
                let w = where_[u];
                if (w == 3 || w == 2) && seen[u] != side {
                    seen[u] = side;
                    if w == 3 {
                        inherited += 1;
                    } else {
                        from_sep += 1;
                    }
                }
            }
        }
    }
    let sep = labels.iter().filter(|&&l| l == 2).count();
    Halo {
        sep,
        outer,
        inherited,
        from_sep,
    }
}

/// Compare the halos of feral's and METIS's bisections of every subproblem
/// down to `depth` (subproblems from feral's own recursion, default options).
pub fn run(p: &Pattern, depth: usize, seeds: &[u64]) -> anyhow::Result<()> {
    let pat = feral_metis::CscPattern::new(p.n, &p.col_ptr, &p.row_idx)
        .ok_or_else(|| anyhow::anyhow!("invalid pattern"))?;
    let opts = feral_metis::MetisOptions::default();
    let subs =
        nd_subproblems_with_maps(&pat, &opts, depth).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    println!(
        "depth        n  outer | feral: sep inherited from_sep | metis: sep inherited from_sep"
    );
    let mut tot = vec![[0f64; 6]; depth + 1];
    for (d, g, map) in &subs {
        let mut f = [Vec::new(), Vec::new(), Vec::new()];
        let mut m = [Vec::new(), Vec::new(), Vec::new()];
        let mut outer = 0;
        for &seed in seeds {
            let (lab, _) =
                traced_bisection(g, &opts, seed).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let h = side_halos(p, map, &lab);
            outer = h.outer;
            f[0].push(h.sep as f64);
            f[1].push(h.inherited as f64);
            f[2].push(h.from_sep as f64);
            let part: Vec<u8> = crate::seps::metis_separator(g, seed as i32)?
                .iter()
                .map(|&x| x as u8)
                .collect();
            let h = side_halos(p, map, &part);
            m[0].push(h.sep as f64);
            m[1].push(h.inherited as f64);
            m[2].push(h.from_sep as f64);
        }
        let fm: Vec<f64> = f.iter().map(|v| median(v)).collect();
        let mm: Vec<f64> = m.iter().map(|v| median(v)).collect();
        for k in 0..3 {
            tot[*d][k] += fm[k];
            tot[*d][3 + k] += mm[k];
        }
        println!(
            "{d:>5} {:>8} {outer:>6} | {:>9.0} {:>9.0} {:>8.0} | {:>9.0} {:>9.0} {:>8.0}",
            g.nvtxs, fm[0], fm[1], fm[2], mm[0], mm[1], mm[2]
        );
    }
    for (d, t) in tot.iter().enumerate() {
        println!(
            "depth {d}: feral sep {:.0} inherited {:.0} from_sep {:.0} | metis sep {:.0} inherited {:.0} from_sep {:.0} | inherited ratio {:.3}",
            t[0], t[1], t[2], t[3], t[4], t[5], t[1] / t[4].max(1.0)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::grid2d;

    #[test]
    fn straight_cut_of_a_whole_grid() {
        // 10x10 grid, separator = column 5, A = columns 0..5, B = 6..10.
        let p = grid2d(10);
        let map: Vec<i32> = (0..100).collect();
        let labels: Vec<u8> = (0..100)
            .map(|v| match v % 10 {
                5 => 2,
                c if c < 5 => 0,
                _ => 1,
            })
            .collect();
        let h = side_halos(&p, &map, &labels);
        assert_eq!(
            h,
            Halo {
                sep: 10,
                outer: 0,
                inherited: 0,
                from_sep: 20
            }
        );
    }

    #[test]
    fn inherited_halo_of_a_subdomain() {
        // Subproblem = columns 0..4 of a 10x10 grid (column 4 is outside and
        // adjacent, so the parent halo is 10 vertices). Cut it along row 5:
        // A = rows 0..5, B = rows 6..10 (of columns 0..4), S = row 5.
        let p = grid2d(10);
        let map: Vec<i32> = (0..100).filter(|v| v % 10 < 4).collect();
        let labels: Vec<u8> = map
            .iter()
            .map(|&v| match v / 10 {
                5 => 2,
                r if r < 5 => 0,
                _ => 1,
            })
            .collect();
        let h = side_halos(&p, &map, &labels);
        // A touches column 4 in rows 0..5 (5), B in rows 6..10 (4).
        assert_eq!(
            h,
            Halo {
                sep: 4,
                outer: 10,
                inherited: 9,
                from_sep: 8
            }
        );
    }
}
