//! Hidden tracing hooks for measuring nested dissection against C METIS
//! (`dev/nd-probe`). Collecting a trace never changes an ordering.

use crate::graph::Graph;
use crate::initial_partition::{PART_A, PART_B};
use crate::{CscPattern, MetisOptions, MetisStats, OrderingError};

/// Sizes at each stage of one multilevel node bisection. Sizes are vertex
/// weights (so coarse-level separators count the fine vertices they hold).
#[derive(Debug, Clone, Default)]
pub struct BisectionTrace {
    /// Total vertex weight of the graph bisected.
    pub n: usize,
    /// Number of coarsening levels.
    pub levels: usize,
    /// Vertex count of the coarsest graph.
    pub coarsest_n: usize,
    /// Post-FM edge cut of every initial-bisection trial.
    pub initial_cuts: Vec<i32>,
    /// The best of `initial_cuts`.
    pub best_initial: i32,
    /// Separator weight at the coarsest level after construction and FM
    /// (`node_refine = true`), 0 otherwise.
    pub sep_at_coarsest: usize,
    /// Per uncoarsening level, from coarse to fine: separator weight after
    /// FM (`node_refine = true`) or edge cut after FM (`false`).
    pub sep_per_level: Vec<usize>,
    /// Final separator weight.
    pub final_sep: usize,
    /// Final weight of side A.
    pub part_a: usize,
    /// Final weight of side B.
    pub part_b: usize,
}

impl BisectionTrace {
    pub(crate) fn finish(&mut self, graph: &Graph, labels: &[u8]) {
        let (mut a, mut b, mut s) = (0usize, 0usize, 0usize);
        for (v, &l) in labels.iter().enumerate() {
            let w = graph.vwgt[v] as usize;
            match l {
                PART_A => a += w,
                PART_B => b += w,
                _ => s += w,
            }
        }
        (self.part_a, self.part_b, self.final_sep) = (a, b, s);
    }
}

/// Subproblems that reach multilevel bisection, recorded during ND.
#[derive(Debug, Default)]
pub struct Collector {
    /// Record subproblems at depth `<= max_depth` (the whole graph is 0).
    pub max_depth: usize,
    /// `(depth, subgraph, local -> original vertex)` in the order the
    /// recursion reaches them.
    pub subs: Vec<(usize, Graph, Vec<i32>)>,
}

/// Run one ND bisection step (including `opts.nseps` runs) and return its
/// labels with the chosen run's trace. The labels equal what nested
/// dissection computes for the same graph, options and subproblem seed.
/// Returns `Interrupted` if an active interrupt cut it short.
pub fn traced_bisection(
    graph: &Graph,
    opts: &MetisOptions,
    seed: u64,
) -> Result<(Vec<u8>, BisectionTrace), OrderingError> {
    let mut t = BisectionTrace::default();
    let mut stats = MetisStats::default();
    let labels = crate::node_nd::node_bisection(graph, opts, seed, &mut stats, Some(&mut t))?;
    Ok((labels, t))
}

/// Replay nested dissection on `pattern` and return `(depth, subgraph)` for
/// every subproblem that reaches multilevel bisection at depth
/// `<= max_depth`, with the same RNG sequence as `metis_order_full`.
pub fn nd_subproblems(
    pattern: &CscPattern<'_>,
    opts: &MetisOptions,
    max_depth: usize,
) -> Result<Vec<(usize, Graph)>, OrderingError> {
    Ok(nd_subproblems_with_maps(pattern, opts, max_depth)?
        .into_iter()
        .map(|(d, g, _)| (d, g))
        .collect())
}

/// [`nd_subproblems`], with each subproblem's map from local to original
/// vertex ids.
pub fn nd_subproblems_with_maps(
    pattern: &CscPattern<'_>,
    opts: &MetisOptions,
    max_depth: usize,
) -> Result<Vec<(usize, Graph, Vec<i32>)>, OrderingError> {
    let mut c = Collector {
        max_depth,
        subs: Vec::new(),
    };
    let mut stats = MetisStats::default();
    crate::node_nd::nd_order_collect(pattern, opts, &mut stats, Some(&mut c))?;
    Ok(c.subs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;
    use crate::{CscPattern, MetisOptions};

    fn grid(k: usize) -> (usize, Vec<i32>, Vec<i32>) {
        let n = k * k;
        let mut cp = vec![0i32];
        let mut ri = Vec::new();
        for j in 0..n {
            let (r, c) = (j / k, j % k);
            let mut col = Vec::new();
            if r > 0 {
                col.push(j - k);
            }
            if c > 0 {
                col.push(j - 1);
            }
            if c + 1 < k {
                col.push(j + 1);
            }
            if r + 1 < k {
                col.push(j + k);
            }
            ri.extend(col.iter().map(|&x| x as i32));
            cp.push(ri.len() as i32);
        }
        (n, cp, ri)
    }

    fn grid_graph(k: usize) -> Graph {
        let (n, cp, ri) = grid(k);
        Graph::from_csc_pattern(&CscPattern::new(n, &cp, &ri).unwrap()).unwrap()
    }

    #[test]
    fn trace_labels_match_untraced() {
        let g = grid_graph(60);
        let opts = MetisOptions::default();
        let mut stats = crate::MetisStats::default();
        let plain = crate::node_nd::node_bisection(&g, &opts, 7, &mut stats, None).unwrap();
        let (traced, _) = traced_bisection(&g, &opts, 7).unwrap();
        assert_eq!(plain, traced);
    }

    #[test]
    fn trace_is_consistent() {
        let g = grid_graph(60);
        let (_, t) = traced_bisection(&g, &MetisOptions::default(), 3).unwrap();
        assert_eq!(t.part_a + t.part_b + t.final_sep, t.n);
        assert_eq!(t.best_initial, *t.initial_cuts.iter().min().unwrap());
        assert!(t.levels > 0 && t.coarsest_n < t.n);
    }

    #[test]
    fn subproblem_maps_point_into_the_original_graph() {
        let (n, cp, ri) = grid(60);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        let subs = nd_subproblems_with_maps(&pat, &MetisOptions::default(), 1).unwrap();
        assert_eq!(subs[0].2, (0..3600).collect::<Vec<i32>>());
        assert_eq!(subs.len(), 3);
        for (_, g, map) in &subs {
            assert_eq!(map.len(), g.nvtxs as usize);
            // Every local edge is an edge of the original grid.
            for v in 0..g.nvtxs as usize {
                for &u in &g.adjncy[g.xadj[v] as usize..g.xadj[v + 1] as usize] {
                    let (a, b) = (map[v] as usize, map[u as usize]);
                    assert!(ri[cp[a] as usize..cp[a + 1] as usize].contains(&b));
                }
            }
        }
    }

    #[test]
    fn subproblems_depth0_is_whole_graph() {
        let (n, cp, ri) = grid(60);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        let subs = nd_subproblems(&pat, &MetisOptions::default(), 0).unwrap();
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].0, 0);
        assert_eq!(subs[0].1.nvtxs, 3600);
    }
}
