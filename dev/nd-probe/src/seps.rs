//! Per-subproblem separators: feral's stages against C METIS on the same graph.

use crate::matrix::Pattern;
use crate::parity::median;
use feral_metis::internals::graph::Graph;
use feral_metis::internals::rng::SplitMix;
use feral_metis::internals::trace::{nd_subproblems, traced_bisection};

/// METIS-style `(xadj, adjncy)` for a feral graph.
pub fn graph_to_xadj(g: &Graph) -> (Vec<i32>, Vec<i32>) {
    (g.xadj.clone(), g.adjncy.clone())
}

/// C METIS `METIS_ComputeVertexSeparator` (default options plus `seed`).
/// Returns `part` with 0/1 for the sides and 2 for the separator.
pub fn metis_separator(g: &Graph, seed: i32) -> anyhow::Result<Vec<i32>> {
    use metis_sys as m;
    let (mut xadj, mut adjncy) = graph_to_xadj(g);
    let mut vwgt = g.vwgt.clone();
    let mut nv = g.nvtxs;
    let mut opts = [0i32; m::METIS_NOPTIONS as usize];
    let mut sepsize = 0i32;
    let mut part = vec![0i32; g.nvtxs as usize];
    // SAFETY: plain C call on owned buffers of the sizes METIS documents.
    let ret = unsafe {
        m::METIS_SetDefaultOptions(opts.as_mut_ptr());
        opts[m::moptions_et_METIS_OPTION_NUMBERING as usize] = 0;
        opts[m::moptions_et_METIS_OPTION_SEED as usize] = seed;
        m::METIS_ComputeVertexSeparator(
            &mut nv,
            xadj.as_mut_ptr(),
            adjncy.as_mut_ptr(),
            vwgt.as_mut_ptr(),
            opts.as_mut_ptr(),
            &mut sepsize,
            part.as_mut_ptr(),
        )
    };
    anyhow::ensure!(
        ret == m::rstatus_et_METIS_OK,
        "METIS_ComputeVertexSeparator returned {ret}"
    );
    Ok(part)
}

fn weights(g: &Graph, part: &[i32]) -> [usize; 3] {
    let mut w = [0usize; 3];
    for (v, &p) in part.iter().enumerate() {
        w[p as usize] += g.vwgt[v] as usize;
    }
    w
}

/// Compare separators per subproblem down to `depth`, then the column-count
/// histograms of the full orderings at seed 1.
pub fn run(p: &Pattern, depth: usize, seeds: &[u64]) -> anyhow::Result<()> {
    let pat = feral_metis::CscPattern::new(p.n, &p.col_ptr, &p.row_idx)
        .ok_or_else(|| anyhow::anyhow!("invalid pattern"))?;
    let opts = feral_metis::MetisOptions::default();
    let subs = nd_subproblems(&pat, &opts, depth).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    println!("depth        n | feral sep  metis sep  ratio | feral: levels coarsest best_cut sep@coarse  bal | metis bal");
    let mut by_depth: Vec<(f64, f64)> = vec![(0.0, 0.0); depth + 1];
    for (d, g) in &subs {
        let mut f_sep = Vec::new();
        let mut f_lv = Vec::new();
        let mut f_cn = Vec::new();
        let mut f_cut = Vec::new();
        let mut f_sc = Vec::new();
        let mut f_bal = Vec::new();
        let mut m_sep = Vec::new();
        let mut m_bal = Vec::new();
        for &seed in seeds {
            let (_, t) = traced_bisection(g, &opts, &mut SplitMix::new(seed));
            f_sep.push(t.final_sep as f64);
            f_lv.push(t.levels as f64);
            f_cn.push(t.coarsest_n as f64);
            f_cut.push(t.best_initial as f64);
            f_sc.push(t.sep_at_coarsest as f64);
            f_bal.push(t.part_a.max(t.part_b) as f64 / t.part_a.min(t.part_b).max(1) as f64);
            let w = weights(g, &metis_separator(g, seed as i32)?);
            m_sep.push(w[2] as f64);
            m_bal.push(w[0].max(w[1]) as f64 / w[0].min(w[1]).max(1) as f64);
        }
        let (fs, ms) = (median(&f_sep), median(&m_sep));
        by_depth[*d].0 += fs;
        by_depth[*d].1 += ms;
        println!(
            "{d:>5} {:>8} | {fs:>9.0} {ms:>10.0} {:>6.3} | {:>13.0} {:>8.0} {:>8.0} {:>10.0} {:>4.2} | {:>9.2}",
            g.nvtxs, fs / ms, median(&f_lv), median(&f_cn), median(&f_cut), median(&f_sc), median(&f_bal), median(&m_bal),
        );
    }
    for (d, (f, m)) in by_depth.iter().enumerate() {
        println!(
            "depth {d} total separator weight: feral {f:.0} metis {m:.0} ratio {:.3}",
            f / m
        );
    }
    for (name, perm) in [
        (
            "feral",
            crate::order::feral(
                p,
                &feral_metis::MetisOptions {
                    seed: seeds[0],
                    ..Default::default()
                },
            )?,
        ),
        ("metis", crate::order::metis(p, seeds[0] as i32, 1)?),
    ] {
        let counts = crate::macs::col_counts(p, &perm)?;
        histogram(name, &counts);
    }
    Ok(())
}

fn histogram(name: &str, counts: &[usize]) {
    let cost = |c: usize| {
        let r = c as f64 - 1.0;
        r + r * (r + 1.0) / 2.0
    };
    let total: f64 = counts.iter().map(|&c| cost(c)).sum();
    let mut buckets: Vec<(usize, f64)> = Vec::new();
    for &c in counts {
        let b = if c < 64 {
            0
        } else {
            (usize::BITS - c.leading_zeros()) as usize - 6
        };
        if buckets.len() <= b {
            buckets.resize(b + 1, (0, 0.0));
        }
        buckets[b].0 += 1;
        buckets[b].1 += cost(c);
    }
    println!("{name}: column counts of L (total multiply-adds {total:.4e})");
    for (b, (cols, macs)) in buckets.iter().enumerate() {
        let label = if b == 0 {
            "<64".to_string()
        } else {
            format!("{}..{}", 32usize << b, 64usize << b)
        };
        println!(
            "  {label:>12} {cols:>9} cols {:>6.1}%",
            100.0 * macs / total
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::grid2d;
    use feral_metis::internals::graph::Graph;

    #[test]
    fn metis_separator_is_valid() {
        let p = grid2d(30);
        let g = Graph::from_csc_pattern(
            &feral_metis::CscPattern::new(p.n, &p.col_ptr, &p.row_idx).unwrap(),
        )
        .unwrap();
        let part = metis_separator(&g, 1).unwrap();
        assert_eq!(part.len(), 900);
        let (xadj, adjncy) = graph_to_xadj(&g);
        for v in 0..900 {
            for &u in &adjncy[xadj[v] as usize..xadj[v + 1] as usize] {
                let (a, b) = (part[v], part[u as usize]);
                assert!(
                    !(a == 0 && b == 1 || a == 1 && b == 0),
                    "edge {v}-{u} crosses the separator"
                );
            }
        }
        let count = |k| part.iter().filter(|&&x| x == k).count();
        assert_eq!(count(0) + count(1) + count(2), 900);
        assert!(count(2) > 0 && count(0) > 0 && count(1) > 0);
    }
}
