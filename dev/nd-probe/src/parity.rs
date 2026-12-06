//! Goal 1 of the rayon-nd design: is the fork's factor cost on par with METIS?

/// Multiply-adds per seed for one matrix.
#[derive(Debug, Clone)]
pub struct Row {
    pub matrix: String,
    pub metis: Vec<f64>,
    pub fork: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Verdict {
    pub pass: bool,
    pub geomean_ratio: f64,
    pub worst: (String, f64),
    pub failures: Vec<String>,
}

pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let k = s.len();
    if k % 2 == 1 {
        s[k / 2]
    } else {
        0.5 * (s[k / 2 - 1] + s[k / 2])
    }
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn min(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

/// The design's pass rule, one-sided since beating METIS is a win.
/// Matrices in `strict` need `median(fork)` at or below METIS's worst seed
/// (`max`). The others need a geometric mean of
/// `median(fork) / median(metis)` of at most 1.02, and no matrix with
/// `median(fork) > 1.10 * max(metis)`.
pub fn verdict(rows: &[Row], strict: &[&str]) -> Verdict {
    let mut failures = Vec::new();
    let mut worst = (String::new(), f64::NEG_INFINITY);
    let (mut log_sum, mut count) = (0.0, 0usize);
    for r in rows {
        let mf = median(&r.fork);
        let ratio = mf / median(&r.metis);
        if ratio > worst.1 {
            worst = (r.matrix.clone(), ratio);
        }
        if strict.contains(&r.matrix.as_str()) {
            if mf > max(&r.metis) {
                failures.push(r.matrix.clone());
            }
        } else {
            log_sum += ratio.ln();
            count += 1;
            if mf > 1.10 * max(&r.metis) {
                failures.push(r.matrix.clone());
            }
        }
    }
    let geomean_ratio = if count > 0 {
        (log_sum / count as f64).exp()
    } else {
        1.0
    };
    let pass = failures.is_empty() && geomean_ratio <= 1.02;
    Verdict {
        pass,
        geomean_ratio,
        worst,
        failures,
    }
}

/// Set a `MetisOptions` field by name, for `--fork-opt key=value`.
pub fn apply_opt(o: &mut feral_metis::MetisOptions, kv: &str) -> anyhow::Result<()> {
    let (k, v) = kv
        .split_once('=')
        .ok_or_else(|| anyhow::anyhow!("expected key=value: {kv}"))?;
    match k {
        "niparts" => o.niparts = v.parse()?,
        "coarsen_floor" => o.coarsen_floor = v.parse()?,
        "nd_to_amd_switch" => o.nd_to_amd_switch = v.parse()?,
        "two_hop_ratio_threshold" => o.two_hop_ratio_threshold = v.parse()?,
        "max_imbalance" => o.max_imbalance = v.parse()?,
        "fm_passes" => o.fm_passes = v.parse()?,
        "node_refine" => o.node_refine = v.parse()?,
        "nseps" => o.nseps = v.parse()?,
        "sep_balance" => o.sep_balance = v.parse()?,
        "matching" => o.matching = v.parse()?,
        "sep_cover" => o.sep_cover = v.parse()?,
        "leaf_order" => o.leaf_order = v.parse()?,
        "multisection" => o.multisection = v.parse()?,
        _ => anyhow::bail!("unknown option {k}"),
    }
    Ok(())
}

/// Parse `a..=b` or a comma list into seeds.
pub fn parse_seeds(s: &str) -> anyhow::Result<Vec<u64>> {
    if let Some((a, b)) = s.split_once("..=") {
        Ok((a.parse()?..=b.parse()?).collect())
    } else {
        s.split(',').map(|x| Ok(x.trim().parse()?)).collect()
    }
}

/// Order every matrix with both METIS and the fork for each seed, print the
/// table and the verdict.
/// Per-seed cost when an ordering step picks the cheaper of nested
/// dissection and AMD (deterministic, so one AMD cost for all seeds).
pub fn cheaper_of(fork: &[f64], amd: f64) -> Vec<f64> {
    fork.iter().map(|&f| f.min(amd)).collect()
}

pub fn run(
    matrices: &[std::path::PathBuf],
    seeds: &[u64],
    strict: &[&str],
    base: &feral_metis::MetisOptions,
    choose_amd: bool,
) -> anyhow::Result<Verdict> {
    let mut rows = Vec::new();
    for path in matrices {
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let p = crate::matrix::load(path)?;
        let mut r = Row {
            matrix: name,
            metis: Vec::new(),
            fork: Vec::new(),
        };
        for &seed in seeds {
            let pm = crate::order::metis(&p, seed as i32, base.nseps.max(1) as i32)?;
            r.metis.push(crate::macs::l_macs(&p, &pm)?.1);
            let opts = feral_metis::MetisOptions {
                seed,
                ..base.clone()
            };
            let pf = crate::order::feral(&p, &opts)?;
            r.fork.push(crate::macs::l_macs(&p, &pf)?.1);
        }
        if choose_amd {
            // AMD on the whole graph: the fork with dissection switched off.
            let amd_opts = feral_metis::MetisOptions {
                nd_to_amd_switch: u32::MAX,
                ..base.clone()
            };
            let t0 = std::time::Instant::now();
            let pa = crate::order::feral(&p, &amd_opts)?;
            let amd_s = t0.elapsed().as_secs_f64();
            let amd = crate::macs::l_macs(&p, &pa)?.1;
            println!("  {} amd {amd:.4e} ({amd_s:.3} s)", r.matrix);
            r.fork = cheaper_of(&r.fork, amd);
        }
        println!(
            "{:<16} n={:<9} metis {:.4e} [{:.4e}, {:.4e}]  fork {:.4e} [{:.4e}, {:.4e}]  ratio {:.4}{}",
            r.matrix, p.n, median(&r.metis), min(&r.metis), max(&r.metis),
            median(&r.fork), min(&r.fork), max(&r.fork),
            median(&r.fork) / median(&r.metis),
            if strict.contains(&r.matrix.as_str()) { "  (strict)" } else { "" },
        );
        rows.push(r);
    }
    let v = verdict(&rows, strict);
    println!(
        "VERDICT {} geomean(non-strict) {:.4} worst {} {:.4} failures {:?}",
        if v.pass { "PASS" } else { "FAIL" },
        v.geomean_ratio,
        v.worst.0,
        v.worst.1,
        v.failures
    );
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(name: &str, metis: &[f64], fork: &[f64]) -> Row {
        Row {
            matrix: name.into(),
            metis: metis.to_vec(),
            fork: fork.to_vec(),
        }
    }

    #[test]
    fn strict_inside_spread_passes() {
        let r = [row(
            "dc_100",
            &[100., 102., 104., 106., 108.],
            &[101., 103., 105., 107., 109.],
        )];
        assert!(verdict(&r, &["dc_100"]).pass);
    }

    #[test]
    fn choose_amd_takes_the_cheaper_per_seed() {
        assert_eq!(cheaper_of(&[5., 2., 7.], 4.), vec![4., 2., 4.]);
    }

    #[test]
    fn strict_below_metis_best_passes() {
        // Beating METIS's best seed is a win, not a parity failure.
        let r = [row(
            "dc_100",
            &[100., 102., 104., 106., 108.],
            &[60., 65., 67., 70., 99.],
        )];
        let v = verdict(&r, &["dc_100"]);
        assert!(v.pass, "{:?}", v.failures);
    }

    #[test]
    fn strict_outside_spread_fails() {
        let r = [row(
            "dc_100",
            &[100., 102., 104., 106., 108.],
            &[109., 110., 111., 112., 113.],
        )];
        let v = verdict(&r, &["dc_100"]);
        assert!(!v.pass);
        assert_eq!(v.failures, vec!["dc_100".to_string()]);
    }

    #[test]
    fn geomean_rule() {
        let m = [100.0; 5];
        let v = verdict(&[row("a", &m, &[100.0; 5]), row("b", &m, &[105.0; 5])], &[]);
        assert!((v.geomean_ratio - 1.0247).abs() < 1e-4);
        assert!(!v.pass);
        let v = verdict(&[row("a", &m, &[100.0; 5]), row("b", &m, &[103.0; 5])], &[]);
        assert!((v.geomean_ratio - 1.0149).abs() < 1e-4);
        assert!(v.pass);
    }

    #[test]
    fn apply_opt_sets_nseps() {
        let mut o = feral_metis::MetisOptions::default();
        apply_opt(&mut o, "nseps=3").unwrap();
        assert_eq!(o.nseps, 3);
    }

    #[test]
    fn cap_rule() {
        let m = [100.0; 5];
        let rows: Vec<Row> = (0..20)
            .map(|i| row(&format!("m{i}"), &m, &[100.0; 5]))
            .chain([row("bad", &m, &[111.0; 5])])
            .collect();
        let v = verdict(&rows, &[]);
        assert!(v.geomean_ratio <= 1.02);
        assert!(!v.pass);
        assert_eq!(v.failures, vec!["bad".to_string()]);
    }
}
