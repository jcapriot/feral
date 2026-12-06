mod halo;
mod macs;
mod matrix;
mod order;
mod parity;
mod seps;

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Measure feral-metis orderings against C METIS")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Factor cost of one ordering of one matrix, as a JSON line.
    Macs {
        matrix: PathBuf,
        #[arg(long, value_parser = ["metis", "feral"])]
        order: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 1)]
        nseps: u32,
    },
    /// Goal 1 check: METIS vs the fork over several seeds on many matrices.
    Parity {
        matrices: Vec<PathBuf>,
        #[arg(long, default_value = "1..=5")]
        seeds: String,
        /// Comma-separated matrix names (file stems) held to the strict rule.
        #[arg(long, default_value = "")]
        strict: String,
        /// MetisOptions overrides for the fork, as key=value.
        #[arg(long = "fork-opt")]
        fork_opt: Vec<String>,
    },
    /// Per-subproblem separator halos, feral against METIS.
    Halo {
        matrix: PathBuf,
        #[arg(long, default_value_t = 3)]
        depth: usize,
        #[arg(long, default_value = "1..=5")]
        seeds: String,
    },
    /// Per-subproblem separators against METIS, plus column-count histograms.
    Seps {
        matrix: PathBuf,
        #[arg(long, default_value_t = 3)]
        depth: usize,
        #[arg(long, default_value = "1..=5")]
        seeds: String,
    },
}

/// Fork options for `macs`: defaults with the given seed and nseps.
fn feral_opts(seed: u64, nseps: u32) -> feral_metis::MetisOptions {
    feral_metis::MetisOptions {
        seed,
        nseps,
        ..Default::default()
    }
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().cmd {
        Cmd::Macs {
            matrix,
            order,
            seed,
            nseps,
        } => {
            let p = matrix::load(&matrix)?;
            let t0 = Instant::now();
            let perm = if order == "metis" {
                order::metis(&p, seed as i32, nseps as i32)?
            } else {
                order::feral(&p, &feral_opts(seed, nseps))?
            };
            let order_s = t0.elapsed().as_secs_f64();
            let (l_entries, l_macs) = macs::l_macs(&p, &perm)?;
            let name = matrix
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            println!(
                "{{\"matrix\": \"{name}\", \"order\": \"{order}\", \"seed\": {seed}, \"nseps\": {nseps}, \"n\": {}, \"l_entries\": {l_entries:.6e}, \"l_macs\": {l_macs:.6e}, \"order_s\": {order_s:.4}}}",
                p.n
            );
        }
        Cmd::Parity {
            matrices,
            seeds,
            strict,
            fork_opt,
        } => {
            let mut base = feral_metis::MetisOptions::default();
            for kv in &fork_opt {
                parity::apply_opt(&mut base, kv)?;
            }
            let strict: Vec<&str> = strict.split(',').filter(|s| !s.is_empty()).collect();
            parity::run(&matrices, &parity::parse_seeds(&seeds)?, &strict, &base)?;
        }
        Cmd::Halo {
            matrix,
            depth,
            seeds,
        } => {
            halo::run(
                &matrix::load(&matrix)?,
                depth,
                &parity::parse_seeds(&seeds)?,
            )?;
        }
        Cmd::Seps {
            matrix,
            depth,
            seeds,
        } => {
            seps::run(
                &matrix::load(&matrix)?,
                depth,
                &parity::parse_seeds(&seeds)?,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn macs_passes_nseps_to_feral() {
        let o = super::feral_opts(4, 3);
        assert_eq!((o.seed, o.nseps), (4, 3));
    }
}
