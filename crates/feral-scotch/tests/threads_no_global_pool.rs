//! `Threads::Serial` and `Threads::Pool` must never start rayon's global
//! pool. Kept as the only test in its own binary, since the global pool is
//! process-wide state.

use feral_scotch::{scotch_order_full, CscPattern, ScotchOptions, Threads};
use std::sync::Arc;

fn grid3(k: usize) -> (usize, Vec<i32>, Vec<i32>) {
    let n = k * k * k;
    let mut cols: Vec<Vec<i32>> = vec![Vec::new(); n];
    for v in 0..n {
        let (x, y, z) = (v % k, (v / k) % k, v / (k * k));
        for (ok, u) in [
            (x + 1 < k, v + 1),
            (y + 1 < k, v + k),
            (z + 1 < k, v + k * k),
        ] {
            if ok {
                cols[v].push(u as i32);
                cols[u].push(v as i32);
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
    (n, cp, ri)
}

#[test]
fn serial_and_pool_leave_the_global_pool_alone() {
    let (n, cp, ri) = grid3(30);
    let pat = CscPattern::new(n, &cp, &ri).unwrap();
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
    );
    for threads in [Threads::Serial, Threads::Pool(pool)] {
        let opts = ScotchOptions {
            threads,
            ..Default::default()
        };
        scotch_order_full(&pat, &opts).unwrap();
    }
    assert!(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .is_ok(),
        "the global pool was started"
    );
}
