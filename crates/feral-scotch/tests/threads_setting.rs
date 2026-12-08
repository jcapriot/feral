//! `ScotchOptions::threads` picks the pool the ordering runs in. The
//! permutation must not depend on it.

use feral_scotch::{
    scotch_order_full, scotch_order_interruptible, CscPattern, Interrupt, OrderingError,
    ScotchOptions, Threads,
};
use std::sync::atomic::AtomicBool;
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

fn order(threads: Threads) -> Vec<i32> {
    let (n, cp, ri) = grid3(30);
    let pat = CscPattern::new(n, &cp, &ri).unwrap();
    let opts = ScotchOptions {
        threads,
        ..Default::default()
    };
    scotch_order_full(&pat, &opts).unwrap().0
}

#[test]
fn same_perm_for_every_threads_setting() {
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
    );
    let current = order(Threads::Current);
    assert_eq!(order(Threads::Pool(pool)), current);
    assert_eq!(order(Threads::Serial), current);
}

/// The caller's interrupt has to reach the pool: an interrupt that has
/// already fired must stop the ordering when it runs in a `Threads::Pool`.
#[test]
fn tripped_interrupt_stops_the_ordering_in_a_pool() {
    let (n, cp, ri) = grid3(30);
    let pat = CscPattern::new(n, &cp, &ri).unwrap();
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
    );
    let opts = ScotchOptions {
        threads: Threads::Pool(pool),
        ..Default::default()
    };
    let tripped = Interrupt::none().with_flag(Arc::new(AtomicBool::new(true)));
    let r = scotch_order_interruptible(&pat, &opts, &tripped);
    assert!(
        matches!(r, Err(OrderingError::Interrupted)),
        "got {:?}",
        r.map(|_| ())
    );
}
