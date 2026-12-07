//! The interrupt census check of `interrupt_threads.rs`, run inside an
//! 8-thread rayon pool so nested dissection really spreads across workers.
//! Every poll must come from a thread that has the caller's interrupt
//! installed. Kept as the only test in its own binary, so that no unrelated
//! thread polls while the census is armed.

use feral_ordering_core::interrupt::census;
use feral_scotch::{scotch_order_interruptible, CscPattern, Interrupt, ScotchOptions};
use std::time::Duration;

/// 7-point 3D grid pattern, full symmetric, no diagonal.
fn grid3(k: usize) -> (usize, Vec<i32>, Vec<i32>) {
    let n = k * k * k;
    let id = |x: usize, y: usize, z: usize| (x + k * (y + k * z)) as i32;
    let mut cp = vec![0i32];
    let mut ri = Vec::new();
    for v in 0..n {
        let (x, y, z) = (v % k, (v / k) % k, v / (k * k));
        let mut c = Vec::new();
        if z > 0 {
            c.push(id(x, y, z - 1));
        }
        if y > 0 {
            c.push(id(x, y - 1, z));
        }
        if x > 0 {
            c.push(id(x - 1, y, z));
        }
        if x + 1 < k {
            c.push(id(x + 1, y, z));
        }
        if y + 1 < k {
            c.push(id(x, y + 1, z));
        }
        if z + 1 < k {
            c.push(id(x, y, z + 1));
        }
        ri.extend(c);
        cp.push(ri.len() as i32);
    }
    (n, cp, ri)
}

#[test]
fn every_poll_is_scoped_at_8_threads() {
    let (n, cp, ri) = grid3(30);
    let pat = CscPattern::new(n, &cp, &ri).expect("pattern");
    let far = Interrupt::after(Duration::from_secs(3600));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let (r, counts) = pool.install(|| {
        census::arm();
        let r = scotch_order_interruptible(&pat, &ScotchOptions::default(), &far);
        (r, census::take())
    });
    r.expect("ordering");
    assert_eq!(
        counts.unscoped, 0,
        "polls from a thread with no scope: {counts:?}"
    );
    assert!(counts.scoped > 0, "the ordering never polled: {counts:?}");
}
