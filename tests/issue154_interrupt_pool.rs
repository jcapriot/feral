//! Issue #154: with `SupernodeParams::threads` set to a pool, the symbolic
//! phase runs on that pool's workers. Every interrupt poll there must still
//! see the caller's interrupt, on the worker that runs the analysis and on
//! every worker nested dissection fans out to.
//!
//! Kept as the only test in its own binary, so that no unrelated thread
//! polls while the census is armed.

use feral::symbolic::supernode::{OrderingPreprocess, SupernodeParams};
use feral::symbolic::{symbolic_factorize_with_method, OrderingMethod};
use feral::{CscMatrix, Interrupt, Threads};
use feral_ordering_core::interrupt::census;
use std::sync::Arc;
use std::time::Duration;

fn grid(k: usize) -> CscMatrix {
    let n = k * k;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        r.push(j);
        c.push(j);
        v.push(4.0);
        if j % k + 1 < k {
            r.push(j + 1);
            c.push(j);
            v.push(-1.0);
        }
        if j + k < n {
            r.push(j + k);
            c.push(j);
            v.push(-1.0);
        }
    }
    CscMatrix::from_triplets(n, &r, &c, &v).expect("grid")
}

#[test]
fn every_poll_in_the_pool_sees_the_interrupt() {
    // Large enough that nested dissection fans out (PAR_CUTOFF is 4096).
    let m = grid(150);
    let far = Interrupt::after(Duration::from_secs(3600));
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
    );
    census::arm();
    for pre in [OrderingPreprocess::None, OrderingPreprocess::LdltCompress] {
        for method in [
            OrderingMethod::MetisND,
            OrderingMethod::ScotchND,
            OrderingMethod::KahipND,
            OrderingMethod::AutoRace,
        ] {
            let params = SupernodeParams {
                preprocess: pre,
                interrupt: Some(far.clone()),
                threads: Threads::Pool(Arc::clone(&pool)),
                ..Default::default()
            };
            symbolic_factorize_with_method(&m, &params, method.clone())
                .unwrap_or_else(|e| panic!("{method:?}/{pre:?}: {e:?}"));
        }
    }
    let counts = census::take();
    assert_eq!(
        counts.unscoped, 0,
        "polls from a thread with no scope: {counts:?}"
    );
    assert!(counts.scoped > 0, "the pipeline never polled: {counts:?}");
}
