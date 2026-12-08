//! Analysis runs in the `Solver`'s own pool, or serially when the solver
//! has none, and never starts rayon's global pool (issue #154). The free
//! function honors `SupernodeParams::threads` the same way.
//!
//! Kept as the only test in its own binary: the global pool is process-wide.

use feral::symbolic::supernode::SupernodeParams;
use feral::symbolic::{symbolic_factorize_with_method, OrderingMethod};
use feral::{CscMatrix, FactorStatus, Solver, Threads};
use std::sync::Arc;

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
fn analysis_never_starts_the_global_pool() {
    let m = grid(150);
    for method in [
        OrderingMethod::MetisND,
        OrderingMethod::ScotchND,
        OrderingMethod::KahipND,
    ] {
        for parallel in [true, false] {
            let mut s = Solver::new()
                .with_parallel(parallel)
                .with_ordering(method.clone());
            assert!(
                matches!(s.factor(&m, None), FactorStatus::Success),
                "{method:?} parallel={parallel}"
            );
        }
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
    );
    for threads in [Threads::Pool(pool), Threads::Serial] {
        let sp = SupernodeParams {
            threads,
            ..SupernodeParams::default()
        };
        symbolic_factorize_with_method(&m, &sp, OrderingMethod::MetisND).unwrap();
    }
    assert!(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .is_ok(),
        "the global pool was started"
    );
}
