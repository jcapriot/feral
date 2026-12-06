//! Nested dissection runs on rayon. These tests pin the contract that the
//! permutation depends only on the graph, the options and the seed, never
//! on the thread count or scheduling (rayon-nd design, goal 2).

use feral_metis::{
    metis_order, metis_order_full, metis_order_interruptible, CscPattern, Interrupt, MetisOptions,
    OrderingError,
};
use rayon::prelude::*;
use std::time::Instant;

/// Full symmetric, off-diagonal pattern from undirected edges.
fn from_edges(n: usize, edges: &[(usize, usize)]) -> (usize, Vec<i32>, Vec<i32>) {
    let mut cols: Vec<Vec<i32>> = vec![Vec::new(); n];
    for &(i, j) in edges {
        if i != j {
            cols[i].push(j as i32);
            cols[j].push(i as i32);
        }
    }
    let mut cp = vec![0i32];
    let mut ri = Vec::new();
    for c in &mut cols {
        c.sort_unstable();
        c.dedup();
        ri.extend_from_slice(c);
        cp.push(ri.len() as i32);
    }
    (n, cp, ri)
}

fn grid2(k: usize) -> (usize, Vec<i32>, Vec<i32>) {
    let mut e = Vec::new();
    for v in 0..k * k {
        if v % k + 1 < k {
            e.push((v, v + 1));
        }
        if v + k < k * k {
            e.push((v, v + k));
        }
    }
    from_edges(k * k, &e)
}

/// 7-point 3D grid. With `drop_every = Some(m)`, every m-th vertex loses
/// all its edges, which leaves many components deep in the recursion.
fn grid3(k: usize, drop_every: Option<usize>) -> (usize, Vec<i32>, Vec<i32>) {
    let n = k * k * k;
    let id = |x: usize, y: usize, z: usize| x + k * (y + k * z);
    let keep = |v: usize| drop_every.is_none_or(|m| v % m != 0);
    let mut e = Vec::new();
    for v in 0..n {
        let (x, y, z) = (v % k, (v / k) % k, v / (k * k));
        for u in [
            (x + 1 < k).then(|| id(x + 1, y, z)),
            (y + 1 < k).then(|| id(x, y + 1, z)),
            (z + 1 < k).then(|| id(x, y, z + 1)),
        ]
        .into_iter()
        .flatten()
        {
            if keep(v) && keep(u) {
                e.push((v, u));
            }
        }
    }
    from_edges(n, &e)
}

fn pool(t: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(t)
        .build()
        .unwrap()
}

fn order_in(t: usize, g: &(usize, Vec<i32>, Vec<i32>), opts: &MetisOptions) -> Vec<i32> {
    let pat = CscPattern::new(g.0, &g.1, &g.2).unwrap();
    pool(t).install(|| metis_order_full(&pat, opts).unwrap().0)
}

fn fnv(p: &[i32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in p.iter().flat_map(|v| v.to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn assert_permutation(p: &[i32], n: usize) {
    let mut seen = vec![false; n];
    assert_eq!(p.len(), n);
    for &v in p {
        assert!(
            !std::mem::replace(&mut seen[v as usize], true),
            "duplicate {v}"
        );
    }
}

#[test]
fn same_perm_any_thread_count() {
    let graphs = [grid2(120), grid3(30, None), grid3(30, Some(7))];
    for nseps in [1, 3] {
        let opts = MetisOptions {
            nseps,
            ..Default::default()
        };
        for g in &graphs {
            let base = order_in(1, g, &opts);
            for t in [2, 8, 32] {
                assert_eq!(
                    order_in(t, g, &opts),
                    base,
                    "n = {}, nseps = {nseps}, {t} threads",
                    g.0
                );
            }
        }
    }
}

#[test]
fn same_perm_as_serial_path() {
    // `sep_balance = 0` reproduces the serial ordering recorded at 865270b
    // (before rayon). The `sep_balance = 2` hashes were recorded from a
    // 1-thread pool when it was the default, and the default hashes
    // (`sep_balance = 6`, `matching = 2`) when that became the default.
    let g = grid3(30, None);
    let old = |nseps| MetisOptions {
        nseps,
        sep_balance: 0,
        matching: 0,
        ..Default::default()
    };
    assert_eq!(fnv(&order_in(8, &g, &old(1))), 0x30517273e4d2eb01);
    assert_eq!(fnv(&order_in(8, &g, &old(3))), 0x76d4b37f01f75789);
    let mode2 = |nseps| MetisOptions {
        nseps,
        sep_balance: 2,
        matching: 0,
        ..Default::default()
    };
    assert_eq!(fnv(&order_in(8, &g, &mode2(1))), 0xd5b8c942927991c5);
    assert_eq!(fnv(&order_in(8, &g, &mode2(3))), 0x8cd87b0af0e52c01);
    let new = |nseps| MetisOptions {
        nseps,
        ..Default::default()
    };
    assert_eq!(fnv(&order_in(8, &g, &new(1))), 0x3b48f8edec2de23d);
    assert_eq!(fnv(&order_in(8, &g, &new(3))), 0x00edb052fe111eed);
}

#[test]
fn leaf_and_cover_options_same_perm_any_thread_count() {
    let g = grid3(30, Some(7));
    for (leaf_order, sep_cover) in [(1, 0), (0, 1), (1, 1)] {
        let opts = MetisOptions {
            leaf_order,
            sep_cover,
            ..Default::default()
        };
        let base = order_in(1, &g, &opts);
        let mut sorted = base.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..g.0 as i32).collect::<Vec<_>>());
        assert_eq!(order_in(8, &g, &opts), base, "{leaf_order} {sep_cover}");
    }
}

#[test]
fn multisection_same_perm_any_thread_count() {
    let g = grid3(30, Some(7));
    let pat = CscPattern::new(g.0, &g.1, &g.2).unwrap();
    let opts = MetisOptions {
        multisection: 1,
        leaf_order: 1,
        ..Default::default()
    };
    let (base, _, stats) = pool(1).install(|| metis_order_full(&pat, &opts).unwrap());
    assert!(stats.n_multisector_vertices > 0);
    let mut sorted = base.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..g.0 as i32).collect::<Vec<_>>());
    assert_eq!(order_in(8, &g, &opts), base);
}

#[test]
fn nested_in_pool() {
    let g = grid3(24, None);
    let pat = CscPattern::new(g.0, &g.1, &g.2).unwrap();
    let perms: Vec<Vec<i32>> = pool(8).install(|| {
        (0..4)
            .into_par_iter()
            .map(|_| metis_order(&pat).unwrap())
            .collect()
    });
    for p in &perms[1..] {
        assert_eq!(p, &perms[0]);
    }
}

#[test]
fn interrupt_at_8_threads() {
    let g = grid3(30, None);
    let pat = CscPattern::new(g.0, &g.1, &g.2).unwrap();
    let r = pool(8).install(|| {
        metis_order_interruptible(
            &pat,
            &MetisOptions::default(),
            &Interrupt::at(Instant::now()),
        )
    });
    assert!(matches!(r, Err(OrderingError::Interrupted)), "got {r:?}");
}

#[test]
fn interrupt_mid_run_at_8_threads() {
    // A 60^3 grid takes far longer than 5 ms to order, so the deadline
    // fires while rayon workers are inside the recursion.
    let g = grid3(60, None);
    let pat = CscPattern::new(g.0, &g.1, &g.2).unwrap();
    let r = pool(8).install(|| {
        let deadline = Interrupt::after(std::time::Duration::from_millis(5));
        metis_order_interruptible(&pat, &MetisOptions::default(), &deadline)
    });
    assert!(matches!(r, Err(OrderingError::Interrupted)), "got {r:?}");
}

#[test]
fn plain_calls_never_see_another_calls_deadline() {
    // Review finding: a worker blocked in a feral join can steal an
    // unrelated job (here the next item of the outer par_iter). That job
    // must not run under the blocked call's interrupt.
    let big = grid3(70, None);
    let small = grid3(28, None);
    let pb = CscPattern::new(big.0, &big.1, &big.2).unwrap();
    let ps = CscPattern::new(small.0, &small.1, &small.2).unwrap();
    let p = pool(4);
    for round in 0..10 {
        let bad: usize = p.install(|| {
            (0..24)
                .into_par_iter()
                .map(|i| {
                    if i % 3 == 0 {
                        let d = Interrupt::after(std::time::Duration::from_millis(
                            400 + 100 * (i as u64 % 5),
                        ));
                        let _ = metis_order_interruptible(&pb, &MetisOptions::default(), &d);
                        0
                    } else {
                        // Started under someone else's deadline?
                        let leaked = feral_ordering_core::interrupt::current()
                            .is_some_and(|i| !i.is_inert());
                        usize::from(leaked) + usize::from(metis_order(&ps).is_err())
                    }
                })
                .sum()
        });
        assert_eq!(
            bad, 0,
            "round {round}: {bad} uninterruptible calls returned an error"
        );
    }
}

#[test]
fn tiny_inputs_at_8_threads() {
    let complete: Vec<(usize, usize)> =
        (0..300).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
    let mut grid_plus_isolated = grid2(40);
    for _ in 0..50 {
        grid_plus_isolated.0 += 1;
        grid_plus_isolated
            .1
            .push(*grid_plus_isolated.1.last().unwrap());
    }
    let cases = [
        from_edges(0, &[]),
        from_edges(1, &[]),
        grid2(12),
        from_edges(300, &complete),
        grid_plus_isolated,
    ];
    for g in &cases {
        let p = order_in(8, g, &MetisOptions::default());
        assert_permutation(&p, g.0);
    }
}
