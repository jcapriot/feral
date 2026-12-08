//! Which rayon pool an ordering runs in.
//!
//! The nested-dissection crates fan subproblems out on rayon. By default
//! that is whatever pool the caller is running in, which is rayon's global
//! pool outside any `install`. A caller that owns a pool (feral's `Solver`)
//! passes it as [`Threads::Pool`], and a caller that must not touch rayon at
//! all (no pool could be built, or parallelism is switched off) passes
//! [`Threads::Serial`]. The ordering is the same in all three cases, since
//! every random choice derives from the seed and not from the schedule.

use std::sync::Arc;

use crate::interrupt::{self, Interrupt};

/// Where an ordering's parallel work runs.
#[derive(Debug, Clone, Default)]
pub enum Threads {
    /// The pool the caller is running in (rayon's global pool when the
    /// caller is outside any `install`).
    #[default]
    Current,
    /// Run inside this pool.
    Pool(Arc<rayon::ThreadPool>),
    /// Run on the calling thread and never touch rayon.
    Serial,
}

impl Threads {
    /// True for [`Threads::Serial`].
    pub fn is_serial(&self) -> bool {
        matches!(self, Threads::Serial)
    }

    /// Run `f` under this setting. For [`Threads::Pool`] that is inside the
    /// pool (directly when the calling thread is already one of its
    /// workers), with the caller's interrupt re-installed on the worker
    /// that runs `f`. Otherwise `f` runs on the calling thread.
    pub fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match self {
            Threads::Pool(pool) if pool.current_thread_index().is_none() => {
                let intr = interrupt::current().unwrap_or_default();
                // While this thread waits in `install` (as a worker of some
                // other pool) rayon can have it run jobs it steals, and those
                // must not inherit this call's interrupt.
                interrupt::scope(&Interrupt::none(), || {
                    pool.install(|| interrupt::scope(&intr, f))
                })
            }
            _ => f(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn pool(n: usize) -> Arc<rayon::ThreadPool> {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn pool_runs_on_one_of_its_workers() {
        let p = pool(2);
        let on_worker = Threads::Pool(Arc::clone(&p)).run(|| p.current_thread_index().is_some());
        assert!(on_worker);
    }

    #[test]
    fn current_and_serial_stay_on_the_calling_thread() {
        let me = std::thread::current().id();
        assert_eq!(Threads::Current.run(|| std::thread::current().id()), me);
        assert_eq!(Threads::Serial.run(|| std::thread::current().id()), me);
    }

    #[test]
    fn pool_runs_inline_when_already_on_that_pool() {
        let p = pool(2);
        let t = Threads::Pool(Arc::clone(&p));
        let (outer, inner) = p.install(|| {
            (
                std::thread::current().id(),
                t.run(|| std::thread::current().id()),
            )
        });
        assert_eq!(outer, inner);
    }

    #[test]
    fn pool_forwards_the_callers_interrupt() {
        let p = pool(2);
        let tripped = Interrupt::none().with_flag(Arc::new(AtomicBool::new(true)));
        let seen = interrupt::scope(&tripped, || {
            Threads::Pool(Arc::clone(&p)).run(interrupt::poll)
        });
        assert!(seen, "the worker must see the caller's interrupt");
    }

    #[test]
    fn pool_leaves_no_interrupt_on_its_workers() {
        let p = pool(1);
        let tripped = Interrupt::none().with_flag(Arc::new(AtomicBool::new(true)));
        interrupt::scope(&tripped, || Threads::Pool(Arc::clone(&p)).run(|| ()));
        assert!(p.install(interrupt::current).is_none());
    }
}
