//! A reusable CPU coordinator for a model route. CUDA submissions stay on the caller.
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::sync::{OnceLock, mpsc};

#[derive(Default)]
pub(super) struct HostWorker(OnceLock<Result<ThreadPool, String>>);

impl HostWorker {
    pub(super) fn run<T: Send, R>(
        &self,
        compute: impl FnOnce() -> T + Send,
        submit: impl FnOnce(mpsc::Receiver<T>) -> R,
    ) -> Result<R, String> {
        let pool = self
            .0
            .get_or_init(|| {
                ThreadPoolBuilder::new()
                    .num_threads(1)
                    .thread_name(|_| "memra-host-experts".into())
                    .build()
                    .map_err(|e| format!("starting host expert worker: {e}"))
            })
            .as_ref()
            .map_err(Clone::clone)?;
        Ok(pool.in_place_scope(|scope| {
            let (tx, rx) = mpsc::channel();
            scope.spawn(move |_| {
                // A failed GPU submission can drop its receiver. The scope still joins
                // the borrowed host work before the checkpoint or request can be released.
                let _ = tx.send(compute());
            });
            submit(rx)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::HostWorker;
    use std::{cell::Cell, sync::mpsc, thread};

    #[test]
    fn reuses_worker_keeps_submission_on_caller_and_joins_on_error() {
        let worker = HostWorker::default();
        let caller = thread::current().id();
        let id = worker
            .run(|| thread::current().id(), |rx| rx.recv().unwrap())
            .unwrap();
        assert_ne!(id, caller);
        let value = String::from("borrowed expert");
        let mark = Cell::new(false);
        let again = worker
            .run(
                || (thread::current().id(), value.as_str()),
                |rx| {
                    assert_eq!(thread::current().id(), caller);
                    mark.set(true);
                    rx.recv().unwrap()
                },
            )
            .unwrap();
        assert!(mark.get());
        assert_eq!(again, (id, "borrowed expert"));
        let (release, start) = mpsc::channel();
        let completed = std::sync::atomic::AtomicBool::new(false);
        let done = &completed;
        let failed = worker
            .run(
                move || {
                    start.recv().unwrap();
                    done.store(true, std::sync::atomic::Ordering::Release);
                },
                |rx| {
                    drop(rx);
                    release.send(()).unwrap();
                    Err::<(), _>("submission failed")
                },
            )
            .unwrap();
        assert_eq!(failed, Err("submission failed"));
        assert!(completed.load(std::sync::atomic::Ordering::Acquire));
    }
}
