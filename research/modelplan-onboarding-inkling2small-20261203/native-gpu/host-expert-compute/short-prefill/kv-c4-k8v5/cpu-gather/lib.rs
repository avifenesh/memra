//! CPU-only bridge to the copy routine and pinned worker pool used in the serving binary.
use rayon_core::ThreadPool;
use std::{ffi::{CStr, c_char}, slice};

#[allow(dead_code)]
mod native_copy {
    include!(env!("MEMRA_WAVE_COPY"));
}
mod worker_pool {
    include!(env!("MEMRA_WAVE_POOL"));
}

#[repr(C)]
pub struct Span {
    start: *const u8,
    length: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn make_team(cpus: *const c_char) -> *mut ThreadPool {
    let spec = unsafe { CStr::from_ptr(cpus) }.to_str().unwrap();
    Box::into_raw(Box::new(worker_pool::new_pool(Some(spec)).unwrap()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn drop_team(pool: *mut ThreadPool) {
    drop(unsafe { Box::from_raw(pool) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gather(pool: *const ThreadPool, spans: *const Span, count: usize,
                                dst: *mut u8, capacity: usize) -> bool {
    // The Python fixture retains immutable mappings and exclusive writable destination
    // pages until the native scoped workers finish. Each input extent is bounds-checked there.
    let src: Vec<_> = unsafe { slice::from_raw_parts(spans, count) }.iter()
        .map(|span| unsafe { slice::from_raw_parts(span.start, span.length) }).collect();
    native_copy::gather_bytes::<false>(unsafe { &*pool }, unsafe { slice::from_raw_parts_mut(dst, capacity) }, &src).is_ok()
}
