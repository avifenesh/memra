use rayon_core::ThreadPool;
use std::{ffi::{CStr, c_char}, slice};

#[allow(dead_code)]
mod copy { include!(env!("MEMRA_WAVE_COPY")); }
mod workers { include!(env!("MEMRA_WAVE_POOL")); }

#[repr(C)]
pub struct Span { start: *const u8, length: usize }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn make_team(cpus: *const c_char) -> *mut ThreadPool {
    let spec = unsafe { CStr::from_ptr(cpus) }.to_str().unwrap();
    let cpus = (!spec.is_empty()).then_some(spec);
    Box::into_raw(Box::new(workers::new_pool(cpus).unwrap()))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn drop_team(pool: *mut ThreadPool) {drop(unsafe {Box::from_raw(pool)});}
#[unsafe(no_mangle)]
pub extern "C" fn has_wide_stores() -> bool {copy::has_wide_stores()}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn gather(pool: *const ThreadPool, spans: *const Span, count: usize,
                                dst: *mut u8, length: usize, wide: bool) -> bool {
    let src: Vec<_> = unsafe {slice::from_raw_parts(spans,count)}.iter()
        .map(|span| unsafe {slice::from_raw_parts(span.start,span.length)}).collect();
    let output = unsafe {slice::from_raw_parts_mut(dst,length)};
    let team = unsafe {&*pool};
    if wide {copy::gather_wide_bytes(team,output,&src).is_ok()}
    else {copy::gather_bytes::<false>(team,output,&src).is_ok()}
}
