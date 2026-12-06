/// The caller supplies the same immutable mmap spans, pinned Rayon pool and
/// exclusive destination used by the original gather() benchmark bridge.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gather_block256(
    pool: *const ThreadPool,
    spans: *const Span,
    count: usize,
    dst: *mut u8,
    capacity: usize,
) -> bool {
    let spans = unsafe { slice::from_raw_parts(spans, count) };
    let sources: Vec<_> = spans.iter().map(|s| unsafe { slice::from_raw_parts(s.start, s.length) }).collect();
    let destination = unsafe { slice::from_raw_parts_mut(dst, capacity) };
    native_copy::gather_bytes::<true>(unsafe { &*pool }, destination, &sources).is_ok()
}
