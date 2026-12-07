/// Pack independently owned experts in a single balanced CPU worker submission.
/// The columns are immutable checkpoint spans. The rows are disjoint host outputs.
pub(super) fn gather_destinations(
    pool: &rayon_core::ThreadPool,
    outputs: &mut [(&mut [u8], Vec<&[u8]>)],
) -> Result<(), String> {
    let mut total = 0usize;
    for (dst, spans) in outputs.iter() {
        let len = spans
            .iter()
            .try_fold(0usize, |sum, span| sum.checked_add(span.len()));
        if dst.is_empty() || Some(dst.len()) != len {
            return Err("each output must cover exactly one packed expert".into());
        }
        total = total
            .checked_add(dst.len())
            .ok_or("expert byte count overflow")?;
    }
    if total == 0 {
        return Ok(());
    }
    let workers = pool.current_num_threads();
    let chunk = total
        .div_ceil(workers)
        .checked_next_multiple_of(64)
        .ok_or("worker chunk overflow")?;
    let mut work: Vec<Vec<(&mut [u8], &[u8])>> = (0..workers).map(|_| Vec::new()).collect();
    let mut offset = 0;
    for (dst, source) in outputs {
        let mut free = &mut **dst;
        for span in source {
            let mut bytes = *span;
            while !bytes.is_empty() {
                let count = bytes.len().min(chunk - offset % chunk);
                let (out, next_out) = free.split_at_mut(count);
                let (input, next_in) = bytes.split_at(count);
                work[offset / chunk].push((out, input));
                offset += count;
                free = next_out;
                bytes = next_in;
            }
        }
    }
    pool.in_place_scope(|scope| {
        for pieces in work.into_iter().filter(|v| !v.is_empty()) {
            scope.spawn(move |_| {
                for (out, input) in pieces {
                    copy_bytes::<false>(out, input);
                }
                publish_stores();
            });
        }
    });
    Ok(())
}
