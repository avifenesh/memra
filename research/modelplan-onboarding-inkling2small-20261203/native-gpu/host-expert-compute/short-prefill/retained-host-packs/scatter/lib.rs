//! CPU qualification for copying selected checkpoint runs to separate host allocations.
use rayon_core::ThreadPool;
use std::{
    ffi::{CStr, c_char},
    slice,
};

#[allow(dead_code)]
mod copy {
    include!(env!("MEMRA_WAVE_COPY"));
    include!("scatter.rs");
}
mod workers {
    include!(env!("MEMRA_WAVE_POOL"));
}

#[repr(C)]
pub struct Span {
    data: *const u8,
    len: usize,
}

#[repr(C)]
pub struct Job {
    dest: *mut u8,
    len: usize,
    spans: *const Span,
    count: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn make_team(cpus: *const c_char) -> *mut ThreadPool {
    let spec = unsafe { CStr::from_ptr(cpus) }.to_str().unwrap();
    Box::into_raw(Box::new(workers::new_pool(Some(spec)).unwrap()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn drop_team(pool: *mut ThreadPool) {
    drop(unsafe { Box::from_raw(pool) });
}

/// The caller owns every source and disjoint destination through the scoped join.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn scatter(pool: *const ThreadPool, jobs: *const Job, count: usize) -> bool {
    let jobs = unsafe { slice::from_raw_parts(jobs, count) };
    let mut rows = Vec::with_capacity(count);
    for job in jobs {
        let dest = unsafe { slice::from_raw_parts_mut(job.dest, job.len) };
        let spans = unsafe { slice::from_raw_parts(job.spans, job.count) };
        let sources = spans
            .iter()
            .map(|span| unsafe { slice::from_raw_parts(span.data, span.len) })
            .collect();
        rows.push((dest, sources));
    }
    copy::gather_destinations(unsafe { &*pool }, &mut rows).is_ok()
}

#[cfg(test)]
mod tests {
    use super::copy;
    use rayon_core::ThreadPoolBuilder;

    #[test]
    fn scattered_outputs_preserve_boundaries_and_fail_before_writing() {
        for workers in [1, 4] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let input: Vec<_> = (0..800_011)
                .map(|n| ((n ^ (n >> 13)) & 255) as u8)
                .collect();
            let mut a = vec![0xa5; 200_007];
            let mut b = vec![0xa5; 550_017];
            let mut c = [0xa5; 3];
            let mut bad = [
                (&mut a[1..200_006], vec![&input[..200_005]]),
                (&mut b[7..550_010], vec![&input[..19]]),
            ];
            assert!(copy::gather_destinations(&pool, &mut bad).is_err());
            assert!(a.iter().chain(&b).all(|&x| x == 0xa5));
            let mut rows = [
                (&mut a[1..200_006], vec![&input[..3], &input[3..200_005]]),
                (
                    &mut b[7..550_010],
                    vec![&input[200_005..200_007], &input[200_007..750_008]],
                ),
                (&mut c[1..2], vec![&input[799_999..800_000]]),
            ];
            copy::gather_destinations(&pool, &mut rows).unwrap();
            assert_eq!(&a[1..200_006], &input[..200_005]);
            assert_eq!(&b[7..550_010], &input[200_005..750_008]);
            assert_eq!(c, [0xa5, input[799_999], 0xa5]);
            assert_eq!((a[0], a[200_006]), (0xa5, 0xa5));
            assert!(b[..7].iter().chain(&b[550_010..]).all(|&x| x == 0xa5));
        }
    }
}
