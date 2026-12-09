//! A driver batch copies immutable checkpoint spans into disjoint parts of one expert bank.
use cudarc::driver::{CudaStream, sys};
use std::marker::PhantomData;

pub(super) fn available() -> bool {
    // cudarc's generated call panics on a missing driver symbol. Check on explicit opt-in.
    unsafe {
        sys::culib()
            .get::<*mut std::ffi::c_void>(b"cuMemcpyBatchAsync_v2\0")
            .is_ok()
    }
}

pub(super) struct Batch<'a> {
    base: u64,
    capacity: usize,
    end: usize,
    sources: Vec<u64>,
    targets: Vec<u64>,
    sizes: Vec<usize>,
    source_lifetime: PhantomData<&'a [u8]>,
}

impl<'a> Batch<'a> {
    pub(super) fn new(base: u64, capacity: usize, ranges: usize) -> Self {
        Self {
            base,
            capacity,
            end: 0,
            sources: Vec::with_capacity(ranges),
            targets: Vec::with_capacity(ranges),
            sizes: Vec::with_capacity(ranges),
            source_lifetime: PhantomData,
        }
    }

    pub(super) fn push(&mut self, source: &'a [u8], offset: usize) -> Result<usize, String> {
        let end = offset
            .checked_add(source.len())
            .ok_or("expert batch length overflow")?;
        if source.is_empty() || offset < self.end || end > self.capacity {
            return Err("overlapping, empty or out-of-bank expert batch copy".into());
        }
        self.base
            .checked_add(end as u64)
            .ok_or("expert batch address overflow")?;
        self.sources.push(source.as_ptr() as u64);
        self.targets.push(self.base + offset as u64);
        self.sizes.push(source.len());
        self.end = end;
        Ok(end)
    }

    pub(super) fn len(&self) -> usize {
        self.sizes.len()
    }

    /// The caller keeps the source mappings and bank alive through stream completion.
    /// `push` has already verified that no two destinations overlap.
    pub(super) unsafe fn submit(mut self, stream: &CudaStream) -> Result<(), String> {
        if self.sizes.is_empty() {
            return Err("cannot submit an empty expert copy batch".into());
        }
        let unspecified = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_INVALID,
            id: 0,
        };
        let mut attributes = sys::CUmemcpyAttributes {
            srcAccessOrder: sys::CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            srcLocHint: unspecified,
            dstLocHint: unspecified,
            flags: 0,
        };
        let mut first = 0;
        let result = unsafe {
            sys::cuMemcpyBatchAsync_v2(
                self.targets.as_mut_ptr(),
                self.sources.as_mut_ptr(),
                self.sizes.as_mut_ptr(),
                self.sizes.len(),
                &mut attributes,
                &mut first,
                1,
                stream.cu_stream(),
            )
        };
        result
            .result()
            .map_err(|e| format!("submit expert copy batch: {e:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_ranges_reconstruct_payload_and_preserve_padding() {
        let source = [3, 21, 5, 8, 13, 2, 34];
        let mut batch = Batch::new(1000, 10, 4);
        let end = batch.push(&source[4..], 0).unwrap();
        batch.push(&source[..2], end).unwrap();
        batch.push(&source[2..4], 8).unwrap();
        let mut result = [0xa5; 10];
        for i in (0..batch.len()).rev() {
            let start = (batch.targets[i] - batch.base) as usize;
            let size = batch.sizes[i];
            let bytes = unsafe { std::slice::from_raw_parts(batch.sources[i] as *const u8, size) };
            result[start..start + size].copy_from_slice(bytes);
        }
        assert_eq!(result, [13, 2, 34, 3, 21, 0xa5, 0xa5, 0xa5, 5, 8]);
    }

    #[test]
    fn rejects_partial_overlap_overflow_and_bank_overrun_before_submission() {
        let bytes = [4; 4];
        let mut batch = Batch::new(16, 8, 2);
        batch.push(&bytes, 0).unwrap();
        for (offset, source) in [
            (2, &bytes[..]),
            (5, &bytes[..]),
            (4, &bytes[..0]),
            (usize::MAX, &bytes[..]),
        ] {
            assert!(batch.push(source, offset).is_err());
        }
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.push(&bytes, 4).unwrap(), 8);
        assert!(Batch::new(u64::MAX - 1, 4, 1).push(&bytes, 0).is_err());
    }
}
