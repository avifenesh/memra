//! Explicit fences for two disjoint ranges of the shared cold-expert slab. Descriptor
//! uploads, all consumer kernels and final reductions remain ordered on the compute stream.
use cudarc::driver::{CudaEvent, CudaStream, DriverError, PinnedHostSlice};
use std::cell::{RefCell, RefMut};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Single,
    SerialBanks,
    OverlapBanks,
    FirstFour,
    SerialBatch,
    OverlapBatch,
    OverlapGather,
    GatherDeferredRetained,
    GatherPinnedRetained,
    GatherResidentFirst,
    GatherGroupedRetained,
    GatherGroupedResidentFirst,
    GatherFile,
    GatherSpread,
    GatherBlock256,
    GatherPacket,
    GatherRegistered,
    GatherRegisteredBatch,
}

impl Mode {
    pub(super) fn parse(name: Option<&str>) -> Result<Self, String> {
        match name.unwrap_or("single") {
            "single" => Ok(Self::Single),
            "serial_banks" => Ok(Self::SerialBanks),
            "overlap_banks" => Ok(Self::OverlapBanks),
            "first_four" => Ok(Self::FirstFour),
            "serial_batch" => Ok(Self::SerialBatch),
            "overlap_batch" => Ok(Self::OverlapBatch),
            "overlap_gather" if cfg!(feature = "inkling-host-experts") => Ok(Self::OverlapGather),
            "overlap_gather_deferred_retained" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherDeferredRetained)
            }
            "overlap_gather_pinned_retained" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherPinnedRetained)
            }
            "overlap_gather_resident_first" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherResidentFirst)
            }
            "overlap_gather_grouped_retained" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherGroupedRetained)
            }
            "overlap_gather_grouped_resident_first" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherGroupedResidentFirst)
            }
            "overlap_gather_file" if cfg!(all(unix, feature = "inkling-host-experts")) => {
                Ok(Self::GatherFile)
            }
            "overlap_gather_spread" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherSpread)
            }
            "overlap_gather_block256" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherBlock256)
            }
            "overlap_gather_packet" if cfg!(feature = "inkling-host-experts") => {
                Ok(Self::GatherPacket)
            }
            "overlap_gather_registered"
                if cfg!(all(target_os = "linux", feature = "inkling-host-experts")) =>
            {
                Ok(Self::GatherRegistered)
            }
            "overlap_gather_registered_batch"
                if cfg!(all(target_os = "linux", feature = "inkling-host-experts")) =>
            {
                Ok(Self::GatherRegisteredBatch)
            }
            _ => Err("unknown expert_wave_transfer mode".into()),
        }
    }

    pub(super) fn overlaps(self) -> bool {
        matches!(
            self,
            Self::OverlapBanks
                | Self::FirstFour
                | Self::OverlapBatch
                | Self::OverlapGather
                | Self::GatherDeferredRetained
                | Self::GatherPinnedRetained
                | Self::GatherResidentFirst
                | Self::GatherGroupedRetained
                | Self::GatherGroupedResidentFirst
                | Self::GatherFile
                | Self::GatherSpread
                | Self::GatherBlock256
                | Self::GatherPacket
                | Self::GatherRegistered
                | Self::GatherRegisteredBatch
        )
    }

    pub(super) fn batches(self) -> bool {
        matches!(self, Self::SerialBatch | Self::OverlapBatch)
    }

    pub(super) fn resident_first(self) -> bool {
        matches!(
            self,
            Self::GatherResidentFirst | Self::GatherGroupedResidentFirst
        )
    }

    #[cfg(feature = "inkling-host-experts")]
    pub(super) fn group_retained(self, pageable: bool) -> bool {
        !pageable
            && matches!(
                self,
                Self::GatherGroupedRetained | Self::GatherGroupedResidentFirst
            )
    }

    #[cfg(feature = "inkling-host-experts")]
    pub(super) fn registered(self) -> bool {
        matches!(self, Self::GatherRegistered | Self::GatherRegisteredBatch)
    }
}

#[cfg(all(test, feature = "inkling-host-experts"))]
mod mode_tests {
    use super::Mode;

    #[test]
    fn grouped_resident_first_preserves_pageable_split_and_grouped_banked_fills() {
        for (name, grouped, resident) in [
            ("overlap_gather_pinned_retained", false, false),
            ("overlap_gather_grouped_retained", true, false),
            ("overlap_gather_resident_first", false, true),
            ("overlap_gather_grouped_resident_first", true, true),
        ] {
            let mode = Mode::parse(Some(name)).unwrap();
            assert!(mode.overlaps());
            assert_eq!(mode.group_retained(false), grouped);
            assert!(!mode.group_retained(true));
            assert_eq!(mode.resident_first(), resident);
        }
    }
}

pub(super) struct Streams {
    pub(super) upload: Arc<CudaStream>,
    route_reads: RefCell<Option<[PinnedHostSlice<u32>; 2]>>,
    #[cfg(feature = "inkling-host-experts")]
    pub(super) gather: std::cell::RefCell<Option<super::wave_gather::Gather>>,
    ready: CudaEvent,
    consumed: [CudaEvent; 2],
}

impl Streams {
    pub(super) fn new(compute: &CudaStream) -> Result<Self, DriverError> {
        let context = compute.context();
        Ok(Self {
            upload: context.new_stream()?,
            route_reads: RefCell::new(None),
            #[cfg(feature = "inkling-host-experts")]
            gather: std::cell::RefCell::new(None),
            ready: context.new_event(None)?,
            consumed: [context.new_event(None)?, context.new_event(None)?],
        })
    }

    pub(super) fn quartet_reads(
        &self,
        count: usize,
    ) -> Result<RefMut<'_, [PinnedHostSlice<u32>; 2]>, DriverError> {
        let mut state = self.route_reads.borrow_mut();
        if state.as_ref().is_none_or(|r| r[0].len() != count) {
            let allocate = || -> Result<PinnedHostSlice<u32>, DriverError> {
                // Initialize every word before exposing this allocation through the typed slice API.
                let mut memory = unsafe { self.upload.context().alloc_pinned::<u32>(count)? };
                unsafe { memory.as_mut_ptr()?.write_bytes(0, count) };
                Ok(memory)
            };
            *state = Some([allocate()?, allocate()?]);
        }
        Ok(RefMut::map(state, |r| {
            r.as_mut().expect("allocated quartet readbacks")
        }))
    }

    // Prior layers and ordinary decode may use the entire shared slab on compute.
    pub(super) fn begin(&self, compute: &CudaStream) -> Result<(), DriverError> {
        self.ready.record(compute)?;
        self.upload.wait(&self.ready)
    }

    pub(super) fn before_copy(&self, wave: usize) -> Result<(), DriverError> {
        if wave >= self.consumed.len() {
            self.upload.wait(&self.consumed[wave % 2])?;
        }
        Ok(())
    }

    pub(super) fn before_compute(&self, compute: &CudaStream) -> Result<(), DriverError> {
        self.ready.record(&self.upload)?;
        compute.wait(&self.ready)
    }

    pub(super) fn consumed(&self, wave: usize, compute: &CudaStream) -> Result<(), DriverError> {
        self.consumed[wave % 2].record(compute)
    }
}
