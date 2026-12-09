# Inkling-2-Small on RTX PRO 6000 (SM120): what the official docs say

Scope: H2D streaming of ~145 GB of experts, pinned-memory limits in a container, host page handling, graphs/L2, and SM120 kernel features. "Doc" means quoted or paraphrased from the cited page. "Inference" means my arithmetic or judgement.

## 0. Arithmetic first (inference)
- **Size of one expert.** 3 x 4608 x 2304 x 3.17/8 bytes = about 12.6 MB. All experts together: 48 x 384 x 12.6 MB = about 232 GB, which matches the 231 GB of weights. Without the 86 GB cached in VRAM, about 145 GB (135 GiB) must stream.
- **PCIe ceiling.** Gen5 x16 runs 32 GT/s x 16 lanes with 128b/130b encoding, about 63 GB/s raw per direction. PNY lists the link as "128 GB/s bidirectional" (https://www.pny.com/nvidia-rtx-pro-6000-blackwell). The Best Practices Guide's Gen3 figures are 16 GB/s theoretical and about 12 GB/s pinned, a 75% ratio (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html, section 10.1). At that ratio, expect about 47-55 GB/s pinned H2D. Measure it with nvbandwidth or bandwidthTest.
- **Sweep cost.** One pass over all uncached experts takes about 145 GB / 50 GB/s = about 3 s. The 450 s for 512 tokens is about 150x that, so the transfer path itself is broken: pageable memory, small transfers, or reloading per token or per expert. Bandwidth is not the limit.
  - Fix: prefill layer by layer. Take a large chunk of tokens, route it, and load each needed expert once per chunk.
  - With 8K-token chunks, a 256K prompt costs 32 chunks x about 3 s, roughly 100 s of transfer floor, and less with bigger chunks.
  - Overlap the transfer with compute, and order expert compute so cached experts run while uncached ones are in flight.
- **Host RAM is short.** 135 GiB uncached against 144 GiB of host RAM. Pinning all of it leaves about 9 GiB for the OS, page cache, the engine and KV staging. That is not viable. Options:
  - cache more in VRAM. KV8 at 256K is small: 8 global layers x 2 x 8 heads x 128 x 1 B = 16 KiB per token, so about 4.3 GB per 256K session, plus about 84 MB for the sliding-window layers. Two sessions need about 9 GB;
  - or stream the tail from NVMe (see section 5).

## 1. Pinned memory and how to get full H2D bandwidth
- **Pinned is required.** Doc: "Page-locked or pinned memory transfers attain the highest bandwidth between the host and the device", and async transfers "require pinned host memory" (Best Practices 10.1.1-10.1.2). With pageable memory, cudaMemcpyAsync "will revert to a synchronous behavior which will not overlap with other work" (https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html, 2.5.2.3).
- **cudaHostRegister vs cudaMallocHost.** cudaHostRegister page-locks an existing range and puts it in the same tracking as cudaHostAlloc, so copies from it take the fast path (https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html). Apply: mmap or allocate one large arena (ideally huge pages, section 4), read the weights in, then register it once with cudaHostRegisterPortable | cudaHostRegisterReadOnly. ReadOnly needs cudaDevAttrHostRegisterReadOnlySupported.
- **Do not register many small ranges.** Register big arenas once at startup and never per step. Registration is expensive, and a page-locked allocation acts as an implicit synchronization between streams (https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-host-programming.html).
- **Write-combined memory.** cudaHostAllocWriteCombined "can be transferred across the PCI Express bus more quickly on some system configurations, but cannot be read efficiently by most CPUs" (Runtime API). It suits weights that the CPU writes once and only the GPU reads. A/B test it against plain pinned memory. Never let the CPU read from a WC buffer, for example for checksums or dequantization.
- **Transfer size.** Doc: "batching many small transfers into one larger transfer performs significantly better" (Best Practices 10.1).
  - Lay out experts contiguously per layer, with gate, up and down for one expert in one blob, so each expert is a single copy of about 12.6 MB. That is far into the bandwidth plateau.
  - Better still, pack the experts that each layer misses into one batch call.
- **cudaMemcpyBatchAsync / cuMemcpyBatchAsync** (CUDA 12.8+). It amortizes "transfer setup overheads". Doc: each copy needs a cudaMemcpyAttributes with srcAccessOrder, otherwise the call returns cudaErrorInvalidValue (https://nvidia.github.io/cuda-python/cuda-bindings/latest/module/runtime.html).
  - The Programming Guide says cudaMemcpyFlagPreferOverlapWithCompute "is currently only supported on Tegra platforms". On this dGPU, expect copy engines (CEs) by default, not SM copies.
  - Caveat: an RMM issue reports that the batch path silently drops copies under CUDA-13 graph capture (https://github.com/rapidsai/rmm/issues/2518). Do not capture it in graphs without a correctness check.
- **Copy engines.** Read cudaDeviceProp::asyncEngineCount. Overlap needs non-default streams, and "it is not possible to overlap a blocking transfer with an asynchronous transfer" (Best Practices 10.1.2).
  - Apply: use one or two dedicated H2D streams with events per layer. Run the compute stream on a separate stream. Use double or triple VRAM landing buffers per layer.
  - A single H2D stream usually saturates the link. A second stream helps only if per-copy gaps show up in an Nsight Systems trace.
- **Zero-copy.** Mapped pinned memory "should be read or written only once" because it is not cached on the GPU (Best Practices 10.1.3). One option for a rarely hit cold expert is to run its GEMV directly over PCIe instead of copying it. Decode on one token reads the weights once, so this avoids staging. Test it against a copy.

## 2. HMM / cudaMallocManaged with access counters
- **Requirements.** HMM needs Linux 6.1.24+, 6.2.11+ or 6.3+, compute capability 7.5+, driver 535+, and the open kernel modules. Access counters work for system-allocated memory from CUDA 12.4, enabled with cudaMemAdviseSetAccessedBy (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html).
- **Fault cost.** Doc: on software-coherent systems, a fault migration "can be an expensive operation", proportional to page size. The guide says to use hints only if they help.
- **Verdict (inference).** Do not use HMM or UVM as the streaming mechanism. Fault-driven migration is far below explicit 12 MB copies, and you already know which experts the router picked before the GEMM. Keep explicit staging.
- **GDS.** GDS P2P mode does not support migratable cudaMallocManaged memory (https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html).

## 3. Container memory limits for pinned memory
- **RLIMIT_MEMLOCK** limits mlock, mlockall and MAP_LOCKED. Since 2.6.9, privileged processes have no limit (https://man7.org/linux/man-pages/man2/getrlimit.2.html). In the container, set `--ulimit memlock=-1` or grant CAP_IPC_LOCK.
  - The NVIDIA driver pins through its own get_user_pages path, not mlock. In practice, a low memlock limit matters most for mlock and for GDS/RDMA paths. Check `ulimit -l` in instabox anyway.
- **cgroup v2.** memory.current counts page cache, anonymous memory, kernel memory and sockets. `file` includes "tmpfs and shared memory", and `shmem` covers tmpfs and shm (https://docs.kernel.org/admin-guide/cgroup-v2.html).
  - Pinned or locked pages are still charged. The controller "will not attempt to reclaim pages on the unevictable list", and too many unevictable pages in a cgroup cause problems (https://docs.kernel.org/mm/unevictable-lru.html).
  - Consequence: with about 135 GiB pinned under the cgroup's memory.max, any page-cache growth while reading the files can trigger the cgroup OOM killer. It cannot reclaim the pinned set.
  - Read the weights with O_DIRECT, or drop cache (POSIX_FADV_DONTNEED) after loading. Check memory.max and memory.stat (unevictable, file, shmem) inside the box.
- **Weights staged in /dev/shm or tmpfs** are charged as shmem to the cgroup that first touched them, and they stay charged (cgroup-v2 doc). Registering them with CUDA does not double the memory, but they then count against the same memory.max.
- **Hugetlb accounting.** Hugetlb pages are tracked by memcg only with the `memory_hugetlb_accounting` mount option. Otherwise they "will not be tracked by the memory controller" (cgroup-v2 doc). Hugetlb pages are reserved outside the normal LRU, which makes them a cleaner way to hold a large pinned arena.
- **ZONE_MOVABLE.** Long-term-pinned pages "cannot reside on ZONE_MOVABLE" and must be migrated off it. Pinning "can fail even if there is plenty of free memory in ZONE_MOVABLE" (https://docs.kernel.org/admin-guide/mm/memory-hotplug.html). Pin early, before memory fragments.

## 4. THP / hugetlbfs for the host arena
- **THP.** Use madvise(MADV_HUGEPAGE) on the arena. With defrag=madvise, the default, those regions direct-reclaim to get huge pages (https://docs.kernel.org/admin-guide/mm/transhuge.html). tmpfs follows shmem_enabled or the `huge=` mount option.
- **Hugetlbfs.** Boot-time `hugepagesz=1G hugepages=N` is "the most reliable method" (https://docs.kernel.org/admin-guide/mm/hugetlbpage.html). MAP_HUGETLB needs no mount. In a container this needs host cooperation, so check whether instabox exposes it.
- **Why bother (inference).** 2M or 1G pages make cudaHostRegister faster, give the driver fewer and larger DMA segments, and lower TLB and IOMMU pressure. For large copies, peak H2D gains are usually small. Registration time and stability at about 135 GiB are the main benefits.
- **Folio pinning.** Large folios keep a pincount in the folio (https://docs.kernel.org/core-api/pin_user_pages.html).

## 5. Page cache vs O_DIRECT, and GDS
- **O_DIRECT rules.** Avoid "mixing O_DIRECT and normal I/O to the same file". Alignment varies by filesystem and can "fall back to buffered I/O". Query it with statx STATX_DIOALIGN (Linux 6.1+) (https://man7.org/linux/man-pages/man2/open.2.html).
  - Apply: load the pinned arena with O_DIRECT reads of 1-16 MB, aligned, using io_uring with queue depth 8-32. This keeps the page cache from doubling memory against memory.max.
- **Disk tier.** If part of the model streams from NVMe per step, use O_DIRECT into a pinned bounce ring, then H2D. One Gen4/Gen5 NVMe gives about 7-14 GB/s, so the disk tier is 4-8x slower than host RAM. Keep the disk-tier experts to the coldest ones, using router frequency statistics.
- **GDS / cuFile** "enables a direct DMA data path between GPU memory and storage, thus avoiding a bounce buffer through the CPU" (https://docs.nvidia.com/gpudirect-storage/design-guide/index.html). It suits "coarse-grained streaming transfers" (overview guide).
  - Settings from the best-practices guide (https://docs.nvidia.com/gpudirect-storage/best-practices-guide/software-settings.html):
    - max_direct_io_size_kb as a multiple of 64K, up to 16 MB;
    - IOMMU on routes traffic through the CPU root ports;
    - "disable ACS";
    - NVMe and GPU under one PCIe switch.
  - In a VM or container (instabox), IOMMU, ACS and nvidia-fs are probably out of your control. GDS would then run in compatibility mode with bounce buffers and give nothing over your own O_DIRECT + pinned ring. Check `gdscheck -p` before investing.

## 6. CUDA graphs with memcpy nodes
- **Memcpy nodes.** Node parameters can be updated with cudaGraphExecMemcpyNodeSetParams. Only 1D copies can change, and changing the memory type or kind is not supported. The per-type add APIs are being replaced by cudaGraphAddNode (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html). Copies inside conditional bodies may touch only device memory or pinned, device-mapped host memory.
- **Apply (inference).** Graph the decode step: compute kernels plus a fixed set of copy-node slots per layer. Patch their src pointers each step from the router output, or use a device-side gather kernel over mapped memory. Routing is data-dependent, so the alternative is an un-graphed copy stream feeding graphed compute through events.

## 7. L2 persistence on SM120
- **API.** cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize), up to persistingL2CacheMaxSize. Apply an accessPolicyWindow with hitRatio, hitProp and missProp per stream or per graph kernel node, then reset with cudaCtxResetPersistingL2Cache. It is disabled under MIG and fixed at startup under MPS (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html). The Blackwell guide says L2 persistence control exists on Blackwell.
- **L2 size.** It is not stated for 12.0 in the docs; TechPowerUp lists 128 MB. Query l2CacheSize and accessPolicyMaxWindowSize at runtime.
- **Use.** Candidates are small hot data: router and shared weights, attention weights of the current layer, or the 1024-token sliding KV. Streamed experts are read once, so mark them Streaming.

## 8. SM120 specifics
- **Limits from the Blackwell Tuning Guide** (https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html):
  - 128 KB shared memory per SM;
  - 99 KB max per block;
  - 48 warps per SM (10.0 has 64);
  - 32 blocks per SM;
  - portable cluster size 8.
  - Carveout options are 0/8/16/32/64/100 KB (https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). Size MoE GEMM tiles and multi-stage pipelines for 99 KB, not the 227 KB used on 10.0.
- **Compile targets.** Use `sm_120a` for arch-specific instructions, or `compute_120f` for the 12.0/12.1 family (compute-capabilities page).
- **Tensor cores.** CUTLASS's Blackwell docs list SM120 MMA as warp-level `mma.sync.aligned` with:
  - kind::f8f6f4;
  - kind::mxf8f6f4.block_scale;
  - kind::mxf4.block_scale;
  - kind::mxf4nvf4.block_scale.scale_vec::[2X|4X].

  SM100 uses tcgen05.mma. Further SM120 limits from the same page (https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/blackwell_functionality.md):
  - only TN layout;
  - cluster shape fixed at 1x1x1 ("no multicast");
  - tiles up to 128x128x128 for FP8/6/4, and up to 256x128 or 128x128x256 for FP4.
- **Not verified.** These points come from my knowledge, not the fetched pages:
  - tcgen05, TMEM and 2-SM MMA are sm_100a/101a/103a-only (PTX ISA "Target ISA notes");
  - wgmma is sm_90a only;
  - SM120 does have TMA (cp.async.bulk.tensor), but without cluster multicast.

  Check them in the PTX ISA PDF (https://docs.nvidia.com/cuda/parallel-thread-execution/).
- **Kernels on SM120 (inference).**
  - EXL3 decode-time dequant feeds mma.sync m16n8k16 BF16/FP16, or FP8 e4m3 m16n8k32.
  - For attention with an 8-bit KV, mma.sync FP8 Q·K works on SM120.
  - The card is listed at 2 PFLOPS FP8 and 4 PFLOPS FP4 (https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/, likely with sparsity). Prefill compute is therefore not the limit; PCIe is.

## Priority actions
1. Switch prefill to layer-major chunking, loading each expert once per chunk. This is the 150x item.
2. Use one registered huge-page arena, packed 12.6 MB expert blobs, and batch copies on a dedicated stream with landing buffers rotated by event.
3. Check memlock, memory.max and unevictable in instabox. Load with O_DIRECT. Pin no more than RAM minus about 12-16 GiB.
4. Use the about 9 GB of KV headroom to grow the VRAM expert cache, keeping the hottest experts by router statistics.
5. Measure H2D with nvbandwidth. Check asyncEngineCount and gdscheck.
