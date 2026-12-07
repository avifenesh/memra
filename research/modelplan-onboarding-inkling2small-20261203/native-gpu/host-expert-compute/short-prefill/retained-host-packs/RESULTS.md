# Reusing packed host experts during four-user decode

The development CPU replayed 63 native four-user grants in synchronous and staggered request order. The median of four uninstrumented rounds gives CPU preparation per late grant below. Each grant produces four tokens. Every logical expert had independent physical source storage and its actual nine-field layout from the fixed Mel checkpoint. Signed bytes from 95 physical experts supplied same-size payloads for the other IDs. The independent histories exercised 1,793 and 2,055 different expert IDs across 22.35 and 25.56 GB of source storage. [Route export](make_routes.py) · [CPU harness](bench_packs.py)

| Host preparation path | Synchronous | Staggered |
|---|---:|---:|
| Current grouped packing | 31.81 ms | 26.64 ms |
| Dynamic 8 GiB cache | 40.74 ms | 24.49 ms |
| Preallocated 8 GiB cache, one dispatch per admitted expert | 24.64 ms | 17.73 ms |
| Preallocated 8 GiB cache, one dispatch for all destinations in a group | 24.21 ms | 17.61 ms |

The preallocated cache with grouped dispatch saved a median 7.60 and 9.07 ms against current packing within paired orderings. It improved all eight pairs. It reused 238 and 285 MB per late grant and reproduced every byte on the two qualification passes. The dynamic cache incurred about 54,921 and 22,663 minor faults per late grant. The preallocated cache incurred a median of zero. Initial preallocation and touching cost 2.63–2.81 s for the grouped-dispatch arm. This cost is paid once per arena lifetime. The measurement uses ordinary development-host memory. [Balanced timings](paired-scatter/summary.json) · [Synchronous](paired-scatter/synchronous.json) · [Staggered](paired-scatter/staggered.json)

The cache gives 568 slots to the three-bit expert size and 111 to the four-bit size based on checkpoint geometry. The two arenas occupy 8,582,451,200 bytes including page rounding. Admission occurs on an expert's second visit. A class evicts its least recently used expert. The grouped CPU writer divides the aggregate payload into cache-line-aligned worker ranges and publishes stores before the join. Raw byte comparisons included both cache hits and overwritten slots. [Cache](arena.py) · [Native writer](scatter/scatter.rs) · [CPU tests](scatter/tests.log)

An earlier comparison with fresh mappings measured both 8 GiB and 16 GiB. The first synchronous control and the first 16 GiB run incurred tens of thousands of major faults. The complete records preserve those outliers. The later matched comparison above directly measured the preallocated cache alongside both controls. [Initial experiment](baseline/summary.json) · [Raw synchronous rounds](baseline/synchronous.json)
