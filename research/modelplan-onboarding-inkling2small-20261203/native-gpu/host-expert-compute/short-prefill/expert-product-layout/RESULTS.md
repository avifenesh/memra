# Packed expert matrix products on the RTX

On three measured four-user decode steps, the expert matrix products alone occupied 20.82–21.41 ms. The first 40 layers use three-bit trellises. They account for 17.98–18.51 ms, about 86% of the product time. The last eight layers use four bits and account for 2.84–2.98 ms. The attribution covers all 243–273 gate, up and down product launches per step. [Per-precision attribution](qualification.json) · [Original per-layer trace](../c4-q8-expert-products/product-costs.json)

Memra’s native product assigns a block to 16 output channels. Neighboring input tiles for that output block start 13,824 or 27,648 bytes apart at three bits and 18,432 or 36,864 at four bits, depending on projection direction. The new CUDA operator keeps each tile’s encoded weights and arithmetic order intact and tests three changes against the native selected-product kernel.

| Arm | Trellis layout | CUDA dispatch |
|---|---|---|
| Native | Original checkpoint order | Original selected-product kernel |
| Fixed precision | Original checkpoint order | Layer precision and warp layout known at compile time |
| Output-major | Consecutive input tiles for one output tile | Fixed precision |
| Groups of eight output tiles | Consecutive input tiles for eight neighboring output tiles | Fixed precision |

The Linux CUDA compiler reports 48 registers and 6,144 bytes of static shared memory for the native selected product. The fixed three-bit products use 40 registers and 512 shared bytes. The fixed four-bit products use 37 registers and 512 shared bytes. All seven entries have zero stack or spill bytes. The same native accumulation, warp reduction and final FP32 addition order are compiled in every arm. [Native source transformation](layout.py) · [CUDA operator](probe.cu) · [Compiler receipt](build.log)

On the development CPU, 24 real gate, up and down matrices passed a byte-exact independent transpose and inverse at both group sizes. Median repacking bandwidth across matrices was 19.0 GB/s for output-major and 23.9 GB/s for groups of eight, using a preallocated destination and NumPy. A 3.98 MB three-bit matrix would take about 0.17–0.21 ms at those rates. If a layout wins, the first deployment candidate is a resident expert packed once at load. On-demand CPU repacking needs independent timing on the full request path. [Real fields and per-matrix timings](cpu-layout.json)

Sponsored job `9c53e265` compares all four arms over two precisions, three matrix roles, one/four/eight routed pairs and two cache conditions. Each paired cycle checks every FP32 product against the native kernel. The runner compares the actual C++ packing against 48 independent whole-matrix digests. Cold trials read a separate array three times the device L2 size before each measured launch. Warm trials prime the selected kernel. Sixteen balanced cycles per case hold back the last eight for validation. The four- and eight-pair cases visit four distinct experts. The benchmark isolates device product cost with deterministic rotated inputs. Real serving and cold expert transfers require separate measurements. [Runner](run.py) · [Sponsored package verification](deployment.json)
