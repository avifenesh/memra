# Pinned host arena capacity and expert DMA retirement

Sponsored RTX job `94aa5423` tests a small control and the two CPU-qualified host arena sizes, 568 three-bit slots and 111 four-bit slots. Each run fills the first, middle and last slots of each class, issues repeated asynchronous H2D copies from a cache hit, records the latest stream event, and waits before overwriting that slot. It verifies 12 complete device-to-host outputs against eight signed physical checkpoint experts. It records allocation, first touch, observed pending evictions and wait times. [Probe](probe.cpp) · [Job](job.json)

The host code compiled and linked against CUDA 13.1 on Linux. The guest verified the package and both weight banks. The standalone probe runs under the same exclusive GPU lock as the serving trials. Co-resident model capacity and serving speed require measurement with the model loaded. [Build](cpu-build.json) · [Deployment](deployment.json)
