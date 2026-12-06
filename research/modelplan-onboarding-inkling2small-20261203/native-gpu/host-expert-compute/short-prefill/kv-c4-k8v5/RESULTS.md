# Inkling 2 Small at four concurrent Layby users

The selected cache uses Q8 keys and Q5 values in global and sliding-window attention. Both it and the Q8/Q8 control use the same native binary, expert placement and pure Mel EXL3 3.17 bpw checkpoint. The four simultaneous BBEH prompts contain 241, 244, 145 and 165 tokens. Each timed request generates 64 tokens. There is one warm-up and two measured bursts per cache. The runner checks the observed peak of four HTTP clients and collects CPU and GPU-related native counters with the timings.

The configured context limits are 262144, 820, 820 and 820 tokens. The trial measures short prompts. The four same-model OpenRouter reference answers include three correct answers. The RTX run compares complete answers up to a 576-token limit and records 28 teacher-forced logit distributions against the same-build Q8/Q8 control.

The two cache planes occupy 56 bytes per group of 32 elements for K8/V5 and 68 for Q8/Q8, including their two scales. At 262144 tokens the global cache accounts for 3.50 GiB and 4.25 GiB respectively. On-demand allocation makes the actual VRAM use depend on the live context.

`rtx-trials.json` identifies both sponsored jobs and the native build. The serving and isolated attention reports are collected separately. The prior eight-client KV serving job was canceled while waiting for the GPU. Its historical inputs and completed attention measurements remain available.
