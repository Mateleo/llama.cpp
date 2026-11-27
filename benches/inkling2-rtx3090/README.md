# Inkling 2 Mini CUDA performance on RTX 3090

DHH's closed branch implemented Vulkan shaders for short convolution, depth mixing, loop control, L2 clipping, and SiTU. The corresponding CUDA fusions were merged upstream. The starting point here is llama.cpp b12801, which also contains indexed-bias CUDA Flash Attention for Inkling 2. We tested the same local model and a CUDA depth-mix specialization on the RTX 3090. [DHH's Vulkan PR](https://github.com/ggml-org/llama.cpp/pull/33116) · [CUDA fusions](https://github.com/ggml-org/llama.cpp/pull/33060) · [Indexed-bias attention](https://github.com/ggml-org/llama.cpp/pull/33063)

## Server settings

- NVIDIA RTX 3090 24 GB (sm_86), 240 W power limit, driver 620.70.06, AMD Ryzen 5 2400G.
- Inkling-2-Mini-UD-IQ4_XS-mainline.gguf and mmproj-F16.gguf. All model layers on the GPU and the vision projector on CPU.
- 262,144-token context, one slot, q4_0 key and value caches, Flash Attention on, logical batch 4096. The table varies the physical microbatch.
- Send 4,096 uncached prompt tokens and generate 128 tokens at depth 0 and after 31,000 cached tokens. Clear the slot between samples. Use deterministic sampling and ignore EOS for timing. Run each condition twice.

## Effects of the newer runtime and microbatch

Throughput is in tokens per second. The table reports means of two samples. Peak GPU memory includes the desktop and was sampled every 500 ms during the timed requests.

| Build | Microbatch | Prefill at 0 | Decode at 0 | Prefill at 31K | Decode at 31K | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous local binary (reports `616633b`) | 64 | 660.2 | 66.2 | 641.3 | 61.8 | 21,760 |
| Official b12801 CUDA 13.5 | 64 | 645.9 | 66.6 | 520.7 | 56.9 | 19,713 |
| Official b12801 CUDA 13.5 | 256 | 1,019.2 | 62.1 | 758.4 | 58.6 | 19,986 |
| Official b12801 CUDA 13.5 | 512 | 1,327.3 | 65.7 | 835.1 | 51.9 | 20,718 |

Microbatch 256 is the balanced setting from the official release sweep. It improves prefill by **54%** at depth 0 and **18%** at 31K over the previous local binary. At 31K it gives up **5%** decode throughput and uses **1,774 MiB less** peak VRAM. Microbatch 512 is better for prompt-heavy workloads, with **30%** faster 31K prefill than the previous local binary and **16%** slower 31K decode.

The release comparison includes all upstream changes since the older fork and a different compiler. The desktop and CUDA compilation were active during the sweep. For example, the two old depth-0 decode samples ranged from 60.9 to 71.5 t/s. Treat small differences as noise.

## Isolating the CUDA fusions and the local kernel

All three runs below use b12801 at microbatch 256. Only the Inkling 2 fusion gate and depth-mix kernel change. The benchmark loaded two locally compiled CUDA objects into the same release process and verified that the runtime resolved both entry points to those objects. The local kernel uses an eight-row compile-time bound for stacks with at most eight rows. The generic kernel handles longer stacks. Both variants keep the same dot products, reduction order, and softmax.

| CUDA mode | Prefill at 0 | Decode at 0 | Prefill at 31K | Decode at 31K | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five Inkling 2 fusions disabled | 907.2 | 52.6 | 692.3 | 48.3 | 20,042 |
| Upstream CUDA fusions | 1,055.6 | 66.0 | 749.3 | 58.8 | 19,987 |
| Upstream fusions with the eight-row depth-mix kernel | 1,031.7 | 63.6 | 748.3 | 59.3 | 19,986 |

At 31K, the five fusions improved prefill by **8%** and decode by **22%**. Mean model time for the 4,096-token prompt and 128-token response fell from 8.55 s to 7.63 s. That change isolates this set of fusions on b12801. The previous local fork already has its own fusions.

On sm_86, the eight-row depth-mix specialization uses 62 registers per thread and 320 bytes of shared memory per block, compared with 80 registers and 576 bytes for the 16-row kernel. Three greedy completions matched the upstream fused path byte for byte. The 31K serving run gained 0.9% decode throughput and lost 0.1% prefill throughput, within the run-to-run variation for the serving workload. The specialization remains opt-in for kernel-level experiments.

## Correctness

- The CUDA backend passed all 128 targeted tests for the five fused patterns, including eight- and nine-row depth-mix stacks. All eight indexed-bias Flash Attention tests for q4_0 and q8_0 passed.
- On two 2,048-token perplexity chunks, the previous local binary scored 3.4212 and b12801 with the five fusions disabled scored 3.4340. Both fused modes scored 3.4254, within 0.13% of the previous local binary. The three unfused greedy samples diverged from the fused samples, consistent with the changed accumulation order in parts of the upstream CUDA port.
- Both the stock CUDA release and the build with the local specialization correctly identified a red square through the OpenAI-compatible vision endpoint with the projector on CPU.

## Native build through the default launcher

The local launcher now uses the native build from kernel commit `6f129ee7c` with the upstream fusions and microbatch 256 for the 262K q4_0 profile. It loaded the CPU vision projector, passed the same 136 backend tests, and identified the red square. Peak GPU memory was **19,991 MiB**, down **1,769 MiB** from the previous setup.

| Depth | Previous prefill | Native prefill | Previous decode | Native decode | Model time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 660.2 t/s | 1,175.5 t/s | 66.2 t/s | 71.7 t/s | 8.19 → 5.26 s |
| 31K | 641.3 t/s | 809.2 t/s | 61.8 t/s | 63.7 t/s | 8.44 → 7.06 s |

At 31K, measured prefill improved **26%** and model time fell **16%**. Decode rose **3%**, close to the margin of variation. The two native 31K samples measured 805.5 and 812.8 t/s prefill. The early baseline ran alongside compilation and the final native run happened after compilation finished. The same-runtime comparison above gives the isolated fusion effect.

## Reproduce

Build the fork with the CUDA toolkit for sm_86.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc -DLLAMA_CURL=OFF
cmake --build build -j 3 --target llama-server llama-bench llama-perplexity test-backend-ops
```

Use the same model, projector and microbatch for each run. Run the server on loopback and give each mode its own process.

- Upstream fusions run by default.
- Set `GGML_CUDA_DISABLE_INKLING2_FUSION=1` to bypass these five fusions while keeping other CUDA fusions active.
- Set `GGML_CUDA_INKLING2_DEPTH_MIX_8=1` to enable the local depth-mix variant with the fusions active.

In the local LLM folder, run `neon-work/probe-neon.sh <build/bin> <run-label> 256 timed` for the two-depth benchmark. It starts the server with the configured context and projector, sends the timed requests, records GPU memory and shuts down the test server.
