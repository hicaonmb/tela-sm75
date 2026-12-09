<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tela-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tela-banner-light.png">
    <img alt="sfumato tela: bare-metal C++20 and CUDA inference engine for MiniMax-H3" src="docs/assets/tela-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA inference for MiniMax-H3 video, audio, and 16 MP stills
</h3>

<p align="center">
| <a href="#about"><b>Why tela</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#visual-showcase"><b>Showcase</b></a> | <a href="#getting-started"><b>Quickstart</b></a> | <a href="docs/cli.md"><b>CLI &amp; Server Docs</b></a> | <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"><b>INT4 Weights</b></a> | <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4"><b>NVFP4 Weights</b></a> | <a href="skills/tela/SKILL.md"><b>Agent Skill</b></a> |
</p>

---

> **Modified fork:** This repository is a fork of [sfumato-ai/tela](https://github.com/sfumato-ai/tela), redistributed under the [Sfumato Source-Available Community License v1.0](LICENSE). Modifications: a full Turing (`sm_75`) adaptation for RTX 2080 / 2080 Ti — detailed in the section below. Vendored third-party code retains its original licenses: SageAttention2 ([thu-ml/SageAttention](https://github.com/thu-ml/SageAttention), Apache-2.0), FlashAttention-2 (BSD-3-Clause), and NVIDIA CUTLASS (BSD-3-Clause).

## Turing (`sm_75`) Adaptation — RTX 2080 Ti

**Final state.** The full MiniMax-H3 pipeline runs on Turing GPUs (compute capability 7.5 — RTX 2080 / 2080 Ti): text-to-video-audio, image-to-video, reference-to-video, first/last-frame video, and 16 MP image generation with reference-image editing. Turing lacks the Ampere+ instructions the upstream paths depend on (`cp.async`, `m16n8k32` s8 / `m16n8k16` fp16 tensor-op shapes, CUTLASS `sm80+` conv3d), so every hot path carries a dedicated `sm_75` implementation. Build with `-DCMAKE_CUDA_ARCHITECTURES=75` (or `cmake --preset sm75`).

### Kernel adaptations

| Path | `sm_75` implementation |
|:---|:---|
| **INT8 GEMM** (DiT linear) | Vendored CUTLASS 3.x `Sm75` port (`native/src/kernels/linear/turing_cutlass_int8.cu`, Apache-2.0): fp16-accumulate `m16n8k8` tensor-op — Turing has no `m16n8k16` fp16 or `m16n8k32` s8 shape — with 128×256 tiles and `SwizzleN<8>` at large M, plus a fused dequant / bias / modulation-gate EVT epilogue (O(1) row→modulation LUT). The hand-rolled `m8n8k16` s8 kernel (`int8_turing.cu`) covers the gate/swiglu epilogues that are not expressible as a CUTLASS EVT. Both run at ~100% of the cuBLASLt INT8 speed-of-light at production shapes (M = 50,688). |
| **Attention** | Vendored SageAttention2-`sm75` (M2 scheme: per-thread int8 QK scores + u8P×s8V PV, `ldmatrix` `m8n8x4`), workspace-gated (`sage_ws_bytes ≤ 2 GB`): K/V quantized once per sequence, Q streamed in 4,096-row chunks. A vendored FlashAttention-2 fp16 `sm_75` port (`flash_turing.cu`) is the dense fallback. |
| **Conv3d** (video VAE) | CUTLASS `DefaultConv3dFprop` instantiated with `arch::Sm75` + fp16 `m16n8k8` + analytic iterators; tile table constrained to Turing's 64 KB shared-memory budget. |
| **Precision & gating** | INT8 weights + activations for DiT GEMM and attention; fp16 conv and VAE encode forced on cc < 80; bf16 outputs. Spark sparse attention auto-degrades to dense; INT4 / W4A8 / NVFP4 (sm_80+ MMA), tileshare VAE decode, and the DWD head are gated off on Turing. |

### Verification

On this tree: **87/87 ctest pass**, `perf_lint --strict` **0 violations**, `ptxas` **zero register spills** across all `sm_75` kernels.

Attention kernel bench at production DiT shapes (56 heads, D = 128, full mask, RTX 2080 Ti):

| Shape | SageAttention int8 | FlashAttention-2 fp16 | Speedup |
|:---|:---|:---|:---|
| rows = 15,787 (T2V) | 79.1 ms · 90.3 TOPS | 131.0 ms · 54.6 TFLOPS | **1.66×** |
| rows = 50,688 (I2V) | 747.5 ms · 98.5 TOPS | 1,332.3 ms · 55.3 TFLOPS | **1.78×** |

End-to-end renders (RTX 2080 Ti 22G · 24 fps · cold = model page cache dropped):

| Mode | Workload | Total | DiT stage |
|:---|:---|:---|:---|
| T2V | 5.2 s · 864×480 (124 f) · 6 steps | 89.8 s warm / 95.7 s cold | 53–55 s |
| I2V | 15.1 s · 576×768 (362 f) · 6 steps | 373.4 s cold / 375.4 s warm | 306.1 s |
| Ref2V | 5.2 s · 576×768 + reference image · 8 steps | 136.3 s | 86.7 s |
| FL2V | 5.2 s · 576×768, shot1→shot2 keyframes · 6 steps | 165.8 s | 69.0 s |
| Image T2I | 4096×4096 (16.8 MP) · 6 steps (PDD) | 91.0 s | 56.1 s |
| Image ref-edit | 3552×4736 (16.8 MP) · 6 steps (PDD) | 107.4 s | 70.7 s |

I2V nsys profile: GPU busy ~97% — SageAttention 204.6 s (67%), GEMMs 80 s (26%, at 99.6–102.2% of cuBLASLt SOL), quant/swiglu 13 s. FL2V keyframe fidelity: first-frame correlation 0.9949, last-frame 0.9913 against the input keyframes.

### Comparison with ComfyUI

Both comparisons ran on the same RTX 2080 Ti (the same card as every tela number above), with identical weights (same pruned INT8 convrot checkpoint, turbo LoRA, Qwen3-VL text encoder, and VAEs) and byte-identical prompts.

**T2V — 5.2 s · 864×480 (124 f) · 24 fps · 6 steps · with audio:**

| | tela (this fork) | ComfyUI |
|:---|:---|:---|
| End-to-end | **95.7 s** cold / 89.8 s warm | 133.0 s |

≈28% faster cold, ≈32% faster warm. (tela used its default euler sampler; the ComfyUI workflow ran res_multistep — both single-evaluation samplers with equal per-step cost.)

**I2V — 15.1 s · 576×768 (362 f) · 6 steps:**

| Stage | tela (this fork) | ComfyUI |
|:---|:---|:---|
| End-to-end | **373.4 s** (cold) | 391.8 s |
| Sampling / DiT | **306.1 s** | 328 s (54.8 s/it) |

≈5% faster end-to-end and ≈7% faster on the DiT sampling stage on identical hardware and workload.

---

## About

**Agents do not connect nodes with wires. They run code.**

Most open-source video and image generation still lives inside Python node graphs designed for dragging wires by hand. `tela` is a zero-Python, single-binary C++20 and CUDA inference engine for the [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) model family (`Ref2VA`, `FL2VA`, [MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image), and [pi-H3](https://arxiv.org/abs/2611.22287)) with predictable CLI flags, a persistent HTTP server, and an [agent skill](skills/tela/SKILL.md).

| Live RTX 4090 CLI HUD · Still | Live RTX 4090 CLI HUD · Video |
|:---:|:---:|
| <img src="docs/assets/cli-hud-live.gif" width="400" alt="RTX 4090 still Kitty HUD"> | <img src="docs/assets/cli-hud-crush-video.gif" width="400" alt="RTX 4090 video mini-GIF Kitty HUD"> |
| 25-step Euler, 6.7 s DiT, 0.8 s decode, inline Kitty preview | 94-frame live mini-GIF across steps 1/6 to 6/6, 1.4 s decode |

<p align="center">
  <img src="docs/assets/fig_speedup_vs_comfyui.png" alt="ComfyUI 0.45 vs tela Speed and Peak VRAM Across Modalities on RTX 4090" width="100%">
</p>

`tela` is fast and built for production:

- **Pre-calibrated drop-in weights on HuggingFace:** universal 11.8 GB [`MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) using Full-Hessian [HSVDQuant](https://arxiv.org/abs/2610.11315) + Hadamard-[GPTQ](https://arxiv.org/abs/2210.17323) and Blackwell 12.8 GB [`MiniMax-H3-NVFP4`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) using [SmoothQuant](https://arxiv.org/abs/2211.10438) + [AWQ](https://arxiv.org/abs/2306.00978) + rank-32 [SVDQuant](https://arxiv.org/abs/2411.05007) + Full-Hessian Schur-Replay [GPTQ](https://arxiv.org/abs/2210.17323) + [Four Over Six](https://arxiv.org/abs/2512.02010). Both auto-select their runtime precision on load, with optional `dit=nvfp4a8` for 8-bit MXFP8 activations on the same NVFP4 checkpoint.
- **Faster than ComfyUI 0.45 across every modality:** 2.4× to 3.2× faster cold boot and faster dense INT8 inference on RTX 4090, plus built-in [Spark](https://arxiv.org/abs/2611.24256) sparse attention and [TeaCache](https://arxiv.org/abs/2411.19108).
- **Zero-spill CUDA/PTX kernels:** native Blackwell `NVFP4` and `NVFP4A8` (`sm_120`/`sm_121`), `W4A8` Tensor Core GEMMs, [SageAttention](https://arxiv.org/abs/2410.02367) FP8/INT8, [FlashAttention-2](https://arxiv.org/abs/2307.08691), and [SpargeAttn](https://arxiv.org/abs/2502.18137) PV-Skip.
- **Turing (sm_75) INT8 linear = ported CUTLASS `Sm75` kernel** (Apache-2.0, from comfy-kitchen's
  `turing_int8.cu`: m8n8k16 s8 tensor-op, fused per-row/per-col dequant + bias epilogue, 128x256
  tiles at large M): the default `int8` GEMM on 2080-class GPUs (~1.5x the hand-rolled kernel).
  Gate/swiglu epilogues keep the hand-rolled kernel (upstream ships no sm_75 gate/swiglu int8
  variant; swiglu's cross-half dependency is not expressible as a CUTLASS EVT).
- **6 GB to 96 GB VRAM scaling & long video:** hugepage streaming down to 6 GB GPUs, flat-VRAM [MultiDiffusion](https://arxiv.org/abs/2302.08113) windowing up to 60 s+, decoder-free [pi-H3 1.5](https://huggingface.co/Lakonik/pi-H3) DWD, and native 16.82 MP stills via [Ostris 2D Image VAE](https://huggingface.co/ostris/ostris_h3_image_vae).
- **Built for agents & real terminal UX:** single binary (`tela render`, `tela serve`, `tela doctor`, `tela quantize`), persistent HTTP server with warm [Qwen3-VL](https://huggingface.co/Qwen) KV prefix cache, Diffusers/Kohya LoRAs (`:fold`, `:branch`, `:ref`), ComfyUI-style `--name` zero-overwrite outputs, live [Kitty Graphics](https://sw.kovidgoyal.net/kitty/graphics-protocol/) HUD, and actionable GPU OOM process diagnostics.

---

## Benchmarks

The hero chart above compares `tela` against ComfyUI 0.45 in identical dense mode (`--spark off`) on an idle RTX 4090 at 400 W. Below are the apples-to-apples **Blackwell `NVFP4` (`sm_120`)** modality benchmarks and **RTX 4090 duration scaling** curves.

### Blackwell `NVFP4` & `NVFP4A8` (`sm_120` / `sm_121`) on Rented RTX PRO 6000

<p align="center">
  <img src="docs/assets/fig_blackwell_nvfp4.png" alt="Blackwell RTX PRO 6000 Speed and Peak VRAM Across Modalities: INT8 vs W4A8 vs NVFP4" width="100%">
</p>

All Blackwell numbers below were measured on a rented **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120`, 96 GB, CUDA 12.9)** using identical inputs, prompts, and seeds. Raw logs live in [`metrics_r18_nvfp4_v2.json`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/metrics/metrics_r18_nvfp4_v2.json), [`metrics_rtx_pro_6000.json`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/metrics/metrics_rtx_pro_6000.json), and [`quant_eval_summary.json`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/metrics/quant_eval_summary.json). **NVFP4** adds Full-Hessian Schur-Replay GPTQ and a rank-32 BF16 SVDQuant branch, reaching **`24.67 dB`** mean Ref2VA fidelity (`0.815` SSIM) while keeping `0` register spills.

| Workload · Rented RTX PRO 6000 (`sm_120`) | INT8 DiT | NVFP4 DiT | Speedup | INT8 VRAM | NVFP4 VRAM | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ref2VA `crush` (`736×1312` · 73 f)** | `19.56 s` | **`17.82 s`** | `1.10×` | `24.0 GiB` | **`16.4 GiB`** (`−7.6 GiB`) | **`21.58 dB`** | **`0.853`** |
| **Ref2VA `steps-5s` (`736×1312` · 124 f)** | `39.87 s` | **`36.64 s`** | `1.09×` | `24.0 GiB` | **`16.4 GiB`** (`−7.6 GiB`) | **`22.23 dB`** | **`0.695`** |
| **Ref2VA `night car` (`1120×864` · 73 f)** | `20.02 s` | **`18.21 s`** | `1.10×` | `23.7 GiB` | **`16.2 GiB`** (`−7.5 GiB`) | **`30.06 dB`** | **`0.951`** |
| **Ref2VA `alpine ridge` (`1280×736` · 73 f)** | `19.34 s` | **`17.45 s`** | `1.11×` | `23.9 GiB` | **`16.4 GiB`** (`−7.5 GiB`) | **`24.80 dB`** | **`0.763`** |
| **H3-Image `16.82 MP` Ref (avg 4)** | `9.12 s` | **`8.14 s`** | `1.12×` | `21.8 GiB` | **`14.3 GiB`** (`−7.5 GiB`) | `14.79 dB` | `0.713` |
| **H3-Image `16.82 MP` Pure T2I** | `8.23 s` | **`7.33 s`** | `1.12×` | `21.6 GiB` | **`14.1 GiB`** (`−7.5 GiB`) | **`18.58 dB`** | **`0.824`** |

Passing `--quant dit=nvfp4a8` on the exact same 12.83 GB NVFP4 checkpoint swaps in 8-bit `MXFP8` activations (`W4A8-FP`), lifting the 4-clip Ref2VA mean from `24.67` to **`25.43 dB`** PSNR (`0.815` to **`0.839`** SSIM) and `H3-Image` Pure T2I from `18.58` to **`20.50 dB`** PSNR (`0.824` to **`0.853`** SSIM) at the same `14.1` to `16.4 GiB` VRAM (`24.7` to `25.8 s` 3 s Ref2VA DiT). On full-character Night Car swap, NVFP4 reaches **`31.44 dB`** PSNR and **`0.959`** SSIM in `19.15 s` DiT at `16.57 GiB` VRAM.

### RTX 4090 Duration Scaling & Built-In Spark `2d/20%`

<p align="center">
  <img src="docs/assets/fig_ref2va_scaling.png" alt="Ref2VA Duration Scaling 3s 5s 10s on RTX 4090 Dense" width="100%">
</p>

Turning on built-in Spark sparse attention adds a large extra speedup on top of the dense baseline, especially on long video where quadratic attention dominates.

| Mode | DiT Size | `crush` 3 s DiT | `swap_00270` 8.71 s DiT | Wall Flicker ↓ | Cold Load (4090) |
|---|---:|---:|---:|---:|---:|
| **ComfyUI 0.45 INT8 Dense** | `21.0 GB` | `34.6 s` | — | — | `4.41 s` |
| **`tela` `dit=int8` + Spark** | `21.0 GB` | **`27.9 s`** | **`116.6 s`** | `0.599` | **`1.81 s`** |
| **`tela` `dit=w4a8` + Spark** | **`11.8 GB`** | `33.4 s` | `132.5 s` | **`0.470`** | **`1.13 s`** |

---

## Visual Showcase

*Sfumato* means "in the manner of smoke" in Leonardo da Vinci's painting method. We pull his public-domain *Lady with an Ermine* from 1489 into one studio character sheet, `dama_sheet_final.png`, and pass that single `<Picture 1>` into every swap, animation, and still below with zero subject LoRA training. Click any preview to open the full HD MP4 with audio or lossless PNG on [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase).

| Source Painting · Leonardo da Vinci, c. 1489 | Input Character Sheet · `<Picture 1>` `dama_sheet_final.png` |
|:---:|:---:|
| <img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_painting_1489.jpg" height="230" alt="Leonardo da Vinci Lady with an Ermine 1489"> | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_sheet_final.jpg" height="230" alt="La Dama studio character sheet front back and close-up">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_sheet_final.png) |
| Public-domain oil on walnut panel, Czartoryski Museum | Single `<Picture 1>` passed to every Ref2VA swap and still below |

**Reading PSNR and SSIM below:** Every quantized run is compared pixel-for-pixel against the 21 GB INT8 Oracle at the exact same seed. Higher PSNR means closer to INT8, with `> 20 dB` a close visual match on diffusion video and `23` to `26 dB` nearly indistinguishable. SSIM runs from `0.0` to `1.0`, with `> 0.85` indicating tight facial and structural lock.

### 1 · Character Swap From 21 GB Down to 6 GB VRAM (`Ref2VA`)

Every row uses identical `dama_sheet_final.png` / `dama_sheet_dressed_2x.png`, motion guide `<Video 1>`, prompt, seed, and forced 48 kHz guide audio. The `INT8`, `W4A8`, and `6 GB Stream` columns were rendered on RTX 4090; the `NVFP4` column was rendered on a rented **NVIDIA RTX PRO 6000 (`sm_120`)** with PSNR measured against the same-GPU RTX PRO 6000 INT8 oracle.

| Input Guide · `<Video 1>` | INT8 Oracle · 21 GB | W4A8 · 11.8 GB | 6 GB Stream | NVFP4 · 12.8 GB (RTX PRO 6000) |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-steps-5s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-steps-5s.mp4)<br>**1 · Full-Body Steps**<br>5.17 s · 124 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_int8.mp4)<br>4090 · Oracle<br>DiT `55.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_w4a8.mp4)<br>4090 · **24.46 dB**<br>DiT `73.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_6gb.mp4)<br>4090 · **21.50 dB**<br>Peak `6.0 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_nvfp4_sm120.mp4)<br>PRO 6000 · **22.23 dB**<br>DiT `36.6 s` |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-3s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-3s.mp4)<br>**2 · `crush`**<br>3.0 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_int8.mp4)<br>4090 · Oracle<br>DiT `27.5 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a8.mp4)<br>4090 · **20.85 dB**<br>DiT `33.6 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_6gb.mp4)<br>4090 · **20.56 dB**<br>Peak `5.4 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_nvfp4_sm120.mp4)<br>PRO 6000 · **21.58 dB**<br>DiT `17.8 s` |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/drive-car-night-3s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/drive-car-night-3s.mp4)<br>**3 · Night Car**<br>3.0 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_int8.mp4)<br>4090 · Oracle<br>DiT `28.0 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a8.mp4)<br>4090 · **26.16 dB**<br>DiT `34.4 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_6gb.mp4)<br>4090 · **26.15 dB**<br>Peak `6.0 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_nvfp4_sm120.mp4)<br>PRO 6000 · **30.06 dB**<br>DiT `18.2 s` |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-mountain-3s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-mountain-3s.mp4)<br>**4 · Alpine Ridge**<br>3.0 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_int8.mp4)<br>4090 · Oracle<br>DiT `27.0 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_w4a8.mp4)<br>4090 · **23.65 dB**<br>DiT `41.7 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_6gb.mp4)<br>4090 · **23.60 dB**<br>Peak `6.0 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_nvfp4_sm120.mp4)<br>PRO 6000 · **24.80 dB**<br>DiT `17.5 s` |

Opt-in [CodecOPSD](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_codecopsd.mp4) prunes reference tokens down to `18.9 s` DiT and `25.0 s` wall, or `1.94×` faster than ComfyUI. Additional pure-Ref2VA scenes with generated 32 kHz [BigVGAN](https://arxiv.org/abs/2206.04658) audio: [Candlelit Palazzo + Live Ermine](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_palazzo_ermine_w4a8.mp4) in `24.5 s`, and [Rainy Shinjuku Walk](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_tokyo_walk_w4a8.mp4) in `26.4 s`.

### 2 · Long-Video Windowing From 6 s to 60 s (`MultiDiffusion`)

Full-sequence attention grows quadratically in VRAM as clip length increases. `tela` runs temporal context windows with `--window-frames 141` on MiniMax-H3's `5k+2` latent grid using `average` pyramid blending for guided V2V swaps and `pin` clean-history seams with ` || ` per-window story beats for unguided long video. The 20.0 s 5-window take below holds `15.5 GiB` flat peak VRAM on RTX 3090 with zero streamed blocks and invisible seams.

| 10.1 s Motion Guide | 10.1 s · 2-Window Swap (`average`) | 20.0 s · 5-Window Single-Take (`pin` + ` \|\| `) |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-10s-real.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-10s-real.mp4)<br>243 f · 10.1 s · 48 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_10s_windowed_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_10s_windowed_w4a8.mp4)<br>2 windows · 243 f · DiT `171.5 s` · RTX 4090 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/6ef82bb/gifs/dama_arcade_20s_5win_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_arcade_20s_5win_w4a8.mp4)<br>5 windows · 481 f · DiT `483.2 s` · RTX 3090 |

Flat-VRAM MultiDiffusion scaling measured on RTX 4090 at 0.92 MP:

| Duration | Frames | Windows | Peak VRAM | DiT Time | Scaling Note |
|---|---:|---:|---:|---:|---|
| 5.9 s | 141 | 1 | `17,425 MiB` | `61.4 s` | Single-window baseline |
| 10.1 s | 243 | 2 | `17,423 MiB` | `123.6 s` | `18.3 s` faster than full-sequence attention |
| 20.0 s | 481 | 5 | `17,423 MiB` | `311.5 s` | `−0.01%` VRAM delta |
| 60.0 s | 1,433 | 14 | `17,423 MiB` | `1.001×` linear | Flat `O(1)` VRAM, seam ratio `0.959×` |

### 3 · Native 16.82 MP Stills & `I2V + Audio`

`MiniMax-H3-Image` renders native `3552×4736` stills in 6 PDD steps at `13.1 GiB` peak VRAM on RTX 4090: `12.4 s` DiT in INT8 or `16.0 s` DiT in W4A8 (`~22 s` wall with `--ref`), plus `0.80 s` decode with `--image-vae auto`. `Ref2VA --frames 1` renders 4.09 MP stills in `~30 s` wall. Dropping `ostris_h3_image_vae_fp16.safetensors` into `~/.tela/models/vae/` cuts the official 2D ViT VAE's 16 px patch seam excess by 85% to 100% at zero extra decode time, falling back automatically to `minimax_h3_image_vae_fp16` if Ostris is absent.

<p align="center">
  <img src="docs/assets/fig_ostris_vs_official_1to1.png" alt="1:1 Cheek Zoom Proof: Official 2D Image VAE vs Ostris 2D Image VAE default" width="100%">
</p>

Rows 1 to 4 pass one raw face crop, [`cara-face.png`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/cara-face.png), via `--ref` with zero LoRA. Row 5 is pure T2I. Click any preview for the lossless PNG. The `NVFP4` column was rendered on a rented **NVIDIA RTX PRO 6000 (`sm_120`)** in `7.3` to `8.2 s` DiT + `0.74 s` Ostris VAE decode at `14.1` to `14.3 GiB` VRAM (`−7.5 GiB` vs INT8).

| Scene | `Ref2VA` 4 MP · W4A8 | `H3-Image` 16.82 MP · INT8 | `H3-Image` 16.82 MP · W4A8 | `H3-Image` 16.82 MP · NVFP4 (RTX PRO 6000) |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Retro Diner**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_16mp.png)<br>4090 · **15.10 dB** · LPIPS `0.272`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **14.46 dB** · SSIM `0.737` |
| **2 · Matcha Café**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.png)<br>4090 · **18.09 dB** · LPIPS `0.193`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **17.68 dB** · SSIM `0.831` |
| **3 · Golden Hallway**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_16mp.png)<br>4090 · **15.80 dB** · LPIPS `0.367`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **15.21 dB** · SSIM `0.686` |
| **4 · Boutique Flash**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_16mp.png)<br>4090 · **14.26 dB** · LPIPS `0.349`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **11.81 dB** · SSIM `0.598` |
| **5 · Golden Hallway**<br>Pure T2I | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.png)<br>4090 · **19.84 dB** · LPIPS `0.195` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **18.58 dB** · SSIM `0.824` |

**Image-to-Video + 32 kHz BigVGAN stereo audio** animating 4 MP *La Dama* stills at `736×1024`, 73 frames on RTX 4090 (`13.4 s` INT8 DiT). Across 5 warm Dense runs, ComfyUI 0.45 INT8 averages `26.64 s` at `23.3 GiB` VRAM, `tela` INT8 averages `20.78 s` for `1.28×` speedup, and `tela` W4A8 averages `23.28 s` at `15.1 GiB` VRAM, saving 35% memory.

| Input 4 MP Frame | INT8 Oracle · 21 GB | W4A8 · 11.8 GB |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe.png)<br>**1 · Milan Café** · [16.82 MP](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_w4a8_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_int8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_int8.mp4)<br>Wall `19.6 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a8.mp4)<br>Wall `22.0 s` · **21.64 dB** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon.jpg" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_tokyo_neon.png)<br>**2 · Tokyo Neon** · [16.82 MP](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_w4a8_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_int8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_int8.mp4)<br>Wall `24.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_w4a8.mp4)<br>Wall `22.2 s` · **19.15 dB** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash.jpg" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_gallery_flash.png)<br>**3 · Art Gallery Flash** · [16.82 MP](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_w4a8_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_int8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_int8.mp4)<br>Wall `18.5 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_w4a8.mp4)<br>Wall `21.0 s` · **24.73 dB** |

### 4 · Synchronized Talking-Head Speech & Decoder-Free `pi-H3` DWD

Audio-safe TeaCache step skipping via `--step-cache tea --step-cache-thresh 0.30` pairs with `--spark-topk 0.15 --spark-warmup 0.12` to skip 8 to 9 of 25 steps at zero extra VRAM while keeping 51/51 spoken words intact.

**15.1 s single-pass UGC speech** at `736×1312` and 362 frames, 50/50 resident in 11.78 GB FL2VA W4A8 on RTX 4090, including a Kohya `RealismSlider 0.8` LoRA and 4-step `pi-H3` DWD:

| W4A8 25-Step Base | W4A8 + Spark + Tea | + `RealismSlider 0.8` LoRA | 4-Step `pi-H3` DWD |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_base.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_base.mp4)<br>Wall `11m 56s` · `1.00×` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_spark_tea.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_spark_tea.mp4)<br>Wall **`7m 21s`** · `1.62×` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_realism08_w4a8_fast.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_realism08_w4a8_fast.mp4)<br>Wall **`7m 37s`** · `1.57×` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_pih3_4step_dwd.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_pih3_4step_dwd.mp4)<br>Wall **`~1m 51s`** · `0 VAE` |

**20.0 s and 25.0 s continuous single-pass speech** at `576×1024`, 481 and 597 frames, 50/50 resident in 11.78 GB FL2VA W4A8 with optional [RIFLEx](https://arxiv.org/abs/2502.15894) `j=8` RoPE extrapolation:

| 20.0 s Single-Pass Stock · 481 f | 20.0 s + RIFLEx `j=8` | 25.0 s Single-Pass Stock · 597 f | 25.0 s + RIFLEx `j=8` |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1a_20s_stock.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1a_20s_stock.mp4)<br>Wall `531 s` · 62/62 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1b_20s_riflex.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1b_20s_riflex.mp4)<br>Wall `531 s` · 62/62 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1c_25s_stock.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1c_25s_stock.mp4)<br>Wall `729 s` · 78/78 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1d_25s_riflex.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1d_25s_riflex.mp4)<br>Wall `725 s` · 78/78 words |

**Stanford `pi-H3 1.5` in DWD or Video VAE mode:** `--dwd-adapter` applies all 544 adapter tensors and bypasses the 2.4B Video VAE with a `~5.1 s` DWD head while generating 32 kHz stereo audio across all runs. To decode through the full 2.4B Video VAE instead, pass either the standalone [`pi_h3_1_5_4step_adapter`](https://huggingface.co/Lakonik/pi-H3/tree/main/pi_h3_1_5_4step_adapter) or any DWD adapter via `--lora <adapter> --sampler piflow --steps 4 --shift 12/3` with no `--dwd-adapter` flag; `tela` automatically folds both the LoRA weights and the DiT weight overrides. On RTX 3090, reference PyTorch [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) 4-step DWD runs in `56.9 s`; `tela pi-H3` finishes 4-step in `33.1 s` for `1.73×` speedup, 2-step draft in `22.1 s`, and 8-step HQ in `58.3 s`.

| Scene · 3 s · 73 f · Audio | FL2VA + [LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 8-Step | pi-H3 2-Step DWD | pi-H3 4-Step DWD · 1.73× | pi-H3 8-Step DWD |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Tokyo Alley** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_tokyo_neon_fl2va.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_tokyo_neon_fl2va.mp4)<br>DiT `65.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_2step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_2step.mp4)<br>DiT **`13.9 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_4step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_4step.mp4)<br>DiT **`25.1 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_8step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_8step.mp4)<br>DiT **`50.4 s`** |
| **2 · Espresso** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_espresso_macro_fl2va.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_espresso_macro_fl2va.mp4)<br>DiT `65.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_2step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_2step.mp4)<br>DiT **`13.9 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_4step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_4step.mp4)<br>DiT **`24.9 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_8step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_8step.mp4)<br>DiT **`50.5 s`** |
| **3 · Amalfi Cliffs** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_amalfi_cliffs_fl2va.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_amalfi_cliffs_fl2va.mp4)<br>DiT `65.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_2step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_2step.mp4)<br>DiT **`14.2 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_4step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_4step.mp4)<br>DiT **`25.3 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_8step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_8step.mp4)<br>DiT **`50.5 s`** |

### 5 · First-Frame & First/Last-Frame Conditioning (`FL2VA`)

Pass `--first-frame`, `--last-frame`, or both on any `FL2VA` checkpoint to lock the opening frame, closing frame, or both endpoints while generating synchronized motion and 32 kHz stereo audio in between. Passing the same image to both flags encodes it once and produces a seamless loop. Canvas size is inferred automatically when `--size` is omitted.

Anchor PSNR and SSIM below measure how closely the rendered start or end frame matches the input PNG after Video VAE encode/decode (higher is closer; `> 32 dB` PSNR and `> 0.91` SSIM confirm near-exact pixel and structural lock). All four clips were rendered at `736×1312` with `FL2VA` INT8 + LightX2V 8-step turbo.

| Start Keyframe · `--first-frame` | End Keyframe · `--last-frame` |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/fl2va_dama_start.jpg" height="230" alt="FL2VA start keyframe">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/fl2va_dama_start.png)<br>`fl2va_dama_start.png` · 736×1312 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/fl2va_dama_end.jpg" height="230" alt="FL2VA end keyframe">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/fl2va_dama_end.png)<br>`fl2va_dama_end.png` · 736×1312 |

| First + Last · 5.17 s · 124 f | Seamless Loop · 3.04 s · 73 f | First-Only · 3.04 s · 73 f | Last-Only · 3.04 s · 73 f |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_first_last_ugc.gif" width="180" alt="FL2VA First + Last">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_first_last_ugc.mp4)<br>f0 **32.63 dB** (`0.916`) · f123 **37.02 dB** (`0.956`)<br>DiT `49.7 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_idle_loop.gif" width="180" alt="FL2VA Seamless Loop">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_idle_loop.mp4)<br>f0 **32.47 dB** (`0.914`) · f72 **32.54 dB** (`0.915`)<br>DiT `24.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_first_only.gif" width="180" alt="FL2VA First-Only">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_first_only.mp4)<br>f0 **32.61 dB** (`0.916`)<br>DiT `22.6 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_last_only.gif" width="180" alt="FL2VA Last-Only">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_last_only.mp4)<br>f72 **37.09 dB** (`0.956`)<br>DiT `21.9 s` |

### 6 · Reference Cache (`--ref-cache`)

Implements [Divide and Accelerate (DnA)](https://arxiv.org/abs/2612.06310) ([project page](https://cornell-vailab.github.io/DnA/)): caches reference-token KV across denoising steps and stacks directly on top of Spark-H3. Pass `--ref-cache dna` (or `--ref-cache dna:0,3` for custom refresh steps), or `--ref-cache auto` to trigger automatically when reference tokens are `>= 35%` of the sequence.

| Default (`--spark on`) | `--ref-cache dna` |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_crush_fullref_spark.gif" width="260" alt="Crush 1:1 default">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_crush_fullref_spark.mp4)<br>**Crush 1:1** · DiT `151.9 s` · Wall `195.7 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_crush_fullref_refcache.gif" width="260" alt="Crush 1:1 DnA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_crush_fullref_refcache.mp4)<br>**Crush 1:1** · DiT **`104.4 s`** (`1.45×`) · Wall **`154.8 s`** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_bridge_fullref_spark.gif" width="260" alt="Bridge 1:1 default">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_bridge_fullref_spark.mp4)<br>**Bridge 1:1** · DiT `147.1 s` · Wall `190.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_bridge_fullref_refcache.gif" width="260" alt="Bridge 1:1 DnA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_bridge_fullref_refcache.mp4)<br>**Bridge 1:1** · DiT **`100.1 s`** (`1.47×`) · Wall **`150.0 s`** |

Measured sequentially on RTX 3090 (`Ref2VA` INT8, 6-step Pika LoRA, `--spark on`, `736×1312`, 73 frames, 50/50 resident):

| Scene | Ref Share | Default DiT | `--ref-cache dna` DiT | DiT Speedup | Default Wall | `--ref-cache dna` Wall | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Crush** (`0.23mp` guide) | `21%` | `74.34 s` | **`63.72 s`** | **`1.17×`** | `110.7 s` | **`100.1 s`** | `21.14 dB` | `0.847` |
| **Crush 1:1** (`0.92mp` guide) | `45%` | `151.90 s` | **`104.41 s`** | **`1.45×`** | `195.7 s` | **`154.8 s`** | `20.35 dB` | `0.838` |
| **Bridge 1:1** (`0.92mp` guide) | `46%` | `147.12 s` | **`100.06 s`** | **`1.47×`** | `190.9 s` | **`150.0 s`** | **`22.11 dB`** | **`0.865`** |

---

## Getting Started

### 1. Install the Binary

Prebuilt Linux and Windows releases ship as multi-arch fatbins for `sm_86`, `sm_89`, and `sm_120`. They require an NVIDIA driver supporting CUDA 12.8+ and `ffmpeg` on `PATH`.

```bash
# Download tela-linux-x86_64.tar.gz or tela-windows-x86_64.zip from GitHub Releases
tar -xzf tela-linux-x86_64.tar.gz -C ~/.local
export PATH="$HOME/.local/bin:$PATH"
tela doctor
```

<details>
<summary><strong>Build from source (Linux &amp; Windows)</strong></summary>

Requires CUDA Toolkit 12.8+, CMake 3.28+, Ninja, and `g++-13`/`g++-15` on Linux or MSVC 2022 on Windows:

```bash
git clone https://github.com/sfumato-ai/tela.git && cd tela

# Local GPU build (on Ubuntu 22.04 add -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13)
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel && cmake --install build --prefix ~/.local

# Optional CPU unit tests (no GPU required)
ctest --test-dir build -L cpu --output-on-failure
```

For portable release fatbins, replace `-DCMAKE_CUDA_ARCHITECTURES=native` with `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"`. On Windows, run the same commands from an **x64 Native Tools Command Prompt for VS 2022**.

**Turing (RTX 2080 / 2080 Ti, sm_75):** build with `-DCMAKE_CUDA_ARCHITECTURES=75` (or `cmake --preset sm75`). The full text-to-video-audio pipeline runs on Turing: INT8 DiT (bit-exact linear kernels plus a dedicated `mma_int8` dense-attention kernel), flash attention via a vendored sm_75 FlashAttention-2 port, video VAE decode, and the audio path. A vendored SageAttention2-sm75 fork (M2: int8 QK + u8P x s8V PV) lives under `native/third_party/sageattention_sm75` with a torch-free raw-pointer launcher and a guarded L0 test. It is **dispatched on sm_75 for the DiT dense path, workspace-gated** (`sage_ws_bytes <= 2 GB`): K/V are quantized once over the full sequence and Q streams per 4096-row chunk, with the K anchor row pre-subtracted in the converter (the vendored `process_k` must not dereference a global anchor index inside a chunk-local buffer — that out-of-bounds bias rescaled per-block int8 scales and corrupted scores on real activations). Validated against the f64 oracle across head counts/tail shapes and against the `mma_int8` dense path on captured production calls; on 2080 Ti it runs the production DiT attention ~1.5x faster than the dense kernel. The vendored `quant_v` only supports fp16 V (its bf16 path is broken), so V goes through an fp16 HND buffer. Gated off on pre-Ampere: INT4/W4A8/NVFP4 weights (sm_80+ MMA), spark attention (auto-degrades to dense), tileshare VAE decode, the DWD head, and video-VAE INT8 encode (encode falls back to fp16; the CUTLASS conv it needs is sm_80+, but a Turing fp16 conv3d port now covers decode and video-reference inputs — Ref2V/FL2V verified on 2080 Ti). The text encoder is searched under `text_encoders/`; point `--text-encoder <abs path>` at it otherwise (e.g. a ComfyUI `clip/` directory).

</details>

### 2. Download Weights

`tela` searches `~/.tela/models` first and falls back to `~/ComfyUI/models`. Existing ComfyUI users can symlink directly with `mkdir -p ~/.tela && ln -s ~/ComfyUI/models ~/.tela/models`.

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras}

# Base stack: Qwen3-VL 32B + Video VAE (INT8 convrot includes full encoder) + BigVGAN Audio VAE
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir "$TELA_MODELS"

# Calibrated 11.8 GB Sfumato INT4/W4A8 DiT trio (universal sm_86/sm_89/sm_120/sm_121, 1.37 s load)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors \
  --local-dir /tmp/h3-dl
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional: Blackwell-only (sm_120/sm_121) 12.8 GB NVFP4 trio (auto-selected on Blackwell)
huggingface-cli download sfumato-ai/MiniMax-H3-NVFP4 \
  dit/minimax-h3-ref2va-nvfp4.safetensors \
  dit/minimax-h3-fl2va-nvfp4.safetensors \
  dit/minimax-h3-image-nvfp4.safetensors \
  --local-dir /tmp/h3-nvfp4
mv /tmp/h3-nvfp4/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# Ostris 2D Image VAE (1.11 GB, default for all stills)
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"
```

### 3. Run via CLI or HTTP Server

> **Prompting tip:** For production `Ref2VA` swaps and multi-reference videos, read the official MiniMax-H3 [Ref2VA prompting guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md) and [Base video prompting guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md), and pass full six-section prompts via `--prompt @prompt.txt`. Complete templates are in [`docs/cli.md#prompting-minimax-h3`](docs/cli.md#prompting-minimax-h3).

```bash
# Native 16.82 MP still with zero-shot face reference
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --lora none --image-vae auto \
  --ref face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_16mp.png

# Ref2VA character swap with guide motion and audio (auto-sizes from guide when --size is omitted)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching motion and lighting." \
  -o swap.mp4

# Blackwell (RTX 5090 / RTX PRO 6000 / DGX Spark): 16.82 MP still with NVFP4 (auto-selected on load)
tela render \
  --checkpoint minimax-h3-image-nvfp4.safetensors --lora none --image-vae auto \
  --ref face.png:640x768 --size 3552x4736 --seed 303 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan."

# FL2VA first/last-frame transition with synchronized audio (omit --last-frame for I2V, or pass the same file for a loop)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame start.png --last-frame end.png --frames 124 --audio generate --seed 42 \
  --prompt "Smooth handheld transition as she raises the skincare bottle toward the camera." \
  -o transition.mp4

# Blackwell: Ref2VA swap with 8-bit MXFP8 activations (dit=nvfp4a8) on the same 12.8 GB NVFP4 checkpoint
tela render \
  --checkpoint minimax-h3-ref2va-nvfp4.safetensors --quant dit=nvfp4a8 --quant vae-video-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching motion and lighting."

# Persistent HTTP/JSON server for agents and backends
tela serve \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

curl -s -X POST http://127.0.0.1:8765/render -H "Content-Type: application/json" -d '{
  "refs": ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
  "prompt": "Replace the person in <Video 1> with the woman from <Picture 1>, matching motion and lighting.",
  "size": "0.92mp", "seed": -1, "audio": "forced", "out": "/abs/out.mp4"
}'

# HTTP FL2VA first/last-frame request (when serving an FL2VA checkpoint)
curl -s -X POST http://127.0.0.1:8765/render -H "Content-Type: application/json" -d '{
  "first_frame": "/abs/start.png", "last_frame": "/abs/end.png", "frames": 124,
  "prompt": "Smooth handheld transition between opening and closing keyframes.",
  "audio": "generate", "seed": 42, "out": "/abs/transition.mp4"
}'
```

### Documentation

- [CLI Recipes, Context Windows, Flags & Environment Variables](docs/cli.md)
- [Full-Hessian Calibration & Audio+Video Balancing](docs/calibration.md)
- [Attention Kernels, Spark-H3 & SageAttention](docs/attention.md)
- [88 C++20 & CUDA Engineering Tricks](docs/tricks.md)
- [Performance Profiling (`nsys`, `[tela:perf]`, `perf_lint`)](docs/PERF_ENGINEERING.md)
- [Development Guide](docs/DEVELOPMENT.md)
- [Coding Style](docs/CODING_STYLE.md)

---

## Pre-Calibrated Checkpoints

| Checkpoint | Size | Precision | Calibration & Role |
|---|---:|---|---|
| [`minimax-h3-ref2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-ref2va-int4.safetensors) | `11.77 GB` | `dit=w4a8` | Full-Hessian HSVDQuant + Hadamard-GPTQ of `Singularity v1.3` for Ref2VA and I2V |
| [`minimax-h3-fl2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-fl2va-int4.safetensors) | `11.78 GB` | `dit=w4a8` | Audio+Video balanced Full-Hessian quant of `FL2VA`; stays 50/50 resident on 24 GB up to 25 s |
| [`minimax-h3-image-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-image-int4.safetensors) | `11.79 GB` | `dit=w4a8` | Native 8 to 16 MP T2I and `--ref` Full-Hessian quant; cuts Hessian error by 59.7% at `13.1 GiB` peak VRAM |
| [`minimax-h3-ref2va-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/blob/main/dit/minimax-h3-ref2va-nvfp4.safetensors) | `12.83 GB` | `dit=nvfp4` | Blackwell (`sm_120`/`sm_121`) NVFP4 Full-Hessian Schur-Replay + rank-32 SVDQuant Ref2VA (`24.67 dB` mean) |
| [`minimax-h3-fl2va-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/blob/main/dit/minimax-h3-fl2va-nvfp4.safetensors) | `12.83 GB` | `dit=nvfp4` | Blackwell (`sm_120`/`sm_121`) NVFP4 Full-Hessian Schur-Replay + rank-32 SVDQuant FL2VA for T2V, first/last-frame, and speech |
| [`minimax-h3-image-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/blob/main/dit/minimax-h3-image-nvfp4.safetensors) | `12.84 GB` | `dit=nvfp4` | Blackwell (`sm_120`/`sm_121`) NVFP4 Full-Hessian Schur-Replay + rank-32 SVDQuant H3-Image (`7.3` to `8.2 s` DiT at 16.82 MP) |
| [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3) | `21.0 GB` | `dit=int8` | Official FL2VA INT8 oracle for pure T2V, LightX2V 8-step turbo, and decoder-free [`pi-H3 1.5`](https://huggingface.co/Lakonik/pi-H3) |
| `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | `21.0 GB` | `dit=int8` | Ref2VA INT8 oracle for character swaps, I2V, and 25-step 4 to 16 MP stills |

Audio tokens make up roughly 1% of MiniMax-H3's joint sequence, so video-only calibration misses `25×` to `52×` SwiGLU outliers in `blocks.41..49.mlp.fc2` and hurts lip-sync. Balancing trace-normalized video and audio Hessians via `H_bal = H_v/tr(H_v) + 0.15·H_a/tr(H_a)` and ratio-capped [`h3-act-scales.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/calibration/h3-act-scales.safetensors) cuts FL2VA audio Hessian error by `68.7%`. Full methodology is in [`docs/calibration.md`](docs/calibration.md).

---

## Calibration

`tela` calibrates both **INT4/W4A8** (`sm_86`/`sm_89`/`sm_120`/`sm_121`) and **Blackwell NVFP4/NVFP4A8** (`sm_120`/`sm_121`, with rank-32 BF16 SVDQuant residuals) natively in C++ and CUDA with zero Python dependencies.

### 1. Fast Zero-Dataset Calibration (`tela quantize`)

Bundled activation scales live in `native/assets/` (`h3-act-scales.safetensors` for video/audio models and `h3-image-act-scales.safetensors` for `MiniMax-H3-Image`) and are selected automatically by checkpoint modality:

```bash
# Fast INT4/W4A8 (~30 s on RTX 4090)
tela quantize --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors -o my-ref2va-int4.safetensors

# Fast Blackwell NVFP4 with rank-32 BF16 SVDQuant (~19 s on RTX PRO 6000)
tela quantize --format nvfp4 --in minimax_h3_image_pruned_int8_convrot.safetensors -o my-image-nvfp4.safetensors
```

### 2. Capturing Your Own Full Hessians (`--capture-hessians`)

To calibrate with exact empirical `[K × K]` activation Hessians `H = (1/N) X^T X`, run `tela render --capture-hessians <dir>` over a prompt list. Starter prompt sets ship in [`docs/calibration/video_audio_prompts.txt`](docs/calibration/video_audio_prompts.txt) and [`docs/calibration/image_prompts.txt`](docs/calibration/image_prompts.txt):

```bash
while IFS= read -r p; do
  [[ -z "$p" || "$p" == \#* ]] && continue
  tela render --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
    --capture-hessians ./calib_hessians --frames 1 --size 1024x1024 --prompt "$p" -o /tmp/calib.png
done < docs/calibration/image_prompts.txt
```

Capture adds less than 1 GB of VRAM via a reusable GPU Gram arena and streams packed FP32 upper triangles directly to disk (`20–30 GB` for all 200 DiT layers). Repeated runs against the same directory accumulate seamlessly, and video and audio tokens are partitioned automatically into `<dir>/video/` and `<dir>/audio/`.

### 3. Native Full-Hessian Calibration (`--hessians`)

Pass `--hessians <dir>` to `tela quantize` to run native zero-cuSOLVER GPU FP64 Cholesky, coupled Full-Hessian HSVDQuant, and Group-ActOrder Hadamard-GPTQ for INT4 or Schur-Replay `4/6` GPTQ for NVFP4:

```bash
# Full-Hessian INT4/W4A8
tela quantize --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --hessians ./calib_hessians -o my-ref2va-full-hessian-int4.safetensors

# Full-Hessian Blackwell NVFP4 with rank-32 BF16 SVDQuant
tela quantize --format nvfp4 --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --hessians ./calib_hessians -o my-ref2va-full-hessian-nvfp4.safetensors
```

`--hessians <dir>` accepts either a flat directory containing `block_00.bin`..`block_49.bin` and `manifest.json`, or a captured root containing `video/` and optional `audio/`, which are blended automatically with trace-normalized audio/video balance.

---

## Architecture

Everything in `tela` is written from scratch in C++20 and CUDA with zero register spills across all kernels, zero compiler warnings, zero `scripts/perf_lint.py` violations, and 47/47 CPU and GPU tests passing. For all 88 engineering techniques linked to exact `file:line` locations, see [`docs/tricks.md`](docs/tricks.md).

- **Memory & zero-OOM streaming:** 2 MiB hugepage-aligned pinned rings stream DiT blocks, Qwen3-VL, Video VAE, and `:ref` LoRAs at `26.9 GB/s` on RTX 4090 and `24.0 GB/s` on RTX 3090, fitting the 54B stack into 6 GB VRAM. A CUDA Driver VMM heap built on `cuMemAddressReserve` reclaims `12.69 GiB` on `POST /free` and restores in `473 ms`, while an interval-colored single-allocation arena packs all 7 DiT phases into one `cudaMalloc`.
- **Quantization & tri-mode LoRA:** Full-Hessian [SVDQuant](https://arxiv.org/abs/2411.05007)-style rank-32 residuals, [QuaRot](https://arxiv.org/abs/2404.00456)/[SpinQuant](https://arxiv.org/abs/2405.16406) rotations, and Group-ActOrder GPTQ run natively alongside `:fold`, `:branch`, and `:ref` LoRAs plus a zero-dependency `tela quantize` calibrator.
- **Custom CUDA kernels:** Native PTX `W4A8` GEMM using `mma.m16n8k32.s32.s8.s8` with 9-instruction SWAR `s4→s8` unpack, mega-fused `AdaLN + Residual + Smooth + H_256 + Quant + lora_down`, and L2-adaptive CTA swizzling across `sm_86` and `sm_89`.
- **Attention & caching:** [SageAttention2](https://arxiv.org/abs/2411.10958) FP8/INT8, FlashAttention-2, Spark-H3 Landmark-Tree block-sparse attention, H.264 CodecOPSD and PCRG reference-token pruning, audio-safe TeaCache, and MMSE-damped [TaylorSeer](https://arxiv.org/abs/2503.06923).
- **Codecs & terminal UX:** seam-free 2D pixel-feathered ViT3D Video VAE decoding, native 24-layer FP16 2D Image VAE, decoder-free `SolH3DWDHead` matching PyTorch at `51.72 dB`, halo-chunked BigVGAN/DAC audio, streaming `mmap` Qwen3-VL 32B, and an inline Kitty Graphics HUD.

---

## ComfyUI-Tela (Coming Soon)

`ComfyUI-Tela` brings 11.77 GB MiniMax-H3 quantized checkpoints directly into ComfyUI with no `nvcc` and no `libtorch`. It ships a prebuilt pure-CUDA `libtela_w4a4.so` / `tela_w4a4.dll` with 8 C ABI symbols, zero register spills, a drop-in `Load MiniMax-H3 INT4 (Tela)` node, and bit-exact native `LoraLoader` and `rgthree` support.

| ComfyUI Loader · RTX 4090 · 3 s · 73 f · 0.50 MP + Pika LoRA | Model VRAM | Peak VRAM | PSNR vs INT8 | Unload Leak |
|---|---:|---:|---:|---:|
| ComfyUI `UNETLoader` INT8 · `Singularity v1.3` | `20.97 GB` | `23.76 GB` | baseline | — |
| **`ComfyUI-Tela` W4A8 High Quality** | **`11.77 GB`** · `−43.9%` | **`17.48 GB`** · `−6.29 GB` | **`28.55 dB`** | **`0 B`** |

---

## Sources

<details>
<summary><strong>Papers, Models &amp; Tools Referenced</strong></summary>

| Paper / Project | Reference | Usage in `tela` |
|---|---|---|
| **MiniMax-H3 & H3-Image** | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | 50-block 20B Ref2VA/FL2VA/Image DiT, 2.4B ViT3D Video VAE, 2D Image VAE, BigVGAN Audio VAE |
| **Ostris 2D Image VAE** | [ostris/ostris_h3_image_vae](https://huggingface.co/ostris/ostris_h3_image_vae) | Default `--image-vae auto` 2D FP16 decoder eliminating 16 px ViT patch seams at zero extra decode cost |
| **HSVDQuant** | [`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315) | Coupled Hadamard + low-rank SVD quantization with `g=256`, `r=32`, `T=3` alternating deflation |
| **SVDQuant / Nunchaku** | [`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007) | Rank-32 BF16 residual branch absorbing activation outliers alongside INT4 and Blackwell NVFP4 GEMMs |
| **GPTQ & Schur Replay** | [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323) · [`arXiv:2609.36654`](https://arxiv.org/abs/2609.36654) | Native C++ empirical Hessian `H = E[XᵀX]` error compensation (Group-ActOrder INT4 and `4/6`-aware NVFP4) |
| **Four Over Six (`4/6`)** | [`arXiv:2512.02010`](https://arxiv.org/abs/2512.02010) | Activation-weighted Blackwell `NVFP4` block-16 `UE4M3` scale selection |
| **SmoothQuant, AWQ & H-Scale** | [`arXiv:2211.10438`](https://arxiv.org/abs/2211.10438) · [`arXiv:2306.00978`](https://arxiv.org/abs/2306.00978) · [`arXiv:2608.28113`](https://arxiv.org/abs/2608.28113) | Scale-invariant channel migration and diagonal second-order scale search inside `tela quantize` |
| **QEffect** | [`arXiv:2609.23536`](https://arxiv.org/abs/2609.23536) | Bitwise-exact static-shape CUDA Graph state and resource capture contracts (`--cuda-graph`) |
| **QuaRot & SpinQuant** | [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456) · [`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406) | Online Walsh-Hadamard `H_256` and ConvRot channel rotations suppressing outliers before quantization |
| **Spark-H3 & SpargeAttn** | [`arXiv:2611.24256`](https://arxiv.org/abs/2611.24256) · [`arXiv:2502.18137`](https://arxiv.org/abs/2502.18137) | Adaptive block-sparse attention with Landmark-Tree reblocking and Stage-2 PV-Skip |
| **SageAttention & SageAttention2** | [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367) · [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958) | Full-rate FP8 `mma.m16n8k32.f16.e4m3` P·V on `sm_89` and tile-median-centered INT8 P·V on `sm_86` |
| **FlashAttention-2** | [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691) | `<48 KB` SMEM online-softmax tiled dense attention and block-sparse Stage-2 kernels |
| **TileShare** | [`arXiv:2610.32233`](https://arxiv.org/abs/2610.32233) | `k=6` spatial tile token-sharing kernels (disabled by default to keep 2D pixel-feathered tile boundaries seam-free) |
| **TeaCache & TaylorSeer** | [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108) · [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923) | Audio-safe `x0`-space step skipping and MMSE-damped feature forecasting for 25-step Euler |
| **RIFLEx** | [`arXiv:2502.15894`](https://arxiv.org/abs/2502.15894) | Training-free intrinsic-frequency RoPE extrapolation tested on 20 s and 25 s continuous speech |
| **Decoding Without a Decoder · `pi-H3 1.5`** | [`arXiv:2611.22287`](https://arxiv.org/abs/2611.22287) · [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) · [Lakonik/ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) | Native C++/CUDA 8-block `SolH3DWDHead` plus `pi-H3 1.5` `piflow` schedule (`max_raw_t=1.0`, `final_step_size_scale=0.5`) bypassing the 2.4B Video VAE |
| **MultiDiffusion** | [`arXiv:2302.08113`](https://arxiv.org/abs/2302.08113) | Overlapping temporal context windows with pyramid blending for 10 s to 60 s+ constant-VRAM video |
| **LCM & Rectified Flow / FlowMatch** | [`arXiv:2310.04378`](https://arxiv.org/abs/2310.04378) · [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003) | Distilled 6/8-step LCM sampler, 25-step FlowMatch Euler + CFG, dual-clock shifted sigma schedules |
| **Qwen3-VL 32B** | [Qwen / Qwen3-VL](https://huggingface.co/Qwen) | Bare-metal C++/CUDA streaming multimodal text/vision encoder with `<Picture 1..N>` KV prefix cache |
| **BigVGAN** | [`arXiv:2206.04658`](https://arxiv.org/abs/2206.04658) | Chunked native C++/CUDA audio neural vocoder producing 32 kHz stereo AAC output |
| **Kitty Graphics Protocol** | [sw.kovidgoyal.net/kitty/graphics-protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/) | Zero-dependency inline RGB24 terminal rendering using `a=T,f=24` |
| **Pika Flex & LightX2V Turbo LoRAs** | [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) · [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 6-step Pika Ref2VA and 8-step LightX2V FL2VA distilled LoRAs |
| **Sfumato INT4, NVFP4 & Showcase** | [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) · [`sfumato-ai/MiniMax-H3-NVFP4`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) · [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase) | Pre-calibrated Full-Hessian INT4/W4A8 and Blackwell NVFP4 checkpoints, plus full-HD showcase media |
| ***Lady with an Ermine*, c. 1489** | Leonardo da Vinci · Public Domain · Wikimedia Commons | Reference painting for zero-shot multi-modality verification |

</details>

---

## License

Licensed under the **Sfumato Source-Available Community License v1.0**. See [`LICENSE`](LICENSE) for full terms. Free for personal use, academic and non-profit research, and organizations with less than **$1,000,000 USD** in annual gross revenue and less than **$1,000,000 USD** in total external funding. Commercial entities at or above `$1M` require a commercial license; contact **francesco@sfumato.ai**. Built by **Sfumato AI** at [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela). MiniMax-H3 base weights remain subject to the MiniMax-H3 Community License Agreement.
