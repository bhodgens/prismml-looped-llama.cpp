# prismml-looped-llama.cpp

> [!IMPORTANT]
> **Project charter (owner, 2026-12-11) - the rule every decision, benchmark, and issue is judged by:**
> make Bonsai 2.5 **as fast as possible, with as much KV capacity as possible, without
> unacceptable loss of quality.** Every proposed change is evaluated against all three axes
> (decode+prefill speed, KV/concurrency capacity, measured quality delta) - a win on one axis
> that silently regresses another does not ship. Regressions in speed, acceptance/tau, KV bytes,
> or capacity are filed as GitHub issues with before/after numbers and revisit triggers, exactly
> like bugs. No result lives only in transcripts or chat.

> [!NOTE]
> **This repository** is bhodgens' private working fork of the PrismML llama.cpp fork.
> Its active branch, `looped-qwen35`, ports **LoopedQwen** - test-time layer looping for
> Qwen3.8-27B / Ternary Bonsai 2.5 - onto the PrismML PTQ1_0 ternary runtime.
>
> **Origin of the looping work:** the reference implementation is
> [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) (vLLM/Zig plugin,
> tag `v3.1.2`), with the model card at blog.tiltastech.com. This port reimplements that
> design natively in llama.cpp: a new `qwen35_looped` architecture
> (`src/models/qwen35-looped.cpp`), the adapter/MTP-head GGUF converter
> (`tools/loopedqwen-convert/`), and LoopCD hidden-state contrastive decoding.
> The reference's `loop_guards.py`, `looped_qwen38.py` and v3.1 adapter checkpoints are
> the fidelity sources; credit to Jason Titus and the LoopCD authors for the method.
>
> **Status (2026-12-09): T>=2 looping ships, posmask on by default (CUDA+HIP), loop LoRAs
> live (#19 fixed, 8deeeddc5); MTP drafts on the legacy route by default (#21 staged route
> regressed acceptance - issue #37 closed by ws81: legacy route is final).**
> Measured decode (tok/s, MTP on,
> paired same-session): V100 sm_70 62.4 vanilla -> T=1 81.0 / T=2 63.1 / T=3 52.7;
> Radeon R9700 (gfx1201) 57.2 vanilla -> **80.2 / 64.2 / 57.0** tg cli (MTP 1.4-2.5x,
> legacy route, ws78 @ 6a36275 - supersedes retired PT-planar rows; pp ladder
> 1233/1191/875/701 at ws71); Strix Halo iGPU 28.3 -> 47 / 38 / 32. LiveCodeBench
> (18 easy, 2 medium) n=20, executed-test grading: V100 vanilla 16/20, looped T=3+MTP
> 17/20 on the fixed binary (ws55/ws56); Strix same-build ladder 18/18/17/17 (vanilla->T=3, no MTP) and
> 16/15 with MTP (ws57, adapter-null) - retired. n=75 easy quality ladder: the ws59
> adapter-null control is FLAT across depth (69-70-69-68, all p >= 0.727); with the loop
> LoRAs live (ws62, binary 8deeeddc5) every depth/LoRA comparison points positive - T=1 70,
> T=2 72, T=3 72 vs LoRA-off anchors 68-70 (all /75; easy tier saturated at 96%, so no
> single cell is significant; medium-40 (ws63) verdict: depth FLAT (T=1 28 / T=2 30 / T=3 29
> of 40) but LoRA-live at T=3 beats LoRA-off by +5 (24->29, p=0.063) - the adapter is the win).
> Medium-40 thinking matrix (ws72, 7/8 arms): depth is null with thinking off too (T=1 33 vs
> T=3 30, p=0.45) AND --reasoning-budget 4096 at T=1 scores 37/40 - +9/0 vs free thinking
> (p=0.0039), the campaign's first significant quality result, and it needs no loop at all.
> Budget curve (ws79, T=1 medium-40): 1024=23, 2048=30, 3072=34, 4096=37, 6144=37, 8192=36, 10240=38, 12288=37 (seed-43 replicate 36) - plateau from 4096 up; easy-75 regression gate PASSED (73/75 vs 70 baseline); validated coding default: T=1 --reasoning-budget 4096 (docs/looped-deployment.md). Hard tier (ws82 FINAL 4/4): budget 4096 ties free thinking (19 vs 19, net 0), think-off LOSES (15, net -4), T=3 think-off 17 (net +2, p=0.69) - third consecutive depth null; budget is tier-agnostic-safe, think-off is latency-only.
> Issue #19 (loop LoRAs loaded but not applied by the graph): FIXED, merged 8deeeddc5
> (2026-12-07). All /20 quality rows are adapter-null and superseded by the ws59/ws62
> n=75 tables.
> T=1 equals stock at pass-set level everywhere; per-token byte identity holds on
> CUDA/Metal, NOT on HIP (deterministic divergence ~token 20-60).
> Key flags per platform: see
> [`docs/looped-deployment.md`](docs/looped-deployment.md) (`scripts/looped-run.sh`
> prints the right command line). Caveat: MTP is verified bit-identical vs no-spec
> on Metal; on CUDA rare near-tie argmax flips appear at long generations (classified
> tie-noise, C5 tolerance, issue #11 closed; accepted tokens remain identical). [`loopedqwen-next-steps.md`](loopedqwen-next-steps.md)
> carries the full record: 15 defects fixed (all in code, none needed retraining),
> converter + overlay exporter tooling (`tools/loopedqwen-convert/`, run
> `check_head.py` before trusting a GGUF), and the AMD port notes.
>
> New to the underlying model? See [Ternary Bonsai 2.5](https://docs.prismml.com/models/bonsai-2-5-27b).

---

# llama.cpp

> [!IMPORTANT]
> **This is the PrismML fork of llama.cpp**, the main line behind the [Bonsai](https://huggingface.co/collections/prism-ml/bonsai) models (branch `prism`, developed as `prism-v7`). It tracks current mainline llama.cpp and adds the fork's low-bit formats and runtime features on top.
>
> **New here? Start with the [Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo) repo.** It downloads the right models and the correct prebuilt binaries for your hardware/backend automatically.
>
> **Which ternary model file to use:**
>
> - `*-PQ2_0.gguf` (fork group-128, ggml id 142): preferred on Metal, CUDA, HIP and CPU. About 6% smaller than group-64.
> - `*-Q2_0_g64.gguf` / 27B `*-Q2_g64.gguf` (official group-64, ggml id 42): runs on every backend here AND on mainline llama.cpp. If unsure, use this. Newer model releases name this file plain `*-Q2_0.gguf`.
> - `*-Q2_0.gguf` on OLDER model repos is the **deprecated legacy format** (group 128 stored as id 42). It does not load on these builds; the error tells you which file to get instead. If you must run it, use the frozen [`prism-v5`](https://github.com/PrismML-Eng/llama.cpp/tree/prism-v5) line and its final release [`prism-b9601`](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b9601-68faa14).
>
> **Speculative decoding (dspark)** is supported via mainline's draft-dspark plus fork patches. Drafters published for older model releases need a one-time conversion with `gguf-dspark-to-dflash` (see [SPECULATIVE.md](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/SPECULATIVE.md) in Bonsai-demo); newer releases ship ready-to-use drafters.
>
> Do NOT build from `prism-v6` (stale mid-migration snapshot) and do NOT mix this fork's `ggml-*` libraries with a stock llama.cpp build.

---

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain

### Method and code provenance

- [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) tag `v3.1.2` - LoopedQwen v3.1 method and numerics (`looped_qwen38.py`, `loop_guards.py`, v3.1 adapter checkpoints), ported natively to `src/models/qwen35-looped.cpp` and `tools/loopedqwen-convert/`
- LoopCD-Hidden contrastive decoding (Apple, arXiv:2610.02185) - implemented as the loopcd overlay in `src/models/qwen35-looped.cpp`; the inherited +3.2 pp figure comes from `docs/V31_AND_LOOPCD_REVIEW.md` in the reference repo
- dspark block-diffusion drafter + Markov resample - upstream [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) commits `ba62b7023` (#55), `b28d513e4` (#57), `3560f10cc` (#59) by bri-prism, in `common/speculative.cpp` and `src/models/dspark.cpp`; related: DFlash (Chen et al. 2026), DSpark (Cheng/Feng/Huang et al. 2026)
- [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) @ `381aa0b93cc71119741f5ece970fc19e27c5b076` (release_latest, 1055 problems) - pinned in `tools/lcb-harness/`, whose `lcb_grade.py` reuses upstream's `lcb_runner` test harness
- [JetBrains-Hardware/llama.cpp](https://github.com/JetBrains-Hardware/llama.cpp) branch `inkling2-mini-500k` - two-tier KV (`--kvq`) evaluation only, not ported; tracked in issue #9
- LoopMax (arXiv:2612.11533, [haiquanlu/LoopMax](https://github.com/haiquanlu/LoopMax), Apache-2.0) - spec-decode framework for looped transformers; related work only, not ported: the T<=3 ternary geometry voids their depth-amortization math and the 0.9B-param drafter campaign is out of reach (issue #30 port ruling). Their one foldable finding, final-pass KV conditioning of the drafter (Table 3), was tested on Bonsai as the opt-in `LLAMA_MTP_KVCOND` flag and measured NEGATIVE-WITH-EVIDENCE (kvspike-1211b, paired V100 A/B, activation lines proven: T2 tau 2.24 -> 1.62, T3 1.96 -> 1.54, deterministic); do not cite their 9.9x next to our MTP ratios (different denominators: naive AR on R=4-32 small models, no trained head)
- MTP/nextn drafting - vendor Qwen3.8 MTP head (15 head tensors, `tools/loopedqwen-convert/transplant_vendor_head.py`) on llama.cpp/PrismML spec-decode machinery; foundational cites: Leviathan et al. 2023, Gloeckle et al. 2024
