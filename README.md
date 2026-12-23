# Qwen4-35B-A3B on a GTX 1660 (6 GB)

🇺🇸 **English** · 🇧🇷 [Português](README.pt-BR.md)

A single script (`qwen4-unsloth-v2.sh`) that runs **Qwen4-35B-A3B** on `llama-server` (llama.cpp, CUDA Docker image) on a **6 GB VRAM** card with **31 GB of RAM**, and exposes an OpenAI-compatible API at `http://localhost:8080/v1`.

The model has 35B parameters, but it is a MoE with only ~3B active per token. That is why it fits: the attention layers and some of the experts stay on the GPU, the remaining experts stay in system RAM, and generation reaches **~20 tokens/s** with a **100k context**.

> All numbers below were measured on the test machine (Dec 2026). On other hardware, treat them as a starting point, not a guarantee.

---

## Contents

- [Results at a glance](#results-at-a-glance)
- [Test machine](#test-machine)
- [How it fits in 6 GB](#how-it-fits-in-6-gb)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration variables](#configuration-variables)
- [Available quants](#available-quants)
- [llama-server arguments](#llama-server-arguments)
- [Benchmarks](#benchmarks)
- [Testing the API](#testing-the-api)
- [Troubleshooting](#troubleshooting)

---

## Results at a glance

| | Value (script defaults) |
|---|---|
| Model | `unsloth/Qwen4-35B-A3B-GGUF`, quant **UD-IQ2_XXS** (23.4 GB, 2 shards) |
| Context | **102,400 tokens** (100k) |
| Generation (decode) | **20.4 tokens/s** |
| Prefill (~3k-token prompt) | **~237–240 tokens/s** |
| Full 100k prompt | ~22 min of prefill |
| Peak VRAM | **5,646 MiB** of 6,144 MiB (~500 MiB headroom) |
| MoE experts on CPU | `--n-cpu-moe 36` |
| KV cache | `q8_0` (K and V), ~1.8 GB at 100k |
| Threads | `-t 4` (generation) / `-tb 8` (prompt) |

---

## Test machine

| Component | Configuration |
|---|---|
| **GPU** | NVIDIA GeForce **GTX 1660**, 6,144 MiB, Turing (compute 7.5), PCIe 3.0 x16, 130 W power limit |
| **Driver / CUDA** | NVIDIA 595.112.07, CUDA 13.2 |
| **CPU** | AMD **Ryzen 5 3350G**: 4 cores / 8 threads, 1.4–3.6 GHz, 4 MiB L3 |
| **Motherboard** | ASUS PRIME A320M-K/BR |
| **RAM** | **31 GiB** usable, **no swap** |
| **Storage (models)** | Kingston SNV2S 1 TB NVMe (holds the `.gguf` files) |
| **Storage (system)** | Pichau PG256X 256 GB SATA SSD |
| **OS** | Linux Mint 22.1, kernel 6.8.0-163-generic |
| **Docker** | 29.10.2 |
| **NVIDIA Container Toolkit** | 1.20.3 |
| **Image** | `ghcr.io/ggml-org/llama.cpp:server-cuda` (built 2026-12-09) |

> **1660 or 1660 Super?** On the test machine, `nvidia-smi` reports the card as a **GTX 1660** (device id `0x2184`). The 1660 Super has the same 6 GB and the same Turing architecture, but with faster GDDR6. The script runs the same on both, and on the Super the prefill and the GPU-side work should be a little faster.

---

## How it fits in 6 GB

```
┌──────────────── GPU (6 GB) ────────────────┐   ┌────────────── RAM (31 GB) ──────────────┐
│ • every layer (-ngl 99): attention,        │   │ • MoE experts of 36 layers              │
│   norms, embeddings, router                │   │   (--n-cpu-moe 36), read via mmap       │
│ • MoE experts of the remaining layers      │   │ • prompt cache (--cache-ram 4096)       │
│ • q8_0 KV cache (~1.8 GB at 100k)          │   │                                         │
│ • compute buffer (-ub 2048)                │   │                                         │
└────────────────────────────────────────────┘   └─────────────────────────────────────────┘
```

1. **MoE with few active parameters.** Each token only uses ~3B of the 35B. The experts on the CPU are read from RAM, but only the ones the router picks, so the CPU keeps up.
2. **`--n-cpu-moe`** sets how many layers keep their experts on the CPU. The lower the number, the more experts move to the GPU and the faster generation gets, until VRAM runs out. At 100k, **36** is the lowest value that works: **35** runs out of memory during warm-up.
3. **Hybrid attention.** Only 1 in 4 layers has full attention, so the KV cache costs ~17–22 MiB per 1k tokens. With `q8_0` plus flash attention, 100k takes ~1.8 GB.
4. **UD (Unsloth Dynamic) quants.** The official ggml-org repo only ships Q2_K / Q4_K_M / Q8_0, which are 33–49 GB because of the PLE table. Unsloth's UD-* quants compress the PLE too and go down to 21–28 GB, which fits in 31 GB of RAM.

### Why v2 uses 100k instead of 147k

v1 used a context of 147,456. v2 dropped to 102,400 because:

- prefill grows quadratically with context: a full prompt went from **~41 min (147k)** to **~22 min (100k)**;
- it frees **~1.1 GB of VRAM**, which now holds 6 layers of experts on the GPU (`--n-cpu-moe` 42 → 36);
- generation went from **18.2 to 20.4 t/s (+11%)**.

---

## Requirements

- Linux with the NVIDIA driver and the **NVIDIA Container Toolkit** (`docker run --gpus all` must work)
- Docker
- `curl` (the model is downloaded with curl, no `huggingface-cli` needed)
- **~25 GB of free RAM** for the default quant (the script warns you if there is less)
- **~24 GB of disk** for UD-IQ2_XXS

Quick check that the GPU works in Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu24.04 nvidia-smi
```

---

## Quick start

```bash
git clone https://github.com/MarcelGFranca/qwen4-1660-super.git
cd qwen4-1660-super
chmod +x qwen4-unsloth-v2.sh

# point it to where you want the models (the default is $HOME/ai_models)
MODEL_DIR=/path/to/models ./qwen4-unsloth-v2.sh
```

On the first run it:

1. downloads both shards of the chosen quant from Hugging Face, resuming if the download drops;
2. checks the available RAM;
3. pulls the `llama.cpp:server-cuda` image if it is missing;
4. starts the `qwen4-unsloth` container on port 8080.

More examples:

```bash
./qwen4-unsloth-v2.sh --help                         # prints the header with the full docs
QUANT=UD-Q2_K_XL ./qwen4-unsloth-v2.sh               # higher quality (close everything else)
CTX=65536 ./qwen4-unsloth-v2.sh                      # less context, more VRAM headroom
CTX=122880 N_CPU_MOE=37 ./qwen4-unsloth-v2.sh        # 120k context
N_CPU_MOE=40 ./qwen4-unsloth-v2.sh                   # safer, less GPU pressure
DRAFTER=1 ./qwen4-unsloth-v2.sh                      # + MTP speculative decoding
AUTO_DOWNLOAD=0 ./qwen4-unsloth-v2.sh                # download nothing, only report what is missing
PORT=8090 ./qwen4-unsloth-v2.sh                      # different port
```

Messages printed by the script are in Portuguese.

To stop it: `Ctrl-C` or `docker rm -f qwen4-unsloth`.

---

## Configuration variables

| Variable | Default | What it does |
|---|---|---|
| `MODEL_DIR` | `$HOME/ai_models` | Folder with the `.gguf` files (mounted read-only in the container as `/models`) |
| `REPO` | `unsloth/Qwen4-35B-A3B-GGUF` | Hugging Face repo |
| `QUANT` | `UD-IQ2_XXS` | Quant to use or download ([list](#available-quants)) |
| `MODEL` | `Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf` | First shard file name |
| `CTX` | `102400` | Context size (`-c`) |
| `N_CPU_MOE` | depends on the quant (36 by default) | Layers whose experts stay on the CPU |
| `NGL` | `99` | Layers on the GPU (`-ngl`) |
| `UB` | `2048` | Micro-batch (`-ub`): bigger means faster prefill and more VRAM |
| `THREADS` | `4` | Generation threads (`-t`) |
| `THREADS_BATCH` | `8` | Prompt threads (`-tb`) |
| `LOAD_MODE` | empty (mmap) | `none` loads the whole model into RAM |
| `DRAFTER` | empty | `1` uses Unsloth's MTP drafter, or a path relative to `MODEL_DIR` |
| `AUTO_DOWNLOAD` | `1` | `0` downloads nothing |
| `HF_TOKEN` | empty | Only needed for gated repos |
| `HF_BASE` | `https://huggingface.co` | HF mirror, if you need one |
| `NAME` | `qwen4-unsloth` | Container name |
| `PORT` | `8080` | Host port |
| `IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda` | llama.cpp image |

---

## Available quants

Total size (2 shards, PLE included) and the default `--n-cpu-moe`, tuned for 100k:

| Quant | Size | Default `N_CPU_MOE` | Fits in 31 GB? |
|---|---:|---:|---|
| UD-IQ1_S | 21.3 GB | 32 | yes, but low quality |
| UD-IQ1_M | 22.4 GB | 34 | yes, but low quality |
| **UD-IQ2_XXS** | **23.4 GB** | **36** ✅ measured | **yes (default)** |
| UD-IQ2_XS | 24.5 GB | 38 | yes, tighter |
| UD-IQ2_S | 25.5 GB | 40 | yes |
| UD-IQ2_M | 26.6 GB | 42 | yes |
| UD-Q2_K_XL | 27.7 GB | 46 | borderline, close everything else |
| UD-IQ3_XXS | 28.7 GB | 50 | not with a desktop running |
| UD-IQ3_S | 29.8 GB | 54 | no |
| UD-Q4_K_M | 35.2 GB | — | no |

> Only **UD-IQ2_XXS** has been tested on real hardware. The other `N_CPU_MOE` values are conservative estimates (v1 − 6). When you change the quant or the context, watch VRAM with `watch -n1 nvidia-smi` on the first run.

---

## llama-server arguments

```bash
-m /models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
--alias qwen4-35b-a3b-ud-iq2_xxs
--jinja                                   # chat template from the GGUF itself
-ngl 99                                   # everything on the GPU...
--n-cpu-moe 36                            # ...except the experts of 36 layers
-c 102400                                 # 100k context
-np 1                                     # 1 slot (the whole context for one conversation)
-b 4096 -ub 2048                          # logical / physical batch
-t 4 -tb 8                                # generation / prompt threads
-fa on                                    # flash attention
-ctk q8_0 -ctv q8_0                       # quantized KV cache
--cache-ram 4096                          # 4 GB prompt cache in RAM
--chat-template-kwargs '{"reasoning_effort":"low"}'
--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0
--host 0.0.0.0 --port 8080
```

With `DRAFTER=1` it also adds:

```bash
-md /models/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf --spec-type draft-mtp --spec-draft-n-max 3
```

The container runs with `--gpus all --ulimit memlock=-1:-1 --init --rm`.

---

## Benchmarks

All on the test machine, with UD-IQ2_XXS and a warmed-up server.

### Generation (decode), 100k context, `-t 4 -tb 8`

| `--n-cpu-moe` | Generation | Peak VRAM |
|---:|---:|---:|
| 42 (v1) | ~18.2 t/s | — |
| 40 | 18.2 t/s | — |
| **36** | **20.4 t/s** | **5,646 MiB** |
| 35 | OOM during warm-up | — |

`-t 8` does not help: generation uses ~3.2 of the 8 cores and is limited by **memory bandwidth**, not by thread count.

### Prefill × context × `-ub` (v1, ~1.4k-token prompt)

| Context | `-ub` | Prefill | VRAM |
|---:|---:|---:|---:|
| 204,800 | 512 | 155.0 tok/s | 5,418 MiB |
| 184,320 | 1024 | 174.7 tok/s | 5,476 MiB |
| 147,456 | 2048 | 194.5 tok/s | 5,402 MiB |
| 65,536 | 4096 | 200.2 tok/s | 4,174 MiB |

Prefill is GPU-bound (97% GPU usage, ~1 CPU core), and on this card it tops out around 200 tok/s for short prompts. Above ~5,600 MiB in use, requests run out of memory.

On v2 (100k, `-ub 2048`), with a ~3k-token prompt: **~237–240 tok/s**.

### Prefill time for a full prompt

Cost per token ≈ `4.5 ms + 1.7e-7 s × N` (N = tokens already in context):

| Full context | Prefill time |
|---:|---:|
| 32k | ~4 min |
| 100k | ~22 min |
| 120k | ~30 min |
| 147k | ~41 min |

---

## Testing the API

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-ud-iq2_xxs",
    "messages": [{"role": "user", "content": "Explain MoE in 3 sentences."}]
  }'
```

Any OpenAI client works. Set `base_url = http://localhost:8080/v1` and use any string as the API key.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| OOM / `cudaMalloc failed` while loading or during warm-up | Raise `N_CPU_MOE` (e.g. 38 or 40) or lower `CTX` |
| First request after boot takes ~2 min | That is the CUDA backend warming up, not the disk. Later requests run at normal speed |
| `request (N tokens) exceeds the available context size` | The prompt plus room for the reply is larger than `CTX`. Shorten the prompt or raise `CTX` |
| Machine freezing, disk at 100% | Not enough free RAM, and with no swap mmap keeps re-reading the disk. Close other programs or use a smaller quant |
| Model fails to load (unknown architecture) | Your local image is outdated. Run `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` |
| Download stopped halfway | Run the script again. `curl --continue-at -` resumes where it left off |
