# Qwen4-35B-A3B numa GTX 1660 (6 GB)

🇺🇸 [English](README.md) · 🇧🇷 **Português**

Um script (`qwen4-unsloth-v2.sh`) que sobe o **Qwen4-35B-A3B** no `llama-server` (llama.cpp, imagem Docker CUDA) numa placa de **6 GB de VRAM** com **31 GB de RAM**, expondo uma API compatível com OpenAI em `http://localhost:8080/v1`.

O modelo tem 35B de parâmetros, mas é MoE com ~3B ativos por token. Por isso ele cabe: as camadas de atenção e parte dos experts ficam na GPU, o resto dos experts fica na RAM, e a geração chega a **~20 tokens/s** com **100k de contexto**.

> Todos os números abaixo foram medidos na máquina de teste (dez/2026). Em outra máquina, use como ponto de partida, não como garantia.

---

## Sumário

- [Resultado em uma tabela](#resultado-em-uma-tabela)
- [Máquina de teste](#máquina-de-teste)
- [Como ele cabe em 6 GB](#como-ele-cabe-em-6-gb)
- [Requisitos](#requisitos)
- [Uso rápido](#uso-rápido)
- [Variáveis de configuração](#variáveis-de-configuração)
- [Quants disponíveis](#quants-disponíveis)
- [Parâmetros passados ao llama-server](#parâmetros-passados-ao-llama-server)
- [Benchmarks](#benchmarks)
- [Testando a API](#testando-a-api)
- [Problemas comuns](#problemas-comuns)

---

## Resultado em uma tabela

| | Valor (padrão do script) |
|---|---|
| Modelo | `unsloth/Qwen4-35B-A3B-GGUF`, quant **UD-IQ2_XXS** (23,4 GB, 2 shards) |
| Contexto | **102 400 tokens** (100k) |
| Geração (decode) | **20,4 tokens/s** |
| Prefill (prompt de ~3k tokens) | **~237–240 tokens/s** |
| Prompt cheio de 100k | ~22 min de prefill |
| VRAM no pico | **5 646 MiB** de 6 144 MiB (~500 MiB de folga) |
| Experts MoE na CPU | `--n-cpu-moe 36` |
| KV cache | `q8_0` (K e V), ~1,8 GB em 100k |
| Threads | `-t 4` (geração) / `-tb 8` (prompt) |

---

## Máquina de teste

| Componente | Configuração |
|---|---|
| **GPU** | NVIDIA GeForce **GTX 1660**, 6 144 MiB, Turing (compute 7.5), PCIe 3.0 x16, limite de 130 W |
| **Driver / CUDA** | NVIDIA 595.112.07, CUDA 13.2 |
| **CPU** | AMD **Ryzen 5 3350G**: 4 núcleos / 8 threads, 1,4–3,6 GHz, 4 MiB de L3 |
| **Placa-mãe** | ASUS PRIME A320M-K/BR |
| **RAM** | **31 GiB** utilizáveis, **sem swap** |
| **Armazenamento (modelos)** | NVMe Kingston SNV2S 1 TB (onde ficam os `.gguf`) |
| **Armazenamento (sistema)** | SSD SATA Pichau PG256X 256 GB |
| **SO** | Linux Mint 22.1, kernel 6.8.0-163-generic |
| **Docker** | 29.10.2 |
| **NVIDIA Container Toolkit** | 1.20.3 |
| **Imagem** | `ghcr.io/ggml-org/llama.cpp:server-cuda` (build de 2026-12-09) |

> **1660 ou 1660 Super?** O `nvidia-smi` da máquina de teste identifica a placa como **GTX 1660** (device id `0x2184`). A 1660 Super tem os mesmos 6 GB e a mesma arquitetura Turing, só que com GDDR6, mais rápida. O script roda igual nas duas, e na Super o prefill e a parte da GPU devem sair um pouco mais rápidos.

---

## Como ele cabe em 6 GB

```
┌──────────────── GPU (6 GB) ────────────────┐   ┌────────────── RAM (31 GB) ──────────────┐
│ • todas as camadas (-ngl 99): atenção,     │   │ • experts MoE de 36 camadas             │
│   normas, embeddings, roteador             │   │   (--n-cpu-moe 36), lidos por mmap      │
│ • experts MoE das camadas restantes        │   │ • cache de prompt (--cache-ram 4096)    │
│ • KV cache q8_0 (~1,8 GB em 100k)          │   │                                         │
│ • buffer de computação (-ub 2048)          │   │                                         │
└────────────────────────────────────────────┘   └─────────────────────────────────────────┘
```

1. **MoE com poucos parâmetros ativos.** Cada token só usa ~3B dos 35B. Os experts que ficam na CPU são lidos da RAM, mas só os escolhidos pelo roteador, então a CPU dá conta.
2. **`--n-cpu-moe`** decide quantas camadas mantêm os experts na CPU. Quanto menor o número, mais experts vão para a GPU e mais rápida fica a geração, até estourar a VRAM. Em 100k, **36** é o mínimo que funciona: com **35** dá OOM no warm-up.
3. **Atenção híbrida.** Só 1 em cada 4 camadas tem atenção completa, então o KV cache custa ~17–22 MiB por 1k tokens. Com `q8_0` + flash attention, 100k ocupam ~1,8 GB.
4. **Quants UD (Unsloth Dynamic).** O repo oficial (ggml-org) só tem Q2_K / Q4_K_M / Q8_0, entre 33 e 49 GB por causa da tabela PLE. Os UD-* da Unsloth comprimem a PLE junto e descem para 21–28 GB, o que cabe nos 31 GB de RAM.

### Por que a v2 usa 100k e não 147k

A v1 usava 147 456 de contexto. A v2 desceu para 102 400 porque:

- o prefill cresce de forma quadrática com o contexto: um prompt cheio caiu de **~41 min (147k)** para **~22 min (100k)**;
- isso libera **~1,1 GB de VRAM**, que agora cabe 6 camadas de experts na GPU (`--n-cpu-moe` 42 → 36);
- a geração subiu de **18,2 para 20,4 t/s (+11%)**.

---

## Requisitos

- Linux com driver NVIDIA e **NVIDIA Container Toolkit** (`docker run --gpus all` funcionando)
- Docker
- `curl` (o download do modelo é por curl, sem `huggingface-cli`)
- **~25 GB de RAM livre** para o quant padrão (o script avisa se faltar)
- **~24 GB de disco** para o UD-IQ2_XXS

Teste rápido da GPU no Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu24.04 nvidia-smi
```

---

## Uso rápido

```bash
git clone https://github.com/MarcelGFranca/qwen4-1660-super.git
cd qwen4-1660-super
chmod +x qwen4-unsloth-v2.sh

# aponte para onde quer guardar os modelos (o padrão é $HOME/ai_models)
MODEL_DIR=/path/to/models ./qwen4-unsloth-v2.sh
```

Na primeira vez ele:

1. baixa os 2 shards do quant escolhido do Hugging Face, retomando o download se cair;
2. confere a RAM disponível;
3. baixa a imagem `llama.cpp:server-cuda` se ela não existir;
4. sobe o container `qwen4-unsloth` na porta 8080.

Outros exemplos:

```bash
./qwen4-unsloth-v2.sh --help                         # mostra o cabeçalho com toda a documentação
QUANT=UD-Q2_K_XL ./qwen4-unsloth-v2.sh               # mais qualidade (feche o resto)
CTX=65536 ./qwen4-unsloth-v2.sh                      # menos contexto, mais folga de VRAM
CTX=122880 N_CPU_MOE=37 ./qwen4-unsloth-v2.sh        # 120k de contexto
N_CPU_MOE=40 ./qwen4-unsloth-v2.sh                   # mais seguro, alivia a GPU
DRAFTER=1 ./qwen4-unsloth-v2.sh                      # + decodificação especulativa MTP
AUTO_DOWNLOAD=0 ./qwen4-unsloth-v2.sh                # não baixa nada, só avisa o que falta
PORT=8090 ./qwen4-unsloth-v2.sh                      # outra porta
```

Para parar: `Ctrl-C` ou `docker rm -f qwen4-unsloth`.

---

## Variáveis de configuração

| Variável | Padrão | O que faz |
|---|---|---|
| `MODEL_DIR` | `$HOME/ai_models` | Pasta dos `.gguf` (montada no container como `/models`, só leitura) |
| `REPO` | `unsloth/Qwen4-35B-A3B-GGUF` | Repo do Hugging Face |
| `QUANT` | `UD-IQ2_XXS` | Quant a usar ou baixar ([lista](#quants-disponíveis)) |
| `MODEL` | `Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf` | Arquivo do shard 1 |
| `CTX` | `102400` | Tamanho do contexto (`-c`) |
| `N_CPU_MOE` | depende do quant (36 no padrão) | Camadas com experts na CPU |
| `NGL` | `99` | Camadas na GPU (`-ngl`) |
| `UB` | `2048` | Micro-batch (`-ub`): maior deixa o prefill mais rápido e gasta mais VRAM |
| `THREADS` | `4` | Threads de geração (`-t`) |
| `THREADS_BATCH` | `8` | Threads de prompt (`-tb`) |
| `LOAD_MODE` | vazio (mmap) | `none` lê o modelo inteiro para a RAM |
| `DRAFTER` | vazio | `1` usa o MTP da Unsloth; ou um caminho relativo a `MODEL_DIR` |
| `AUTO_DOWNLOAD` | `1` | `0` não baixa nada |
| `HF_TOKEN` | vazio | Só para repos com acesso restrito |
| `HF_BASE` | `https://huggingface.co` | Espelho do HF, se precisar |
| `NAME` | `qwen4-unsloth` | Nome do container |
| `PORT` | `8080` | Porta no host |
| `IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda` | Imagem do llama.cpp |

---

## Quants disponíveis

Tamanho total (2 shards, PLE incluso) e `--n-cpu-moe` padrão calibrado para 100k:

| Quant | Tamanho | `N_CPU_MOE` padrão | Cabe em 31 GB? |
|---|---:|---:|---|
| UD-IQ1_S | 21,3 GB | 32 | sim, mas a qualidade é baixa |
| UD-IQ1_M | 22,4 GB | 34 | sim, mas a qualidade é baixa |
| **UD-IQ2_XXS** | **23,4 GB** | **36** ✅ medido | **sim (padrão)** |
| UD-IQ2_XS | 24,5 GB | 38 | sim, mais apertado |
| UD-IQ2_S | 25,5 GB | 40 | sim |
| UD-IQ2_M | 26,6 GB | 42 | sim |
| UD-Q2_K_XL | 27,7 GB | 46 | no limite, exige fechar tudo |
| UD-IQ3_XXS | 28,7 GB | 50 | não, com o desktop aberto |
| UD-IQ3_S | 29,8 GB | 54 | não |
| UD-Q4_K_M | 35,2 GB | — | não |

> Só o **UD-IQ2_XXS** foi validado em hardware. Os outros valores de `N_CPU_MOE` são estimativas conservadoras (v1 − 6). Ao trocar de quant ou de contexto, acompanhe a VRAM com `watch -n1 nvidia-smi` no primeiro uso.

---

## Parâmetros passados ao llama-server

```bash
-m /models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
--alias qwen4-35b-a3b-ud-iq2_xxs
--jinja                                   # chat template do próprio GGUF
-ngl 99                                   # tudo na GPU...
--n-cpu-moe 36                            # ...menos os experts de 36 camadas
-c 102400                                 # 100k de contexto
-np 1                                     # 1 slot (o contexto inteiro para uma conversa)
-b 4096 -ub 2048                          # batch lógico / físico
-t 4 -tb 8                                # threads geração / prompt
-fa on                                    # flash attention
-ctk q8_0 -ctv q8_0                       # KV cache quantizado
--cache-ram 4096                          # 4 GB de cache de prompt na RAM
--chat-template-kwargs '{"reasoning_effort":"low"}'
--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0
--host 0.0.0.0 --port 8080
```

Com `DRAFTER=1`, entra também:

```bash
-md /models/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf --spec-type draft-mtp --spec-draft-n-max 3
```

O container roda com `--gpus all --ulimit memlock=-1:-1 --init --rm`.

---

## Benchmarks

Todos na máquina de teste, com UD-IQ2_XXS e o servidor já aquecido.

### Geração (decode), 100k de contexto, `-t 4 -tb 8`

| `--n-cpu-moe` | Geração | VRAM no pico |
|---:|---:|---:|
| 42 (v1) | ~18,2 t/s | — |
| 40 | 18,2 t/s | — |
| **36** | **20,4 t/s** | **5 646 MiB** |
| 35 | OOM no warm-up | — |

`-t 8` não ajuda: a geração usa ~3,2 dos 8 cores e é limitada pela **banda de memória**, não pelo número de threads.

### Prefill × contexto × `-ub` (v1, prompt de ~1,4k tokens)

| Contexto | `-ub` | Prefill | VRAM |
|---:|---:|---:|---:|
| 204 800 | 512 | 155,0 tok/s | 5 418 MiB |
| 184 320 | 1024 | 174,7 tok/s | 5 476 MiB |
| 147 456 | 2048 | 194,5 tok/s | 5 402 MiB |
| 65 536 | 4096 | 200,2 tok/s | 4 174 MiB |

O prefill é limitado pela GPU (97% de uso, ~1 núcleo de CPU), e o teto nesta placa fica em torno de 200 tok/s em prompts curtos. Acima de ~5 600 MiB usados, a requisição estoura.

Na v2 (100k, `-ub 2048`), com prompt de ~3k tokens: **~237–240 tok/s**.

### Tempo de prefill de um prompt cheio

Custo por token ≈ `4,5 ms + 1,7e-7 s × N` (N = tokens já no contexto):

| Contexto cheio | Tempo de prefill |
|---:|---:|
| 32k | ~4 min |
| 100k | ~22 min |
| 120k | ~30 min |
| 147k | ~41 min |

---

## Testando a API

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-ud-iq2_xxs",
    "messages": [{"role": "user", "content": "Explique MoE em 3 frases."}]
  }'
```

Funciona com qualquer cliente OpenAI. Use `base_url = http://localhost:8080/v1` e qualquer string como API key.

---

## Problemas comuns

| Sintoma | Causa / solução |
|---|---|
| OOM / `cudaMalloc failed` na carga ou no warm-up | Suba o `N_CPU_MOE` (ex.: 38 ou 40) ou reduza o `CTX` |
| A primeira requisição depois do boot demora ~2 min | É o warm-up do backend CUDA, não o disco. As seguintes saem na velocidade normal |
| `request (N tokens) exceeds the available context size` | O prompt mais o espaço da resposta passou do `CTX`. Corte o prompt ou suba o `CTX` |
| Máquina travando, disco a 100% | Pouca RAM livre, e sem swap o mmap fica relendo o disco o tempo todo. Feche o que estiver rodando ou use um quant menor |
| Erro ao carregar o modelo (arquitetura desconhecida) | A imagem local está velha. Rode `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda` |
| Download caiu no meio | Rode o script de novo. O `curl --continue-at -` retoma de onde parou |
