#!/usr/bin/env bash
# Qwen4-35B-A3B — perfil Unsloth (quants UD-*) para GTX 1660 (6 GB) + 31 GB de RAM.
# v2 — ajustado depois de benchmark real na maquina (dez/2026).
#
# Diferencas em relacao ao v1:
#   - CTX padrao 102400 (100k) em vez de 147456. O prefill e quadratico no
#     contexto (atencao na GPU): o prompt cheio cai de ~41 min (147k) para ~22 min
#     (100k). E libera memoria: o KV q8_0 ocupa ~17-22 MiB por 1k tokens e e
#     pre-alocado no load; 147k->100k libera ~1,1 GB de VRAM.
#   - N_CPU_MOE padrao calibrado para 100k: com a VRAM liberada, 4 camadas de
#     experts MoE passam para a GPU (UD-IQ2_XXS: 42 -> 36). Medido em 100k,
#     -t 4 -tb 8: geracao 18,2 -> 20,4 t/s (+11%); VRAM pico 5646 MiB (500 MiB de
#     folga). ncmoe 35 estoura a VRAM no warm-up (OOM) — nao desca sem testar.
#   - -t 8 nao ajuda: a geracao ja satura os 4 threads (~3,2 cores de 8) e e
#     limitada por banda de memoria, nao por threads. Mantido -t 4 -tb 8.
#   - Atencao: a primeira requisicao depois de cada boot e sempre lenta (~2 min
#     para decodificar 200 tokens), e warm-up do backend CUDA, nao disco.
#   - O cliente precisa enviar prompt <= CTX (incluindo espaco para a resposta).
#     Prompt maior e rejeitado com "request (N tokens) exceeds the available
#     context size".
#
# Este e o irmao do qwen4-docker.sh, mas em vez de fixar um arquivo ele escolhe
# o quant pelo nome (QUANT=...) e sabe baixar so o que precisa do repo da Unsloth.
#
# Por que Unsloth e nao ggml-org: o repo oficial so tem Q2_K / Q4_K_M / Q8_0, e os
# tres ficam entre 33 GB e 49 GB por causa da tabela PLE. A Unsloth publica UD-*
# (unsloth dynamic), que comprime a PLE junto e desce ate 21 GB.
#
# Tamanhos totais (2 shards, PLE incluso) e o que cabe nos 31 GB:
#   UD-IQ1_S     21.3 GB   qualidade baixa, so se nao houver alternativa
#   UD-IQ1_M     22.4 GB   idem
#   UD-IQ2_XXS   23.4 GB   <- padrao, mesmo tamanho do seu Qwen3.6 Q4_K_M
#   UD-IQ2_XS    24.5 GB   um pouco melhor, mais apertado
#   UD-IQ2_S     25.5 GB
#   UD-IQ2_M     26.6 GB
#   UD-Q2_K_XL   27.7 GB   teto pratico; exige fechar tudo que roda
#   UD-IQ3_XXS   28.7 GB   nao cabe com o desktop aberto
#   UD-IQ3_S     29.8 GB   nao cabe
#   UD-Q4_K_M    35.2 GB   nao cabe
#
# Uso:
#   ./qwen4-unsloth-v2.sh                               # UD-IQ2_XXS, 100k de ctx, 8080
#   QUANT=UD-Q2_K_XL ./qwen4-unsloth-v2.sh              # mais qualidade
#   CTX=65536 ./qwen4-unsloth-v2.sh                     # contexto menor, libera mais VRAM
#   CTX=122880 N_CPU_MOE=37 ./qwen4-unsloth-v2.sh       # 120k (cabe 3 layers na GPU)
#   UB=1024 ./qwen4-unsloth-v2.sh                       # menos split no prompt, mais VRAM
#   AUTO_DOWNLOAD=0 ./qwen4-unsloth-v2.sh               # nao baixa, so avisa o que falta
#   DRAFTER=1 ./qwen4-unsloth-v2.sh                     # + MTP especulativo
#   N_CPU_MOE=40 ./qwen4-unsloth-v2.sh                  # mais seguro/alivia a GPU
#
# Se o .gguf do quant nao estiver no disco, ele e baixado por curl antes de subir
# (AUTO_DOWNLOAD=1 e o padrao; rodar de novo depois de uma queda retoma o download).

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/ai_models}"
REPO="${REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
QUANT="${QUANT:-UD-IQ2_XXS}"
NAME="${NAME:-qwen4-unsloth}"
PORT="${PORT:-8080}"
IMAGE="${IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"

# 100k com -ub 2048. O prefill e limitado pela GPU (atencao quadratica no
# contexto; acima de ~26k tokens ela domina). Curva medida no v1 (147k):
#   custo por token ~ 4,5 ms + 1,7e-7 s * N   (N = tokens ja no contexto)
#   prompt cheio: 147k ~41 min | 120k ~30 min | 100k ~22 min | 32k ~4 min
# Medido quente em 100k (-c 102400, -ub 2048):
#   prompt ~3k tokens -> ~237-240 tok/s
#   geracao            -> 20,4 t/s com N_CPU_MOE=36 (18,2 t/s com 40)
# O KV q8_0 custa ~17-22 MiB por 1k tokens (o modelo e hibrido: so 1 a cada 4
# camadas tem atencao completa) e e pre-alocado no load. 102400 ocupa ~1,8 GB
# de VRAM. O modelo aceita ate 1048576 de contexto treinado, entao ate la nao ha
# extensao de RoPE nem perda de qualidade.
CTX="${CTX:-102400}"
THREADS="${THREADS:-4}"
THREADS_BATCH="${THREADS_BATCH:-8}"
# ub maior = mais tokens por chamada de GPU (prefill mais rapido) e mais VRAM de
# buffer de computacao, que sai do KV cache. Nao muda qualidade.
UB="${UB:-2048}"
# vazio = mmap (padrao do llama.cpp). "none" le o modelo inteiro para a RAM
# (aviso do proprio llama.cpp recomenda isso com experts na CPU).
LOAD_MODE="${LOAD_MODE:-}"
# vazio = calculado a partir do quant
N_CPU_MOE="${N_CPU_MOE:-}"
NGL="${NGL:-99}"
DRAFTER="${DRAFTER:-}"

die() { echo "erro: $*" >&2; exit 1; }

# --- tamanho por quant e ajuste automatico --------------------------------
# def_moe calibrado para CTX=102400 (6 GB de VRAM): v1 usava 147k e deixava todos
# os experts na CPU; em 100k sobram ~1,1 GB e da para por 4-6 camadas na GPU.
# Validado so para UD-IQ2_XXS (36); os demais sao estimativa conservadora
# (v1 - 6). Se mudar de quant/CTX, confira a VRAM antes de baixar mais.
case "$QUANT" in
  UD-IQ1_S)   size_gb=21.3; def_moe=32 ;;
  UD-IQ1_M)   size_gb=22.4; def_moe=34 ;;
  UD-IQ2_XXS) size_gb=23.4; def_moe=36 ;;
  UD-IQ2_XS)  size_gb=24.5; def_moe=38 ;;
  UD-IQ2_S)   size_gb=25.5; def_moe=40 ;;
  UD-IQ2_M)   size_gb=26.6; def_moe=42 ;;
  UD-Q2_K_XL) size_gb=27.7; def_moe=46 ;;
  UD-IQ3_XXS) size_gb=28.7; def_moe=50 ;;
  UD-IQ3_S)   size_gb=29.8; def_moe=54 ;;
  *) die "quant desconhecido: $QUANT (veja a lista no topo do script)" ;;
esac

[[ -n "$N_CPU_MOE" ]] || N_CPU_MOE="$def_moe"

# O llama.cpp le o modelo inteiro a partir do shard 1; os demais vem sozinhos.
MODEL="${MODEL:-Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf}"
QUANT_DIR="$MODEL_DIR/$QUANT"
MODEL_PATH="$QUANT_DIR/$MODEL"

command -v docker >/dev/null || die "docker nao encontrado no PATH"

for arg in "$@"; do
  case "$arg" in
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *) die "argumento desconhecido: $arg (use --help)" ;;
  esac
done

# --- download por curl ----------------------------------------------------
# Sem huggingface-cli/hf: a API /tree lista o que existe na pasta do quant e
# /resolve/main/<path> serve o arquivo. O -C - retoma de onde parou, entao
# rodar de novo depois de uma queda nao rebaixa o que ja veio.
# HF_TOKEN=... so e necessario em repos com acesso restrito.
HF_BASE="${HF_BASE:-https://huggingface.co}"

hf_url() {
  local path="$1"
  path=$(printf '%s' "$path" | sed -e 's| |%20|g')
  printf '%s/%s/resolve/main/%s' "$HF_BASE" "$REPO" "$path"
}

# caminhos dos arquivos dentro de uma pasta do repo
hf_list() {
  curl -fsSL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} \
    "$HF_BASE/api/models/$REPO/tree/main/$1" \
  | grep -o '"path":"[^"]*"' \
  | sed -e 's/^"path":"//' -e 's/"$//'
}

# tamanho remoto em bytes (0 se a resposta nao informar)
hf_size() {
  curl -fsSIL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} "$1" \
  | awk 'BEGIN { IGNORECASE = 1 } /^content-length:/ { n = $2 + 0 } END { print n + 0 }'
}

# baixa um arquivo, pulando se ja estiver com o tamanho certo
hf_get() {
  local path="$1" url want have
  url=$(hf_url "$path")
  want=$(hf_size "$url" || echo 0)
  have=0
  if [[ -f "$MODEL_DIR/$path" ]]; then
    have=$(stat -c %s "$MODEL_DIR/$path")
  fi
  if (( want > 0 && have == want )); then
    echo "ok, ja completo: $path" >&2
    return 0
  fi
  if (( want > 0 && have > want )); then
    rm -f "$MODEL_DIR/$path"   # resto de download corrompido
  fi
  mkdir -p "$MODEL_DIR/$(dirname "$path")"
  echo "baixando $path (~$(( want / 1048576 )) MB) ..." >&2
  curl -fL --retry 5 --retry-delay 2 --continue-at - \
    ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} \
    -o "$MODEL_DIR/$path" "$url"
}

# baixa tudo que estiver sob o prefixo (ex: UD-IQ2_XXS) em $MODEL_DIR
hf_download() {
  local prefix="$1" files path
  files=$(hf_list "$prefix") || die "nao consegui listar $REPO/$prefix"
  [[ -n "$files" ]] || die "nada para baixar em $REPO/$prefix"
  while IFS= read -r path; do
    hf_get "$path"
  done <<< "$files"
}

# --- download opcional ----------------------------------------------------
if [[ ! -f "$MODEL_PATH" ]]; then
  if [[ "$AUTO_DOWNLOAD" == "1" ]]; then
    echo "baixando $REPO/$QUANT (~${size_gb} GB) em $QUANT_DIR ..." >&2
    hf_download "$QUANT"
  else
    cat >&2 <<EOF
modelo nao encontrado: $MODEL_PATH

rode de novo com AUTO_DOWNLOAD=1, ou baixe manualmente:
  Q=$QUANT
  for s in 00001 00002; do
    f="Qwen4-35B-A3B-\$Q-\$s-of-00002.gguf"
    curl -fL --create-dirs -C - -o "$MODEL_DIR/\$Q/\$f" \\
      "$HF_BASE/$REPO/resolve/main/\$Q/\$f"
  done

alternativa: mover o .gguf para $QUANT_DIR
EOF
    exit 1
  fi
fi
[[ -f "$MODEL_PATH" ]] || die "download nao produziu $MODEL_PATH"

# --- memoria --------------------------------------------------------------
avail_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
need_mb=$(awk -v s="$size_gb" 'BEGIN {printf "%d", (s + 2) * 1024}')
if (( avail_mb < need_mb )); then
  echo "aviso: ${avail_mb} MB disponiveis, este quant pede ~${need_mb} MB." >&2
  echo "       sem swap, o mmap vai thrashar. feche outros programas ou use um quant menor." >&2
  echo "       seguindo em 10s... (Ctrl-C para abortar)" >&2
  sleep 10
fi

# --- imagem ---------------------------------------------------------------
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "imagem ausente, baixando $IMAGE ..." >&2
  docker pull "$IMAGE"
else
  echo "nota: imagem local de $IMAGE; se o Qwen4 falhar no load, rode 'docker pull $IMAGE'." >&2
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true

# --- argumentos -----------------------------------------------------------
args=(
  -m "/models/$QUANT/$MODEL"
  --alias "qwen4-35b-a3b-${QUANT,,}"
  --jinja
  -ngl "$NGL"
  --n-cpu-moe "$N_CPU_MOE"
  -c "$CTX"
  -np 1
  -b 4096 -ub "$UB"
  -t "$THREADS" -tb "$THREADS_BATCH"
  -fa on
  -ctk q8_0 -ctv q8_0
  --cache-ram 4096
  --chat-template-kwargs '{"reasoning_effort":"low"}'
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0
  --host 0.0.0.0 --port 8080
)
if [[ -n "$LOAD_MODE" ]]; then
  args+=( --load-mode "$LOAD_MODE" )
fi

# DRAFTER=1 usa o MTP oficial da Unsloth; DRAFTER=<arquivo> aceita um local
if [[ -n "$DRAFTER" ]]; then
  if [[ "$DRAFTER" == "1" ]]; then
    DRAFTER="MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
  fi
  [[ -f "$MODEL_DIR/$DRAFTER" ]] || {
    if [[ "$AUTO_DOWNLOAD" == "1" ]]; then
      echo "baixando drafter $DRAFTER ..." >&2
      hf_get "$DRAFTER"
    else
      die "drafter ausente: $MODEL_DIR/$DRAFTER (use AUTO_DOWNLOAD=1)"
    fi
  }
  args+=( -md "/models/$DRAFTER" --spec-type draft-mtp --spec-draft-n-max 3 )
  echo "MTP especulativo ativo ($DRAFTER)"
fi

# --- sobe -----------------------------------------------------------------
echo "subindo $NAME: $QUANT (${size_gb} GB) na porta $PORT"
echo "  ctx $CTX | n-cpu-moe $N_CPU_MOE | alias qwen4-35b-a3b-${QUANT,,}"
echo "  API: http://localhost:$PORT/v1"
echo

exec docker run --rm --init --name "$NAME" --gpus all -p "$PORT:8080" \
  --ulimit memlock=-1:-1 \
  -v "$MODEL_DIR":/models:ro \
  "$IMAGE" "${args[@]}"
