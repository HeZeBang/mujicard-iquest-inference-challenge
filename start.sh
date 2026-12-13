#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T_START=$(date +%s)
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,::1}" no_proxy="${no_proxy:-127.0.0.1,localhost,::1}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CACHE_BASE="${Q1_CACHE_DIR:-/tmp/q1_cache_${UID:-0}}"
export TRITON_CACHE_MANAGER="${TRITON_CACHE_MANAGER:-q1_engine.cache:LocalCache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_BASE}/triton}"
export TRITON_DUMP_DIR="${TRITON_DUMP_DIR:-${CACHE_BASE}/triton_dump}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${CACHE_BASE}/inductor}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${CACHE_BASE}/cuda}"
mkdir -p "${TRITON_CACHE_DIR}" "${TRITON_DUMP_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${CUDA_CACHE_PATH}" 2>/dev/null || true
export Q1_DIST_BACKEND="${Q1_DIST_BACKEND:-gloo}"
export Q1_NVLS_ALLREDUCE="${Q1_NVLS_ALLREDUCE:-1}"
export Q1_W4_CODEBOOK="${Q1_W4_CODEBOOK:-e2m1}"
export Q1_W4_NORM_EQ="${Q1_W4_NORM_EQ:-joint}"
export Q1_MOE_W4_FP8_LAYERS="${Q1_MOE_W4_FP8_LAYERS:-auto_e2m1_fast}"
export Q1_W4_TP4_GU_MODE="${Q1_W4_TP4_GU_MODE:-base}"
export Q1_W4_TP4_DN_MODE="${Q1_W4_TP4_DN_MODE:-burst64}"
export Q1_DENSE_SWIZ="${Q1_DENSE_SWIZ:-1}"
export Q1_PDL="${Q1_PDL:-1}"
export Q1_MTP_FP8="${Q1_MTP_FP8:-1}"
export Q1_MTP_EH_BF16="${Q1_MTP_EH_BF16:-1}"
export Q1_MTP_EH_SPLIT="${Q1_MTP_EH_SPLIT:-1}"
export Q1_TARGET_LM_FUSED="${Q1_TARGET_LM_FUSED:-1}"
export Q1_MTP_LM_FUSED="${Q1_MTP_LM_FUSED:-1}"
export Q1_MTP_SHARE_LM_HEAD="${Q1_MTP_SHARE_LM_HEAD:-1}"
export Q1_MTP_AUX_OVERLAP="${Q1_MTP_AUX_OVERLAP:-1}"
export Q1_MTP_TREE="${Q1_MTP_TREE:-0}"
export Q1_DYN_K="${Q1_DYN_K:-0}"
export Q1_NUM_SPEC="${Q1_NUM_SPEC:-5}"
export Q1_SUFFIX_V12="${Q1_SUFFIX_V12:-1}"
export Q1_SUFFIX_HYBRID="${Q1_SUFFIX_HYBRID:-1}"
export Q1_ROUTER_1K="${Q1_ROUTER_1K:-1}"
export Q1_ATTN_PREQUANT_Q="${Q1_ATTN_PREQUANT_Q:-1}"
export Q1_MOE_DIRECT_IN_F32="${Q1_MOE_DIRECT_IN_F32:-1}"
export Q1_AR_L2_PREFETCH="${Q1_AR_L2_PREFETCH:-2}"
export Q1_ATTN_S2_L2PF="${Q1_ATTN_S2_L2PF:-1}"
export Q1_MTP_W4_GEMV="${Q1_MTP_W4_GEMV:-1}"
export Q1_MTP_DIRECT_F32="${Q1_MTP_DIRECT_F32:-1}"
export Q1_MTP_BPE_SHORTLIST="${Q1_MTP_BPE_SHORTLIST:-0}"
export Q1_TARGET_LM_INT4="${Q1_TARGET_LM_INT4:-0}"
export Q1_MTP_LM_INT4="${Q1_MTP_LM_INT4:-0}"
export Q1_ASYNC_STEP="${Q1_ASYNC_STEP:-1}"
export Q1_THINK_CAP="${Q1_THINK_CAP:-0}"
export Q1_MAX_TOKENS_CAP="${Q1_MAX_TOKENS_CAP:-2000}"
export Q1_REP_STOP="${Q1_REP_STOP:-1}"
export Q1_REP_MIN_TOKENS="${Q1_REP_MIN_TOKENS:-512}"
export Q1_DEV_CACHE_DIR="${Q1_DEV_CACHE_DIR:-}"
export Q1_LOADER_NUM_INSTANCES="${Q1_LOADER_NUM_INSTANCES:-2}"
export Q1_LOADER_IPC_MIRROR="${Q1_LOADER_IPC_MIRROR:-1}"
export Q1_LOADER_BUF_MB="${Q1_LOADER_BUF_MB:-256}"
export Q1_LOADER_STAGE_SLOTS="${Q1_LOADER_STAGE_SLOTS:-4}"
export Q1_W4_TP_MAX_T="${Q1_W4_TP_MAX_T:-72}"
export Q1_FP8_TP_MAX_T="${Q1_FP8_TP_MAX_T:-64}"
export Q1_EXT_BUILD_DIR="${Q1_EXT_BUILD_DIR:-${CACHE_BASE}/ext_build}"
mkdir -p "${Q1_EXT_BUILD_DIR}" 2>/dev/null || true
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0a}"
export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
if [[ "${Q1_LOADER_IPC_MIRROR}" != "0" && "${Q1_LOADER_NUM_INSTANCES}" == "2" ]]; then
export Q1_LOADER_THREADS="${Q1_LOADER_THREADS:-12}"
else
export Q1_LOADER_THREADS="${Q1_LOADER_THREADS:-4}"
fi
export Q1_LORA_DIR="${Q1_LORA_DIR:-}"
export Q1_LORA_SCALE="${Q1_LORA_SCALE:-1.0}"
Q1_COLDSTART_PACK="${Q1_COLDSTART_PACK:-${ROOT}/q1_engine/finals_selfproof_inthink_v8_220kb.jsonl.bz2}"
Q1_COLDSTART_LORA_SCALE="${Q1_COLDSTART_LORA_SCALE:-0.53}"
Q1_COLDSTART_LORA_STEPS="${Q1_COLDSTART_LORA_STEPS:-84}"
Q1_COLDSTART_PACK_TOKENS="${Q1_COLDSTART_PACK_TOKENS:-8192}"
Q1_COLDSTART_CKPT_EVERY="${Q1_COLDSTART_CKPT_EVERY:-0}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${PATH}"
VENV_DIR="${UV_PROJECT_ENVIRONMENT:-${ROOT}/.venv}"
if [[ -d "${VENV_DIR}" || -n "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
if [[ -x "${VENV_DIR}/bin/python" ]]; then
VENV_DIR="$(cd "${VENV_DIR}" && pwd)"
PYTHON_BIN="${VENV_DIR}/bin/python"
export PATH="${VENV_DIR}/bin:${PATH}"
IMAGE_SITES="$(/usr/bin/python3 -I -c 'import sys; print(":".join(p for p in sys.path if "dist-packages" in p or "site-packages" in p))')"
export PYTHONPATH="${ROOT}:${VENV_DIR}/lib/python3.12/site-packages:${IMAGE_SITES}"
fi
fi
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
export PYTHONPATH="${PYTHONPATH:-${ROOT}}"
if [[ "${1:-}" == "--check" ]]; then
for tool in ninja c++ "${CUDA_HOME}/bin/nvcc"; do command -v "${tool}"; done
exec env -u LD_PRELOAD "${PYTHON_BIN}" -c 'import sys, torch, triton, cutlass.cute, numpy, safetensors, tokenizers, serve_q1, serve_2xtp4, q1_engine.cache, q1_engine.coldstart_lora, q1_engine.eagle2_tree
assert torch.version.cuda and torch.distributed.is_nccl_available() and torch.distributed.is_gloo_available()
print("CHECK_OK", sys.executable, torch.__version__, torch.version.cuda, triton.__version__, numpy.__version__, safetensors.__version__, tokenizers.__version__)'
fi
ROUTER_HOST="0.0.0.0"
ROUTER_PORT="8000"
API_KEY_VAL="${API_KEY:-}"
MODEL_DIR=""
HAS_MTP_ARG=0
HAS_SPEC_ARG=0
BACKEND_MAX_BATCH="${Q1_TP4_MAX_BATCH_SIZE:-1}"
BACKEND_PORT_0="${Q1_TP4_PORT_0:-8101}"
BACKEND_PORT_1="${Q1_TP4_PORT_1:-8102}"
MASTER_PORT_0="${Q1_TP4_MASTER_PORT_0:-29521}"
MASTER_PORT_1="${Q1_TP4_MASTER_PORT_1:-29522}"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
case "$1" in
--host) ROUTER_HOST="$2"; shift 2 ;;
--host=*) ROUTER_HOST="${1#*=}"; shift ;;
--port) ROUTER_PORT="$2"; shift 2 ;;
--port=*) ROUTER_PORT="${1#*=}"; shift ;;
--api-key) API_KEY_VAL="$2"; shift 2 ;;
--api-key=*) API_KEY_VAL="${1#*=}"; shift ;;
--max-batch-size) BACKEND_MAX_BATCH="$2"; shift 2 ;;
--max-batch-size=*) BACKEND_MAX_BATCH="${1#*=}"; shift ;;
--model) MODEL_DIR="$2"; EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
--model=*) MODEL_DIR="${1#*=}"; EXTRA_ARGS+=("$1"); shift ;;
--mtp) HAS_MTP_ARG=1; EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
--no-mtp) HAS_MTP_ARG=1; EXTRA_ARGS+=("$1"); shift ;;
--mtp=*) HAS_MTP_ARG=1; EXTRA_ARGS+=("$1"); shift ;;
--num-spec-tokens) HAS_SPEC_ARG=1; EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
--num-spec-tokens=*) HAS_SPEC_ARG=1; EXTRA_ARGS+=("$1"); shift ;;
*) EXTRA_ARGS+=("$1"); shift ;;
esac
done
MTP_ARGS=()
if [[ "${HAS_MTP_ARG}" -eq 0 && -n "${MODEL_DIR}" && -d "${MODEL_DIR}/mtp" ]]; then
MTP_ARGS=(--mtp "${MODEL_DIR}/mtp")
fi
SPEC_ARGS=()
if [[ "${HAS_SPEC_ARG}" -eq 0 ]]; then
SPEC_ARGS=(--num-spec-tokens "${Q1_NUM_SPEC}")
fi
SAN_UNSET=(-u LD_PRELOAD -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY)
PID0=""
PID1=""
ROUTER_PID=""
CS_PID=""
IPC_DIR_OWNED=0
CS_LORA_DIR=""
CS_LORA_OWNED=0
_kill_tree() {
local sig="$1" pid="$2"
[[ -n "${pid}" ]] || return 0
command -v pkill >/dev/null 2>&1 && pkill -"${sig}" -P "${pid}" 2>/dev/null || true
kill -"${sig}" "${pid}" 2>/dev/null || true
}
cleanup() {
local rc=$?
trap - EXIT INT TERM
local pids=("${ROUTER_PID}" "${PID0}" "${PID1}" "${CS_PID}")
for pid in "${pids[@]}"; do _kill_tree TERM "${pid}"; done
local i alive
for i in 1 2 3 4 5 6; do
alive=0
for pid in "${pids[@]}"; do [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && { alive=1; break; }; done
[[ "${alive}" -eq 0 ]] && break
sleep 0.5
done
for pid in "${pids[@]}"; do _kill_tree KILL "${pid}"; done
wait 2>/dev/null || true
[[ "${IPC_DIR_OWNED}" -eq 1 && -n "${Q1_LOADER_IPC_DIR:-}" ]] && rm -rf "${Q1_LOADER_IPC_DIR}" 2>/dev/null || true
[[ "${CS_LORA_OWNED}" -eq 1 && -n "${CS_LORA_DIR}" ]] && rm -rf "${CS_LORA_DIR}" 2>/dev/null || true
exit "${rc}"
}
trap cleanup EXIT INT TERM
if [[ "${Q1_SKIP_PREBUILD:-0}" != "1" ]]; then
env "${SAN_UNSET[@]}" \
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
"${PYTHON_BIN}" -m q1_engine.build_ext --active-only --jobs "${Q1_BUILD_JOBS:-9}" --build-dir "${Q1_EXT_BUILD_DIR}"
fi
AUTH_ARGS=()
if [[ -n "${API_KEY_VAL}" ]]; then
AUTH_ARGS=(--api-key "${API_KEY_VAL}")
fi
TORCHRUN_SNIPPET='
import signal, sys
from torch.distributed.run import main
if signal.getsignal(signal.SIGHUP) == signal.SIG_IGN:
    _sig = signal.signal
    signal.signal = lambda s, h: signal.SIG_IGN if s == signal.SIGHUP else _sig(s, h)
sys.exit(main())
'
SHM_BASE="/tmp"
[[ -d /dev/shm && -w /dev/shm ]] && SHM_BASE="/dev/shm"
if [[ "${Q1_COLDSTART_ENABLE:-1}" != "0" && -z "${Q1_LORA_DIR}" && -n "${MODEL_DIR}" && -n "${Q1_COLDSTART_PACK}" && -r "${Q1_COLDSTART_PACK}" ]]; then
REM_BUDGET=$(( ${Q1_TOTAL_COLDSTART_BUDGET:-1140} - ($(date +%s) - T_START) - ${Q1_SERVE_INIT_RESERVE:-240} ))
if [[ "${REM_BUDGET}" -lt 60 ]]; then
echo "[COLDSTART] WARNING: Only ${REM_BUDGET}s left before serve reserve; skipping Stage 1 LoRA (using base BF16)" >&2
else
if [[ -n "${Q1_COLDSTART_LORA_DIR:-}" ]]; then CS_LORA_DIR="${Q1_COLDSTART_LORA_DIR}"; else CS_LORA_DIR="${SHM_BASE}/q1_cs_lora_$$"; CS_LORA_OWNED=1; fi
rm -rf "${CS_LORA_DIR}" && mkdir -p "${CS_LORA_DIR}"
CS_PORT="${Q1_COLDSTART_MASTER_PORT:-29529}"
CS_TIMEOUT="${Q1_COLDSTART_TIMEOUT:-600}"
[[ "${CS_TIMEOUT}" -gt "${REM_BUDGET}" ]] && CS_TIMEOUT="${REM_BUDGET}"
CS_TB="${Q1_COLDSTART_TRAIN_BUDGET:-480}"
MAX_TB=$(( CS_TIMEOUT > 60 ? CS_TIMEOUT - 45 : 15 ))
[[ "${CS_TB}" -gt "${MAX_TB}" ]] && CS_TB="${MAX_TB}"
echo "[COLDSTART] Stage 1: 8xH200 Attn LoRA on ${Q1_COLDSTART_PACK} -> ${CS_LORA_DIR} (steps=${Q1_COLDSTART_LORA_STEPS}, scale=${Q1_COLDSTART_LORA_SCALE}, budget=${CS_TB}s, timeout=${CS_TIMEOUT}s)"
set +e
timeout -k 30 "${CS_TIMEOUT}" env "${SAN_UNSET[@]}" -u API_KEY \
Q1_LOADER_NUM_INSTANCES=1 Q1_LOADER_IPC_MIRROR=0 Q1_LOADER_DROP_CACHE=0 \
Q1_TRAIN_DIST_BACKEND="${Q1_TRAIN_DIST_BACKEND:-nccl}" \
NCCL_NVLS_ENABLE="${Q1_TRAIN_NCCL_NVLS:-0}" GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo \
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
"${PYTHON_BIN}" -c "${TORCHRUN_SNIPPET}" \
--nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port="${CS_PORT}" \
-m q1_engine.coldstart_lora \
--model "${MODEL_DIR}" --data "${Q1_COLDSTART_PACK}" --out-dir "${CS_LORA_DIR}" \
--lora-rank 32 --alpha 64 --lr 1.2e-4 \
--train-router --router-lr 2e-5 --kl-coef 0.008 --epochs 3 \
--max-steps "${Q1_COLDSTART_LORA_STEPS}" \
--pack-max-tokens "${Q1_COLDSTART_PACK_TOKENS}" \
--ckpt-every "${Q1_COLDSTART_CKPT_EVERY}" \
--cache-ref-hidden --time-budget "${CS_TB}" --seed 42 &
CS_PID=$!; wait "${CS_PID}"; CS_RC=$?; CS_PID=""
set -e
if [[ "${CS_RC}" -eq 0 && -s "${CS_LORA_DIR}/lora_adapter.safetensors" && -s "${CS_LORA_DIR}/lora_config.json" ]]; then
export Q1_LORA_DIR="${CS_LORA_DIR}" Q1_LORA_SCALE="${Q1_COLDSTART_LORA_SCALE}"
else
echo "[COLDSTART] WARNING: Stage 1 LoRA failed/timed out (rc=${CS_RC}) or missing artifacts; falling back to base BF16 weights" >&2
rm -rf "${CS_LORA_DIR}" 2>/dev/null || true
export Q1_LORA_DIR=""
fi
fi
fi
if [[ "${Q1_LOADER_IPC_MIRROR}" != "0" && "${Q1_LOADER_NUM_INSTANCES}" == "2" ]]; then
if [[ -z "${Q1_LOADER_IPC_DIR:-}" ]]; then
export Q1_LOADER_IPC_DIR="${SHM_BASE}/q1_ipc_mirror_$$_$(date +%s%N)"
IPC_DIR_OWNED=1
fi
mkdir -p "${Q1_LOADER_IPC_DIR}"
fi
env "${SAN_UNSET[@]}" -u API_KEY \
Q1_LOADER_INSTANCE_ID=0 \
GLOO_SOCKET_IFNAME=lo \
NCCL_SOCKET_IFNAME=lo \
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
"${PYTHON_BIN}" -c "${TORCHRUN_SNIPPET}" \
--nnodes=1 --nproc_per_node=4 --master_addr=127.0.0.1 --master_port="${MASTER_PORT_0}" \
"${ROOT}/serve_q1.py" \
--host 127.0.0.1 --port "${BACKEND_PORT_0}" \
--gpu-offset 0 \
--max-batch-size "${BACKEND_MAX_BATCH}" \
--early-stop-boxed \
"${SPEC_ARGS[@]}" \
"${MTP_ARGS[@]}" \
"${EXTRA_ARGS[@]}" &
PID0=$!
env "${SAN_UNSET[@]}" -u API_KEY \
Q1_LOADER_INSTANCE_ID=1 \
GLOO_SOCKET_IFNAME=lo \
NCCL_SOCKET_IFNAME=lo \
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
"${PYTHON_BIN}" -c "${TORCHRUN_SNIPPET}" \
--nnodes=1 --nproc_per_node=4 --master_addr=127.0.0.1 --master_port="${MASTER_PORT_1}" \
"${ROOT}/serve_q1.py" \
--host 127.0.0.1 --port "${BACKEND_PORT_1}" \
--gpu-offset 4 \
--max-batch-size "${BACKEND_MAX_BATCH}" \
--early-stop-boxed \
"${SPEC_ARGS[@]}" \
"${MTP_ARGS[@]}" \
"${EXTRA_ARGS[@]}" &
PID1=$!
env "${SAN_UNSET[@]}" \
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
"${PYTHON_BIN}" "${ROOT}/serve_2xtp4.py" \
--host "${ROUTER_HOST}" --port "${ROUTER_PORT}" \
--backends "http://127.0.0.1:${BACKEND_PORT_0},http://127.0.0.1:${BACKEND_PORT_1}" \
--max-inflight-per-backend "${Q1_ROUTER_PREQUEUE:-${BACKEND_MAX_BATCH}}" \
"${AUTH_ARGS[@]}" &
ROUTER_PID=$!
wait -n "${PID0}" "${PID1}" "${ROUTER_PID}"
