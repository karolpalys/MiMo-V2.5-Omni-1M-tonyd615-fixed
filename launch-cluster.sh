#!/usr/bin/env bash
# =============================================================================
# MiMo-V2.5 Omni · TP=2 · 1M context · NVFP4-KV on 2x DGX Spark  —  FIXED launcher
# Run this from the HEAD node. It performs the full end-to-end bring-up with all
# five environment fixes baked in (see README "Fixes"). Idempotent: it tears down
# any previous instance first.
#
#   ./launch-cluster.sh                       # 1M ctx, thinking OFF (default)
#   ENABLE_THINKING=true ./launch-cluster.sh  # serve with reasoning ON by default
#   GPU_MEMORY_UTILIZATION=0.80 MAX_MODEL_LEN=262144 ./launch-cluster.sh   # OOM-safe fallback
# =============================================================================
set -uo pipefail

# ============================ CONFIG — EDIT THESE ============================
HEAD_ROCE_IP="${HEAD_ROCE_IP:-10.20.20.1}"      # THIS (head) node's RoCE/cluster IP
WORKER_ROCE_IP="${WORKER_ROCE_IP:-10.20.20.2}"  # the worker node's RoCE/cluster IP
ROCE_IFACE="${ROCE_IFACE:-enP2p1s0f0np0}"       # RoCE NIC name, SAME on both nodes (check: ip -br addr)
MODELS_DIR="${MODELS_DIR:-$HOME/models}"        # holds MiMo-V2.5-NVFP4/ — must exist on BOTH nodes
MODEL_SUBDIR="${MODEL_SUBDIR:-MiMo-V2.5-NVFP4}"
IMAGE="${IMAGE:-ghcr.io/tonyd2wild/mimo-v2.5-tp2-1m-nvfp4kv:20260620}"
CONTAINER="${CONTAINER:-vllm_mimo_tp2}"
PORT="${PORT:-8000}"
SSH_WORKER="${SSH_WORKER:-$WORKER_ROCE_IP}"     # ssh target for worker — use the RoCE IP, NOT a WiFi hostname
# ---- tuning (override via env) ----
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1000000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.84}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"     # default serving reasoning mode (per-request override still works)
# ========================== END CONFIG ======================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RC_IN="cd /workspace/recipe/recipe && source env.sh && export GLOO_SOCKET_IFNAME=$ROCE_IFACE NCCL_SOCKET_IFNAME=$ROCE_IFACE"
say(){ echo -e "\n=== $* ==="; }
ssh_w(){ ssh -o BatchMode=yes "$SSH_WORKER" "$@"; }

# --- 0. pre-flight ---
say "pre-flight"
if systemctl is-active --quiet earlyoom; then echo "stopping earlyoom on head (it kills vLLM at load)"; systemctl stop earlyoom 2>/dev/null || sudo systemctl stop earlyoom; fi
ssh_w 'hostname' >/dev/null 2>&1 || { echo "ERROR: worker ($SSH_WORKER) unreachable over RoCE"; exit 1; }
[ -e "$MODELS_DIR/$MODEL_SUBDIR" ] || { echo "ERROR: model missing on head: $MODELS_DIR/$MODEL_SUBDIR"; exit 1; }
ssh_w "[ -e '$MODELS_DIR/$MODEL_SUBDIR' ]" || { echo "ERROR: model missing on worker. Copy it: rsync -a $MODELS_DIR/$MODEL_SUBDIR $SSH_WORKER:$MODELS_DIR/"; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "ERROR: image missing on head. Pull it, or: docker save $IMAGE | ssh $SSH_WORKER docker load"; exit 1; }
ssh_w "docker image inspect '$IMAGE' >/dev/null 2>&1" || { echo "ERROR: image missing on worker. Ship it: docker save $IMAGE | ssh $SSH_WORKER docker load"; exit 1; }

# --- 1. sync this repo to the worker (same path) ---
say "sync recipe to worker"
ssh_w "mkdir -p '$REPO_DIR'"; rsync -a --exclude='.git' "$REPO_DIR/" "$SSH_WORKER:$REPO_DIR/"

# --- 2. tear down any previous instance ---
say "tear down previous"
docker exec "$CONTAINER" ray stop --force >/dev/null 2>&1 || true
ssh_w "docker exec $CONTAINER ray stop --force" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
ssh_w "docker rm -f $CONTAINER" >/dev/null 2>&1 || true

# --- 3. containers on both nodes (mount models -> /models) ---
say "start containers"
IMAGE="$IMAGE" CONTAINER="$CONTAINER" MODELS_DIR="$MODELS_DIR" RECIPE_DIR="$REPO_DIR" bash "$REPO_DIR/recipe/run-container.sh"
ssh_w "IMAGE='$IMAGE' CONTAINER='$CONTAINER' MODELS_DIR='$MODELS_DIR' RECIPE_DIR='$REPO_DIR' bash '$REPO_DIR/recipe/run-container.sh'"

# --- 4. apply the 6 vendored mods on both nodes ---
say "apply mods"
bash "$REPO_DIR/recipe/apply-mods.sh" "$CONTAINER" >/dev/null 2>&1 && echo "head mods OK"
ssh_w "bash '$REPO_DIR/recipe/apply-mods.sh' $CONTAINER" >/dev/null 2>&1 && echo "worker mods OK"

# --- 5. FIX: worker getfqdn() DNS hang -> raylet abort. Add hostname to /etc/hosts ---
say "fix worker /etc/hosts (getfqdn 20s hang)"
ssh_w "docker exec $CONTAINER bash -c 'h=\$(hostname); grep -q \" \$h\$\" /etc/hosts || echo \"127.0.0.1 \$h\" >> /etc/hosts'"

# --- 6. Ray: head then worker (object-store capped 1 GiB; VLLM_HOST_IP per node) ---
say "ray head ($HEAD_ROCE_IP)"
docker exec "$CONTAINER" bash -c "$RC_IN && export VLLM_HOST_IP=$HEAD_ROCE_IP && rm -rf /tmp/ray/session_* 2>/dev/null; ray start --head --port=6379 --node-ip-address=$HEAD_ROCE_IP --dashboard-host=0.0.0.0 --num-gpus=1 --object-store-memory=1073741824" 2>&1 | grep -iE "Ray runtime started|error" | head -1
say "ray worker ($WORKER_ROCE_IP)"
ssh_w "docker exec $CONTAINER bash -c '$RC_IN && export VLLM_HOST_IP=$WORKER_ROCE_IP && rm -rf /tmp/ray/session_* 2>/dev/null; ray start --address=$HEAD_ROCE_IP:6379 --node-ip-address=$WORKER_ROCE_IP --num-gpus=1 --object-store-memory=1073741824'" 2>&1 | grep -iE "Ray runtime started|error" | head -1

say "wait for 2/2 GPU"
for i in $(seq 1 30); do docker exec "$CONTAINER" ray status 2>/dev/null | grep -qE '2\.0/2\.0 GPU|2\.0 GPU' && { echo "2 GPU OK"; break; }; sleep 2; done

# --- 7. launch vLLM from the head (VLLM_HOST_IP fixes the placement-group node:IP) ---
say "launch vLLM (1M / nvfp4-KV / MTP1 / thinking=$ENABLE_THINKING) -> /tmp/vllm_serve.log"
docker exec "$CONTAINER" bash -c "$RC_IN && export VLLM_HOST_IP=$HEAD_ROCE_IP MODEL_PATH=/models/$MODEL_SUBDIR MAX_MODEL_LEN=$MAX_MODEL_LEN GPU_MEMORY_UTILIZATION=$GPU_MEMORY_UTILIZATION MAX_NUM_SEQS=$MAX_NUM_SEQS ENABLE_THINKING=$ENABLE_THINKING && nohup bash launch.sh > /tmp/vllm_serve.log 2>&1 & echo vLLM-PID \$!"

cat <<EOF

Model is loading (~5-7 min: ~86 GiB/node + KV profiling). Watch:
  docker exec $CONTAINER tail -f /tmp/vllm_serve.log
Ready when you see 'Application startup complete'. Smoke test:
  curl -s http://$HEAD_ROCE_IP:$PORT/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{"model":"$MODEL_SUBDIR","messages":[{"role":"user","content":"Reply exactly: OK"}],"max_tokens":8,"temperature":0}'
EOF
