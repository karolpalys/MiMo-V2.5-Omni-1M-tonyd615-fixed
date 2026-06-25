# MiMo-V2.5 Omni · TP=2 · 1M context · NVFP4-KV on 2× DGX Spark — **fixed**

A hardened, **end-to-end** recipe for serving [`lukealonso/MiMo-V2.5-NVFP4`](https://huggingface.co/lukealonso/MiMo-V2.5-NVFP4)
(Omni: text + image + video + audio) tensor-parallel across **two NVIDIA DGX Spark (GB10)** boxes,
with **4-bit `nvfp4` KV cache** + MTP speculative decoding, serving a **1,000,000-token** context.

This is a **fixed fork** of [tonyd2wild/MiMo-V2.5-TP2-1M-NVFP4-KV-2xDGX-Spark](https://github.com/tonyd2wild/MiMo-V2.5-TP2-1M-NVFP4-KV-2xDGX-Spark).
The original recipe is correct, but a real 2-Spark bring-up hits **five environment problems that aren't in
the upstream README** (and that several people on the [NVIDIA forum](https://forums.developer.nvidia.com/t/mimo-v2-5-omni-tp-2-1m-context-nvfp4-kv-on-2x-dgx-spark/374262)
got stuck on). This fork bakes all of them into a single idempotent launcher and documents each one.

Verified working on a 2× DGX Spark pair: **~28–30 tok/s** decode, **1M context**, KV pool **~2M tokens** at `gpu-util 0.84`.

---

## What this fork fixes vs. upstream

| # | Symptom you hit | Root cause | Fix (baked into `launch-cluster.sh`) |
|---|---|---|---|
| 1 | OOM at load: *"gets to 121/122 GB and earlyoom kills it"* | `earlyoom` kills vLLM; util is near-ceiling | stop `earlyoom`; keep the recipe's stability env vars; cap Ray object-store to 1 GiB/node |
| 2 | Ray worker **raylet aborts**: `Timed out waiting for file …/metrics_export_port_…` | dashboard agent hangs ~20 s in `socket.getfqdn()` (reverse-DNS); raylet's ~15 s wait fires first | add the hostname to `/etc/hosts` inside the worker container |
| 3 | `gloo … Unable to find address for: <iface>` during distributed init | gloo/NCCL picked a **DOWN** NIC | pin `GLOO_SOCKET_IFNAME` + `NCCL_SOCKET_IFNAME` to the RoCE iface on **both** nodes |
| 4 | Placement group never fills: `No available node types can fulfill resource request {'GPU':1.0,'node:10.0.0.x':…}` | vLLM auto-detected the wrong host IP (default-route NIC, not RoCE) | export `VLLM_HOST_IP=<this node's RoCE IP>` before `ray start` **and** `vllm serve` |
| 5 | Worker can't `docker pull` from ghcr (DNS/egress) | flaky egress on one node | `docker save … \| ssh <worker> docker load` over the fast link |

Plus two upstream bugs fixed in `recipe/`:
- `run-head.sh` / `run-worker.sh` had an apostrophe inside `${VAR:?…node's…}` → `unexpected EOF` bash parse error. Fixed.
- `GLOO_SOCKET_IFNAME` / `NCCL_SOCKET_IFNAME` in `recipe/env.sh` are now overridable.

---

## Results

| | Value |
|---|---|
| Model | `lukealonso/MiMo-V2.5-NVFP4` (Omni) |
| Nodes | 2× DGX Spark / GB10, TP=2, PP=1 |
| Max context | **1,000,000** (verified) |
| KV cache dtype | `nvfp4` (4-bit) |
| GPU KV pool | ~2.0–2.3M tokens at `gpu-util 0.84` |
| Speculative decoding | MTP, `num_speculative_tokens=1` |
| Decode | ~28–30 tok/s |
| Vision | working (verified) |
| Reasoning | per-request toggle (`enable_thinking`) — **works in both directions** |

---

## Prerequisites

- **2× DGX Spark (GB10)** connected by their high-speed RoCE link (e.g. `10.20.20.1` ↔ `10.20.20.2`).
- Docker on both nodes (with the NVIDIA runtime), password-less `ssh` from head → worker **over the RoCE IP**.
- The model **on both nodes** at `~/models/MiMo-V2.5-NVFP4` (≈171 GB, 38 safetensors shards).
  Each TP rank loads its shard from local disk, so the full checkpoint must be present on each node.
- The patched vLLM image (next section).

> **Do not** try to build this on stock vLLM or on 0.23 — it diverges and will reject `--kv-cache-dtype nvfp4`
> / `triton_attn_diffkv`. Use the published image below.

---

## Step-by-step (start to finish)

### 0. Clone this repo on the **head** node
```bash
git clone https://github.com/<you>/MiMo-V2.5-Omni-1M-tonyd615-fixed.git
cd MiMo-V2.5-Omni-1M-tonyd615-fixed
```
Edit the `CONFIG` block at the top of `launch-cluster.sh` (node RoCE IPs, RoCE iface name from `ip -br addr`, model dir).

### 1. Get the model on **both** nodes
```bash
# on the head (and copy to the worker over the RoCE link):
hf download lukealonso/MiMo-V2.5-NVFP4 --local-dir ~/models/MiMo-V2.5-NVFP4
rsync -a ~/models/MiMo-V2.5-NVFP4 10.20.20.2:~/models/      # explicit RoCE IP, not a WiFi hostname
```

### 2. Get the image on **both** nodes
```bash
docker pull ghcr.io/tonyd2wild/mimo-v2.5-tp2-1m-nvfp4kv:20260620
# if the worker can't reach ghcr (Fix #5), ship it over the fast link instead of pulling:
docker save ghcr.io/tonyd2wild/mimo-v2.5-tp2-1m-nvfp4kv:20260620 | ssh 10.20.20.2 docker load
```
> The image is the patched vLLM dev build (`0.21.1rc1.dev85+gd87ee1893`). The 6 required mods are vendored in
> [`recipe/mods/`](recipe/mods) and applied at runtime by the launcher (via `apply-mods.sh`).

### 3. Launch (one command, from the head)
```bash
./launch-cluster.sh
```
This runs the full sequence with every fix applied: tear down → containers (mount `~/models`→`/models`) →
apply mods → **/etc/hosts fix** → Ray head → Ray worker (object-store capped) → wait for 2/2 GPU → `vllm serve`.

Model loads in ~5–7 min. Watch it:
```bash
docker exec vllm_mimo_tp2 tail -f /tmp/vllm_serve.log     # ready at "Application startup complete"
```

### 4. Smoke test
```bash
curl -s http://10.20.20.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"MiMo-V2.5-NVFP4","messages":[{"role":"user","content":"Reply exactly: OK"}],"max_tokens":8,"temperature":0}'
```

---

## Configuration

All overridable via env on the launcher:

```bash
# serve with reasoning ON by default (per-request override still works either way):
ENABLE_THINKING=true ./launch-cluster.sh

# OOM-safe fallback (frees host RAM, smaller KV pool — still ~600K tokens, beats any 64K-class wall):
GPU_MEMORY_UTILIZATION=0.80 MAX_MODEL_LEN=262144 MAX_NUM_SEQS=2 ./launch-cluster.sh
```

**Reasoning toggle:** the default-served mode is set by `ENABLE_THINKING`. Clients can override per request:
```json
{ "model": "MiMo-V2.5-NVFP4", "messages": [...], "chat_template_kwargs": {"enable_thinking": true} }
```
With `--reasoning-parser mimo`, the scratchpad lands in `message.reasoning` and the final answer in
`message.content`. For tool/agent loops prefer **OFF** (cheaper, strict format); for hard reasoning prefer **ON**.

**Memory note:** `gpu-util 0.84` is near-ceiling and weights are ~86 GiB/node. Keep the host baseline low
(stop other vLLM, `drop-caches`), and keep `earlyoom` stopped during the run. If load still OOMs, drop to `0.80`.

---

## Troubleshooting (error signature → fix)

- **`gets to 121/122 GB … early oom kills it`** → `systemctl stop earlyoom` before launch (Fix #1). The launcher does this for you.
- **`Timed out waiting for file …metrics_export_port…` / raylet `Check failed`** → worker `getfqdn()` DNS hang (Fix #2). The launcher appends the hostname to the worker container's `/etc/hosts`.
- **`gloo … Unable to find address for: <iface>`** → set `ROCE_IFACE` in the CONFIG block to your RoCE NIC (`ip -br addr`) (Fix #3).
- **`No available node types can fulfill resource request {'GPU':1.0,'node:10.0.0.x':…}`** → wrong auto-detected IP; the launcher exports `VLLM_HOST_IP` per node (Fix #4).
- **worker `docker pull` times out (`context deadline exceeded`)** → ship the image with `docker save | ssh … docker load` (Fix #5).
- **`mp` / vLLM-distributed worker crashes** → for 2 nodes you **must** use Ray; the `mp` executor is single-host and cannot span boxes. Keep `--distributed-executor-backend ray`.

---

## Repo layout

```
launch-cluster.sh        # the fixed, idempotent end-to-end launcher (run from the head)
recipe/
  env.sh                 # vLLM/NCCL env (iface now overridable)
  launch.sh              # vllm serve command (reasoning mode now via $ENABLE_THINKING)
  run-container.sh       # starts the patched container (mounts ~/models -> /models)
  run-head.sh/-worker.sh # Ray bring-up (apostrophe parse bug fixed)
  apply-mods.sh          # applies the 6 vendored mods
  mods/                  # the 6 patch mods (nvfp4-kv-diffkv, fix-mimo-v2-vllm, …)
benchmarks/              # upstream 69-scenario tool-eval results
```

---

## Credits & license

Original recipe, image, and the 6 vendored mods: **[tonyd2wild](https://github.com/tonyd2wild)**.
This fork adds the five environment fixes, the hardened launcher, and the two `recipe/` bug fixes.
Model: **[lukealonso/MiMo-V2.5-NVFP4](https://huggingface.co/lukealonso/MiMo-V2.5-NVFP4)**.

MIT (see [LICENSE](LICENSE)) — inherited from upstream.
