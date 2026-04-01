#!/usr/bin/env bash
set -euo pipefail

# 目的：不改训练代码的前提下，记录“慢”的原因（CPU/内存/系统阻塞/GPU利用率等）
# 用法：
#   bash tools/run_with_monitor.sh -- python tarin11.py [你的参数...]
#   # 不带命令时，默认运行：python tarin11.py

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ROOT="${LOG_ROOT:-$ROOT_DIR/logs}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$LOG_ROOT/monitor_$TS"
mkdir -p "$LOG_DIR"
INTERVAL_SEC="${INTERVAL_SEC:-1}"

# 默认选择可用的 Python（优先使用当前 conda 环境；否则尝试 dl-env；最后回退到 PATH 中的 python）
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
  elif [[ -x "/home/bian/miniconda3/envs/dl-env/bin/python" ]]; then
    PYTHON_BIN="/home/bian/miniconda3/envs/dl-env/bin/python"
  else
    PYTHON_BIN="$(command -v python || true)"
  fi
fi

if [[ $# -eq 0 ]]; then
  CMD=("$PYTHON_BIN" "$ROOT_DIR/tarin11.py")
else
  if [[ "${1:-}" == "--" ]]; then shift; fi
  CMD=("$@")
fi

printf '%q ' "${CMD[@]}" >"$LOG_DIR/cmd.txt"
echo >>"$LOG_DIR/cmd.txt"

echo "[Monitor] log_dir=$LOG_DIR"
echo "[Monitor] cmd=$(cat "$LOG_DIR/cmd.txt")"

# 运行环境快照（失败也不影响主流程）
{
  echo "===== date ====="
  date
  echo "===== uname ====="
  uname -a
  echo "===== pwd ====="
  pwd
  echo "===== which python ====="
  echo "$PYTHON_BIN"
  echo "===== python -V ====="
  "$PYTHON_BIN" -V || true
} >"$LOG_DIR/env.txt" 2>&1 || true

"$PYTHON_BIN" - <<'PY' >"$LOG_DIR/torch_env.txt" 2>&1 || true
try:
    import torch
    print("torch:", torch.__version__)
    print("cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print("torch.version.cuda:", torch.version.cuda)
        print("cudnn:", torch.backends.cudnn.version())
except Exception as e:
    print("torch_env_error:", repr(e))
PY

# GPU：先探测 nvidia-smi 是否可用（有些机器会因驱动/权限问题不可用）
GPU_OK=0
if command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi -L >/dev/null 2>&1; then
    GPU_OK=1
    nvidia-smi >"$LOG_DIR/nvidia_smi_snapshot.txt" 2>&1 || true
  else
    nvidia-smi >"$LOG_DIR/nvidia_smi_error.txt" 2>&1 || true
  fi
fi

# 启动训练（stdout/stderr 同时保存 + 实时打印到终端；不改你的训练脚本）
# 注意：这里用 /usr/bin/time 做资源汇总，因此后台 PID 先拿到的是 time 的 PID；
#       训练脚本的 PID 需要从其子进程中解析出来。
/usr/bin/time -v -o "$LOG_DIR/time.txt" "${CMD[@]}" \
  > >(tee "$LOG_DIR/stdout.log") \
  2> >(tee "$LOG_DIR/stderr.log" >&2) &
TIME_PID=$!
echo "$TIME_PID" >"$LOG_DIR/time_pid.txt"

# 解析真正的训练进程 PID（通常是 time 的唯一子进程，如 python）
TRAIN_PID=""
for _ in $(seq 1 50); do
  TRAIN_PID="$(pgrep -P "$TIME_PID" | head -n 1 || true)"
  if [[ -n "$TRAIN_PID" ]]; then
    break
  fi
  sleep 0.1
done
if [[ -z "$TRAIN_PID" ]]; then
  # 兜底：解析失败时，至少监控 time 进程，避免脚本崩溃
  TRAIN_PID="$TIME_PID"
fi
echo "$TRAIN_PID" >"$LOG_DIR/pid.txt"

echo "[Monitor] time_pid=$TIME_PID"
echo "[Monitor] train_pid=$TRAIN_PID"
echo "[Monitor] press Ctrl+C to stop (will stop monitor + training)"

cleanup() {
  # 停止监控子进程
  if [[ -n "${VMSTAT_PID:-}" ]]; then
    kill "$VMSTAT_PID" >/dev/null 2>&1 || true
  fi
  # 如果训练仍在跑，尝试结束
  if kill -0 "$TRAIN_PID" >/dev/null 2>&1; then
    kill "$TRAIN_PID" >/dev/null 2>&1 || true
  fi
  if kill -0 "$TIME_PID" >/dev/null 2>&1; then
    kill "$TIME_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup INT TERM

# 系统级监控：vmstat（CPU runnable/阻塞、swap、IO wait 等）
if command -v vmstat >/dev/null 2>&1; then
  vmstat "$INTERVAL_SEC" >"$LOG_DIR/vmstat_${INTERVAL_SEC}s.log" 2>&1 &
  VMSTAT_PID=$!
fi

# 进程级监控：每秒记录该 PID 的 CPU/MEM/RSS/运行时间等
while kill -0 "$TIME_PID" >/dev/null 2>&1; do
  date '+%F %T' >>"$LOG_DIR/ps_${INTERVAL_SEC}s.log"
  ps -p "$TRAIN_PID" -o pid,ppid,etime,%cpu,%mem,rss,vsz,cmd --no-headers >>"$LOG_DIR/ps_${INTERVAL_SEC}s.log" 2>&1 || true
  # 记录子进程（如 DataLoader workers），便于判断是否被数据加载拖慢
  ps --ppid "$TRAIN_PID" -o pid,etime,%cpu,%mem,rss,cmd --no-headers >>"$LOG_DIR/children_${INTERVAL_SEC}s.log" 2>&1 || true

  if [[ "$GPU_OK" -eq 1 ]]; then
    # GPU 利用率/显存（每秒一条）
    nvidia-smi \
      --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw \
      --format=csv,noheader,nounits \
      >>"$LOG_DIR/gpu_${INTERVAL_SEC}s.csv" 2>&1 || true
    # GPU 进程列表（用于确认“是否真的在用 GPU”）
    nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits \
      >>"$LOG_DIR/gpu_procs_${INTERVAL_SEC}s.csv" 2>&1 || true
  fi

  sleep "$INTERVAL_SEC"
done

wait "$TIME_PID"
EC=$?
echo "$EC" >"$LOG_DIR/exit_code.txt"

if [[ -n "${VMSTAT_PID:-}" ]]; then
  kill "$VMSTAT_PID" >/dev/null 2>&1 || true
fi

echo "[Monitor] done exit_code=$EC log_dir=$LOG_DIR"
exit "$EC"
