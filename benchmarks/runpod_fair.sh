#!/bin/bash
# Mujoco (CPU, x64) against MjxWarp (GPU) at the same world counts on one pod
# (benchmarks/fair_speed.py): compile both in parallel, then time the CPU alone and the GPU alone.
set -u
mkdir -p outputs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
LOCAL=$HOME/cache
mkdir -p $LOCAL/jax $LOCAL/xdg $LOCAL/mjnax
export JAX_COMPILATION_CACHE_DIR=$LOCAL/jax JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export XDG_CACHE_HOME=$LOCAL/xdg MJNAX_DATA_DIR=$LOCAL/mjnax
uv pip install -q -p .bv --no-deps --reinstall -e ./engines -e . 2>&1 | tail -2
.bv/bin/python engines/build.py --inplace > outputs/build_engines.txt 2>&1; tail -1 outputs/build_engines.txt
echo "cpus $(OMP_NUM_THREADS= nproc); quota v2 $(cat /sys/fs/cgroup/cpu.max 2>/dev/null) v1 $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null); $(grep -m1 'model name' /proc/cpuinfo)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PY=".bv/bin/python benchmarks/fair_speed.py"
CPU="env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu JAX_ENABLE_X64=1"
phase() { echo "== $1 $(date +%T)"; }

PHASES=" $(echo ${PHASES:-cpu,warp} | tr , ' ') "
on() { [[ $PHASES == *" $1 "* ]]; }

phase COMPILE
K=${K:-6}
for i in $(seq 0 $((K - 1))); do
  on warp && timeout ${T_COMPILE:-15m} $PY compile MjxWarp $i $K > outputs/compile_warp_$i.txt 2>&1 &
  on cpu && timeout ${T_COMPILE:-15m} $CPU $PY compile Mujoco $i $K > outputs/compile_cpu_$i.txt 2>&1 &
done
wait
grep -h "^failed" outputs/compile_*.txt | cut -c1-200

on cpu && phase CPU && timeout ${T_CPU:-15m} $CPU $PY cpu > outputs/cpu.txt 2>&1
grep -E "usable|round" outputs/cpu.txt | tail -2

on warp && phase WARP
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 2 > outputs/gpu_util.txt &
SMI=$!
timeout ${T_WARP:-28m} $PY warp > outputs/warp.txt 2>&1
kill $SMI
tail -3 outputs/warp.txt
awk '{u += $1; n += 1} END {printf "GPU utilization: mean %.0f%% over %d samples\n", u / n, n}' outputs/gpu_util.txt
phase DONE
