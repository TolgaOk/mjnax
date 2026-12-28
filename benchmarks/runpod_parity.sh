#!/bin/bash
# dmc parity and speed (benchmarks/dmc_parity.py): dm_control references; MjxWarp's error against
# them while mjnax Mujoco's rollouts compile; then dm_control's and Mujoco's speed, each alone.
# Each phase has a time limit, and every CSV is written as it goes.
set -u
mkdir -p outputs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
VOL=/workspace/cache
LOCAL=$HOME/cache
mkdir -p $LOCAL/jax $LOCAL/xdg $LOCAL/mjnax
if [ -d $VOL ]; then echo "cache on the volume: $(du -sh $VOL | cut -f1)"; cp -a $VOL/. $LOCAL/; fi
export JAX_COMPILATION_CACHE_DIR=$LOCAL/jax JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export XDG_CACHE_HOME=$LOCAL/xdg MJNAX_DATA_DIR=$LOCAL/mjnax
uv pip install -q -p .bv --no-deps --reinstall -e ./engines -e . 2>&1 | tail -2
.bv/bin/python engines/build.py --inplace > outputs/build_engines.txt 2>&1; tail -1 outputs/build_engines.txt
echo "cpus $(OMP_NUM_THREADS= nproc); quota v2 $(cat /sys/fs/cgroup/cpu.max 2>/dev/null) v1 $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null); $(grep -m1 'model name' /proc/cpuinfo)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PY=".bv/bin/python benchmarks/dmc_parity.py"
CPU="env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu"
phase() { echo "== $1 $(date +%T)"; }

PHASES=" $(echo ${PHASES:-refs,warp,speed} | tr , ' ') "
on() { [[ $PHASES == *" $1 "* ]]; }

on refs && phase REFS && timeout ${T_REFS:-10m} $CPU $PY refs > outputs/refs.txt 2>&1
grep -E "failed|wall" outputs/refs.txt

phase "WARP ERROR + CPU COMPILE"
KW=${KW:-5}
KC=${KC:-6}
for i in $(seq 0 $((KW - 1))); do
  on warp && timeout ${T_WARP:-22m} $PY warp $i $KW > outputs/warp_$i.txt 2>&1 &
done
for i in $(seq 0 $((KC - 1))); do
  on speed && timeout ${T_WARP:-22m} $CPU JAX_ENABLE_X64=1 $PY cpu_compile $i $KC > outputs/cpu_compile_$i.txt 2>&1 &
done
wait
grep -h "^failed" outputs/cpu_compile_*.txt | cut -c1-200
echo "warp capacity warnings: $(grep -ih "increase\|overflow -" outputs/warp_*.txt | sort | uniq -c)"

on speed && phase DMC_SPEED && timeout ${T_DMC:-6m} $CPU $PY dmc_speed > outputs/dmc_speed.txt 2>&1
tail -1 outputs/dmc_speed.txt

on speed && phase CPU_MEASURE && timeout ${T_CPU:-12m} $CPU JAX_ENABLE_X64=1 $PY cpu_measure > outputs/cpu_measure.txt 2>&1
head -1 outputs/cpu_measure.txt; tail -1 outputs/cpu_measure.txt

phase RESULTS
(head -1 outputs/warp_error_0.csv; for f in outputs/warp_error_*.csv; do tail -n +2 "$f"; done) > outputs/warp_error.csv 2>/dev/null
for f in warp_error cpu_speed dmc_speed; do echo "-- $f"; cut -c1-220 outputs/$f.csv; done

phase "SAVE CACHE"
mkdir -p $VOL && cp -a $LOCAL/. $VOL/ && du -sh $VOL
phase DONE
