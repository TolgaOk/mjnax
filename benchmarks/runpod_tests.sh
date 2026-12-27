#!/bin/bash
# Full suite on a pod's CPU, every engine, with CUDA hidden from Warp, and the engine tests.
# The MJX tests run on the CPU here.
set -u
mkdir -p outputs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "cpus $(OMP_NUM_THREADS= nproc); affinity $(.bv/bin/python -c 'import os; print(len(os.sched_getaffinity(0)))'); quota $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.bv/bin/python engines/build.py --inplace > outputs/build_engines.txt 2>&1; tail -2 outputs/build_engines.txt
uv pip install -q -p .bv --no-deps --reinstall -e ./engines -e . 2>&1 | tail -2
.bv/bin/python -c "import mjnax_engines; print('engines', mjnax_engines.versions())"
echo "== CPU TESTS"
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu timeout 5400 .bv/bin/python -m pytest -q -rfEs -p no:cacheprovider \
  -n 8 --durations=20 -W ignore::UserWarning tests > outputs/tests_cpu.txt 2>&1
grep -E "crashed|^FAILED|^ERROR|passed|failed" outputs/tests_cpu.txt | tail -30
echo "== ENGINE TESTS"
(cd engines && CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu timeout 1800 ../.bv/bin/python -m pytest -q -rfE \
  -p no:cacheprovider tests) > outputs/engines_tests.txt 2>&1
grep -E "^FAILED|^ERROR|passed|failed" outputs/engines_tests.txt | tail -10
echo "== DONE"
