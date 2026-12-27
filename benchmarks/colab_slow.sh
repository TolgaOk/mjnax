#!/bin/bash
# The slow tests (pytest -m slow) on N Colab high-RAM CPU sessions slow0 .. slow{N-1}, in the
# background; tasks are dealt in turn, each with both its backends, so that every session gets
# a share of the heavy Mjx compiles. Logs land in outputs/colab_slow_K.txt.
#   bash benchmarks/colab_slow.sh start N      create the sessions, upload the tree, start
#   bash benchmarks/colab_slow.sh status N     the last lines of each session's log
#   bash benchmarks/colab_slow.sh collect N    download the logs and stop the sessions
set -u
command=$1
N=$2

remote() {  # on a session, in /content/mjnax: setup, then shard $1 of $2
  pip install -q uv
  echo "labmaze; sys_platform == 'never'" > /tmp/ov.txt
  uv venv -q -p 3.13 .bv
  uv pip install -q -p .bv --no-sources --override /tmp/ov.txt -e ./engines ".[warp]" \
    "jax==0.12.1" "pytest==9.0.1" "pytest-xdist==3.9.0" "dm-control==1.0.53"
  .bv/bin/python engines/build.py --inplace > build.txt 2>&1
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  ids=$(.bv/bin/python -m pytest -m slow --collect-only -q -p no:cacheprovider tests \
    | grep '::' | awk -v n="$2" -v k="$1" 'int((NR - 1) / 2) % n == k')
  echo "cpus $(OMP_NUM_THREADS= nproc), memory $(free -g | awk '/Mem/ {print $2}') GB, tests $(echo "$ids" | wc -l)"
  .bv/bin/python -m pytest -q -rfE -p no:cacheprovider -m slow -n "$(OMP_NUM_THREADS= nproc)" \
    --durations=10 -W ignore::UserWarning $ids
  echo "exit $?"
}

case $command in
  remote) remote "$2" "$3" > slow.txt 2>&1 ;;
  start)
    tree=$(mktemp -d)/tree.tar.gz
    git ls-files -co --exclude-standard | COPYFILE_DISABLE=1 tar --no-xattrs -czf "$tree" -T -
    for k in $(seq 0 $((N - 1))); do
      colab new -s slow$k --high-mem > /dev/null && colab upload -s slow$k "$tree" /content/tree.tar.gz > /dev/null &&
        colab ssh -s slow$k -- bash -c "mkdir -p /content/mjnax && cd /content/mjnax && tar xzf /content/tree.tar.gz &&
          (setsid nohup bash benchmarks/colab_slow.sh remote $k $N > /dev/null 2>&1 < /dev/null &) && echo slow$k started" &
    done
    wait ;;
  status)
    for k in $(seq 0 $((N - 1))); do
      echo "slow$k: $(colab ssh -s slow$k -- bash -c 'tail -c 300 /content/mjnax/slow.txt 2>/dev/null | tail -2' 2>&1 | tr '\n' ' ')"
    done ;;
  collect)
    mkdir -p outputs
    for k in $(seq 0 $((N - 1))); do
      colab download -s slow$k /content/mjnax/slow.txt outputs/colab_slow_$k.txt > /dev/null && colab stop -s slow$k > /dev/null
      echo "slow$k: $(grep -E 'passed|failed' outputs/colab_slow_$k.txt | tail -1)"
    done ;;
esac
