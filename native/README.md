# mjnax-native

Batched, threaded C MuJoCo steps for mjnax's `Mujoco` backend, as a JAX FFI custom call on CPU.

- Compiled against the headers of the pinned `mujoco` and the XLA FFI headers of the pinned `jaxlib`.
- One native thread pool per process steps the worlds of a batch, each on a reused `mjData`.
- Results equal mjnax's Python path bit for bit.

Build for this platform:

```
uv run python native/build.py
```

Stress the pool under ThreadSanitizer (C++ harness, real MuJoCo, results checked bit for bit):

```
uv run python native/tests/stress.py --callers 8 --iterations 400
```
