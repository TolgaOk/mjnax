// Batched, threaded C MuJoCo steps as an XLA FFI custom call.
//
// Compiled once per MuJoCo release, against its headers; every MuJoCo function is
// reached through pointers that Python resolves from that release's library, already
// loaded in the process. A process-wide pool of native threads steps the worlds of a
// batch, each on its own reused mjData, and writes straight into XLA buffers.

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#endif

#include "xla/ffi/api/ffi.h"

#if defined(_WIN32)
#define MJNAX_EXPORT __declspec(dllexport)
#else
#define MJNAX_EXPORT __attribute__((visibility("default")))
#endif

// MuJoCo 3 added the state functions; MuJoCo 4.1 the thread-local log handler,
// sleeping, and IPC.
#define MJNAX_HAS_STATE (mjVERSION_HEADER >= 300)
#define MJNAX_HAS_LOG_HANDLER (mjVERSION_HEADER >= 410)
#define MJNAX_HAS_SLEEP (mjVERSION_HEADER >= 410)

namespace ffi = xla::ffi;

namespace {

// ---------------------------------------------------------------- MuJoCo API

#if MJNAX_HAS_LOG_HANDLER
typedef mjfLogHandler (*SetTlsLogHandler)(mjfLogHandler);
#endif

struct Api {
  decltype(&mj_copyModel) copy_model = nullptr;
  decltype(&mj_deleteModel) delete_model = nullptr;
  decltype(&mj_makeData) make_data = nullptr;
  decltype(&mj_deleteData) delete_data = nullptr;
  decltype(&mj_resetData) reset_data = nullptr;
  decltype(&mj_forward) forward = nullptr;
  decltype(&mj_step) step = nullptr;
  decltype(&mj_rnePostConstraint) rne_post_constraint = nullptr;
#if MJNAX_HAS_LOG_HANDLER
  SetTlsLogHandler set_tls_log_handler = nullptr;
#endif
#if MJNAX_HAS_STATE
  decltype(&mj_stateSize) state_size = nullptr;
  decltype(&mj_getState) get_state = nullptr;
  decltype(&mj_setState) set_state = nullptr;
#endif
  // Process globals that must keep one of two values given at init: a callback
  // set there later could run Python on a native thread without the GIL.
  struct Fixed {
    void* const* address;
    void* value;
    void* also;
  };
  std::vector<Fixed> fixed;
};

Api* g_api = nullptr;  // leaked; set once

// ------------------------------------------------------------- field table

enum class Kind { kArray, kTime };

struct Field {
  const char* name;
  Kind kind;
  mjtNum* mjData::*member;
  int (*count)(const mjModel*);
};

#define MJNAX_FIELD(name, count) \
  Field { #name, Kind::kArray, &mjData::name, [](const mjModel* m) -> int { return count; } }

// Outputs, in this order: Python's (*STATE, *DERIVED, "native").
const Field kOutputs[] = {
    MJNAX_FIELD(qpos, m->nq),
    MJNAX_FIELD(qvel, m->nv),
    MJNAX_FIELD(act, m->na),
    MJNAX_FIELD(ctrl, m->nu),
    Field{"time", Kind::kTime, nullptr, [](const mjModel*) -> int { return 1; }},
    MJNAX_FIELD(mocap_pos, 3 * m->nmocap),
    MJNAX_FIELD(mocap_quat, 4 * m->nmocap),
    MJNAX_FIELD(xpos, 3 * m->nbody),
    MJNAX_FIELD(xmat, 9 * m->nbody),
    MJNAX_FIELD(xipos, 3 * m->nbody),
    MJNAX_FIELD(xanchor, 3 * m->njnt),
    MJNAX_FIELD(geom_xpos, 3 * m->ngeom),
    MJNAX_FIELD(geom_xmat, 9 * m->ngeom),
    MJNAX_FIELD(site_xpos, 3 * m->nsite),
    MJNAX_FIELD(site_xmat, 9 * m->nsite),
    MJNAX_FIELD(subtree_com, 3 * m->nbody),
    MJNAX_FIELD(cinert, 10 * m->nbody),
    MJNAX_FIELD(cvel, 6 * m->nbody),
    MJNAX_FIELD(cfrc_ext, 6 * m->nbody),
    MJNAX_FIELD(qfrc_actuator, m->nv),
    MJNAX_FIELD(qfrc_constraint, m->nv),
    MJNAX_FIELD(sensordata, m->nsensordata),
    MJNAX_FIELD(qacc_warmstart, m->nv),
};
constexpr int kNumOutputs = sizeof(kOutputs) / sizeof(kOutputs[0]);

// Inputs of a step, in this order.
const Field kStepInputs[] = {
    MJNAX_FIELD(qpos, m->nq),
    MJNAX_FIELD(qvel, m->nv),
    MJNAX_FIELD(act, m->na),
    Field{"time", Kind::kTime, nullptr, [](const mjModel*) -> int { return 1; }},
    MJNAX_FIELD(mocap_pos, 3 * m->nmocap),
    MJNAX_FIELD(mocap_quat, 4 * m->nmocap),
    MJNAX_FIELD(qacc_warmstart, m->nv),
    MJNAX_FIELD(ctrl, m->nu),
};
constexpr int kNumStepInputs = sizeof(kStepInputs) / sizeof(kStepInputs[0]);

enum Op : int64_t { kInit = 0, kStep = 1, kStepOrInit = 2 };

// ------------------------------------------------------------------ context

struct Context {
  mjModel* model = nullptr;
  bool contact_forces = false;
  std::vector<mjData*> scratch;  // one per worker, made by that worker
  int64_t owners = 0;
  // Integration state of a reset mjData; restoring it restarts a world exactly, since
  // every other mjData field is a function of it. Empty where that does not hold.
  std::vector<mjtNum> initial;

  ~Context() {
    for (mjData* d : scratch) {
      if (d != nullptr) g_api->delete_data(d);
    }
    if (model != nullptr) g_api->delete_model(model);
  }
};

using Key = std::pair<uint64_t, uint64_t>;

struct Registry {
  std::mutex* mu = new std::mutex();  // replaced in a forked child
  std::map<Key, std::shared_ptr<Context>> contexts;
};

Registry* g_registry = new Registry();  // leaked

std::shared_ptr<Context> Lookup(Key key) {
  std::lock_guard<std::mutex> lock(*g_registry->mu);
  auto it = g_registry->contexts.find(key);
  return it == g_registry->contexts.end() ? nullptr : it->second;
}

// --------------------------------------------------------------------- pool

struct Job;

struct Pool {
  // Starts up to ``requested - 1`` threads; ``size`` counts those started, and the caller.
  explicit Pool(int requested) {
    int started = 1;
    for (int w = 1; w < requested; ++w) {
      try {
        std::thread(&Pool::Work, this, w).detach();
      } catch (...) {
        break;
      }
      ++started;
    }
    size = started;
  }

  void Work(int worker);
  void Run(Job* job);

  int size = 1;
  std::mutex batch;  // one batch at a time
  std::mutex mu;
  std::condition_variable start, done;
  uint64_t generation = 0;
  Job* job = nullptr;
  int running = 0;
};

std::atomic<int> g_size{0};
Pool* g_pool = nullptr;  // leaked; replaced in a forked child
std::mutex* g_pool_mu = new std::mutex();

Pool* GetPool() {
  std::lock_guard<std::mutex> lock(*g_pool_mu);
  if (g_pool == nullptr) {
    int size = g_size.load();
    if (size < 1) size = std::max(1u, std::thread::hardware_concurrency());
    g_pool = new Pool(size);
  }
  return g_pool;
}

#if !defined(_WIN32)
// The forking thread holds both locks, so the child copies a consistent registry.
void BeforeFork() {
  g_pool_mu->lock();
  g_registry->mu->lock();
}

void AfterForkInParent() {
  g_registry->mu->unlock();
  g_pool_mu->unlock();
}

void AfterForkInChild() {
  // Threads do not survive fork, and pthread mutexes may not be unlocked in the child.
  g_pool = nullptr;
  g_pool_mu = new std::mutex();
  g_registry->mu = new std::mutex();
}
#endif

// ---------------------------------------------------------------------- job

struct Job {
  Context* ctx = nullptr;
  int64_t op = 0;
  int64_t nstep = 0;
  int64_t size = 0;    // worlds
  int64_t chunk = 1;   // worlds per grab
  int workers = 1;     // participating, caller included
  bool f64 = true;
  const void* const* in = nullptr;
  void* const* out = nullptr;
  std::atomic<int64_t> next{0};
  std::atomic<bool> failed{false};
  std::mutex error_mu;
  std::string error;
};

thread_local std::jmp_buf* tls_jmp = nullptr;
thread_local char tls_error[2048];

#if MJNAX_HAS_LOG_HANDLER
void ErrorHandler(const mjLogMessage* msg) {
  if (msg->level != mjLOG_ERROR) {
    // Info and debug messages are opt-in topics, off by default.
    if (msg->level == mjLOG_WARNING) std::fprintf(stderr, "MuJoCo warning: %s\n", msg->subject);
    return;
  }
  if (msg->func != nullptr) {
    std::snprintf(tls_error, sizeof(tls_error), "%s: %s", msg->func, msg->subject);
  } else {
    std::snprintf(tls_error, sizeof(tls_error), "%s", msg->subject);
  }
  std::longjmp(*tls_jmp, 1);
}
#else
// The release's mju_user_error, set once: its library is loaded for mjnax alone. Outside
// a world an error ends the process, as MuJoCo's default handler does.
void ErrorHandler(const char* msg) {
  if (tls_jmp == nullptr) {
    std::fprintf(stderr, "ERROR: %s\n", msg);
    std::exit(EXIT_FAILURE);
  }
  std::snprintf(tls_error, sizeof(tls_error), "%s", msg);
  std::longjmp(*tls_jmp, 1);
}
#endif

template <typename T>
void Load(mjData* d, const mjModel* m, const Field& f, const T* src) {
  int n = f.count(m);
  if (f.kind == Kind::kTime) {
    d->time = static_cast<mjtNum>(src[0]);
    return;
  }
  mjtNum* dst = d->*(f.member);
  for (int j = 0; j < n; ++j) dst[j] = static_cast<mjtNum>(src[j]);
}

template <typename T>
void Store(const mjData* d, const mjModel* m, const Field& f, T* dst) {
  int n = f.count(m);
  if (f.kind == Kind::kTime) {
    dst[0] = static_cast<T>(d->time);
    return;
  }
  const mjtNum* src = d->*(f.member);
  for (int j = 0; j < n; ++j) dst[j] = static_cast<T>(src[j]);
}

// Restart scratch data as mj_resetData does, restoring only the integration state and
// zeroing the outputs that a call may not compute: cfrc_ext without mj_rnePostConstraint,
// and sensordata with sensors disabled. Every other output is in the state or computed.
void Restart(const Context* ctx, mjData* d) {
  const mjModel* m = ctx->model;
  if (ctx->initial.empty()) {
    g_api->reset_data(m, d);
    return;
  }
#if MJNAX_HAS_STATE
  g_api->set_state(m, d, ctx->initial.data(), mjSTATE_INTEGRATION);
  std::memset(d->warning, 0, sizeof(d->warning));
  std::memset(d->cfrc_ext, 0, sizeof(mjtNum) * 6 * m->nbody);
  std::memset(d->sensordata, 0, sizeof(mjtNum) * m->nsensordata);
#endif
}

// One world, in a frame without objects that need destruction, since an error
// longjmps out of MuJoCo back to the setjmp in RunWorld.
template <typename T>
void World(const Job& job, mjData* d, int64_t i) {
  const mjModel* m = job.ctx->model;
  const T* const* in = reinterpret_cast<const T* const*>(job.in);
  T* const* out = reinterpret_cast<T* const*>(job.out);
  Restart(job.ctx, d);
  bool init = job.op == kInit;
  int base = 0;
  if (job.op == kStepOrInit) {
    init = in[0][i] != T(0);
    base = 3;
  }
  if (init) {
    const T* qpos = job.op == kInit ? in[0] : in[1];
    const T* qvel = job.op == kInit ? in[1] : in[2];
    Load(d, m, kStepInputs[0], qpos + i * m->nq);
    Load(d, m, kStepInputs[1], qvel + i * m->nv);
    g_api->forward(m, d);
  } else {
    for (int k = 0; k < kNumStepInputs; ++k) {
      const Field& f = kStepInputs[k];
      Load(d, m, f, in[base + k] + i * f.count(m));
    }
    for (int64_t s = 0; s < job.nstep; ++s) g_api->step(m, d);
    if (job.ctx->contact_forces) g_api->rne_post_constraint(m, d);
  }
  for (int k = 0; k < kNumOutputs; ++k) {
    const Field& f = kOutputs[k];
    Store(d, m, f, out[k] + i * f.count(m));
  }
}

bool RunWorld(const Job& job, mjData* d, int64_t i) {
  std::jmp_buf buf;
  std::jmp_buf* prev_jmp = tls_jmp;
  tls_jmp = &buf;
#if MJNAX_HAS_LOG_HANDLER
  mjfLogHandler prev_handler = g_api->set_tls_log_handler(&ErrorHandler);
#endif
  volatile bool ok = true;
  if (setjmp(buf) == 0) {
    if (job.f64) {
      World<double>(job, d, i);
    } else {
      World<float>(job, d, i);
    }
  } else {
    ok = false;
  }
#if MJNAX_HAS_LOG_HANDLER
  g_api->set_tls_log_handler(prev_handler);
#endif
  tls_jmp = prev_jmp;
  // An error leaves the stack and arena marked; a full reset clears them.
  if (!ok) g_api->reset_data(job.ctx->model, d);
  return ok;
}

// Runs in the default floating-point environment, as C MuJoCo does: XLA executes with
// subnormals flushed to zero, which would change the physics.
void RunChunks(Job& job, int worker) {
  std::fesetenv(FE_DFL_ENV);
  Context* ctx = job.ctx;
  mjData*& d = ctx->scratch[worker];
  if (d == nullptr) d = g_api->make_data(ctx->model);
  if (d == nullptr) {
    job.failed = true;
    std::lock_guard<std::mutex> lock(job.error_mu);
    if (job.error.empty()) job.error = "mjnax: mj_makeData failed";
    return;
  }
  while (!job.failed.load(std::memory_order_relaxed)) {
    int64_t first = job.next.fetch_add(job.chunk);
    if (first >= job.size) break;
    int64_t last = std::min(first + job.chunk, job.size);
    for (int64_t i = first; i < last; ++i) {
      if (!RunWorld(job, d, i)) {
        job.failed = true;
        std::lock_guard<std::mutex> lock(job.error_mu);
        if (job.error.empty()) job.error = tls_error;
        break;
      }
    }
  }
}

void Pool::Work(int worker) {
  uint64_t seen = 0;
  for (;;) {
    Job* current = nullptr;
    {
      std::unique_lock<std::mutex> lock(mu);
      start.wait(lock, [&] { return generation != seen; });
      seen = generation;
      // Decide under the lock: a job that does not count this worker may end, and
      // its memory go, as soon as the lock is released.
      if (job != nullptr && worker < job->workers) current = job;
    }
    if (current == nullptr) continue;
    RunChunks(*current, worker);
    std::lock_guard<std::mutex> lock(mu);
    if (--running == 0) done.notify_one();
  }
}

void Pool::Run(Job* current) {
  if (current->workers <= 1) {
    RunChunks(*current, 0);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mu);
    job = current;
    running = current->workers - 1;
    ++generation;
  }
  start.notify_all();
  RunChunks(*current, 0);
  std::unique_lock<std::mutex> lock(mu);
  done.wait(lock, [&] { return running == 0; });
  job = nullptr;
}

// Step ``size`` worlds on the pool; returns the first MuJoCo error, or "".
std::string RunBatch(Context* ctx, int64_t op, int64_t nstep, int64_t size, bool f64,
                     const void* const* in, void* const* out) {
  Pool* pool = GetPool();
  std::lock_guard<std::mutex> batch(pool->batch);
  if (static_cast<int>(ctx->scratch.size()) < pool->size) ctx->scratch.resize(pool->size, nullptr);
  Job job;
  job.ctx = ctx;
  job.op = op;
  job.nstep = nstep;
  job.size = size;
  job.f64 = f64;
  job.in = in;
  job.out = out;
  job.error.reserve(sizeof(tls_error));  // so workers never allocate
  job.chunk = std::max<int64_t>(1, size / (static_cast<int64_t>(pool->size) * 32));
  int64_t chunks = (size + job.chunk - 1) / job.chunk;
  job.workers = static_cast<int>(std::min<int64_t>(pool->size, chunks));
  std::fenv_t caller;
  std::fegetenv(&caller);
  pool->Run(&job);
  std::fesetenv(&caller);
  return job.failed ? job.error : std::string();
}

// ------------------------------------------------------------------ handler

ffi::Error Handle(ffi::RemainingArgs args, ffi::RemainingRets rets, int64_t op, int64_t key_hi,
                  int64_t key_lo, int64_t nstep) {
  if (g_api == nullptr) return ffi::Error::Internal("mjnax: native library not initialized");
  for (const auto& [global, value, also] : g_api->fixed) {
    if (*global != value && *global != also) {
      return ffi::Error::Internal("mjnax: a MuJoCo callback or handler was set after tracing");
    }
  }
  std::shared_ptr<Context> ctx = Lookup({static_cast<uint64_t>(key_hi), static_cast<uint64_t>(key_lo)});
  if (ctx == nullptr) return ffi::Error::Internal("mjnax: no context for this model in this process");
  const mjModel* m = ctx->model;

  if (op < kInit || op > kStepOrInit) return ffi::Error::InvalidArgument("mjnax: unknown op");
  int num_in = op == kInit ? 2 : op == kStep ? kNumStepInputs : kNumStepInputs + 3;
  if (static_cast<int>(args.size()) != num_in || static_cast<int>(rets.size()) != kNumOutputs) {
    return ffi::Error::InvalidArgument("mjnax: wrong number of buffers");
  }

  std::array<const void*, kNumStepInputs + 3> in{};
  std::array<void*, kNumOutputs> out{};
  ffi::DataType dtype = ffi::DataType::INVALID;
  int64_t size = -1;
  auto check = [&](ffi::DataType t, size_t elements, int count) -> bool {
    if (dtype == ffi::DataType::INVALID) dtype = t;
    if (t != dtype || (t != ffi::DataType::F64 && t != ffi::DataType::F32)) return false;
    if (count == 0) return elements == 0;
    if (elements % count != 0) return false;
    int64_t n = static_cast<int64_t>(elements / count);
    if (size < 0) size = n;
    return n == size;
  };
  for (int k = 0; k < num_in; ++k) {
    auto buf = args.get<ffi::AnyBuffer>(k);
    if (!buf.has_value()) return buf.error();
    int count;
    if (op == kInit) {
      count = kStepInputs[k].count(m);
    } else if (op == kStepOrInit && k < 3) {
      count = k == 0 ? 1 : kStepInputs[k - 1].count(m);
    } else {
      count = kStepInputs[k - (op == kStepOrInit ? 3 : 0)].count(m);
    }
    if (!check(buf->element_type(), buf->element_count(), count)) {
      return ffi::Error::InvalidArgument("mjnax: input buffer does not match the model");
    }
    in[k] = buf->untyped_data();
  }
  for (int k = 0; k < kNumOutputs; ++k) {
    auto buf = rets.get<ffi::AnyBuffer>(k);
    if (!buf.has_value()) return buf.error();
    if (!check((*buf)->element_type(), (*buf)->element_count(), kOutputs[k].count(m))) {
      return ffi::Error::InvalidArgument("mjnax: output buffer does not match the model");
    }
    out[k] = (*buf)->untyped_data();
  }
  if (size < 0) return ffi::Error::InvalidArgument("mjnax: cannot infer the batch size");
  if (size == 0) return ffi::Error::Success();

  std::string error = RunBatch(ctx.get(), op, nstep, size, dtype == ffi::DataType::F64, in.data(),
                               out.data());
  if (!error.empty()) return ffi::Error::Internal("mjnax: MuJoCo error: " + error);
  return ffi::Error::Success();
}

// The handler: a C++ exception, such as std::bad_alloc, must not cross XLA's C interface.
ffi::Error Mujoco(ffi::RemainingArgs args, ffi::RemainingRets rets, int64_t op, int64_t key_hi,
                  int64_t key_lo, int64_t nstep) {
  try {
    return Handle(args, rets, op, key_hi, key_lo, nstep);
  } catch (const std::exception& error) {
    return ffi::Error::Internal(std::string("mjnax: ") + error.what());
  } catch (...) {
    return ffi::Error::Internal("mjnax: unknown C++ exception");
  }
}

}  // namespace

XLA_FFI_DEFINE_HANDLER(kMujoco, Mujoco,
                       ffi::Ffi::Bind()
                           .RemainingArgs()
                           .RemainingRets()
                           .Attr<int64_t>("op")
                           .Attr<int64_t>("key_hi")
                           .Attr<int64_t>("key_lo")
                           .Attr<int64_t>("nstep"));

extern "C" {

MJNAX_EXPORT XLA_FFI_Error* MjnaxMujoco(XLA_FFI_CallFrame* call_frame) {
  return (*kMujoco)(call_frame);
}

// Names of the outputs in order, comma separated.
MJNAX_EXPORT const char* mjnax_outputs() {
  static std::string names = [] {
    std::string s;
    for (int k = 0; k < kNumOutputs; ++k) {
      if (k) s += ",";
      s += kOutputs[k].name;
    }
    return s;
  }();
  return names.c_str();
}

MJNAX_EXPORT int mjnax_version() { return mjVERSION_HEADER; }

// Set the MuJoCo functions once; returns 0, or 1 if one the release has is missing.
//
// ``fns`` holds, in this order: mj_copyModel, mj_deleteModel, mj_makeData,
// mj_deleteData, mj_resetData, mj_forward, mj_step, mj_rnePostConstraint,
// _mjPRIVATE_setTlsLogHandler, mj_stateSize, mj_getState, mj_setState; entries the
// release lacks are NULL. ``fixed`` holds the addresses of globals that must keep one
// of their values in ``values`` or ``also``. ``error_hook`` is the address of the
// release's ``mju_user_error`` if it has no log handler, else NULL.
MJNAX_EXPORT int mjnax_init(void* const* fns, void* const* const* fixed, void* const* values,
                            void* const* also, int nfixed, void** error_hook) {
  if (g_api != nullptr) return 0;
  for (int k = 0; k < 8; ++k) {
    if (fns[k] == nullptr) return 1;
  }
#if MJNAX_HAS_LOG_HANDLER
  if (fns[8] == nullptr) return 1;
#else
  if (error_hook == nullptr) return 1;
#endif
#if MJNAX_HAS_STATE
  if (fns[9] == nullptr || fns[10] == nullptr || fns[11] == nullptr) return 1;
#endif
  Api* api = new Api();
  api->copy_model = reinterpret_cast<decltype(api->copy_model)>(fns[0]);
  api->delete_model = reinterpret_cast<decltype(api->delete_model)>(fns[1]);
  api->make_data = reinterpret_cast<decltype(api->make_data)>(fns[2]);
  api->delete_data = reinterpret_cast<decltype(api->delete_data)>(fns[3]);
  api->reset_data = reinterpret_cast<decltype(api->reset_data)>(fns[4]);
  api->forward = reinterpret_cast<decltype(api->forward)>(fns[5]);
  api->step = reinterpret_cast<decltype(api->step)>(fns[6]);
  api->rne_post_constraint = reinterpret_cast<decltype(api->rne_post_constraint)>(fns[7]);
#if MJNAX_HAS_LOG_HANDLER
  api->set_tls_log_handler = reinterpret_cast<SetTlsLogHandler>(fns[8]);
#else
  // The hook must stay ours: an error in a world then reaches the setjmp of that world.
  *reinterpret_cast<void (**)(const char*)>(error_hook) = &ErrorHandler;
  void* handler = reinterpret_cast<void*>(&ErrorHandler);
  api->fixed.push_back({const_cast<void* const*>(error_hook), handler, handler});
#endif
#if MJNAX_HAS_STATE
  api->state_size = reinterpret_cast<decltype(api->state_size)>(fns[9]);
  api->get_state = reinterpret_cast<decltype(api->get_state)>(fns[10]);
  api->set_state = reinterpret_cast<decltype(api->set_state)>(fns[11]);
#endif
  for (int k = 0; k < nfixed; ++k) api->fixed.push_back({fixed[k], values[k], also[k]});
  g_api = api;
#if !defined(_WIN32)
  pthread_atfork(&BeforeFork, &AfterForkInParent, &AfterForkInChild);
#endif
  return 0;
}

// Fix the pool size before first use; returns the size in effect.
MJNAX_EXPORT int mjnax_set_threads(int size) {
  try {
    std::lock_guard<std::mutex> lock(*g_pool_mu);
    if (g_pool == nullptr && size > 0) g_size = size;
    return g_pool != nullptr ? g_pool->size : g_size.load();
  } catch (...) {
    return -1;
  }
}

// Hold off batches, for a caller that swaps the release's global error hook for a while,
// as the compiler of MuJoCo 2 does; returns 0, or 1 on failure. Pair with mjnax_resume.
MJNAX_EXPORT int mjnax_pause() {
  try {
    GetPool()->batch.lock();
    return 0;
  } catch (...) {
    return 1;
  }
}

MJNAX_EXPORT void mjnax_resume() { GetPool()->batch.unlock(); }

// Add an owner of the context ``key``, copying ``model`` if it is new.
MJNAX_EXPORT int mjnax_acquire(int64_t key_hi, int64_t key_lo, const mjModel* model,
                               int contact_forces) {
  try {
    if (g_api == nullptr) return 1;
    Key key{static_cast<uint64_t>(key_hi), static_cast<uint64_t>(key_lo)};
    std::lock_guard<std::mutex> lock(*g_registry->mu);
    auto& slot = g_registry->contexts[key];
    if (slot == nullptr) {
      auto ctx = std::make_shared<Context>();
      ctx->model = g_api->copy_model(nullptr, model);
      if (ctx->model == nullptr) {
        g_registry->contexts.erase(key);
        return 2;
      }
      ctx->contact_forces = contact_forces != 0;
  #if MJNAX_HAS_STATE
  #if MJNAX_HAS_SLEEP
      // Sleep and IPC keep bookkeeping outside the integration state.
      bool full_reset = (ctx->model->opt.enableflags & (mjENBL_SLEEP | mjENBL_IPC)) != 0;
  #else
      bool full_reset = false;
  #endif
      // Plugins reset their own data, which mj_resetData asks them to do.
      full_reset = full_reset || ctx->model->nplugin > 0;
      if (!full_reset) {
        mjData* d = g_api->make_data(ctx->model);
        if (d == nullptr) {
          g_registry->contexts.erase(key);
          return 2;
        }
        ctx->initial.resize(g_api->state_size(ctx->model, mjSTATE_INTEGRATION));
        g_api->get_state(ctx->model, d, ctx->initial.data(), mjSTATE_INTEGRATION);
        g_api->delete_data(d);
      }
  #endif
      slot = ctx;
    }
    ++slot->owners;
    return 0;
  } catch (...) {
    return 2;
  }
}

// Run a batch without XLA, on float64 buffers in the handler's order; for tests.
// Returns 0, 1 if the context is unknown, or 2 on a MuJoCo error.
MJNAX_EXPORT int mjnax_run_batch(int64_t key_hi, int64_t key_lo, int64_t op, int64_t nstep,
                                 int64_t size, const void* const* in, void* const* out) {
  std::shared_ptr<Context> ctx =
      Lookup({static_cast<uint64_t>(key_hi), static_cast<uint64_t>(key_lo)});
  if (ctx == nullptr) return 1;
  return RunBatch(ctx.get(), op, nstep, size, true, in, out).empty() ? 0 : 2;
}

// Number of live contexts; for tests.
MJNAX_EXPORT int mjnax_context_count() {
  std::lock_guard<std::mutex> lock(*g_registry->mu);
  return static_cast<int>(g_registry->contexts.size());
}

// Drop an owner; the last one frees the context after running calls end.
MJNAX_EXPORT void mjnax_release(int64_t key_hi, int64_t key_lo) {
  Key key{static_cast<uint64_t>(key_hi), static_cast<uint64_t>(key_lo)};
  std::lock_guard<std::mutex> lock(*g_registry->mu);
  auto it = g_registry->contexts.find(key);
  if (it != g_registry->contexts.end() && --it->second->owners <= 0) {
    g_registry->contexts.erase(it);
  }
}

}  // extern "C"
