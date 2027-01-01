// Batched, threaded C MuJoCo programs as an XLA FFI custom call.
//
// Compiled once per MuJoCo release, against its headers; every MuJoCo function is
// reached through pointers that Python resolves from that release's library, already
// loaded in the process. A call runs a program on every world of a batch: it resets the
// world's reused mjData, loads the program's state fields, calls the program's MuJoCo
// functions, and stores every field. A process-wide pool of native threads runs the
// worlds, each on its own mjData, and writes straight into XLA buffers.
//
// Each thread's mjData last held another world, so five rules make a world's outputs
// depend on its inputs and program alone, as if it ran on a fresh mjData:
//   1. A program loads only state fields (see kFields) and model fields (rule 5).
//   2. A program calls a function only after computing the stage it needs (see
//      MJNAX_FUNCTIONS), and every call runs at least once.
//   3. The reset gives every field that a program neither loads nor computes its value in
//      a reset world (see Reset).
//   4. A model whose state outside the loaded fields changes as it steps is refused,
//      since every call would drop that state (see Unsupported).
//   5. A program loads only the model fields of kModelFields, which a world may carry its
//      own values of. They go into the thread's own copy of the model, as a user writes
//      mjModel between steps: nothing derived from them is recomputed. A field that an
//      earlier world wrote and the program does not load is restored first (see Own).
// Decode checks rules 1, 2, and 5, mjnax_acquire rule 4.
//
// A call fails, as on a MuJoCo error, if MuJoCo warns in any world (see kWarnings): it then
// changed the physics to carry on, resetting a world whose state went bad, dropping
// contacts or constraints, or ignoring a bad control, and the outputs would hide it.
//
// A program compiled for an NVIDIA GPU calls the same code: the worlds still run on the CPU,
// between copies of the batch to and from pinned host memory (see RunFromGpu).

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
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#endif
#if defined(__linux__)
#include <dlfcn.h>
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

// ----------------------------------------------------------------- functions

// MuJoCo functions that a program may call, each taking only the model and the data,
// which the static_asserts below check against the release's headers. A program names a
// function by its index here: 0 is mj_step, 1 mj_forward, 2 mj_step1, 3
// mj_rnePostConstraint. Python reads the names from mjnax_functions() and never hard-codes
// an index; a new function is appended, with its stages and a test that it matches C
// MuJoCo bit for bit.
//
// Each function needs a stage of computation and leaves one, in MuJoCo's mjtStage terms.
// After the reset and load, the data holds the loaded state and nothing computed from it
// (mjSTAGE_NONE): every later stage, including the contacts and constraint forces in the
// arena that the reset does not clear, belongs to another world. A function runs only once
// the program has computed the stage it needs; it then leaves its own.
//
//   function              needs         leaves
//   mj_step               mjSTAGE_NONE  mjSTAGE_ACC, as its last physics step computed it,
//                                       before integrating (with RK4, at the last
//                                       intermediate state)
//   mj_forward            mjSTAGE_NONE  mjSTAGE_ACC at the state
//   mj_step1              mjSTAGE_NONE  mjSTAGE_VEL at the state: it rebuilds the contacts
//                                       and constraints but does not solve them
//   mj_rnePostConstraint  mjSTAGE_ACC   mjSTAGE_ACC: it reads contacts and constraint forces
using Function = void (*)(const mjModel*, mjData*);

#define MJNAX_FUNCTIONS(X)                           \
  X(mj_step, mjSTAGE_NONE, mjSTAGE_ACC)              \
  X(mj_forward, mjSTAGE_NONE, mjSTAGE_ACC)           \
  X(mj_step1, mjSTAGE_NONE, mjSTAGE_VEL)             \
  X(mj_rnePostConstraint, mjSTAGE_ACC, mjSTAGE_ACC)

struct Allowed {
  const char* name;
  int needs;   // mjtStage that the program must have computed before the call
  int leaves;  // mjtStage computed after it
};

#define MJNAX_ALLOWED(fn, needs, leaves) Allowed{#fn, needs, leaves},
const Allowed kFunctions[] = {MJNAX_FUNCTIONS(MJNAX_ALLOWED)};
#undef MJNAX_ALLOWED
constexpr int kNumFunctions = sizeof(kFunctions) / sizeof(kFunctions[0]);

const char* const kStageNames[] = {"mjSTAGE_NONE", "mjSTAGE_POS", "mjSTAGE_VEL", "mjSTAGE_ACC"};

#define MJNAX_CHECK(fn, needs, leaves) \
  static_assert(std::is_same_v<decltype(&fn), Function>, #fn " takes more than (m, d)");
MJNAX_FUNCTIONS(MJNAX_CHECK)
#undef MJNAX_CHECK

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
  Function functions[kNumFunctions] = {};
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

enum class Kind { kArray, kTime, kCount };

struct Field {
  const char* name;
  Kind kind;
  mjtNum* mjData::*member;
  int (*count)(const mjModel*);
  bool derived = false;  // computed from the state, zero in a reset world; else a state field
};

#define MJNAX_FIELD(name, count) \
  Field { #name, Kind::kArray, &mjData::name, [](const mjModel* m) -> int { return count; } }
#define MJNAX_DERIVED(name, count)                                                         \
  Field {                                                                                \
    #name, Kind::kArray, &mjData::name, [](const mjModel* m) -> int { return count; }, true \
  }

// Fields of mjData that every call stores, all of them in this order: Python's (*STATE,
// *DERIVED, "native"), read from mjnax_outputs(). A program names a field by its index
// here (0 is qpos, 1 qvel, 2 act, 3 ctrl, 4 time, ...) and loads only state fields: those
// of MuJoCo's integration state (mjSTATE_INTEGRATION) that tasks read and write. The rest
// of the integration state, applied forces, active equalities, and user data, keeps its
// reset value, since only callers change it.
const Field kFields[] = {
    MJNAX_FIELD(qpos, m->nq),
    MJNAX_FIELD(qvel, m->nv),
    MJNAX_FIELD(act, m->na),
    MJNAX_FIELD(ctrl, m->nu),
    Field{"time", Kind::kTime, nullptr, [](const mjModel*) -> int { return 1; }},
    MJNAX_FIELD(mocap_pos, 3 * m->nmocap),
    MJNAX_FIELD(mocap_quat, 4 * m->nmocap),
    MJNAX_DERIVED(xpos, 3 * m->nbody),
    MJNAX_DERIVED(xmat, 9 * m->nbody),
    MJNAX_DERIVED(xquat, 4 * m->nbody),
    MJNAX_DERIVED(xipos, 3 * m->nbody),
    MJNAX_DERIVED(xanchor, 3 * m->njnt),
    MJNAX_DERIVED(geom_xpos, 3 * m->ngeom),
    MJNAX_DERIVED(geom_xmat, 9 * m->ngeom),
    MJNAX_DERIVED(site_xpos, 3 * m->nsite),
    MJNAX_DERIVED(site_xmat, 9 * m->nsite),
    MJNAX_DERIVED(subtree_com, 3 * m->nbody),
    MJNAX_DERIVED(cinert, 10 * m->nbody),
    MJNAX_DERIVED(cvel, 6 * m->nbody),
    MJNAX_DERIVED(cfrc_ext, 6 * m->nbody),
    MJNAX_DERIVED(qfrc_actuator, m->nv),
    MJNAX_DERIVED(qfrc_constraint, m->nv),
    MJNAX_DERIVED(sensordata, m->nsensordata),
    Field{"ncon", Kind::kCount, nullptr, [](const mjModel*) -> int { return 1; }, true},
    MJNAX_FIELD(qacc_warmstart, m->nv),
};
constexpr int kNumFields = sizeof(kFields) / sizeof(kFields[0]);

// Fields of mjModel that a world may carry its own values of (rule 5), in this order:
// Python's MODEL_FIELDS, read from mjnax_model_fields(). A program names one by kNumFields
// plus its index here. Each is one that dm_control writes without recomputing anything:
// the coefficients of point_mass's fixed tendons and quadruped's terrain heights every
// episode, and the disable flags under which its resets run mj_forward, without actuation.
struct ModelField {
  const char* name;
  int (*count)(const mjModel*);
  float* (*floats)(const mjModel*);   // the field, if MuJoCo stores it in float
  mjtNum* (*nums)(const mjModel*);    // the field, if MuJoCo stores it in mjtNum
  int* (*ints)(const mjModel*);       // the field, if MuJoCo stores it in int
};

const ModelField kModelFields[] = {
    {"hfield_data", [](const mjModel* m) -> int { return m->nhfielddata; },
     [](const mjModel* m) -> float* { return m->hfield_data; }, nullptr, nullptr},
    {"wrap_prm", [](const mjModel* m) -> int { return m->nwrap; }, nullptr,
     [](const mjModel* m) -> mjtNum* { return m->wrap_prm; }, nullptr},
    {"disableflags", [](const mjModel*) -> int { return 1; }, nullptr, nullptr,
     [](const mjModel* m) -> int* { return const_cast<int*>(&m->opt.disableflags); }},
};
constexpr int kNumModelFields = sizeof(kModelFields) / sizeof(kModelFields[0]);
constexpr int kNumInputs = kNumFields + kNumModelFields;
static_assert(kNumModelFields <= 32, "Own::written holds one bit per model field");

// Elements per world of input field ``field``, a field of mjData or of mjModel.
int Count(int field, const mjModel* m) {
  return field < kNumFields ? kFields[field].count(m) : kModelFields[field - kNumFields].count(m);
}

const char* Name(int field) {
  return field < kNumFields ? kFields[field].name : kModelFields[field - kNumFields].name;
}

// MuJoCo's warnings, each a change MuJoCo made to the physics to carry on, by their value in
// this release; MuJoCo 4.1 dropped mjWARN_VGEOMFULL, which shifts the others. The
// static_assert fails to compile a release with a warning this table does not name.
struct Warning {
  int value;
  const char* name;
};

#define MJNAX_WARNING(name) Warning{name, #name}
const Warning kWarnings[] = {
    MJNAX_WARNING(mjWARN_INERTIA),    MJNAX_WARNING(mjWARN_CONTACTFULL),
    MJNAX_WARNING(mjWARN_CNSTRFULL),
#if mjVERSION_HEADER < 410
    MJNAX_WARNING(mjWARN_VGEOMFULL),
#endif
    MJNAX_WARNING(mjWARN_BADQPOS),    MJNAX_WARNING(mjWARN_BADQVEL),
    MJNAX_WARNING(mjWARN_BADQACC),    MJNAX_WARNING(mjWARN_BADCTRL),
};
#undef MJNAX_WARNING
static_assert(sizeof(kWarnings) / sizeof(kWarnings[0]) == mjNWARNING,
              "kWarnings must name every warning of this MuJoCo release");

// ------------------------------------------------------------------ program

constexpr int kMaxCalls = 16;

// What a call runs on a world: the state fields it loads, from consecutive input buffers
// starting at ``first``, then its MuJoCo functions in order, each ``repeat`` times. A
// field it neither loads nor computes keeps the value of a reset world.
//
// A program arrives as two int64 arrays. ``calls`` is flat pairs (function index,
// repeat); ``fields`` is field indices, the k-th naming the field of input buffer
// ``first + k``. For example, dm_control's step with 10 physics steps is
//
//   calls  = [0, 10,                      mj_step x10
//             2, 1]                       mj_step1
//   fields = [0, 1, 2, 4, 5, 6, 22, 3]    qpos qvel act time mocap_pos mocap_quat
//                                         qacc_warmstart ctrl
struct Program {
  int ncalls = 0;
  int function[kMaxCalls] = {};
  int64_t repeat[kMaxCalls] = {};
  int ninputs = 0;
  int field[kNumInputs] = {};
  int first = 0;
  uint32_t model = 0;  // one bit per model field it loads
};

// Decode ``calls`` (pairs of function index and repeat) and ``fields`` (field indices)
// into ``program``, checking rules 1 and 2; returns why the program is refused, or "".
std::string Decode(const int64_t* calls, size_t ncalls, const int64_t* fields, size_t nfields,
                   int first, Program& program) {
  if (ncalls % 2 != 0 || ncalls / 2 > static_cast<size_t>(kMaxCalls)) {
    return "mjnax: a program is pairs of function and repeat, at most " +
           std::to_string(kMaxCalls) + " of them";
  }
  program.ncalls = static_cast<int>(ncalls / 2);
  int stage = mjSTAGE_NONE;
  for (int k = 0; k < program.ncalls; ++k) {
    int64_t function = calls[2 * k], repeat = calls[2 * k + 1];
    if (function < 0 || function >= kNumFunctions) {
      return "mjnax: function " + std::to_string(function) + " is not one programs may call";
    }
    const Allowed& allowed = kFunctions[function];
    if (repeat < 1) {
      return std::string("mjnax: ") + allowed.name + " must run at least once, not " +
             std::to_string(repeat) + " times";
    }
    if (stage < allowed.needs) {
      return std::string("mjnax: ") + allowed.name + " needs " + kStageNames[allowed.needs] +
             ", which no earlier call of the program computes";
    }
    stage = allowed.leaves;
    program.function[k] = static_cast<int>(function);
    program.repeat[k] = repeat;
  }
  if (nfields > static_cast<size_t>(kNumInputs)) return "mjnax: a program loads too many fields";
  bool seen[kNumInputs] = {};
  program.ninputs = static_cast<int>(nfields);
  for (size_t k = 0; k < nfields; ++k) {
    int64_t field = fields[k];
    if (field < 0 || field >= kNumInputs) {
      return "mjnax: field " + std::to_string(field) +
             " is not one of mjnax_outputs() or mjnax_model_fields()";
    }
    if (field < kNumFields && kFields[field].derived) {
      return std::string("mjnax: a program loads only state fields, not ") + kFields[field].name;
    }
    if (seen[field]) return std::string("mjnax: a program loads ") + Name(field) + " twice";
    seen[field] = true;
    program.field[k] = static_cast<int>(field);
    if (field >= kNumFields) program.model |= 1u << (field - kNumFields);
  }
  program.first = first;
  return "";
}

// Model sizes that some releases lack, zero there.
#define MJNAX_SIZE(name)                                                           \
  template <typename M>                                                            \
  auto Size_##name(const M* m, int) -> decltype(static_cast<int64_t>(m->name)) {  \
    return static_cast<int64_t>(m->name);                                          \
  }                                                                                \
  template <typename M>                                                            \
  int64_t Size_##name(const M*, long) {                                            \
    return 0;                                                                      \
  }
MJNAX_SIZE(npluginstate)
MJNAX_SIZE(nhistory)
MJNAX_SIZE(nplastic)
#undef MJNAX_SIZE

// Why programs cannot run ``m`` exactly (rule 4), or "". A call resets every world and loads
// only its state fields, so any other state that changes as the model steps would be lost
// between calls: plugin state, the history of delays, and plastic state, which are in the
// integration state, and sleep and IPC, which keep theirs outside it.
std::string Unsupported(const mjModel* m) {
  std::string parts;
  auto add = [&](const char* part) {
    if (!parts.empty()) parts += ", ";
    parts += part;
  };
  if (Size_npluginstate(m, 0) > 0) add("plugin state");
  if (Size_nhistory(m, 0) > 0) add("delay history");
  if (Size_nplastic(m, 0) > 0) add("plastic state");
#if MJNAX_HAS_SLEEP
  if (m->opt.enableflags & mjENBL_SLEEP) add("sleep");
  if (m->opt.enableflags & mjENBL_IPC) add("IPC");
#endif
  if (parts.empty()) return parts;
  return "mjnax: the model has state that programs do not carry between calls: " + parts;
}

// ------------------------------------------------------------------ context

// A worker's own copy of the model, for programs that load model fields, and which of
// them a world wrote into it.
struct Own {
  mjModel* model = nullptr;
  uint32_t written = 0;
};

struct Context {
  mjModel* model = nullptr;
  std::vector<mjData*> scratch;  // one per worker, made by that worker
  std::vector<Own> own;          // one per worker, made by that worker if a program needs it
  int64_t owners = 0;
  // Integration state of a reset mjData; restoring it resets a world exactly, since every
  // other mjData field is a function of it. Empty where that does not hold: on MuJoCo 2,
  // which has no state functions, and with plugins, which reset their own data.
  std::vector<mjtNum> initial;

  ~Context() {
    for (mjData* d : scratch) {
      if (d != nullptr) g_api->delete_data(d);
    }
    for (Own& o : own) {
      if (o.model != nullptr) g_api->delete_model(o.model);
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
  Program main;
  Program alternative;  // run where the leading flag buffer is nonzero, if ``branch``
  bool branch = false;
  uint32_t model = 0;  // model fields that either program loads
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
    std::snprintf(tls_error, sizeof(tls_error), "MuJoCo error: %s: %s", msg->func, msg->subject);
  } else {
    std::snprintf(tls_error, sizeof(tls_error), "MuJoCo error: %s", msg->subject);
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
  std::snprintf(tls_error, sizeof(tls_error), "MuJoCo error: %s", msg);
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
  if (f.kind == Kind::kCount) {
    dst[0] = static_cast<T>(d->ncon);
    return;
  }
  const mjtNum* src = d->*(f.member);
  for (int j = 0; j < n; ++j) dst[j] = static_cast<T>(src[j]);
}

// Write model field ``f`` of one world into ``m``, a worker's own copy.
template <typename T>
void LoadModel(const mjModel* m, const ModelField& f, const T* src) {
  int n = f.count(m);
  if (f.floats != nullptr) {
    float* dst = f.floats(m);
    for (int j = 0; j < n; ++j) dst[j] = static_cast<float>(src[j]);
  } else if (f.nums != nullptr) {
    mjtNum* dst = f.nums(m);
    for (int j = 0; j < n; ++j) dst[j] = static_cast<mjtNum>(src[j]);
  } else {
    int* dst = f.ints(m);
    for (int j = 0; j < n; ++j) dst[j] = static_cast<int>(src[j]);
  }
}

// Prepare a worker's own model for a program that loads the model fields ``loads`` (rule
// 5): give back the shared model's values of those an earlier world wrote and this
// program does not load, since another program of the same model may not carry them.
void Restore(const mjModel* shared, Own& own, uint32_t loads) {
  uint32_t stale = own.written & ~loads;
  for (int j = 0; j < kNumModelFields; ++j) {
    if (((stale >> j) & 1u) == 0) continue;
    const ModelField& f = kModelFields[j];
    int n = f.count(shared);
    if (f.floats != nullptr) {
      std::memcpy(f.floats(own.model), f.floats(shared), sizeof(float) * n);
    } else if (f.nums != nullptr) {
      std::memcpy(f.nums(own.model), f.nums(shared), sizeof(mjtNum) * n);
    } else {
      std::memcpy(f.ints(own.model), f.ints(shared), sizeof(int) * n);
    }
  }
  own.written = loads;
}

// Reset scratch data as a world (rule 3): restore the integration state, as mj_resetData
// does, and zero the warnings and every derived field. The data last held another world,
// so without this a field that a program neither loads nor computes would return that
// world's value; with it, the field returns its value in a reset world. Contacts and
// constraints, in the arena, keep the other world's values; rule 2 keeps programs from
// reading them before computing them.
void Reset(const Context* ctx, mjData* d) {
  const mjModel* m = ctx->model;
  if (ctx->initial.empty()) {
    g_api->reset_data(m, d);
  } else {
#if MJNAX_HAS_STATE
    g_api->set_state(m, d, ctx->initial.data(), mjSTATE_INTEGRATION);
    std::memset(d->warning, 0, sizeof(d->warning));
#endif
  }
  for (const Field& f : kFields) {
    if (!f.derived) continue;
    if (f.kind == Kind::kCount) {
      d->ncon = 0;
    } else {
      std::memset(d->*(f.member), 0, sizeof(mjtNum) * f.count(m));
    }
  }
}

// Write why world ``i``, which started its call at ``time``, fails if MuJoCo warned in it;
// returns whether it did. The reset zeroed the counts, so they are the world's own.
bool Warned(const mjData* d, int64_t i, mjtNum time) {
  for (const Warning& w : kWarnings) {
    if (d->warning[w.value].number > 0) {
      std::snprintf(tls_error, sizeof(tls_error),
                    "MuJoCo warning in world %lld, from time %.17g: %s (info %d)",
                    static_cast<long long>(i), static_cast<double>(time), w.name,
                    static_cast<int>(d->warning[w.value].lastinfo));
      return true;
    }
  }
  return false;
}

// One world, in a frame without objects that need destruction, since an error
// longjmps out of MuJoCo back to the setjmp in RunWorld. Whatever the program, a world
// runs the same steps: pick the program (the alternative where its flag is nonzero),
// reset the scratch data as a world, load the program's fields from row ``i`` of its
// input buffers, call each function ``repeat`` times, fail if MuJoCo warned, and store
// every field into row ``i`` of the outputs. A program that loads model fields runs on the
// worker's own copy of the model, ``own``. Returns whether the world succeeded.
template <typename T>
bool World(const Job& job, mjData* d, Own& own, int64_t i) {
  const mjModel* m = job.ctx->model;
  const T* const* in = reinterpret_cast<const T* const*>(job.in);
  T* const* out = reinterpret_cast<T* const*>(job.out);
  const Program& program = job.branch && in[0][i] != T(0) ? job.alternative : job.main;
  if (program.model != 0) {
    Restore(m, own, program.model);
    m = own.model;
  }
  Reset(job.ctx, d);
  for (int k = 0; k < program.ninputs; ++k) {
    int field = program.field[k];
    const T* src = in[program.first + k] + i * Count(field, m);
    if (field < kNumFields) {
      Load(d, m, kFields[field], src);
    } else {
      LoadModel(m, kModelFields[field - kNumFields], src);
    }
  }
  mjtNum time = d->time;
  for (int k = 0; k < program.ncalls; ++k) {
    Function function = g_api->functions[program.function[k]];
    for (int64_t s = 0; s < program.repeat[k]; ++s) function(m, d);
  }
  if (Warned(d, i, time)) return false;
  for (int k = 0; k < kNumFields; ++k) {
    const Field& f = kFields[k];
    Store(d, m, f, out[k] + i * f.count(m));
  }
  return true;
}

bool RunWorld(const Job& job, mjData* d, Own& own, int64_t i) {
  std::jmp_buf buf;
  std::jmp_buf* prev_jmp = tls_jmp;
  tls_jmp = &buf;
#if MJNAX_HAS_LOG_HANDLER
  mjfLogHandler prev_handler = g_api->set_tls_log_handler(&ErrorHandler);
#endif
  volatile bool ok = true;
  if (setjmp(buf) == 0) {
    ok = job.f64 ? World<double>(job, d, own, i) : World<float>(job, d, own, i);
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
  Own& own = ctx->own[worker];
  if (job.model != 0 && own.model == nullptr) own.model = g_api->copy_model(nullptr, ctx->model);
  if (d == nullptr || (job.model != 0 && own.model == nullptr)) {
    job.failed = true;
    std::lock_guard<std::mutex> lock(job.error_mu);
    if (job.error.empty()) job.error = d == nullptr ? "mj_makeData failed" : "mj_copyModel failed";
    return;
  }
  while (!job.failed.load(std::memory_order_relaxed)) {
    int64_t first = job.next.fetch_add(job.chunk);
    if (first >= job.size) break;
    int64_t last = std::min(first + job.chunk, job.size);
    for (int64_t i = first; i < last; ++i) {
      if (!RunWorld(job, d, own, i)) {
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

// Run ``main``, or ``alternative`` where the leading flag buffer is nonzero if one is given,
// on ``size`` worlds on the pool; returns why the first failing world failed, or "".
std::string RunBatch(Context* ctx, const Program& main, const Program* alternative, int64_t size,
                     bool f64, const void* const* in, void* const* out) {
  Pool* pool = GetPool();
  std::lock_guard<std::mutex> batch(pool->batch);
  if (static_cast<int>(ctx->scratch.size()) < pool->size) ctx->scratch.resize(pool->size, nullptr);
  if (static_cast<int>(ctx->own.size()) < pool->size) ctx->own.resize(pool->size);
  Job job;
  job.ctx = ctx;
  job.main = main;
  job.branch = alternative != nullptr;
  if (alternative != nullptr) job.alternative = *alternative;
  job.model = main.model | (alternative != nullptr ? alternative->model : 0u);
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

// ---------------------------------------------------------------------- gpu

#if defined(__linux__)

// The CUDA driver's functions that move a batch between a GPU and the host. They are opened
// when the first batch arrives from a GPU, whose program has the driver loaded, so that the
// library needs no CUDA to build or to load.
struct Driver {
  using Address = unsigned long long;
  static constexpr unsigned kPortable = 1;  // CU_MEMHOSTALLOC_PORTABLE: pinned for every GPU

  int (*context_of)(void* stream, void** context) = nullptr;
  int (*push)(void* context) = nullptr;
  int (*pop)(void** context) = nullptr;
  int (*to_host)(void* to, Address from, size_t bytes, void* stream) = nullptr;
  int (*to_gpu)(Address to, const void* from, size_t bytes, void* stream) = nullptr;
  int (*wait)(void* stream) = nullptr;
  int (*allocate)(void** host, size_t bytes, unsigned flags) = nullptr;
  int (*free)(void* host) = nullptr;
  bool found = false;

  Driver() {
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) return;
    auto open = [&](auto& function, const char* name) {
      function = reinterpret_cast<std::decay_t<decltype(function)>>(dlsym(library, name));
      return function != nullptr;
    };
    found = open(context_of, "cuStreamGetCtx") && open(push, "cuCtxPushCurrent_v2") &&
            open(pop, "cuCtxPopCurrent_v2") && open(to_host, "cuMemcpyDtoHAsync_v2") &&
            open(to_gpu, "cuMemcpyHtoDAsync_v2") && open(wait, "cuStreamSynchronize") &&
            open(allocate, "cuMemHostAlloc") && open(free, "cuMemFreeHost");
  }
};

// Run a batch whose buffers, of ``in_bytes`` and ``out_bytes``, are on the GPU of ``stream``:
// wait for the inputs, copied to pinned host memory, run the batch on the pool, and wait for
// the outputs, copied back. Returns why it failed, or "".
std::string RunFromGpu(void* stream, Context* ctx, const Program& main,
                       const Program* alternative, int64_t size, bool f64, int num_in,
                       const void* const* in, const size_t* in_bytes, void* const* out,
                       const size_t* out_bytes) {
  static const Driver driver;
  static std::mutex mu;  // guards the pinned memory, which batches reuse and grow
  static char* pinned = nullptr;
  static size_t capacity = 0;
  if (!driver.found) return "the CUDA driver library, libcuda.so.1, is missing";

  std::lock_guard<std::mutex> lock(mu);
  void* gpu = nullptr;
  if (driver.context_of(stream, &gpu) != 0 || driver.push(gpu) != 0) return "no CUDA context";
  struct Pop {
    ~Pop() {
      void* context = nullptr;
      driver.pop(&context);
    }
    const Driver& driver;
  } pop{driver};

  auto aligned = [](size_t bytes) { return (bytes + 63) & ~static_cast<size_t>(63); };
  size_t total = 0;
  for (int k = 0; k < num_in; ++k) total += aligned(in_bytes[k]);
  for (int k = 0; k < kNumFields; ++k) total += aligned(out_bytes[k]);
  if (total > capacity) {
    if (pinned != nullptr) driver.free(pinned);
    pinned = nullptr;
    capacity = 0;
    if (driver.allocate(reinterpret_cast<void**>(&pinned), total, Driver::kPortable) != 0) {
      pinned = nullptr;
      return "cannot allocate pinned host memory for the batch";
    }
    capacity = total;
  }

  std::array<const void*, 1 + 2 * kNumInputs> host_in{};
  std::array<void*, kNumFields> host_out{};
  char* next = pinned;
  int failed = 0;
  for (int k = 0; k < num_in; ++k) {
    host_in[k] = next;
    if (in_bytes[k] > 0) {
      failed |= driver.to_host(next, reinterpret_cast<Driver::Address>(in[k]), in_bytes[k], stream);
    }
    next += aligned(in_bytes[k]);
  }
  failed |= driver.wait(stream);
  if (failed != 0) return "cannot copy the batch from the GPU";

  for (int k = 0; k < kNumFields; ++k) {
    host_out[k] = next;
    next += aligned(out_bytes[k]);
  }
  std::string error =
      RunBatch(ctx, main, alternative, size, f64, host_in.data(), host_out.data());
  if (!error.empty()) return error;

  for (int k = 0; k < kNumFields; ++k) {
    if (out_bytes[k] > 0) {
      failed |= driver.to_gpu(reinterpret_cast<Driver::Address>(out[k]), host_out[k],
                              out_bytes[k], stream);
    }
  }
  failed |= driver.wait(stream);
  return failed != 0 ? "cannot copy the batch to the GPU" : "";
}

#else

std::string RunFromGpu(void*, Context*, const Program&, const Program*, int64_t, bool, int,
                       const void* const*, const size_t*, void* const*, const size_t*) {
  return "programs compiled for a GPU run only on Linux";
}

#endif

// ------------------------------------------------------------------ handler

// The handler's attributes:
//   key_hi, key_lo       the context of the model
//   program, inputs      the main program, as Program describes: calls and fields
//   alternative,         a second program and its fields, run on the worlds whose flag
//   alternative_inputs   is nonzero; empty if there is none
// The buffers, each with the batch on axis 0:
//   inputs   [flag, alternative's fields..., program's fields...] with an alternative,
//            else [program's fields...]; a field is one of mjData or of mjModel
//   outputs  every field of kFields, in order
// They are on the GPU of ``stream``, or on the host if it is null.
using Ints = ffi::Span<const int64_t>;

const int64_t* Begin(Ints span) { return span.size() == 0 ? nullptr : &span[0]; }

ffi::Error Handle(void* stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                  int64_t key_hi, int64_t key_lo, Ints program, Ints inputs, Ints alternative,
                  Ints alternative_inputs) {
  if (g_api == nullptr) return ffi::Error::Internal("mjnax: native library not initialized");
  for (const auto& [global, value, also] : g_api->fixed) {
    if (*global != value && *global != also) {
      return ffi::Error::Internal("mjnax: a MuJoCo callback or handler was set after tracing");
    }
  }
  std::shared_ptr<Context> ctx = Lookup({static_cast<uint64_t>(key_hi), static_cast<uint64_t>(key_lo)});
  if (ctx == nullptr) return ffi::Error::Internal("mjnax: no context for this model in this process");
  const mjModel* m = ctx->model;

  bool branch = alternative.size() > 0;
  Program main, other;
  int first = branch ? 1 + static_cast<int>(alternative_inputs.size()) : 0;
  std::string bad = Decode(Begin(program), program.size(), Begin(inputs), inputs.size(), first, main);
  if (bad.empty() && branch) {
    bad = Decode(Begin(alternative), alternative.size(), Begin(alternative_inputs),
                 alternative_inputs.size(), 1, other);
  }
  if (!bad.empty()) return ffi::Error::InvalidArgument(bad);
  int num_in = first + main.ninputs;
  if (static_cast<int>(args.size()) != num_in || static_cast<int>(rets.size()) != kNumFields) {
    return ffi::Error::InvalidArgument("mjnax: wrong number of buffers");
  }

  std::array<const void*, 1 + 2 * kNumInputs> in{};
  std::array<void*, kNumFields> out{};
  std::array<size_t, 1 + 2 * kNumInputs> in_bytes{};
  std::array<size_t, kNumFields> out_bytes{};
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
    if (branch && k == 0) {
      count = 1;
    } else if (k < first) {
      count = Count(other.field[k - 1], m);
    } else {
      count = Count(main.field[k - first], m);
    }
    if (!check(buf->element_type(), buf->element_count(), count)) {
      return ffi::Error::InvalidArgument("mjnax: input buffer does not match the model");
    }
    in[k] = buf->untyped_data();
    in_bytes[k] = buf->size_bytes();
  }
  for (int k = 0; k < kNumFields; ++k) {
    auto buf = rets.get<ffi::AnyBuffer>(k);
    if (!buf.has_value()) return buf.error();
    if (!check((*buf)->element_type(), (*buf)->element_count(), kFields[k].count(m))) {
      return ffi::Error::InvalidArgument("mjnax: output buffer does not match the model");
    }
    out[k] = (*buf)->untyped_data();
    out_bytes[k] = (*buf)->size_bytes();
  }
  if (size < 0) return ffi::Error::InvalidArgument("mjnax: cannot infer the batch size");
  if (size == 0) return ffi::Error::Success();

  bool f64 = dtype == ffi::DataType::F64;
  const Program* second = branch ? &other : nullptr;
  std::string error =
      stream == nullptr
          ? RunBatch(ctx.get(), main, second, size, f64, in.data(), out.data())
          : RunFromGpu(stream, ctx.get(), main, second, size, f64, num_in, in.data(),
                       in_bytes.data(), out.data(), out_bytes.data());
  if (!error.empty()) return ffi::Error::Internal("mjnax: " + error);
  return ffi::Error::Success();
}

// Handle without letting a C++ exception, such as std::bad_alloc, cross XLA's C interface.
template <typename... Args>
ffi::Error Guarded(Args... args) {
  try {
    return Handle(args...);
  } catch (const std::exception& error) {
    return ffi::Error::Internal(std::string("mjnax: ") + error.what());
  } catch (...) {
    return ffi::Error::Internal("mjnax: unknown C++ exception");
  }
}

// The handler of programs compiled for the CPU.
ffi::Error Mujoco(ffi::RemainingArgs args, ffi::RemainingRets rets, int64_t key_hi,
                  int64_t key_lo, Ints program, Ints inputs, Ints alternative,
                  Ints alternative_inputs) {
  return Guarded(static_cast<void*>(nullptr), args, rets, key_hi, key_lo, program, inputs,
                 alternative, alternative_inputs);
}

// The handler of programs compiled for an NVIDIA GPU, whose stream orders the copies.
ffi::Error MujocoFromGpu(void* stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                         int64_t key_hi, int64_t key_lo, Ints program, Ints inputs,
                         Ints alternative, Ints alternative_inputs) {
  if (stream == nullptr) return ffi::Error::Internal("mjnax: a GPU program without a stream");
  return Guarded(stream, args, rets, key_hi, key_lo, program, inputs, alternative,
                 alternative_inputs);
}

}  // namespace

XLA_FFI_DEFINE_HANDLER(kMujoco, Mujoco,
                       ffi::Ffi::Bind()
                           .RemainingArgs()
                           .RemainingRets()
                           .Attr<int64_t>("key_hi")
                           .Attr<int64_t>("key_lo")
                           .Attr<Ints>("program")
                           .Attr<Ints>("inputs")
                           .Attr<Ints>("alternative")
                           .Attr<Ints>("alternative_inputs"));

XLA_FFI_DEFINE_HANDLER(kMujocoFromGpu, MujocoFromGpu,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<void*>>()
                           .RemainingArgs()
                           .RemainingRets()
                           .Attr<int64_t>("key_hi")
                           .Attr<int64_t>("key_lo")
                           .Attr<Ints>("program")
                           .Attr<Ints>("inputs")
                           .Attr<Ints>("alternative")
                           .Attr<Ints>("alternative_inputs"));

extern "C" {

MJNAX_EXPORT XLA_FFI_Error* MjnaxMujoco(XLA_FFI_CallFrame* call_frame) {
  return (*kMujoco)(call_frame);
}

MJNAX_EXPORT XLA_FFI_Error* MjnaxMujocoFromGpu(XLA_FFI_CallFrame* call_frame) {
  return (*kMujocoFromGpu)(call_frame);
}

// Names of the fields in order, comma separated: the outputs, and what programs load.
MJNAX_EXPORT const char* mjnax_outputs() {
  static std::string names = [] {
    std::string s;
    for (int k = 0; k < kNumFields; ++k) {
      if (k) s += ",";
      s += kFields[k].name;
    }
    return s;
  }();
  return names.c_str();
}

// Names of the model fields that programs may load, in order, comma separated.
MJNAX_EXPORT const char* mjnax_model_fields() {
  static std::string names = [] {
    std::string s;
    for (int k = 0; k < kNumModelFields; ++k) {
      if (k) s += ",";
      s += kModelFields[k].name;
    }
    return s;
  }();
  return names.c_str();
}

// Names of the MuJoCo functions that programs may call, in order, comma separated.
MJNAX_EXPORT const char* mjnax_functions() {
  static std::string names = [] {
    std::string s;
    for (int k = 0; k < kNumFunctions; ++k) {
      if (k) s += ",";
      s += kFunctions[k].name;
    }
    return s;
  }();
  return names.c_str();
}

// Check a program as every call does, as Program describes its ``calls`` and ``fields``;
// returns 0, or 1 with the reason in ``error``, of ``size`` bytes.
MJNAX_EXPORT int mjnax_check(const int64_t* calls, int64_t ncalls, const int64_t* fields,
                             int64_t nfields, char* error, int64_t size) {
  try {
    Program program;
    std::string bad = ncalls < 0 || nfields < 0
                          ? std::string("mjnax: negative program size")
                          : Decode(calls, static_cast<size_t>(ncalls), fields,
                                   static_cast<size_t>(nfields), 0, program);
    if (bad.empty()) return 0;
    if (size > 0) std::snprintf(error, static_cast<size_t>(size), "%s", bad.c_str());
    return 1;
  } catch (...) {
    if (size > 0) std::snprintf(error, static_cast<size_t>(size), "mjnax: out of memory");
    return 1;
  }
}

MJNAX_EXPORT int mjnax_version() { return mjVERSION_HEADER; }

// Set the MuJoCo functions once; returns 0, or 1 if one the release has is missing.
//
// ``fns`` holds, in this order: mj_copyModel, mj_deleteModel, mj_makeData,
// mj_deleteData, mj_resetData, _mjPRIVATE_setTlsLogHandler, mj_stateSize, mj_getState,
// mj_setState; entries the release lacks are NULL. ``functions`` holds the ``nfunctions``
// functions that programs may call, in the order of ``mjnax_functions``. ``fixed`` holds the addresses of globals that must keep one of their
// values in ``values`` or ``also``. ``error_hook`` is the address of the release's
// ``mju_user_error`` if it has no log handler, else NULL.
MJNAX_EXPORT int mjnax_init(void* const* fns, void* const* functions, int nfunctions,
                            void* const* const* fixed, void* const* values, void* const* also,
                            int nfixed, void** error_hook) {
  if (g_api != nullptr) return 0;
  if (nfunctions != kNumFunctions) return 1;
  for (int k = 0; k < 5; ++k) {
    if (fns[k] == nullptr) return 1;
  }
  for (int k = 0; k < kNumFunctions; ++k) {
    if (functions[k] == nullptr) return 1;
  }
#if MJNAX_HAS_LOG_HANDLER
  if (fns[5] == nullptr) return 1;
#else
  if (error_hook == nullptr) return 1;
#endif
#if MJNAX_HAS_STATE
  if (fns[6] == nullptr || fns[7] == nullptr || fns[8] == nullptr) return 1;
#endif
  Api* api = new Api();
  api->copy_model = reinterpret_cast<decltype(api->copy_model)>(fns[0]);
  api->delete_model = reinterpret_cast<decltype(api->delete_model)>(fns[1]);
  api->make_data = reinterpret_cast<decltype(api->make_data)>(fns[2]);
  api->delete_data = reinterpret_cast<decltype(api->delete_data)>(fns[3]);
  api->reset_data = reinterpret_cast<decltype(api->reset_data)>(fns[4]);
  for (int k = 0; k < kNumFunctions; ++k) {
    api->functions[k] = reinterpret_cast<Function>(functions[k]);
  }
#if MJNAX_HAS_LOG_HANDLER
  api->set_tls_log_handler = reinterpret_cast<SetTlsLogHandler>(fns[5]);
#else
  // The hook must stay ours: an error in a world then reaches the setjmp of that world.
  *reinterpret_cast<void (**)(const char*)>(error_hook) = &ErrorHandler;
  void* handler = reinterpret_cast<void*>(&ErrorHandler);
  api->fixed.push_back({const_cast<void* const*>(error_hook), handler, handler});
#endif
#if MJNAX_HAS_STATE
  api->state_size = reinterpret_cast<decltype(api->state_size)>(fns[6]);
  api->get_state = reinterpret_cast<decltype(api->get_state)>(fns[7]);
  api->set_state = reinterpret_cast<decltype(api->set_state)>(fns[8]);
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

// Add an owner of the context ``key``, copying ``model`` if it is new; returns 0, else 2 if
// programs cannot run the model exactly (rule 4) or 1 on another failure, with the reason in
// ``error``, of ``size`` bytes.
MJNAX_EXPORT int mjnax_acquire(int64_t key_hi, int64_t key_lo, const mjModel* model, char* error,
                               int64_t size) {
  auto fail = [&](const std::string& reason, int status = 1) {
    if (size > 0) std::snprintf(error, static_cast<size_t>(size), "%s", reason.c_str());
    return status;
  };
  try {
    if (g_api == nullptr) return fail("mjnax: native library not initialized");
    std::string unsupported = Unsupported(model);
    if (!unsupported.empty()) return fail(unsupported, 2);
    Key key{static_cast<uint64_t>(key_hi), static_cast<uint64_t>(key_lo)};
    std::lock_guard<std::mutex> lock(*g_registry->mu);
    auto& slot = g_registry->contexts[key];
    if (slot == nullptr) {
      auto ctx = std::make_shared<Context>();
      ctx->model = g_api->copy_model(nullptr, model);
      if (ctx->model == nullptr) {
        g_registry->contexts.erase(key);
        return fail("mjnax: mj_copyModel failed");
      }
#if MJNAX_HAS_STATE
      // Plugins reset their own data, which mj_resetData asks them to do.
      if (ctx->model->nplugin == 0) {
        mjData* d = g_api->make_data(ctx->model);
        if (d == nullptr) {
          g_registry->contexts.erase(key);
          return fail("mjnax: mj_makeData failed");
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
    return fail("mjnax: out of memory");
  }
}

// Run a program without XLA, on float64 buffers in the handler's order; for tests.
// ``calls`` holds ``ncalls`` integers, pairs of function index and repeat, and ``fields``
// the ``nfields`` input field indices. Returns 0, 1 if the context is unknown, 2 on a
// MuJoCo error or warning, or 3 if the program is malformed.
MJNAX_EXPORT int mjnax_run_batch(int64_t key_hi, int64_t key_lo, const int64_t* calls,
                                 int64_t ncalls, const int64_t* fields, int64_t nfields,
                                 int64_t size, const void* const* in, void* const* out) {
  std::shared_ptr<Context> ctx =
      Lookup({static_cast<uint64_t>(key_hi), static_cast<uint64_t>(key_lo)});
  if (ctx == nullptr) return 1;
  Program program;
  if (!Decode(calls, static_cast<size_t>(ncalls), fields, static_cast<size_t>(nfields), 0,
              program).empty()) {
    return 3;
  }
  return RunBatch(ctx.get(), program, nullptr, size, true, in, out).empty() ? 0 : 2;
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
