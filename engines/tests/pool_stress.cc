// Stress the native pool from several caller threads with batches of mixed sizes,
// and check every world against a one-thread reference, bit for bit.
//
// Build with ThreadSanitizer through engines/tests/stress.py; usage:
//     pool_stress MODEL.xml POOL_SIZE CALLERS ITERATIONS

#include "../src/mjnax_ffi.cc"

#include <cstdlib>
#include <random>

#if defined(__APPLE__)
#include <malloc/malloc.h>
size_t HeapBlocks() {
  malloc_statistics_t stats;
  malloc_zone_statistics(nullptr, &stats);
  return stats.blocks_in_use;
}
#elif defined(__GLIBC__)
#include <malloc.h>
size_t HeapBlocks() { return mallinfo2().uordblks; }
#else
size_t HeapBlocks() { return 0; }
#endif

extern "C" mjfLogHandler _mjPRIVATE_setTlsLogHandler(mjfLogHandler handler);

namespace {

// Index of a function that programs may call, or -1.
int64_t Index(const char* name) {
  for (int k = 0; k < kNumFunctions; ++k) {
    if (std::strcmp(kFunctions[k].name, name) == 0) return k;
  }
  return -1;
}

// Index of a field, or -1.
int64_t FieldIndex(const char* name) {
  for (int k = 0; k < kNumFields; ++k) {
    if (std::strcmp(kFields[k].name, name) == 0) return k;
  }
  return -1;
}

// A step: mj_step five times, then mj_rnePostConstraint, after loading the state fields.
const int64_t kCalls[] = {Index("mj_step"), 5, Index("mj_rnePostConstraint"), 1};
const int64_t kInputs[] = {FieldIndex("qpos"),       FieldIndex("qvel"),
                           FieldIndex("act"),        FieldIndex("time"),
                           FieldIndex("mocap_pos"),  FieldIndex("mocap_quat"),
                           FieldIndex("qacc_warmstart"), FieldIndex("ctrl")};
constexpr int kProgramInputs = sizeof(kInputs) / sizeof(kInputs[0]);

struct Batch {
  std::vector<std::vector<double>> in, out;
  std::vector<const void*> in_ptrs;
  std::vector<void*> out_ptrs;
};

Batch Make(const mjModel* m, int64_t size) {
  Batch b;
  for (int k = 0; k < kProgramInputs; ++k) b.in.emplace_back(size * kFields[kInputs[k]].count(m));
  for (int k = 0; k < kNumFields; ++k) b.out.emplace_back(size * kFields[k].count(m));
  for (auto& v : b.in) b.in_ptrs.push_back(v.data());
  for (auto& v : b.out) b.out_ptrs.push_back(v.data());
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  int pool_size = std::atoi(argv[2]), callers = std::atoi(argv[3]), iterations = std::atoi(argv[4]);
  char error[1000];
  mjModel* m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
  if (m == nullptr) {
    std::fprintf(stderr, "%s\n", error);
    return 2;
  }
  void* fns[] = {
      reinterpret_cast<void*>(&mj_copyModel), reinterpret_cast<void*>(&mj_deleteModel),
      reinterpret_cast<void*>(&mj_makeData),  reinterpret_cast<void*>(&mj_deleteData),
      reinterpret_cast<void*>(&mj_resetData),
      reinterpret_cast<void*>(&_mjPRIVATE_setTlsLogHandler), reinterpret_cast<void*>(&mj_stateSize),
      reinterpret_cast<void*>(&mj_getState),  reinterpret_cast<void*>(&mj_setState)};
#define MJNAX_POINTER(fn, needs, leaves) reinterpret_cast<void*>(&fn),
  void* functions[] = {MJNAX_FUNCTIONS(MJNAX_POINTER)};
#undef MJNAX_POINTER
  mjnax_init(fns, functions, kNumFunctions, nullptr, nullptr, nullptr, 0, nullptr);
  mjnax_set_threads(pool_size);
  if (mjnax_acquire(1, 2, m, error, sizeof(error)) != 0) {
    std::fprintf(stderr, "%s\n", error);
    return 2;
  }
  Context* ctx = Lookup({1, 2}).get();
  Program step;
  if (!Decode(kCalls, 4, kInputs, kProgramInputs, 0, step).empty()) return 2;

  // Inputs of the largest batch, and its one-thread reference outputs.
  const int64_t kMax = 300;
  Batch full = Make(m, kMax);
  std::mt19937 rng(0);
  std::uniform_real_distribution<double> noise(-0.1, 0.1);
  for (int64_t i = 0; i < kMax; ++i) {
    for (int j = 0; j < m->nq; ++j) full.in[0][i * m->nq + j] = m->qpos0[j] + 0.01 * noise(rng);
    for (int j = 0; j < m->nv; ++j) full.in[1][i * m->nv + j] = noise(rng);
    for (int j = 0; j < m->nu; ++j) full.in[7][i * m->nu + j] = 4 * noise(rng);  // ctrl
  }
  Batch ref = Make(m, kMax);
  {
    Job job;
    job.ctx = ctx;
    job.main = step;
    job.size = kMax;
    job.in = full.in_ptrs.data();
    job.out = ref.out_ptrs.data();
    mjData* d = mj_makeData(m);
    Own own;  // unused: the step loads no model fields
    for (int64_t i = 0; i < kMax; ++i) World<double>(job, d, own, i);
    mj_deleteData(d);
  }

  const int64_t sizes[] = {1, 2, 3, 5, 17, 64, 300};
  std::atomic<int64_t> mismatches{0}, failures{0}, worlds{0};
  std::vector<std::thread> threads;
  for (int c = 0; c < callers; ++c) {
    threads.emplace_back([&, c] {
      std::mt19937 local(c + 1);
      for (int it = 0; it < iterations; ++it) {
        int64_t size = sizes[local() % (sizeof(sizes) / sizeof(sizes[0]))];
        Batch b = Make(m, size);
        for (int k = 0; k < kProgramInputs; ++k) {
          std::copy(full.in[k].begin(), full.in[k].begin() + b.in[k].size(), b.in[k].begin());
        }
        if (mjnax_run_batch(1, 2, kCalls, 4, kInputs, kProgramInputs, size, b.in_ptrs.data(),
                            b.out_ptrs.data()) != 0) {
          ++failures;
          continue;
        }
        for (int k = 0; k < kNumFields; ++k) {
          if (std::memcmp(b.out[k].data(), ref.out[k].data(), b.out[k].size() * sizeof(double))) {
            ++mismatches;
          }
        }
        worlds += size;
      }
    });
  }
  for (auto& t : threads) t.join();

  // Steady state: repeated batches on warm scratch data allocate nothing.
  Batch steady = Make(m, kMax);
  for (int k = 0; k < kProgramInputs; ++k) steady.in[k] = full.in[k];
  for (int k = 0; k < kProgramInputs; ++k) steady.in_ptrs[k] = steady.in[k].data();
  mjnax_run_batch(1, 2, kCalls, 4, kInputs, kProgramInputs, kMax, steady.in_ptrs.data(),
                  steady.out_ptrs.data());
  size_t before = HeapBlocks();
  for (int it = 0; it < 50; ++it) {
    mjnax_run_batch(1, 2, kCalls, 4, kInputs, kProgramInputs, kMax, steady.in_ptrs.data(),
                    steady.out_ptrs.data());
  }
  long long heap = static_cast<long long>(HeapBlocks()) - static_cast<long long>(before);
  mjnax_release(1, 2);
  int left = mjnax_context_count();
  std::printf("heap delta over 50 batches %lld, contexts left %d\n", heap, left);
  std::printf("pool %d callers %d worlds %lld mismatches %lld failures %lld\n", pool_size, callers,
              static_cast<long long>(worlds.load()), static_cast<long long>(mismatches.load()),
              static_cast<long long>(failures.load()));
  return mismatches || failures || heap != 0 || left != 0 ? 1 : 0;
}
