// Semantic Leases C ABI (Stage-15): a minimal stable interface for
// driving the runtime from other languages (see demo/python/demo.py).
// All functions are thread-unsafe per context (one context per
// thread); sl_last_error() is thread-local.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SlContext SlContext;

// Load a v2 contract (JSON sidecar) and create a context.
// Returns NULL on failure; query sl_last_error() for the message.
SlContext* sl_create_context(const char* contract_path);

// Run one indirect-update workload through the full pipeline
// (evidence -> leases -> executor). `index` has n entries;
// `output` must have capacity >= max(index)+1 and is treated as
// the zero-initialised accumulator: the API zeroes the range
// [0, max(index)+1) in place and executes directly on the
// caller's buffer (zero-copy span path, P4).
//   use_metal: 0 = CPU only, 1 = Metal forced (where available),
//              2 = Metal cost-aware
// Returns 0 on success, -1 on error (sl_last_error() set), -2 when
// the contract region is rejected (output untouched).
int sl_run_workload(SlContext* ctx, const int* index, size_t n,
                    uint64_t* output, size_t output_capacity,
                    int use_metal);

// Additive v1 extension: same contract, explicit accelerator choice.
//   accelerator: 0 = CPU only
//                1 = Metal forced (where available)
//                2 = Metal cost-aware
//                3 = NVPTX forced (where available)
//                4 = NVPTX cost-aware
// Returns -1 with sl_last_error() set when the requested backend is
// unavailable (e.g. NVPTX without a CUDA driver/device).
int sl_run_workload_ex(SlContext* ctx, const int* index, size_t n,
                       uint64_t* output, size_t output_capacity,
                       int accelerator);

// Additive v1 extension (P4 zero-copy): like _ex, but `output`
// carries the caller's initial accumulator values -- they are
// updated in place, with no zeroing and no internal copies.
// Capacity rule and error returns are identical; on rejection
// (-2) the buffer contents are unspecified-but-unmodified
// beyond window-local staging (treat as untouched).
int sl_run_workload_inplace(SlContext* ctx, const int* index, size_t n,
                            uint64_t* output, size_t output_capacity,
                            int accelerator);

const char* sl_last_error(void);
void sl_destroy_context(SlContext* ctx);

#ifdef __cplusplus
}
#endif
