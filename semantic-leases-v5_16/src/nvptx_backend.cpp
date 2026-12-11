// NVPTX (NVIDIA GPU) accelerator backend adapter.
//
// The mechanism counterpart of the Metal adapter (metal_backend.mm):
// opt-in ExecutionBackends that execute already-authorised windows on
// an NVIDIA GPU via the CUDA driver API. Like Metal they are
// mechanisms, not new eligibility tiers: the CPU-class adapter
// reports the CPU component (id 0) and executes ConflictFreeParallel
// and integer AtomicParallel windows; the staged adapter reports the
// near-memory component (id 1) and executes NearMemoryStaged windows
// only. The scheduler/leases still decide legality.
//
// Design notes:
//   * No CUDA toolkit at build time. The driver API subset used here
//     is declared locally and resolved with dlopen("libcuda.so.1"),
//     so the runtime builds unchanged on machines without CUDA; the
//     factories simply report unavailable there.
//   * Kernels are embedded PTX text (compiled by the driver's JIT at
//     module load), mirroring the Metal shader string. The PTX
//     targets sm_90, which the host driver JITs forward to newer
//     architectures (verified on an RTX 5090 / sm_120); devices below
//     compute capability 9.0 are refused at factory time.
//   * Integer atomics are native 64-bit PTX atomics
//     (atom.global.add.u64): exact modulo 2^64 for integer-modular
//     addition regardless of interleaving, no lo/hi pair decomposition
//     as Apple GPUs require. Copy-back runs only after the stream
//     completion barrier, so no torn state is ever observed.
//   * Staging mirrors the Metal staged paths: dense staging for
//     narrow spans (zeroed span, atomic accumulation, merge), sparse
//     staging for wide spans (host-sorted (destination, delta) pairs
//     and distinct keys; device binary-search + atomic accumulation
//     into compact staging, then scatter-merge).
//   * Allocations: grow-only cached buffers, recopied on every
//     submission (only the authorised index slice and destination
//     span cross the bus). Explicit cuMemAlloc is probed first; where
//     it is unavailable (e.g. some WSL/DXG container shims return
//     CUDA_ERROR_INVALID_CONTEXT for it) the adapter falls back to
//     managed allocations. Managed buffers are host-touched only
//     after quiescing every stream with pending work: touching fresh
//     managed pages while a kernel is in flight on another stream
//     segfaults the process on that shim (reproduced standalone),
//     and cuMemcpyHtoDAsync into managed memory is rejected there.
//     Buffer sets in use by pending work are
//     never reused (the Stage-13 aliasing rule).
//   * Submissions are distributed round-robin over the backend's
//     stream pool (one stream for the standard adapter, two for the
//     pipelined variant). poll() reports the owning stream's state
//     and performs the span copy-back exactly once on completion, so
//     poll()==Completed implies the host output is final; wait()
//     remains idempotent afterwards. A failed submission never copies
//     back: the output is untouched and the caller fails the leases
//     without retrying.

#include "semantic_leases.hpp"

#if defined(__linux__)

#include <dlfcn.h>

#include <cstring>
#include <deque>

namespace {

// ---- Minimal CUDA driver-API declarations (stable C ABI) -------------

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = std::uint64_t;

constexpr CUresult kCudaSuccess = 0;
constexpr CUresult kCudaErrorNotReady = 600;
constexpr unsigned int kCuStreamNonBlocking = 0x01;
constexpr unsigned int kCuMemAttachGlobal = 0x01;
// CUjit_option values used for cuModuleLoadDataEx diagnostics.
constexpr int kCuJitErrorLogBuffer = 5;
constexpr int kCuJitErrorLogBufferSizeBytes = 6;

using PFN_cuInit = CUresult (*)(unsigned int);
using PFN_cuDeviceGetCount = CUresult (*)(int*);
using PFN_cuDeviceGet = CUresult (*)(CUdevice*, int);
using PFN_cuDeviceGetName = CUresult (*)(char*, int, CUdevice);
using PFN_cuDeviceComputeCapability = CUresult (*)(int*, int*, CUdevice);
using PFN_cuDevicePrimaryCtxRetain = CUresult (*)(CUcontext*, CUdevice);
using PFN_cuDevicePrimaryCtxRelease = CUresult (*)(CUdevice);
using PFN_cuCtxSetCurrent = CUresult (*)(CUcontext);
using PFN_cuGetErrorString = CUresult (*)(CUresult, const char**);
using PFN_cuModuleLoadDataEx = CUresult (*)(CUmodule*, const char*,
                                            unsigned int, int*, void**);
using PFN_cuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule,
                                             const char*);
using PFN_cuModuleUnload = CUresult (*)(CUmodule);
using PFN_cuMemAlloc = CUresult (*)(CUdeviceptr*, std::size_t);
using PFN_cuMemAllocManaged = CUresult (*)(void**, std::size_t, unsigned int,
                                           unsigned int);
using PFN_cuMemFree = CUresult (*)(CUdeviceptr);
using PFN_cuMemsetD32Async = CUresult (*)(CUdeviceptr, unsigned int,
                                          std::size_t, CUstream);
using PFN_cuMemcpyHtoDAsync = CUresult (*)(CUdeviceptr, const void*,
                                           std::size_t, CUstream);
using PFN_cuMemcpyDtoH = CUresult (*)(void*, CUdeviceptr, std::size_t);
using PFN_cuStreamCreate = CUresult (*)(CUstream*, unsigned int);
using PFN_cuStreamDestroy = CUresult (*)(CUstream);
using PFN_cuStreamQuery = CUresult (*)(CUstream);
using PFN_cuStreamSynchronize = CUresult (*)(CUstream);
using PFN_cuLaunchKernel = CUresult (*)(CUfunction, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int,
                                        unsigned int, unsigned int, CUstream,
                                        void**, void**);

struct DriverApi {
    void* handle = nullptr;
    PFN_cuInit cuInit = nullptr;
    PFN_cuDeviceGetCount cuDeviceGetCount = nullptr;
    PFN_cuDeviceGet cuDeviceGet = nullptr;
    PFN_cuDeviceGetName cuDeviceGetName = nullptr;
    PFN_cuDeviceComputeCapability cuDeviceComputeCapability = nullptr;
    PFN_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain = nullptr;
    PFN_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease = nullptr;
    PFN_cuCtxSetCurrent cuCtxSetCurrent = nullptr;
    PFN_cuGetErrorString cuGetErrorString = nullptr;
    PFN_cuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    PFN_cuModuleGetFunction cuModuleGetFunction = nullptr;
    PFN_cuModuleUnload cuModuleUnload = nullptr;
    PFN_cuMemAlloc cuMemAlloc = nullptr;
    PFN_cuMemAllocManaged cuMemAllocManaged = nullptr;
    PFN_cuMemFree cuMemFree = nullptr;
    PFN_cuMemsetD32Async cuMemsetD32Async = nullptr;
    PFN_cuMemcpyHtoDAsync cuMemcpyHtoDAsync = nullptr;
    PFN_cuMemcpyDtoH cuMemcpyDtoH = nullptr;
    PFN_cuStreamCreate cuStreamCreate = nullptr;
    PFN_cuStreamDestroy cuStreamDestroy = nullptr;
    PFN_cuStreamQuery cuStreamQuery = nullptr;
    PFN_cuStreamSynchronize cuStreamSynchronize = nullptr;
    PFN_cuLaunchKernel cuLaunchKernel = nullptr;

    template <typename Fn>
    bool load(const char* name, Fn& slot) {
        slot = reinterpret_cast<Fn>(dlsym(handle, name));
        return slot != nullptr;
    }

    bool load_all(std::string& why) {
        handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle) handle = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            const char* err = dlerror();
            why = "libcuda.so.1 not available (NVIDIA driver not "
                  "visible to this process)";
            if (err) {
                why += ": ";
                why += err;
            }
            return false;
        }
        bool ok = true;
        ok = load("cuInit", cuInit) && ok;
        ok = load("cuDeviceGetCount", cuDeviceGetCount) && ok;
        ok = load("cuDeviceGet", cuDeviceGet) && ok;
        ok = load("cuDeviceGetName", cuDeviceGetName) && ok;
        ok = load("cuDeviceComputeCapability",
                  cuDeviceComputeCapability) && ok;
        ok = load("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain) && ok;
        // Release is cleanup-only; tolerate its absence.
        load("cuDevicePrimaryCtxRelease", cuDevicePrimaryCtxRelease);
        ok = load("cuCtxSetCurrent", cuCtxSetCurrent) && ok;
        ok = load("cuGetErrorString", cuGetErrorString) && ok;
        ok = load("cuModuleLoadDataEx", cuModuleLoadDataEx) && ok;
        ok = load("cuModuleGetFunction", cuModuleGetFunction) && ok;
        ok = load("cuModuleUnload", cuModuleUnload) && ok;
        ok = load("cuMemAlloc", cuMemAlloc) && ok;
        ok = load("cuMemAllocManaged", cuMemAllocManaged) && ok;
        ok = load("cuMemFree", cuMemFree) && ok;
        ok = load("cuMemsetD32Async", cuMemsetD32Async) && ok;
        ok = load("cuMemcpyHtoDAsync", cuMemcpyHtoDAsync) && ok;
        ok = load("cuMemcpyDtoH", cuMemcpyDtoH) && ok;
        ok = load("cuStreamCreate", cuStreamCreate) && ok;
        ok = load("cuStreamDestroy", cuStreamDestroy) && ok;
        ok = load("cuStreamQuery", cuStreamQuery) && ok;
        ok = load("cuStreamSynchronize", cuStreamSynchronize) && ok;
        ok = load("cuLaunchKernel", cuLaunchKernel) && ok;
        if (!ok) {
            why = "libcuda is missing required driver-API entry points";
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }

    void close() {
        if (handle) {
            dlclose(handle);
            handle = nullptr;
        }
    }

    std::string error_string(CUresult result) const {
        const char* text = nullptr;
        if (cuGetErrorString &&
            cuGetErrorString(result, &text) == kCudaSuccess && text) {
            return text;
        }
        return "unknown CUDA error " + std::to_string(result);
    }
};

// ---- Embedded PTX kernels ---------------------------------------------
// Direct kernels take the same parameters as the Metal kernels:
//   p_output    -- A[dest_min, dest_min+span) slice on device
//   p_index     -- index[begin, begin+count) slice on device
//   p_work_scale, p_count, p_begin -- iteration space
//   p_dest_min, p_span -- authorised destination window
// Must match work(i, work_scale) in execution.cpp exactly.
const char* kNvptxKernelSource = R"PTX(
.version 8.0
.target sm_90
.address_size 64

.visible .entry sl_indirect_add_cf(
    .param .u64 p_output,
    .param .u64 p_index,
    .param .u32 p_work_scale,
    .param .u32 p_count,
    .param .u32 p_begin,
    .param .u64 p_dest_min,
    .param .u64 p_span)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_count;
    .reg .u32 %r_begin;
    .reg .u32 %r_scale;
    .reg .u32 %r_iters;
    .reg .u32 %r_twenty;
    .reg .u32 %r_k;
    .reg .u32 %r_shift;
    .reg .s32 %r_idx_s;
    .reg .u64 %r_index_base;
    .reg .u64 %r_output_base;
    .reg .u64 %r_dest_min;
    .reg .u64 %r_span;
    .reg .u64 %r_gid64;
    .reg .u64 %r_four;
    .reg .u64 %r_off;
    .reg .u64 %r_idx64;
    .reg .u64 %r_local;
    .reg .u64 %r_i;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_delta;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr_off;
    .reg .u64 %r_addr;
    .reg .u64 %r_old;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    setp.ge.u32 %r_pred, %r_gid, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_index_base, [p_index];
    ld.param.u64 %r_output_base, [p_output];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    ld.param.u64 %r_dest_min, [p_dest_min];
    ld.param.u64 %r_span, [p_span];

    cvt.u64.u32 %r_gid64, %r_gid;
    mov.u64 %r_four, 4;
    mul.lo.u64 %r_off, %r_gid64, %r_four;
    add.u64 %r_off, %r_off, %r_index_base;
    ld.global.s32 %r_idx_s, [%r_off];
    cvt.u64.s32 %r_idx64, %r_idx_s;
    sub.u64 %r_local, %r_idx64, %r_dest_min;
    setp.ge.u64 %r_pred, %r_local, %r_span;
    @%r_pred bra DONE;

    cvt.u64.u32 %r_i, %r_begin;
    add.u64 %r_i, %r_i, %r_gid64;
    add.u64 %r_x, %r_i, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_k, 0;
WORK_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra WORK_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra WORK_LOOP;
WORK_DONE:
    and.b64 %r_delta, %r_x, %r_mask;

    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_addr_off, %r_local, %r_eight;
    add.u64 %r_addr, %r_output_base, %r_addr_off;
    ld.global.u64 %r_old, [%r_addr];
    add.u64 %r_old, %r_old, %r_delta;
    st.global.u64 [%r_addr], %r_old;

DONE:
    ret;
}

// Integer-atomic variant: identical addressing and work(), but the
// update is a single device atomic add. Exact modulo 2^64 for
// integer-modular addition regardless of interleaving.
.visible .entry sl_indirect_add_atomic(
    .param .u64 p_output,
    .param .u64 p_index,
    .param .u32 p_work_scale,
    .param .u32 p_count,
    .param .u32 p_begin,
    .param .u64 p_dest_min,
    .param .u64 p_span)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_count;
    .reg .u32 %r_begin;
    .reg .u32 %r_scale;
    .reg .u32 %r_iters;
    .reg .u32 %r_twenty;
    .reg .u32 %r_k;
    .reg .u32 %r_shift;
    .reg .s32 %r_idx_s;
    .reg .u64 %r_index_base;
    .reg .u64 %r_output_base;
    .reg .u64 %r_dest_min;
    .reg .u64 %r_span;
    .reg .u64 %r_gid64;
    .reg .u64 %r_four;
    .reg .u64 %r_off;
    .reg .u64 %r_idx64;
    .reg .u64 %r_local;
    .reg .u64 %r_i;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_delta;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr_off;
    .reg .u64 %r_addr;
    .reg .u64 %r_old;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    setp.ge.u32 %r_pred, %r_gid, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_index_base, [p_index];
    ld.param.u64 %r_output_base, [p_output];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    ld.param.u64 %r_dest_min, [p_dest_min];
    ld.param.u64 %r_span, [p_span];

    cvt.u64.u32 %r_gid64, %r_gid;
    mov.u64 %r_four, 4;
    mul.lo.u64 %r_off, %r_gid64, %r_four;
    add.u64 %r_off, %r_off, %r_index_base;
    ld.global.s32 %r_idx_s, [%r_off];
    cvt.u64.s32 %r_idx64, %r_idx_s;
    sub.u64 %r_local, %r_idx64, %r_dest_min;
    setp.ge.u64 %r_pred, %r_local, %r_span;
    @%r_pred bra DONE;

    cvt.u64.u32 %r_i, %r_begin;
    add.u64 %r_i, %r_i, %r_gid64;
    add.u64 %r_x, %r_i, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_k, 0;
WORK_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra WORK_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra WORK_LOOP;
WORK_DONE:
    and.b64 %r_delta, %r_x, %r_mask;

    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_addr_off, %r_local, %r_eight;
    add.u64 %r_addr, %r_output_base, %r_addr_off;
    atom.global.add.u64 %r_old, [%r_addr], %r_delta;

DONE:
    ret;
}

// Dense staging accumulation: atomically accumulate into device
// staging (zeroed by the host submission path) at the span-local
// destination. Identical addressing to the atomic kernel with the
// staging buffer in place of the output slice.
.visible .entry sl_stage_add(
    .param .u64 p_staging,
    .param .u64 p_index,
    .param .u32 p_work_scale,
    .param .u32 p_count,
    .param .u32 p_begin,
    .param .u64 p_dest_min,
    .param .u64 p_span)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_count;
    .reg .u32 %r_begin;
    .reg .u32 %r_scale;
    .reg .u32 %r_iters;
    .reg .u32 %r_twenty;
    .reg .u32 %r_k;
    .reg .u32 %r_shift;
    .reg .s32 %r_idx_s;
    .reg .u64 %r_index_base;
    .reg .u64 %r_staging_base;
    .reg .u64 %r_dest_min;
    .reg .u64 %r_span;
    .reg .u64 %r_gid64;
    .reg .u64 %r_four;
    .reg .u64 %r_off;
    .reg .u64 %r_idx64;
    .reg .u64 %r_local;
    .reg .u64 %r_i;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_delta;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr_off;
    .reg .u64 %r_addr;
    .reg .u64 %r_old;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    setp.ge.u32 %r_pred, %r_gid, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_index_base, [p_index];
    ld.param.u64 %r_staging_base, [p_staging];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    ld.param.u64 %r_dest_min, [p_dest_min];
    ld.param.u64 %r_span, [p_span];

    cvt.u64.u32 %r_gid64, %r_gid;
    mov.u64 %r_four, 4;
    mul.lo.u64 %r_off, %r_gid64, %r_four;
    add.u64 %r_off, %r_off, %r_index_base;
    ld.global.s32 %r_idx_s, [%r_off];
    cvt.u64.s32 %r_idx64, %r_idx_s;
    sub.u64 %r_local, %r_idx64, %r_dest_min;
    setp.ge.u64 %r_pred, %r_local, %r_span;
    @%r_pred bra DONE;

    cvt.u64.u32 %r_i, %r_begin;
    add.u64 %r_i, %r_i, %r_gid64;
    add.u64 %r_x, %r_i, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_k, 0;
WORK_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra WORK_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra WORK_LOOP;
WORK_DONE:
    and.b64 %r_delta, %r_x, %r_mask;

    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_addr_off, %r_local, %r_eight;
    add.u64 %r_addr, %r_staging_base, %r_addr_off;
    atom.global.add.u64 %r_old, [%r_addr], %r_delta;

DONE:
    ret;
}

// Dense merge: output[gid] += staging[gid] over the span.
.visible .entry sl_stage_merge(
    .param .u64 p_staging,
    .param .u64 p_output,
    .param .u64 p_span)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u64 %r_gid64;
    .reg .u64 %r_span;
    .reg .u64 %r_staging;
    .reg .u64 %r_output;
    .reg .u64 %r_eight;
    .reg .u64 %r_off;
    .reg .u64 %r_addr;
    .reg .u64 %r_val;
    .reg .u64 %r_out;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;
    cvt.u64.u32 %r_gid64, %r_gid;

    ld.param.u64 %r_span, [p_span];
    setp.ge.u64 %r_pred, %r_gid64, %r_span;
    @%r_pred bra DONE;

    ld.param.u64 %r_staging, [p_staging];
    ld.param.u64 %r_output, [p_output];
    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_off, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_staging, %r_off;
    ld.global.u64 %r_val, [%r_addr];
    add.u64 %r_addr, %r_output, %r_off;
    ld.global.u64 %r_out, [%r_addr];
    add.u64 %r_out, %r_out, %r_val;
    st.global.u64 [%r_addr], %r_out;

DONE:
    ret;
}

// Sparse staging accumulation: binary-search the destination in the
// sorted distinct-key table and atomic-add into compact staging.
.visible .entry sl_stage_sparse_add(
    .param .u64 p_dests,
    .param .u64 p_deltas,
    .param .u64 p_keys,
    .param .u64 p_staging,
    .param .u64 p_key_count,
    .param .u64 p_count)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_u1;
    .reg .u64 %r_gid64;
    .reg .u64 %r_count;
    .reg .u64 %r_key_count;
    .reg .u64 %r_dests;
    .reg .u64 %r_deltas;
    .reg .u64 %r_keys;
    .reg .u64 %r_staging;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr;
    .reg .u64 %r_dest;
    .reg .u64 %r_delta;
    .reg .u64 %r_lo;
    .reg .u64 %r_hi;
    .reg .u64 %r_diff;
    .reg .u64 %r_half;
    .reg .u64 %r_mid;
    .reg .u64 %r_keyval;
    .reg .u64 %r_old;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;
    cvt.u64.u32 %r_gid64, %r_gid;

    ld.param.u64 %r_count, [p_count];
    setp.ge.u64 %r_pred, %r_gid64, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_dests, [p_dests];
    ld.param.u64 %r_deltas, [p_deltas];
    ld.param.u64 %r_keys, [p_keys];
    ld.param.u64 %r_staging, [p_staging];
    ld.param.u64 %r_key_count, [p_key_count];
    mov.u64 %r_eight, 8;
    mov.u32 %r_u1, 1;

    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_dests, %r_addr;
    ld.global.u64 %r_dest, [%r_addr];

    mov.u64 %r_lo, 0;
    mov.u64 %r_hi, %r_key_count;
SEARCH_LOOP:
    setp.ge.u64 %r_pred, %r_lo, %r_hi;
    @%r_pred bra SEARCH_DONE;
    sub.u64 %r_diff, %r_hi, %r_lo;
    shr.u64 %r_half, %r_diff, %r_u1;
    add.u64 %r_mid, %r_lo, %r_half;
    mul.lo.u64 %r_addr, %r_mid, %r_eight;
    add.u64 %r_addr, %r_keys, %r_addr;
    ld.global.u64 %r_keyval, [%r_addr];
    setp.lt.u64 %r_pred, %r_keyval, %r_dest;
    @%r_pred bra LO_NEXT;
    mov.u64 %r_hi, %r_mid;
    bra SEARCH_LOOP;
LO_NEXT:
    add.u64 %r_lo, %r_mid, 1;
    bra SEARCH_LOOP;
SEARCH_DONE:
    setp.ge.u64 %r_pred, %r_lo, %r_key_count;
    @%r_pred bra DONE;
    mul.lo.u64 %r_addr, %r_lo, %r_eight;
    add.u64 %r_addr, %r_keys, %r_addr;
    ld.global.u64 %r_keyval, [%r_addr];
    setp.ne.u64 %r_pred, %r_keyval, %r_dest;
    @%r_pred bra DONE;

    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.u64 %r_delta, [%r_addr];
    mul.lo.u64 %r_addr, %r_lo, %r_eight;
    add.u64 %r_addr, %r_staging, %r_addr;
    atom.global.add.u64 %r_old, [%r_addr], %r_delta;

DONE:
    ret;
}

// Sparse merge: output[keys[gid]] += staging[gid] (keys distinct).
.visible .entry sl_merge_sparse(
    .param .u64 p_keys,
    .param .u64 p_staging,
    .param .u64 p_output,
    .param .u64 p_key_count)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u64 %r_gid64;
    .reg .u64 %r_key_count;
    .reg .u64 %r_keys;
    .reg .u64 %r_staging;
    .reg .u64 %r_output;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr;
    .reg .u64 %r_key;
    .reg .u64 %r_val;
    .reg .u64 %r_out;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;
    cvt.u64.u32 %r_gid64, %r_gid;

    ld.param.u64 %r_key_count, [p_key_count];
    setp.ge.u64 %r_pred, %r_gid64, %r_key_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_keys, [p_keys];
    ld.param.u64 %r_staging, [p_staging];
    ld.param.u64 %r_output, [p_output];
    mov.u64 %r_eight, 8;

    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_keys, %r_addr;
    ld.global.u64 %r_key, [%r_addr];
    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_staging, %r_addr;
    ld.global.u64 %r_val, [%r_addr];
    mul.lo.u64 %r_addr, %r_key, %r_eight;
    add.u64 %r_addr, %r_output, %r_addr;
    ld.global.u64 %r_out, [%r_addr];
    add.u64 %r_out, %r_out, %r_val;
    st.global.u64 [%r_addr], %r_out;

DONE:
    ret;
}
)PTX";

std::string g_nvptx_description;

struct ResolvedNvptxRequest {
    long long count = 0;
    long long dest_min = 0;
    long long span = 0;
};

// Same resolution rules as the Metal adapter: the executor passes the
// certificate span (or the union span of a conflict-free batch); a
// zero span means the whole output was authorised (direct submits).
bool resolve_nvptx_request(const ExecutionRequest& request,
                           ResolvedNvptxRequest& out, std::string& why) {
    if (!request.requirements || !request.index || !request.output) {
        why = "NVPTX submission is missing a request buffer";
        return false;
    }
    if (request.begin < 0 || request.end < request.begin ||
        request.end > static_cast<long long>(request.index->size())) {
        why = "NVPTX submission range is outside the index buffer";
        return false;
    }
    out.count = request.end - request.begin;
    if (out.count <= 0) {
        why = "NVPTX submission has an empty iteration range";
        return false;
    }
    if (out.count > 0xffffffffLL) {
        why = "NVPTX submission exceeds the 32-bit dispatch limit";
        return false;
    }
    if (request.output->empty()) {
        why = "NVPTX submission has an empty output buffer";
        return false;
    }
    out.dest_min = 0;
    out.span = static_cast<long long>(request.output->size());
    if (request.destination_span > 0) {
        out.dest_min = request.destination_min;
        out.span = request.destination_span;
        if (out.dest_min < 0 || out.span <= 0 ||
            out.dest_min + out.span >
                static_cast<long long>(request.output->size())) {
            why = "NVPTX submission destination span is outside "
                  "the output buffer";
            return false;
        }
    }
    return true;
}

struct BufferSet {
    CUdeviceptr index_ptr = 0;
    CUdeviceptr output_ptr = 0;
    CUdeviceptr staging_ptr = 0;
    CUdeviceptr dests_ptr = 0;
    CUdeviceptr deltas_ptr = 0;
    CUdeviceptr keys_ptr = 0;
    std::size_t index_bytes = 0;
    std::size_t output_bytes = 0;
    std::size_t staging_bytes = 0;
    std::size_t dests_bytes = 0;
    std::size_t deltas_bytes = 0;
    std::size_t keys_bytes = 0;
};

struct PendingWork {
    std::size_t buffer_index = 0;
    CUstream stream = nullptr;
    Data* output = nullptr;
    long long dest_min = 0;
    long long span = 0;
    bool copied_back = false;
};

struct Kernels {
    CUfunction conflict_free = nullptr;
    CUfunction atomic = nullptr;
    CUfunction stage_add = nullptr;
    CUfunction stage_merge = nullptr;
    CUfunction stage_sparse_add = nullptr;
    CUfunction merge_sparse = nullptr;
};

class NvptxBackend final : public ExecutionBackend {
public:
    enum class ComponentKind { CpuClass, NearMemoryClass };

    NvptxBackend(DriverApi api, CUmodule module, Kernels kernels,
                 std::vector<CUstream> streams, CUdevice device,
                 bool use_managed, ComponentKind kind)
        : api_(std::move(api)),
          module_(module),
          kernels_(kernels),
          streams_(std::move(streams)),
          device_(device),
          use_managed_(use_managed),
          kind_(kind),
          cpu_component_(make_cpu_component()),
          near_memory_component_(make_near_memory_component()) {}

    ~NvptxBackend() override {
        if (api_.cuStreamDestroy) {
            for (CUstream stream : streams_) {
                if (stream) api_.cuStreamDestroy(stream);
            }
        }
        if (api_.cuModuleUnload && module_) api_.cuModuleUnload(module_);
        if (api_.cuMemFree) {
            for (const BufferSet& set : pool_) {
                if (set.index_ptr) api_.cuMemFree(set.index_ptr);
                if (set.output_ptr) api_.cuMemFree(set.output_ptr);
                if (set.staging_ptr) api_.cuMemFree(set.staging_ptr);
                if (set.dests_ptr) api_.cuMemFree(set.dests_ptr);
                if (set.deltas_ptr) api_.cuMemFree(set.deltas_ptr);
                if (set.keys_ptr) api_.cuMemFree(set.keys_ptr);
            }
        }
        if (api_.cuDevicePrimaryCtxRelease) {
            api_.cuDevicePrimaryCtxRelease(device_);
        }
        api_.close();
    }

    NvptxBackend(const NvptxBackend&) = delete;
    NvptxBackend& operator=(const NvptxBackend&) = delete;

    void backend_stats(long long& submissions, long long& iterations,
                       long long& bytes_transferred) const {
        submissions = stat_submissions_;
        iterations = stat_iterations_;
        bytes_transferred = stat_bytes_transferred_;
    }

    const Component& component() const override {
        // The plan and lease describe the component class this
        // adapter was built for; NVPTX is the mechanism performing
        // the authorised work.
        return kind_ == ComponentKind::NearMemoryClass
                   ? near_memory_component_
                   : cpu_component_;
    }

    bool supports(ScheduleMode mode) const override {
        if (kind_ == ComponentKind::NearMemoryClass) {
            return mode == ScheduleMode::NearMemoryStaged;
        }
        return mode == ScheduleMode::ConflictFreeParallel ||
               mode == ScheduleMode::AtomicParallel;
    }

    bool submit(const ExecutionRequest& request, CompletionToken& token,
                std::string& why) override {
        if (!supports(request.mode)) {
            why = "NVPTX backend does not execute this mode";
            return false;
        }
        if (request.mode == ScheduleMode::NearMemoryStaged) {
            return submit_staged(request, token, why);
        }
        return submit_direct(request, token, why);
    }

    ExecutionCompletion poll(CompletionToken& token,
                             std::string& why) override {
        auto it = pending_.find(token.id);
        if (it == pending_.end()) {
            why = "unknown NVPTX completion token";
            return ExecutionCompletion::Failed;
        }
        const CUresult q = api_.cuStreamQuery(it->second.stream);
        if (q == kCudaSuccess) {
            // Managed copy-back host-touches managed pages, which is
            // only safe once no kernel is in flight anywhere (see
            // quiesce_streams); defer while other streams still run.
            if (use_managed_) {
                for (const auto& entry : pending_) {
                    if (entry.first != token.id &&
                        api_.cuStreamQuery(entry.second.stream) !=
                            kCudaSuccess) {
                        return ExecutionCompletion::Pending;
                    }
                }
            }
            // The owning stream is drained, so this submission's
            // work is complete. Copy back exactly once here as well,
            // so poll()==Completed implies the host output is final.
            if (!copy_back_span(it->second, why)) {
                finish_pending(it);
                return ExecutionCompletion::Failed;
            }
            return ExecutionCompletion::Completed;
        }
        if (q == kCudaErrorNotReady) {
            return ExecutionCompletion::Pending;
        }
        why = "NVPTX stream query failed: " + api_.error_string(q);
        return ExecutionCompletion::Failed;
    }

    bool wait(CompletionToken& token, std::string& why) override {
        auto it = pending_.find(token.id);
        if (it == pending_.end()) {
            why = "unknown NVPTX completion token";
            return false;
        }
        const CUresult synced =
            api_.cuStreamSynchronize(it->second.stream);
        if (synced != kCudaSuccess) {
            // No copy-back on failure: the host output stays
            // untouched, and the lease is failed by the caller.
            finish_pending(it);
            token.state = ExecutionCompletion::Failed;
            why = "NVPTX stream did not complete: " +
                  api_.error_string(synced);
            return false;
        }
        if (!copy_back_span(it->second, why)) {
            finish_pending(it);
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        finish_pending(it);
        token.state = ExecutionCompletion::Completed;
        return true;
    }

private:
    // ---- Direct (conflict-free / atomic) submission -------------------
    bool submit_direct(const ExecutionRequest& request,
                       CompletionToken& token, std::string& why) {
        ResolvedNvptxRequest resolved;
        if (!resolve_nvptx_request(request, resolved, why)) return false;
        const long long count = resolved.count;
        const long long dest_min = resolved.dest_min;
        const long long span = resolved.span;
        const std::size_t index_bytes =
            static_cast<std::size_t>(count) * sizeof(int);
        const std::size_t span_bytes =
            static_cast<std::size_t>(span) * sizeof(std::uint64_t);

        std::size_t buffer_index = 0;
        if (!acquire_buffers(index_bytes, span_bytes, 0, 0, 0, 0,
                             buffer_index, why)) {
            return false;
        }
        BufferSet& buffers = pool_[buffer_index];
        CUstream stream = next_stream();
        if (!quiesce_streams(why)) {
            release_buffers(buffer_index);
            return false;
        }
        const CUresult copy_in = copy_to_device(buffers.index_ptr,
                                                request.index->data() +
                                                    request.begin,
                                                index_bytes, stream);
        const CUresult copy_in2 =
            copy_in == kCudaSuccess
                ? copy_to_device(buffers.output_ptr,
                                 request.output->data() + dest_min,
                                 span_bytes, stream)
                : copy_in;
        if (copy_in2 != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX host-to-device copy failed: " +
                  api_.error_string(copy_in2);
            return false;
        }

        CUfunction kernel = request.mode == ScheduleMode::AtomicParallel
                                ? kernels_.atomic
                                : kernels_.conflict_free;
        CUdeviceptr dev_output = buffers.output_ptr;
        CUdeviceptr dev_index = buffers.index_ptr;
        std::uint32_t work_scale = static_cast<std::uint32_t>(
            std::max(0, request.requirements->work_scale));
        std::uint32_t gpu_count = static_cast<std::uint32_t>(count);
        std::uint32_t gpu_begin =
            static_cast<std::uint32_t>(request.begin);
        std::uint64_t gpu_dest_min =
            static_cast<std::uint64_t>(dest_min);
        std::uint64_t gpu_span = static_cast<std::uint64_t>(span);
        void* args[] = {&dev_output, &dev_index,   &work_scale,
                        &gpu_count,   &gpu_begin,   &gpu_dest_min,
                        &gpu_span};
        const CUresult launched = launch(kernel, count, stream, args);
        if (launched != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX kernel launch failed: " +
                  api_.error_string(launched);
            return false;
        }

        register_pending(token, buffer_index, stream, request.output,
                         dest_min, span);
        ++stat_submissions_;
        stat_iterations_ += count;
        stat_bytes_transferred_ +=
            static_cast<long long>(index_bytes + 2 * span_bytes);
        return true;
    }

    // ---- Staged submission (near-memory class only) -------------------
    // Zero a dense staging span, accumulate with device atomics, then
    // merge into the output slice -- two launches on one stream (the
    // stream order is the barrier). Copy-back in wait()/poll() is
    // identical to the direct kernels.
    bool submit_staged(const ExecutionRequest& request,
                       CompletionToken& token, std::string& why) {
        ResolvedNvptxRequest resolved;
        if (!resolve_nvptx_request(request, resolved, why)) return false;
        const long long count = resolved.count;
        const long long dest_min = resolved.dest_min;
        const long long span = resolved.span;
        // Dense staging allocates one uint64 per destination in the
        // span; refuse absurd spans instead of attempting a huge
        // allocation (the executor's dense rule keeps the dense path
        // on spans comparable to the iteration count, and the sparse
        // path still copies the authorised span).
        constexpr long long kMaxStagedSpan = 1LL << 26;
        if (span > kMaxStagedSpan) {
            why = "NVPTX staged span is too large";
            return false;
        }

        // Wide spans go through the sparse path: compact staging over
        // the distinct destinations instead of one slot per covered
        // destination.
        const long long dense_limit = std::max(4096LL, 4 * count);
        if (span > dense_limit) {
            return submit_staged_sparse(request, token, why, resolved);
        }

        const std::size_t index_bytes =
            static_cast<std::size_t>(count) * sizeof(int);
        const std::size_t span_bytes =
            static_cast<std::size_t>(span) * sizeof(std::uint64_t);
        std::size_t buffer_index = 0;
        if (!acquire_buffers(index_bytes, span_bytes, span_bytes, 0, 0, 0,
                             buffer_index, why)) {
            return false;
        }
        BufferSet& buffers = pool_[buffer_index];
        CUstream stream = next_stream();
        if (!quiesce_streams(why)) {
            release_buffers(buffer_index);
            return false;
        }
        CUresult r = zero_buffer(buffers.staging_ptr,
                                 static_cast<std::size_t>(span), stream);
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.index_ptr,
                               request.index->data() + request.begin,
                               index_bytes, stream);
        }
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.output_ptr,
                               request.output->data() + dest_min, span_bytes,
                               stream);
        }
        if (r != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX staged copy-in failed: " + api_.error_string(r);
            return false;
        }

        std::uint32_t work_scale = static_cast<std::uint32_t>(
            std::max(0, request.requirements->work_scale));
        std::uint32_t gpu_count = static_cast<std::uint32_t>(count);
        std::uint32_t gpu_begin =
            static_cast<std::uint32_t>(request.begin);
        std::uint64_t gpu_dest_min =
            static_cast<std::uint64_t>(dest_min);
        std::uint64_t gpu_span = static_cast<std::uint64_t>(span);
        CUdeviceptr dev_index = buffers.index_ptr;
        CUdeviceptr dev_staging = buffers.staging_ptr;
        CUdeviceptr dev_output = buffers.output_ptr;
        void* stage_args[] = {&dev_staging, &dev_index, &work_scale,
                              &gpu_count,   &gpu_begin, &gpu_dest_min,
                              &gpu_span};
        r = launch(kernels_.stage_add, count, stream, stage_args);
        if (r == kCudaSuccess) {
            void* merge_args[] = {&dev_staging, &dev_output, &gpu_span};
            r = launch(kernels_.stage_merge, span, stream, merge_args);
        }
        if (r != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX staged kernel launch failed: " +
                  api_.error_string(r);
            return false;
        }

        register_pending(token, buffer_index, stream, request.output,
                         dest_min, span);
        ++stat_submissions_;
        stat_iterations_ += count;
        stat_bytes_transferred_ +=
            static_cast<long long>(index_bytes + 2 * span_bytes);
        return true;
    }

    // Sparse staged submission for wide destination spans: the host
    // forms (destination, delta) pairs with the exact work()
    // arithmetic and sorts out the distinct keys; the device then
    // binary-searches + atomic-accumulates into compact staging
    // before scattering back. Mirrors the Metal sparse path.
    bool submit_staged_sparse(const ExecutionRequest& request,
                              CompletionToken& token, std::string& why,
                              const ResolvedNvptxRequest& resolved) {
        const long long count = resolved.count;
        const long long dest_min = resolved.dest_min;
        const long long span = resolved.span;
        struct Pair {
            std::uint64_t dest;
            std::uint64_t delta;
        };
        std::vector<Pair> pairs;
        pairs.reserve(static_cast<std::size_t>(count));
        for (long long i = request.begin; i < request.end; ++i) {
            const long long dest = static_cast<long long>(
                (*request.index)[static_cast<std::size_t>(i)]);
            if (dest < dest_min || dest >= dest_min + span) {
                why = "NVPTX staged destination outside the authorised span";
                return false;
            }
            pairs.push_back(Pair{static_cast<std::uint64_t>(dest - dest_min),
                                 work(i, request.requirements->work_scale)});
        }
        std::sort(pairs.begin(), pairs.end(),
                  [](const Pair& a, const Pair& b) { return a.dest < b.dest; });
        std::vector<std::uint64_t> keys;
        keys.reserve(pairs.size());
        for (const Pair& pair : pairs) {
            if (keys.empty() || keys.back() != pair.dest) {
                keys.push_back(pair.dest);
            }
        }
        std::vector<std::uint64_t> dests(pairs.size());
        std::vector<std::uint64_t> deltas(pairs.size());
        for (std::size_t k = 0; k < pairs.size(); ++k) {
            dests[k] = pairs[k].dest;
            deltas[k] = pairs[k].delta;
        }

        const std::size_t span_bytes =
            static_cast<std::size_t>(span) * sizeof(std::uint64_t);
        const std::size_t staging_bytes =
            keys.size() * sizeof(std::uint64_t);
        std::size_t buffer_index = 0;
        if (!acquire_buffers(0, span_bytes, staging_bytes,
                             dests.size() * sizeof(std::uint64_t),
                             deltas.size() * sizeof(std::uint64_t),
                             keys.size() * sizeof(std::uint64_t),
                             buffer_index, why)) {
            return false;
        }
        BufferSet& buffers = pool_[buffer_index];
        CUstream stream = next_stream();
        if (!quiesce_streams(why)) {
            release_buffers(buffer_index);
            return false;
        }
        CUresult r = zero_buffer(buffers.staging_ptr, keys.size(), stream);
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.dests_ptr, dests.data(),
                               dests.size() * sizeof(std::uint64_t), stream);
        }
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.deltas_ptr, deltas.data(),
                               deltas.size() * sizeof(std::uint64_t), stream);
        }
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.keys_ptr, keys.data(),
                               keys.size() * sizeof(std::uint64_t), stream);
        }
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.output_ptr,
                               request.output->data() + dest_min, span_bytes,
                               stream);
        }
        if (r != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX sparse staged copy-in failed: " +
                  api_.error_string(r);
            return false;
        }

        std::uint64_t gpu_keys = static_cast<std::uint64_t>(keys.size());
        std::uint64_t gpu_count = static_cast<std::uint64_t>(count);
        CUdeviceptr dev_dests = buffers.dests_ptr;
        CUdeviceptr dev_deltas = buffers.deltas_ptr;
        CUdeviceptr dev_keys = buffers.keys_ptr;
        CUdeviceptr dev_staging = buffers.staging_ptr;
        CUdeviceptr dev_output = buffers.output_ptr;
        void* stage_args[] = {&dev_dests, &dev_deltas, &dev_keys,
                              &dev_staging, &gpu_keys,  &gpu_count};
        r = launch(kernels_.stage_sparse_add, count, stream, stage_args);
        if (r == kCudaSuccess) {
            void* merge_args[] = {&dev_keys, &dev_staging, &dev_output,
                                  &gpu_keys};
            r = launch(kernels_.merge_sparse,
                       static_cast<long long>(keys.size()), stream,
                       merge_args);
        }
        if (r != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX sparse staged launch failed: " +
                  api_.error_string(r);
            return false;
        }

        register_pending(token, buffer_index, stream, request.output,
                         dest_min, span);
        ++stat_submissions_;
        stat_iterations_ += count;
        // Host<->device traffic: (dest,delta) pairs + keys in, the
        // authorised span in and out (staging stays on device).
        stat_bytes_transferred_ += static_cast<long long>(
            (dests.size() + deltas.size() + keys.size()) *
                sizeof(std::uint64_t) +
            2 * span_bytes);
        return true;
    }

    // ---- Shared helpers -----------------------------------------------
    CUstream next_stream() {
        CUstream stream = streams_[next_stream_ % streams_.size()];
        ++next_stream_;
        return stream;
    }

    void register_pending(CompletionToken& token, std::size_t buffer_index,
                          CUstream stream, Data* output, long long dest_min,
                          long long span) {
        const std::uint64_t id = next_id_++;
        pending_[id] = PendingWork{buffer_index, stream, output, dest_min,
                                   span, false};
        token.id = id;
        token.state = ExecutionCompletion::Pending;
    }

    CUresult launch(CUfunction kernel, long long items, CUstream stream,
                    void** args) {
        const unsigned int grid =
            static_cast<unsigned int>((items + 255) / 256);
        return api_.cuLaunchKernel(kernel, grid, 1, 1, 256, 1, 1, 0, stream,
                                   args, nullptr);
    }

    bool alloc_buffer(std::size_t bytes, CUdeviceptr& ptr,
                      std::string& why) {
        CUresult r;
        if (use_managed_) {
            void* managed = nullptr;
            r = api_.cuMemAllocManaged(&managed, bytes, kCuMemAttachGlobal,
                                       0);
            ptr = reinterpret_cast<CUdeviceptr>(managed);
        } else {
            r = api_.cuMemAlloc(&ptr, bytes);
        }
        if (r != kCudaSuccess) {
            why = std::string(use_managed_ ? "NVPTX managed allocation"
                                           : "NVPTX device allocation") +
                  " failed: " + api_.error_string(r);
            return false;
        }
        return true;
    }

    bool ensure_buffer(CUdeviceptr& ptr, std::size_t& capacity,
                       std::size_t need, std::string& why) {
        if (need == 0 || capacity >= need) return true;
        if (ptr != 0 && api_.cuMemFree) {
            // Best effort: some shims reject cuMemFree; the old
            // allocation then leaks until process exit, which the
            // grow-only pool bounds by the distinct sizes seen.
            api_.cuMemFree(ptr);
            ptr = 0;
        }
        capacity = 0;
        if (!alloc_buffer(need, ptr, why)) return false;
        capacity = need;
        return true;
    }

    // Grow-only cached buffer sets. A set referenced by pending work
    // is never handed out again; completed sets return to the free
    // list and are recopied on the next submission, so interleaved
    // CPU windows between GPU batches can never go stale.
    bool acquire_buffers(std::size_t index_bytes, std::size_t span_bytes,
                         std::size_t staging_bytes, std::size_t dests_bytes,
                         std::size_t deltas_bytes, std::size_t keys_bytes,
                         std::size_t& out_index, std::string& why) {
        auto fits = [&](const BufferSet& set) {
            return set.index_bytes >= index_bytes &&
                   set.output_bytes >= span_bytes &&
                   set.staging_bytes >= staging_bytes &&
                   set.dests_bytes >= dests_bytes &&
                   set.deltas_bytes >= deltas_bytes &&
                   set.keys_bytes >= keys_bytes;
        };
        for (std::size_t k = 0; k < free_list_.size(); ++k) {
            if (fits(pool_[free_list_[k]])) {
                out_index = free_list_[k];
                free_list_.erase(free_list_.begin() + static_cast<long>(k));
                return true;
            }
        }
        // No fitting free set: grow the first free set in place if
        // there is one (it is not referenced by pending work),
        // otherwise append a fresh set.
        std::size_t index = 0;
        if (!free_list_.empty()) {
            index = free_list_.front();
            free_list_.erase(free_list_.begin());
        } else {
            pool_.push_back(BufferSet{});
            index = pool_.size() - 1;
        }
        BufferSet& set = pool_[index];
        if (!ensure_buffer(set.index_ptr, set.index_bytes, index_bytes,
                           why) ||
            !ensure_buffer(set.output_ptr, set.output_bytes, span_bytes,
                           why) ||
            !ensure_buffer(set.staging_ptr, set.staging_bytes, staging_bytes,
                           why) ||
            !ensure_buffer(set.dests_ptr, set.dests_bytes, dests_bytes,
                           why) ||
            !ensure_buffer(set.deltas_ptr, set.deltas_bytes, deltas_bytes,
                           why) ||
            !ensure_buffer(set.keys_ptr, set.keys_bytes, keys_bytes, why)) {
            release_buffers(index);
            return false;
        }
        out_index = index;
        return true;
    }

    void release_buffers(std::size_t buffer_index) {
        free_list_.push_back(buffer_index);
    }

    void finish_pending(
        std::unordered_map<std::uint64_t, PendingWork>::iterator it) {
        release_buffers(it->second.buffer_index);
        pending_.erase(it);
    }

    // Copy-in. Managed buffers are written with host memcpy, which
    // requires quiescing in-flight streams first (see
    // quiesce_streams): on the Docker/WSL DXG shim, touching managed
    // pages from the host while a kernel is in flight on another
    // stream segfaults the process (reproduced standalone), and
    // cuMemcpyHtoDAsync into managed memory is rejected there.
    // Explicit device allocations use the async copy on-stream.
    CUresult copy_to_device(CUdeviceptr dst, const void* src,
                            std::size_t bytes, CUstream stream) {
        if (bytes == 0) return kCudaSuccess;
        if (use_managed_) {
            std::memcpy(reinterpret_cast<void*>(dst), src, bytes);
            return kCudaSuccess;
        }
        return api_.cuMemcpyHtoDAsync(dst, src, bytes, stream);
    }

    // Synchronize every stream that has pending work. Managed-buffer
    // host accesses (copy-in memcpy, staging memset, copy-back
    // memcpy) are only performed after this quiesces the device, so
    // the host never touches managed pages while a kernel is in
    // flight. On the explicit-allocation path this is a no-op and
    // submissions stay fully pipelined.
    bool quiesce_streams(std::string& why) {
        if (!use_managed_) return true;
        std::vector<CUstream> streams;
        for (const auto& entry : pending_) {
            if (std::find(streams.begin(), streams.end(),
                          entry.second.stream) == streams.end()) {
                streams.push_back(entry.second.stream);
            }
        }
        for (CUstream stream : streams) {
            const CUresult r = api_.cuStreamSynchronize(stream);
            if (r != kCudaSuccess) {
                why = "NVPTX stream quiesce failed: " +
                      api_.error_string(r);
                return false;
            }
        }
        return true;
    }

    CUresult zero_buffer(CUdeviceptr dst, std::size_t elements,
                         CUstream stream) {
        if (elements == 0) return kCudaSuccess;
        if (use_managed_) {
            // Host memset; callers quiesce streams first (see
            // quiesce_streams).
            std::memset(reinterpret_cast<void*>(dst), 0,
                        elements * sizeof(std::uint64_t));
            return kCudaSuccess;
        }
        // Zero-fill via 32-bit words (two per u64 element): exact for
        // a zero fill, and the D32 entry point is present in libcuda
        // shims that omit the D64 variants (e.g. Docker/WSL DXG).
        return api_.cuMemsetD32Async(
            dst, 0u, elements * sizeof(std::uint64_t) / sizeof(std::uint32_t),
            stream);
    }

    // Exactly-once span copy-back, shared by poll() and wait().
    bool copy_back_span(PendingWork& work, std::string& why) {
        if (work.copied_back) return true;
        if (work.dest_min < 0 || work.span <= 0 ||
            work.dest_min + work.span >
                static_cast<long long>(work.output->size())) {
            why = "NVPTX output span is no longer valid";
            return false;
        }
        const BufferSet& buffers = pool_[work.buffer_index];
        const std::size_t span_bytes =
            static_cast<std::size_t>(work.span) * sizeof(std::uint64_t);
        CUresult r;
        if (use_managed_) {
            // Host memcpy from managed memory, only after quiescing
            // every stream with pending work (see quiesce_streams).
            if (!quiesce_streams(why)) return false;
            std::memcpy(work.output->data() + work.dest_min,
                        reinterpret_cast<const void*>(buffers.output_ptr),
                        span_bytes);
            r = kCudaSuccess;
        } else {
            r = api_.cuMemcpyDtoH(work.output->data() + work.dest_min,
                                  buffers.output_ptr, span_bytes);
        }
        if (r != kCudaSuccess) {
            why = "NVPTX device-to-host copy failed: " +
                  api_.error_string(r);
            return false;
        }
        work.copied_back = true;
        return true;
    }

    DriverApi api_;
    CUmodule module_ = nullptr;
    Kernels kernels_;
    std::vector<CUstream> streams_;
    CUdevice device_ = 0;
    bool use_managed_ = false;
    ComponentKind kind_ = ComponentKind::CpuClass;
    Component cpu_component_;
    Component near_memory_component_;
    std::deque<BufferSet> pool_;
    std::vector<std::size_t> free_list_;
    std::unordered_map<std::uint64_t, PendingWork> pending_;
    std::uint64_t next_id_ = 1;
    std::size_t next_stream_ = 0;
    long long stat_submissions_ = 0;
    long long stat_iterations_ = 0;
    long long stat_bytes_transferred_ = 0;
};

using BackendKind = NvptxBackend::ComponentKind;

std::unique_ptr<ExecutionBackend> make_nvptx_backend_of_kind(
    BackendKind kind, unsigned int stream_count, std::string& why) {
    DriverApi api;
    if (!api.load_all(why)) return nullptr;

    auto fail = [&](const std::string& text) {
        why = text;
        api.close();
        return nullptr;
    };

    CUresult r = api.cuInit(0);
    if (r != kCudaSuccess) {
        return fail("cuInit failed: " + api.error_string(r));
    }
    int device_count = 0;
    r = api.cuDeviceGetCount(&device_count);
    if (r != kCudaSuccess) {
        return fail("cuDeviceGetCount failed: " + api.error_string(r));
    }
    if (device_count < 1) {
        return fail("no CUDA device visible to this process");
    }
    CUdevice device = 0;
    r = api.cuDeviceGet(&device, 0);
    if (r != kCudaSuccess) {
        return fail("cuDeviceGet failed: " + api.error_string(r));
    }
    char name[256] = {};
    api.cuDeviceGetName(name, static_cast<int>(sizeof(name)), device);
    int major = 0, minor = 0;
    api.cuDeviceComputeCapability(&major, &minor, device);
    if (major < 9) {
        return fail("NVPTX backend requires compute capability >= 9.0 "
                    "for the embedded sm_90 PTX (device is " +
                    std::to_string(major) + "." + std::to_string(minor) +
                    ")");
    }

    CUcontext context = nullptr;
    r = api.cuDevicePrimaryCtxRetain(&context, device);
    if (r != kCudaSuccess) {
        return fail("cuDevicePrimaryCtxRetain failed: " +
                    api.error_string(r));
    }
    r = api.cuCtxSetCurrent(context);
    if (r != kCudaSuccess) {
        return fail("cuCtxSetCurrent failed: " + api.error_string(r));
    }

    // Load the embedded PTX through cuModuleLoadDataEx so a JIT
    // failure carries the driver's ptxas diagnostic in `why`.
    char log_buffer[8192] = {};
    unsigned int log_bytes = sizeof(log_buffer);
    int options[] = {kCuJitErrorLogBuffer, kCuJitErrorLogBufferSizeBytes};
    void* values[] = {log_buffer, &log_bytes};
    CUmodule module = nullptr;
    r = api.cuModuleLoadDataEx(&module, kNvptxKernelSource, 2, options,
                               values);
    if (r != kCudaSuccess) {
        std::string text = "NVPTX module load (JIT) failed: " +
                           api.error_string(r);
        if (log_buffer[0] != '\0') {
            text += ": ";
            text += log_buffer;
        }
        return fail(text);
    }
    Kernels kernels;
    const struct {
        const char* name;
        CUfunction* slot;
    } kernel_table[] = {
        {"sl_indirect_add_cf", &kernels.conflict_free},
        {"sl_indirect_add_atomic", &kernels.atomic},
        {"sl_stage_add", &kernels.stage_add},
        {"sl_stage_merge", &kernels.stage_merge},
        {"sl_stage_sparse_add", &kernels.stage_sparse_add},
        {"sl_merge_sparse", &kernels.merge_sparse},
    };
    for (const auto& entry : kernel_table) {
        r = api.cuModuleGetFunction(entry.slot, module, entry.name);
        if (r != kCudaSuccess) {
            api.cuModuleUnload(module);
            return fail(std::string("NVPTX kernel lookup failed for ") +
                        entry.name + ": " + api.error_string(r));
        }
    }
    std::vector<CUstream> streams;
    for (unsigned int i = 0; i < stream_count; ++i) {
        CUstream stream = nullptr;
        r = api.cuStreamCreate(&stream, kCuStreamNonBlocking);
        if (r != kCudaSuccess) {
            for (CUstream created : streams) api.cuStreamDestroy(created);
            api.cuModuleUnload(module);
            return fail("NVPTX stream creation failed: " +
                        api.error_string(r));
        }
        streams.push_back(stream);
    }

    // Allocation strategy probe: prefer explicit device allocations;
    // some environments (notably Docker/WSL DXG shims) reject
    // cuMemAlloc with CUDA_ERROR_INVALID_CONTEXT while managed
    // allocations work. Probe once with a tiny allocation.
    bool use_managed = true;
    CUdeviceptr probe_ptr = 0;
    if (api.cuMemAlloc(&probe_ptr, 8) == kCudaSuccess) {
        use_managed = false;
        if (api.cuMemFree) api.cuMemFree(probe_ptr);
    }

    g_nvptx_description = std::string(name) + " (compute " +
                          std::to_string(major) + "." +
                          std::to_string(minor) + ", " +
                          (use_managed ? "managed" : "device") +
                          " allocations)";
    return std::unique_ptr<ExecutionBackend>(new NvptxBackend(
        std::move(api), module, kernels, std::move(streams), device,
        use_managed, kind));
}

}  // namespace

std::unique_ptr<ExecutionBackend> make_nvptx_backend(std::string& why) {
    return make_nvptx_backend_of_kind(NvptxBackend::ComponentKind::CpuClass,
                                      1, why);
}

std::unique_ptr<ExecutionBackend> make_nvptx_pipelined_backend(
    std::string& why) {
    return make_nvptx_backend_of_kind(NvptxBackend::ComponentKind::CpuClass,
                                      2, why);
}

std::unique_ptr<ExecutionBackend> make_nvptx_staged_backend(
    std::string& why) {
    return make_nvptx_backend_of_kind(
        NvptxBackend::ComponentKind::NearMemoryClass, 1, why);
}

bool query_nvptx_backend_stats(ExecutionBackend* backend,
                               NvptxBackendStats& out) {
    auto* nvptx = dynamic_cast<NvptxBackend*>(backend);
    if (!nvptx) return false;
    nvptx->backend_stats(out.submissions, out.iterations,
                         out.bytes_transferred);
    return true;
}

std::string nvptx_backend_description() {
    return g_nvptx_description;
}

#else  // !__linux__

// The driver-API implementation above is Linux-only (dlopen-based
// libcuda loading). Other platforms build this stub, mirroring
// metal_backend_stub.cpp: the factories report unavailable and the
// tests SKIP.

std::unique_ptr<ExecutionBackend> make_nvptx_backend(std::string& why) {
    why = "NVPTX backend requires Linux with libcuda "
          "(run on Linux, WSL2, or a GPU-enabled Docker container)";
    return nullptr;
}

std::unique_ptr<ExecutionBackend> make_nvptx_pipelined_backend(
    std::string& why) {
    return make_nvptx_backend(why);
}

std::unique_ptr<ExecutionBackend> make_nvptx_staged_backend(
    std::string& why) {
    return make_nvptx_backend(why);
}

bool query_nvptx_backend_stats(ExecutionBackend*, NvptxBackendStats&) {
    return false;
}

std::string nvptx_backend_description() {
    return std::string();
}

#endif  // __linux__
