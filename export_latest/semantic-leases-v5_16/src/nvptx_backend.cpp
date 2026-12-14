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
//   * Launch sequences are captured into CUDA graphs per
//     (kernel, buffers, parameters) shape when the factory probe
//     succeeds (SL_NVPTX_GRAPHS=0 disables); capture/instantiate
//     failures fall back permanently to direct launches. PDL
//     (CUDA Programming Guide 4.5): primary kernels trigger
//     dependents via griddepcontrol.launch_dependents; a successor
//     on the same stream with a disjoint destination span launches
//     early via cuLaunchKernelEx (config-first, attribute 6), and
//     staged merges griddepcontrol.wait before reading staging.
//     Note the managed-path quiesce (above) serializes before
//     copy-in, so on managed allocations PDL overlap is mostly
//     latent; it pays off on the explicit-allocation path.

#include "semantic_leases.hpp"

#if defined(__linux__) || defined(_WIN32)

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>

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
// CUdevice_attribute values used here (verified against libcuda on
// an RTX 5090: attr 1 -> 1024 max threads/block, attr 16 -> 170 SMs).
using PFN_cuDeviceGetAttribute = CUresult (*)(int*, int, CUdevice);
constexpr int kCuDeviceAttributeMaxThreadsPerBlock = 1;
constexpr int kCuDeviceAttributeMultiprocessorCount = 16;
using PFN_cuDevicePrimaryCtxRetain = CUresult (*)(CUcontext*, CUdevice);
using PFN_cuDevicePrimaryCtxRelease = CUresult (*)(CUdevice);
using PFN_cuCtxSetCurrent = CUresult (*)(CUcontext);
using PFN_cuGetErrorString = CUresult (*)(CUresult, const char**);
using PFN_cuModuleLoadDataEx = CUresult (*)(CUmodule*, const char*,
                                            unsigned int, int*, void**);
using PFN_cuModuleLoadData = CUresult (*)(CUmodule*, const char*);
using PFN_cuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule,
                                             const char*);
using PFN_cuModuleUnload = CUresult (*)(CUmodule);
using PFN_cuMemAlloc = CUresult (*)(CUdeviceptr*, std::size_t);
// cuMemAllocManaged: declared with the trailing stream parameter
// (NULL = legacy default stream). Harmless on drivers whose
// signature ends at flags (extra SysV arguments are ignored) and
// correct where the stream parameter exists (CUDA 12.8+).
using PFN_cuMemAllocManaged = CUresult (*)(void**, std::size_t, unsigned int,
                                           unsigned int, CUstream);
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
// CUDA graphs (optional, probed at factory time): capture a launch
// sequence once per (kernel, buffers, parameters) shape and replay
// it with cuGraphLaunch, cutting per-submission launch overhead.
using CUgraph = void*;
using CUgraphExec = void*;
using CUgraphNode = void*;
using PFN_cuStreamBeginCapture = CUresult (*)(CUstream, int);
using PFN_cuStreamEndCapture = CUresult (*)(CUstream, CUgraph*);
using PFN_cuGraphInstantiate = CUresult (*)(CUgraphExec*, CUgraph,
                                            CUgraphNode*, char*, std::size_t);
using PFN_cuGraphLaunch = CUresult (*)(CUgraphExec, CUstream);
using PFN_cuGraphDestroy = CUresult (*)(CUgraph);
using PFN_cuGraphExecDestroy = CUresult (*)(CUgraphExec);
// Driver launch with attributes: (config, function, params,
// extra) -- config FIRST (unlike cuLaunchKernel). The
// programmatic-stream-serialization attribute ID is 6.
using PFN_cuLaunchKernelEx = CUresult (*)(const void*, CUfunction, void**,
                                         void**);
// TMA (tensor memory accelerator) tensormap encode: host-side
// pure computation over a 128-byte opaque descriptor. Probed
// optionally; the data path currently stages through global
// scratch, so this is capability surface for a future
// shared-memory staged kernel family (see docs).
using PFN_cuTensorMapEncodeTiled = CUresult (*)(
    void*, int, unsigned int, void*, const std::uint64_t*,
    const std::uint64_t*, const std::uint32_t*, const std::uint32_t*,
    int, int, int, int);
constexpr std::uint32_t kCuLaunchAttributeProgrammaticStreamSerialization = 6;

struct DriverApi {
    void* handle = nullptr;
    PFN_cuInit cuInit = nullptr;
    PFN_cuDeviceGetCount cuDeviceGetCount = nullptr;
    PFN_cuDeviceGet cuDeviceGet = nullptr;
    PFN_cuDeviceGetName cuDeviceGetName = nullptr;
    PFN_cuDeviceComputeCapability cuDeviceComputeCapability = nullptr;
    PFN_cuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    PFN_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain = nullptr;
    PFN_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease = nullptr;
    PFN_cuCtxSetCurrent cuCtxSetCurrent = nullptr;
    PFN_cuGetErrorString cuGetErrorString = nullptr;
    PFN_cuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    PFN_cuModuleLoadData cuModuleLoadData = nullptr;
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
    // Optional graph entry points (probed, not required).
    PFN_cuStreamBeginCapture cuStreamBeginCapture = nullptr;
    PFN_cuStreamEndCapture cuStreamEndCapture = nullptr;
    PFN_cuGraphInstantiate cuGraphInstantiate = nullptr;
    PFN_cuGraphLaunch cuGraphLaunch = nullptr;
    PFN_cuGraphDestroy cuGraphDestroy = nullptr;
    PFN_cuGraphExecDestroy cuGraphExecDestroy = nullptr;
    PFN_cuLaunchKernelEx cuLaunchKernelEx = nullptr;
    PFN_cuTensorMapEncodeTiled cuTensorMapEncodeTiled = nullptr;

    bool has_tma_api() const { return cuTensorMapEncodeTiled != nullptr; }

    // Host-side tensormap encode smoke: a 2-D UINT64 box
    // (64x1 elements, 512B row stride). ~Free; validates that
    // this driver accepts TMA descriptors on this device.
    bool tma_encode_probe() const {
        if (!has_tma_api()) return false;
        alignas(64) unsigned char tm[128];
        const std::uint64_t dims[2] = {64, 64};
        const std::uint64_t strides[1] = {64 * sizeof(std::uint64_t)};
        const std::uint32_t box[2] = {64, 1};
        const std::uint32_t estrides[2] = {1, 1};
        // DataType UINT64=4 in CUtensorMapDataType (driver 12+).
        return cuTensorMapEncodeTiled(tm, 4, 2,
                                      reinterpret_cast<void*>(
                                          static_cast<std::uintptr_t>(0x1000)),
                                      dims, strides, box, estrides,
                                      0, 0, 0, 0) == kCudaSuccess;
    }

    bool has_graph_api() const {
        return cuStreamBeginCapture && cuStreamEndCapture &&
               cuGraphInstantiate && cuGraphLaunch && cuGraphDestroy &&
               cuGraphExecDestroy;
    }

    template <typename Fn>
    bool load(const char* name, Fn& slot) {
#if defined(_WIN32)
        slot = reinterpret_cast<Fn>(reinterpret_cast<void*>(
            GetProcAddress(static_cast<HMODULE>(handle), name)));
#else
        slot = reinterpret_cast<Fn>(dlsym(handle, name));
#endif
        return slot != nullptr;
    }

    bool load_all(std::string& why) {
#if defined(_WIN32)
        // The Windows driver-API library is nvcuda.dll (the
        // libcuda.dll name is the Linux convention).
        handle = reinterpret_cast<void*>(LoadLibraryA("nvcuda.dll"));
        if (!handle) {
            handle = reinterpret_cast<void*>(LoadLibraryA("libcuda.dll"));
        }
        if (!handle) {
            why = "CUDA driver library (nvcuda.dll/libcuda.dll) not "
                  "available (NVIDIA driver not visible to this process)";
            return false;
        }
#else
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
#endif
        bool ok = true;
        ok = load("cuInit", cuInit) && ok;
        ok = load("cuDeviceGetCount", cuDeviceGetCount) && ok;
        ok = load("cuDeviceGet", cuDeviceGet) && ok;
        ok = load("cuDeviceGetName", cuDeviceGetName) && ok;
        ok = load("cuDeviceComputeCapability",
                  cuDeviceComputeCapability) && ok;
        // Adaptive launch configuration only; tolerate absence.
        load("cuDeviceGetAttribute", cuDeviceGetAttribute);
        ok = load("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain) && ok;
        // Release is cleanup-only; tolerate its absence.
        load("cuDevicePrimaryCtxRelease", cuDevicePrimaryCtxRelease);
        ok = load("cuCtxSetCurrent", cuCtxSetCurrent) && ok;
        ok = load("cuGetErrorString", cuGetErrorString) && ok;
        ok = load("cuModuleLoadDataEx", cuModuleLoadDataEx) && ok;
        ok = load("cuModuleLoadData", cuModuleLoadData) && ok;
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
        load("cuStreamBeginCapture", cuStreamBeginCapture);
        load("cuStreamEndCapture", cuStreamEndCapture);
        load("cuGraphInstantiate", cuGraphInstantiate);
        load("cuGraphLaunch", cuGraphLaunch);
        load("cuGraphDestroy", cuGraphDestroy);
        load("cuGraphExecDestroy", cuGraphExecDestroy);
        load("cuLaunchKernelEx", cuLaunchKernelEx);
        load("cuTensorMapEncodeTiled", cuTensorMapEncodeTiled);
        if (!ok) {
            why = "libcuda is missing required driver-API entry points";
            close();
            return false;
        }
        return true;
    }

    void close() {
        if (handle) {
#if defined(_WIN32)
            FreeLibrary(static_cast<HMODULE>(handle));
#else
            dlclose(handle);
#endif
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
    .param .u64 p_span,
    .param .u64 p_deltas,
    .param .u64 p_predicate,
    .param .u32 p_delta_kind,
    .param .u64 p_delta_const,
    .param .u32 p_op,
    .param .u32 p_saturating,
    .param .u32 p_row_width,
    .param .u64 p_mask)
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
    .reg .u32 %r_row;
    .reg .u32 %r_iter;
    .reg .u32 %r_lane;
    .reg .b8 %r_pv8;
    .reg .u32 %r_pv;
    .reg .s32 %r_idx_s;
    .reg .u64 %r_index_base;
    .reg .u64 %r_output_base;
    .reg .u64 %r_deltas;
    .reg .u64 %r_predicate;
    .reg .u64 %r_dest_min;
    .reg .u64 %r_span;
    .reg .u64 %r_gid64;
    .reg .u64 %r_total;
    .reg .u64 %r_row64;
    .reg .u64 %r_iter64;
    .reg .u64 %r_lane64;
    .reg .u64 %r_four;
    .reg .u64 %r_off;
    .reg .u64 %r_idx64;
    .reg .u64 %r_dest;
    .reg .u64 %r_local;
    .reg .u64 %r_i;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_delta;
    .reg .u64 %r_cur;
    .reg .u64 %r_res;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask1023;
    .reg .u64 %r_wmask;
    .reg .u32 %r_kind;
    .reg .u64 %r_dconst;
    .reg .u32 %r_op;
    .reg .u32 %r_sat;
    .reg .pred %r_pred;
    .reg .pred %r_pred2;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    ld.param.u32 %r_row, [p_row_width];
    cvt.u64.u32 %r_gid64, %r_gid;
    cvt.u64.u32 %r_total, %r_count;
    cvt.u64.u32 %r_row64, %r_row;
    mul.lo.u64 %r_total, %r_total, %r_row64;
    setp.ge.u64 %r_pred, %r_gid64, %r_total;
    @%r_pred bra DONE;

    div.u32 %r_iter, %r_gid, %r_row;
    rem.u32 %r_lane, %r_gid, %r_row;

    ld.param.u64 %r_predicate, [p_predicate];
    cvt.u64.u32 %r_iter64, %r_iter;
    mov.u64 %r_tmp, 1;
    add.u64 %r_addr, %r_predicate, %r_iter64;
    ld.global.b8 %r_pv8, [%r_addr];
    cvt.u32.u8 %r_pv, %r_pv8;
    setp.eq.u32 %r_pred, %r_pv, 0;
    @%r_pred bra DONE;

    ld.param.u64 %r_index_base, [p_index];
    ld.param.u64 %r_output_base, [p_output];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    ld.param.u64 %r_dest_min, [p_dest_min];
    ld.param.u64 %r_span, [p_span];
    ld.param.u64 %r_deltas, [p_deltas];
    ld.param.u32 %r_kind, [p_delta_kind];
    ld.param.u64 %r_dconst, [p_delta_const];
    ld.param.u32 %r_op, [p_op];
    ld.param.u32 %r_sat, [p_saturating];
    ld.param.u64 %r_wmask, [p_mask];

    mov.u64 %r_four, 4;
    mul.lo.u64 %r_off, %r_iter64, %r_four;
    add.u64 %r_off, %r_off, %r_index_base;
    ld.global.s32 %r_idx_s, [%r_off];
    cvt.u64.s32 %r_idx64, %r_idx_s;
    mul.lo.u64 %r_dest, %r_idx64, %r_row64;
    cvt.u64.u32 %r_lane64, %r_lane;
    add.u64 %r_dest, %r_dest, %r_lane64;
    sub.u64 %r_local, %r_dest, %r_dest_min;
    setp.ge.u64 %r_pred, %r_local, %r_span;
    @%r_pred bra DONE;

    setp.eq.u32 %r_pred, %r_kind, 0;
    @%r_pred bra DELTA_WORK;
    setp.eq.u32 %r_pred, %r_kind, 1;
    @%r_pred bra DELTA_CONST;
    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.u64 %r_delta, [%r_addr];
    bra DELTA_DONE;
DELTA_CONST:
    mov.u64 %r_delta, %r_dconst;
    bra DELTA_DONE;
DELTA_WORK:
    cvt.u64.u32 %r_i, %r_begin;
    add.u64 %r_i, %r_i, %r_iter64;
    add.u64 %r_x, %r_i, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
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
    and.b64 %r_delta, %r_x, %r_mask1023;
DELTA_DONE:

    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_off, %r_local, %r_eight;
    add.u64 %r_addr, %r_output_base, %r_off;
    ld.global.u64 %r_cur, [%r_addr];
    mov.u64 %r_res, %r_cur;
    setp.eq.u32 %r_pred, %r_op, 0;
    @%r_pred bra APPLY_ADD;
    setp.eq.u32 %r_pred, %r_op, 1;
    @%r_pred bra APPLY_SUB;
    setp.eq.u32 %r_pred, %r_op, 2;
    @%r_pred bra APPLY_XOR;
    setp.eq.u32 %r_pred, %r_op, 3;
    @%r_pred bra APPLY_MIN;
    setp.eq.u32 %r_pred, %r_op, 4;
    @%r_pred bra APPLY_MAX;
    mov.u64 %r_res, %r_delta;
    bra APPLY_DONE;
APPLY_ADD:
    add.u64 %r_res, %r_cur, %r_delta;
    sub.u64 %r_tmp, %r_wmask, %r_cur;
    setp.lt.u64 %r_pred, %r_tmp, %r_delta;
    @!%r_pred bra APPLY_DONE;
    setp.eq.u32 %r_pred, %r_sat, 0;
    @%r_pred bra APPLY_DONE;
    mov.u64 %r_res, %r_wmask;
    bra APPLY_DONE;
APPLY_SUB:
    sub.u64 %r_res, %r_cur, %r_delta;
    setp.eq.u32 %r_pred, %r_sat, 0;
    @%r_pred bra APPLY_DONE;
    setp.le.u64 %r_pred, %r_cur, %r_delta;
    @!%r_pred bra APPLY_DONE;
    mov.u64 %r_res, 0;
    bra APPLY_DONE;
APPLY_XOR:
    xor.b64 %r_res, %r_cur, %r_delta;
    bra APPLY_DONE;
APPLY_MIN:
    min.u64 %r_res, %r_cur, %r_delta;
    bra APPLY_DONE;
APPLY_MAX:
    max.u64 %r_res, %r_cur, %r_delta;
APPLY_DONE:
    and.b64 %r_res, %r_res, %r_wmask;
    st.global.u64 [%r_addr], %r_res;

DONE:
    griddepcontrol.launch_dependents;
    ret;
}

.visible .entry sl_indirect_add_atomic(
    .param .u64 p_output,
    .param .u64 p_index,
    .param .u32 p_work_scale,
    .param .u32 p_count,
    .param .u32 p_begin,
    .param .u64 p_dest_min,
    .param .u64 p_span,
    .param .u64 p_deltas,
    .param .u64 p_predicate,
    .param .u32 p_delta_kind,
    .param .u64 p_delta_const,
    .param .u32 p_op,
    .param .u32 p_saturating,
    .param .u32 p_row_width,
    .param .u64 p_mask)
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
    .reg .u32 %r_row;
    .reg .u32 %r_iter;
    .reg .u32 %r_lane;
    .reg .b8 %r_pv8;
    .reg .u32 %r_pv;
    .reg .s32 %r_idx_s;
    .reg .u64 %r_index_base;
    .reg .u64 %r_output_base;
    .reg .u64 %r_deltas;
    .reg .u64 %r_predicate;
    .reg .u64 %r_dest_min;
    .reg .u64 %r_span;
    .reg .u64 %r_gid64;
    .reg .u64 %r_total;
    .reg .u64 %r_row64;
    .reg .u64 %r_iter64;
    .reg .u64 %r_lane64;
    .reg .u64 %r_four;
    .reg .u64 %r_off;
    .reg .u64 %r_idx64;
    .reg .u64 %r_dest;
    .reg .u64 %r_local;
    .reg .u64 %r_i;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_delta;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr;
    .reg .u64 %r_old;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask1023;
    .reg .u32 %r_kind;
    .reg .u64 %r_dconst;
    .reg .u32 %r_op;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    ld.param.u32 %r_row, [p_row_width];
    cvt.u64.u32 %r_gid64, %r_gid;
    cvt.u64.u32 %r_total, %r_count;
    cvt.u64.u32 %r_row64, %r_row;
    mul.lo.u64 %r_total, %r_total, %r_row64;
    setp.ge.u64 %r_pred, %r_gid64, %r_total;
    @%r_pred bra DONE;

    div.u32 %r_iter, %r_gid, %r_row;
    rem.u32 %r_lane, %r_gid, %r_row;

    ld.param.u64 %r_predicate, [p_predicate];
    cvt.u64.u32 %r_iter64, %r_iter;
    add.u64 %r_addr, %r_predicate, %r_iter64;
    ld.global.b8 %r_pv8, [%r_addr];
    cvt.u32.u8 %r_pv, %r_pv8;
    setp.eq.u32 %r_pred, %r_pv, 0;
    @%r_pred bra DONE;

    ld.param.u64 %r_index_base, [p_index];
    ld.param.u64 %r_output_base, [p_output];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    ld.param.u64 %r_dest_min, [p_dest_min];
    ld.param.u64 %r_span, [p_span];
    ld.param.u64 %r_deltas, [p_deltas];
    ld.param.u32 %r_kind, [p_delta_kind];
    ld.param.u64 %r_dconst, [p_delta_const];
    ld.param.u32 %r_op, [p_op];

    mov.u64 %r_four, 4;
    mul.lo.u64 %r_off, %r_iter64, %r_four;
    add.u64 %r_off, %r_off, %r_index_base;
    ld.global.s32 %r_idx_s, [%r_off];
    cvt.u64.s32 %r_idx64, %r_idx_s;
    mul.lo.u64 %r_dest, %r_idx64, %r_row64;
    cvt.u64.u32 %r_lane64, %r_lane;
    add.u64 %r_dest, %r_dest, %r_lane64;
    sub.u64 %r_local, %r_dest, %r_dest_min;
    setp.ge.u64 %r_pred, %r_local, %r_span;
    @%r_pred bra DONE;

    setp.eq.u32 %r_pred, %r_kind, 0;
    @%r_pred bra DELTA_WORK;
    setp.eq.u32 %r_pred, %r_kind, 1;
    @%r_pred bra DELTA_CONST;
    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.u64 %r_delta, [%r_addr];
    bra DELTA_DONE;
DELTA_CONST:
    mov.u64 %r_delta, %r_dconst;
    bra DELTA_DONE;
DELTA_WORK:
    cvt.u64.u32 %r_i, %r_begin;
    add.u64 %r_i, %r_i, %r_iter64;
    add.u64 %r_x, %r_i, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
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
    and.b64 %r_delta, %r_x, %r_mask1023;
DELTA_DONE:

    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_off, %r_local, %r_eight;
    add.u64 %r_addr, %r_output_base, %r_off;
    setp.eq.u32 %r_pred, %r_op, 2;
    @%r_pred bra ATOM_XOR;
    setp.eq.u32 %r_pred, %r_op, 1;
    @%r_pred bra ATOM_SUB;
    atom.global.add.u64 %r_old, [%r_addr], %r_delta;
    bra DONE;
ATOM_XOR:
    atom.global.xor.b64 %r_old, [%r_addr], %r_delta;
    bra DONE;
ATOM_SUB:
    mov.u64 %r_tmp, 0;
    sub.u64 %r_delta, %r_tmp, %r_delta;
    atom.global.add.u64 %r_old, [%r_addr], %r_delta;

DONE:
    griddepcontrol.launch_dependents;
    ret;
}

.visible .entry sl_stage_add(
    .param .u64 p_staging,
    .param .u64 p_index,
    .param .u32 p_work_scale,
    .param .u32 p_count,
    .param .u32 p_begin,
    .param .u64 p_dest_min,
    .param .u64 p_span,
    .param .u64 p_deltas,
    .param .u64 p_predicate,
    .param .u32 p_delta_kind,
    .param .u64 p_delta_const,
    .param .u32 p_op)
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
    .reg .b8 %r_pv8;
    .reg .u32 %r_pv;
    .reg .s32 %r_idx_s;
    .reg .u64 %r_index_base;
    .reg .u64 %r_staging_base;
    .reg .u64 %r_deltas;
    .reg .u64 %r_predicate;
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
    .reg .u64 %r_addr;
    .reg .u64 %r_old;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask1023;
    .reg .u32 %r_kind;
    .reg .u64 %r_dconst;
    .reg .u32 %r_op;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    setp.ge.u32 %r_pred, %r_gid, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_predicate, [p_predicate];
    cvt.u64.u32 %r_gid64, %r_gid;
    add.u64 %r_addr, %r_predicate, %r_gid64;
    ld.global.b8 %r_pv8, [%r_addr];
    cvt.u32.u8 %r_pv, %r_pv8;
    setp.eq.u32 %r_pred, %r_pv, 0;
    @%r_pred bra DONE;

    ld.param.u64 %r_index_base, [p_index];
    ld.param.u64 %r_staging_base, [p_staging];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    ld.param.u64 %r_dest_min, [p_dest_min];
    ld.param.u64 %r_span, [p_span];
    ld.param.u64 %r_deltas, [p_deltas];
    ld.param.u32 %r_kind, [p_delta_kind];
    ld.param.u64 %r_dconst, [p_delta_const];
    ld.param.u32 %r_op, [p_op];

    mov.u64 %r_four, 4;
    mul.lo.u64 %r_off, %r_gid64, %r_four;
    add.u64 %r_off, %r_off, %r_index_base;
    ld.global.s32 %r_idx_s, [%r_off];
    cvt.u64.s32 %r_idx64, %r_idx_s;
    sub.u64 %r_local, %r_idx64, %r_dest_min;
    setp.ge.u64 %r_pred, %r_local, %r_span;
    @%r_pred bra DONE;

    setp.eq.u32 %r_pred, %r_kind, 0;
    @%r_pred bra DELTA_WORK;
    setp.eq.u32 %r_pred, %r_kind, 1;
    @%r_pred bra DELTA_CONST;
    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.u64 %r_delta, [%r_addr];
    bra DELTA_DONE;
DELTA_CONST:
    mov.u64 %r_delta, %r_dconst;
    bra DELTA_DONE;
DELTA_WORK:
    cvt.u64.u32 %r_i, %r_begin;
    add.u64 %r_i, %r_i, %r_gid64;
    add.u64 %r_x, %r_i, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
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
    and.b64 %r_delta, %r_x, %r_mask1023;
DELTA_DONE:

    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_off, %r_local, %r_eight;
    add.u64 %r_addr, %r_staging_base, %r_off;
    setp.eq.u32 %r_pred, %r_op, 2;
    @%r_pred bra ATOM_XOR;
    setp.eq.u32 %r_pred, %r_op, 1;
    @%r_pred bra ATOM_SUB;
    atom.global.add.u64 %r_old, [%r_addr], %r_delta;
    bra DONE;
ATOM_XOR:
    atom.global.xor.b64 %r_old, [%r_addr], %r_delta;
    bra DONE;
ATOM_SUB:
    mov.u64 %r_tmp, 0;
    sub.u64 %r_delta, %r_tmp, %r_delta;
    atom.global.add.u64 %r_old, [%r_addr], %r_delta;

DONE:
    griddepcontrol.launch_dependents;
    ret;
}

.visible .entry sl_stage_merge(
    .param .u64 p_staging,
    .param .u64 p_output,
    .param .u64 p_span,
    .param .u32 p_op,
    .param .u32 p_saturating,
    .param .u64 p_mask)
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
    .reg .u64 %r_staged;
    .reg .u64 %r_cur;
    .reg .u64 %r_res;
    .reg .u64 %r_tmp;
    .reg .u64 %r_wmask;
    .reg .u32 %r_op;
    .reg .u32 %r_sat;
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
    ld.param.u32 %r_op, [p_op];
    ld.param.u32 %r_sat, [p_saturating];
    ld.param.u64 %r_wmask, [p_mask];
    mov.u64 %r_eight, 8;
    griddepcontrol.wait;
    mul.lo.u64 %r_off, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_staging, %r_off;
    ld.global.u64 %r_staged, [%r_addr];
    add.u64 %r_addr, %r_output, %r_off;
    ld.global.u64 %r_cur, [%r_addr];
    mov.u64 %r_res, %r_cur;
    setp.eq.u32 %r_pred, %r_op, 0;
    @%r_pred bra APPLY_ADD;
    setp.eq.u32 %r_pred, %r_op, 1;
    @%r_pred bra APPLY_SUB;
    setp.eq.u32 %r_pred, %r_op, 2;
    @%r_pred bra APPLY_XOR;
    setp.eq.u32 %r_pred, %r_op, 3;
    @%r_pred bra APPLY_MIN;
    setp.eq.u32 %r_pred, %r_op, 4;
    @%r_pred bra APPLY_MAX;
    mov.u64 %r_res, %r_staged;
    bra APPLY_DONE;
APPLY_ADD:
    add.u64 %r_res, %r_cur, %r_staged;
    sub.u64 %r_tmp, %r_wmask, %r_cur;
    setp.lt.u64 %r_pred, %r_tmp, %r_staged;
    @!%r_pred bra APPLY_DONE;
    setp.eq.u32 %r_pred, %r_sat, 0;
    @%r_pred bra APPLY_DONE;
    mov.u64 %r_res, %r_wmask;
    bra APPLY_DONE;
APPLY_SUB:
    sub.u64 %r_res, %r_cur, %r_staged;
    setp.eq.u32 %r_pred, %r_sat, 0;
    @%r_pred bra APPLY_DONE;
    setp.le.u64 %r_pred, %r_cur, %r_staged;
    @!%r_pred bra APPLY_DONE;
    mov.u64 %r_res, 0;
    bra APPLY_DONE;
APPLY_XOR:
    xor.b64 %r_res, %r_cur, %r_staged;
    bra APPLY_DONE;
APPLY_MIN:
    min.u64 %r_res, %r_cur, %r_staged;
    bra APPLY_DONE;
APPLY_MAX:
    max.u64 %r_res, %r_cur, %r_staged;
APPLY_DONE:
    and.b64 %r_res, %r_res, %r_wmask;
    st.global.u64 [%r_addr], %r_res;

DONE:
    ret;
}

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
    griddepcontrol.launch_dependents;
    ret;
}

// Sparse merge: output[keys[gid]] += staging[gid] (keys distinct).
.visible .entry sl_merge_sparse(
    .param .u64 p_keys,
    .param .u64 p_staging,
    .param .u64 p_output,
    .param .u64 p_key_count,
    .param .u32 p_op,
    .param .u32 p_saturating,
    .param .u64 p_mask)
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
    .reg .u64 %r_staged;
    .reg .u64 %r_cur;
    .reg .u64 %r_res;
    .reg .u64 %r_tmp;
    .reg .u64 %r_wmask;
    .reg .u32 %r_op;
    .reg .u32 %r_sat;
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
    ld.param.u32 %r_op, [p_op];
    ld.param.u32 %r_sat, [p_saturating];
    ld.param.u64 %r_wmask, [p_mask];
    mov.u64 %r_eight, 8;

    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_keys, %r_addr;
    ld.global.u64 %r_key, [%r_addr];
    griddepcontrol.wait;
    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_staging, %r_addr;
    ld.global.u64 %r_staged, [%r_addr];
    mul.lo.u64 %r_addr, %r_key, %r_eight;
    add.u64 %r_addr, %r_output, %r_addr;
    ld.global.u64 %r_cur, [%r_addr];
    mov.u64 %r_res, %r_cur;
    setp.eq.u32 %r_pred, %r_op, 0;
    @%r_pred bra APPLY_ADD;
    setp.eq.u32 %r_pred, %r_op, 1;
    @%r_pred bra APPLY_SUB;
    setp.eq.u32 %r_pred, %r_op, 2;
    @%r_pred bra APPLY_XOR;
    setp.eq.u32 %r_pred, %r_op, 3;
    @%r_pred bra APPLY_MIN;
    setp.eq.u32 %r_pred, %r_op, 4;
    @%r_pred bra APPLY_MAX;
    mov.u64 %r_res, %r_staged;
    bra APPLY_DONE;
APPLY_ADD:
    add.u64 %r_res, %r_cur, %r_staged;
    sub.u64 %r_tmp, %r_wmask, %r_cur;
    setp.lt.u64 %r_pred, %r_tmp, %r_staged;
    @!%r_pred bra APPLY_DONE;
    setp.eq.u32 %r_pred, %r_sat, 0;
    @%r_pred bra APPLY_DONE;
    mov.u64 %r_res, %r_wmask;
    bra APPLY_DONE;
APPLY_SUB:
    sub.u64 %r_res, %r_cur, %r_staged;
    setp.eq.u32 %r_pred, %r_sat, 0;
    @%r_pred bra APPLY_DONE;
    setp.le.u64 %r_pred, %r_cur, %r_staged;
    @!%r_pred bra APPLY_DONE;
    mov.u64 %r_res, 0;
    bra APPLY_DONE;
APPLY_XOR:
    xor.b64 %r_res, %r_cur, %r_staged;
    bra APPLY_DONE;
APPLY_MIN:
    min.u64 %r_res, %r_cur, %r_staged;
    bra APPLY_DONE;
APPLY_MAX:
    max.u64 %r_res, %r_cur, %r_staged;
APPLY_DONE:
    and.b64 %r_res, %r_res, %r_wmask;
    st.global.u64 [%r_addr], %r_res;

DONE:
    ret;
}

.visible .entry sl_indirect_add_cf_vec2(
    .param .u64 p_output,
    .param .u32 p_work_scale,
    .param .u32 p_groups,
    .param .u32 p_begin)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_groups;
    .reg .u32 %r_begin;
    .reg .u32 %r_scale;
    .reg .u32 %r_iters;
    .reg .u32 %r_twenty;
    .reg .u32 %r_k;
    .reg .u32 %r_shift;
    .reg .u64 %r_output;
    .reg .u64 %r_i;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_four;
    .reg .u64 %r_addr;
    .reg .u64 %r_d0;
    .reg .u64 %r_d1;
    .reg .u64 %r_d2;
    .reg .u64 %r_d3;
    .reg .u64 %r_two;
    .reg .u64 %r_o0;
    .reg .u64 %r_o1;
    .reg .u64 %r_o2;
    .reg .u64 %r_o3;
    .reg .u64 %r_eight;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_groups, [p_groups];
    setp.ge.u32 %r_pred, %r_gid, %r_groups;
    @%r_pred bra DONE;

    ld.param.u64 %r_output, [p_output];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u64 %r_eight, 8;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u64 %r_two, 2;

    cvt.u64.u32 %r_i, %r_begin;
    mov.u64 %r_four, 4;
    cvt.u64.u32 %r_tmp, %r_gid;
    mul.lo.u64 %r_tmp, %r_tmp, %r_two;
    add.u64 %r_i, %r_i, %r_tmp;

    add.u64 %r_x, %r_i, 1;
    mov.u32 %r_k, 0;
W0_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra W0_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra W0_LOOP;
W0_DONE:
    and.b64 %r_d0, %r_x, %r_mask;

    add.u64 %r_i, %r_i, 1;
    add.u64 %r_x, %r_i, 1;
    mov.u32 %r_k, 0;
W1_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra W1_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra W1_LOOP;
W1_DONE:
    and.b64 %r_d1, %r_x, %r_mask;

    cvt.u64.u32 %r_tmp, %r_gid;
    mul.lo.u64 %r_addr, %r_tmp, %r_four;
    mul.lo.u64 %r_addr, %r_addr, %r_four;
    add.u64 %r_addr, %r_output, %r_addr;
    ld.global.v2.u64 {%r_o0, %r_o1}, [%r_addr];
    add.u64 %r_o0, %r_o0, %r_d0;
    add.u64 %r_o1, %r_o1, %r_d1;
    st.global.v2.u64 [%r_addr], {%r_o0, %r_o1};

DONE:
    griddepcontrol.launch_dependents;
    ret;
}
)PTX";

// FP-reproducible kernels (Tier-4 parity with the Metal path):
// per-iteration partials float(work(i)) * 2^-10 (exact scaling, no
// FMA contraction divergence), gathered into (destination,
// iteration) order by the host, reduced by fixed-shape pairwise
// tree rounds whose association depends only on segment lengths,
// then added into the output by a segment-finish kernel. Bitwise
// reproducible across runs/thread counts and oracle-equal.
const char* kNvptxFpKernelSource = R"PTX(
.version 8.0
.target sm_90
.address_size 64

.visible .entry sl_fp_partial(
    .param .u64 p_partials,
    .param .u32 p_work_scale,
    .param .u32 p_count)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_count;
    .reg .u32 %r_scale;
    .reg .u32 %r_iters;
    .reg .u32 %r_twenty;
    .reg .u32 %r_k;
    .reg .u32 %r_shift;
    .reg .b32 %r_sbits;
    .reg .f32 %r_f;
    .reg .f32 %r_scale_f;
    .reg .f32 %r_val;
    .reg .u64 %r_partials;
    .reg .u64 %r_gid64;
    .reg .u64 %r_four;
    .reg .u64 %r_addr;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_delta;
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

    ld.param.u64 %r_partials, [p_partials];
    ld.param.u32 %r_scale, [p_work_scale];

    cvt.u64.u32 %r_x, %r_gid;
    add.u64 %r_x, %r_x, 1;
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
    cvt.rn.f32.u64 %r_f, %r_delta;
    mov.b32 %r_sbits, 0x3a800000;
    mov.f32 %r_scale_f, %r_sbits;
    mul.f32 %r_val, %r_f, %r_scale_f;

    cvt.u64.u32 %r_gid64, %r_gid;
    mov.u64 %r_four, 4;
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_partials, %r_addr;
    st.global.f32 [%r_addr], %r_val;

DONE:
    ret;
}

.visible .entry sl_fp_gather(
    .param .u64 p_order,
    .param .u64 p_partials,
    .param .u64 p_sorted,
    .param .u32 p_count)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_count;
    .reg .u32 %r_ord;
    .reg .f32 %r_val;
    .reg .u64 %r_order;
    .reg .u64 %r_partials;
    .reg .u64 %r_sorted;
    .reg .u64 %r_gid64;
    .reg .u64 %r_ord64;
    .reg .u64 %r_four;
    .reg .u64 %r_addr;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    setp.ge.u32 %r_pred, %r_gid, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_order, [p_order];
    ld.param.u64 %r_partials, [p_partials];
    ld.param.u64 %r_sorted, [p_sorted];

    cvt.u64.u32 %r_gid64, %r_gid;
    mov.u64 %r_four, 4;
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_order, %r_addr;
    ld.global.u32 %r_ord, [%r_addr];
    cvt.u64.u32 %r_ord64, %r_ord;
    mul.lo.u64 %r_addr, %r_ord64, %r_four;
    add.u64 %r_addr, %r_partials, %r_addr;
    ld.global.f32 %r_val, [%r_addr];
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_sorted, %r_addr;
    st.global.f32 [%r_addr], %r_val;

DONE:
    ret;
}

.visible .entry sl_fp_tree_round(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_seg_of,
    .param .u64 p_pos,
    .param .u64 p_lens,
    .param .u32 p_offset,
    .param .u32 p_count)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_count;
    .reg .u32 %r_offset;
    .reg .u32 %r_seg;
    .reg .u32 %r_pos;
    .reg .u32 %r_len;
    .reg .u32 %r_two_off;
    .reg .u32 %r_two;
    .reg .u32 %r_rem;
    .reg .u32 %r_sum;
    .reg .f32 %r_a;
    .reg .f32 %r_b;
    .reg .u64 %r_in;
    .reg .u64 %r_out;
    .reg .u64 %r_seg_of;
    .reg .u64 %r_pos_base;
    .reg .u64 %r_lens;
    .reg .u64 %r_gid64;
    .reg .u64 %r_seg64;
    .reg .u64 %r_four;
    .reg .u64 %r_addr;
    .reg .pred %r_pred;
    .reg .pred %r_pred2;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_count];
    setp.ge.u32 %r_pred, %r_gid, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_in, [p_in];
    ld.param.u64 %r_out, [p_out];
    ld.param.u64 %r_seg_of, [p_seg_of];
    ld.param.u64 %r_pos_base, [p_pos];
    ld.param.u64 %r_lens, [p_lens];
    ld.param.u32 %r_offset, [p_offset];

    cvt.u64.u32 %r_gid64, %r_gid;
    mov.u64 %r_four, 4;
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_seg_of, %r_addr;
    ld.global.u32 %r_seg, [%r_addr];
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_pos_base, %r_addr;
    ld.global.u32 %r_pos, [%r_addr];
    cvt.u64.u32 %r_seg64, %r_seg;
    mul.lo.u64 %r_addr, %r_seg64, %r_four;
    add.u64 %r_addr, %r_lens, %r_addr;
    ld.global.u32 %r_len, [%r_addr];

    mov.u32 %r_two, 2;
    mul.lo.u32 %r_two_off, %r_offset, %r_two;
    rem.u32 %r_rem, %r_pos, %r_two_off;
    setp.eq.u32 %r_pred, %r_rem, 0;
    add.u32 %r_sum, %r_pos, %r_offset;
    setp.lt.u32 %r_pred2, %r_sum, %r_len;
    and.pred %r_pred, %r_pred, %r_pred2;
    @!%r_pred bra COPY_ONLY;

    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_in, %r_addr;
    ld.global.f32 %r_a, [%r_addr];
    // Partner element: in the sorted layout segment elements are
    // contiguous and gid == seg_start + pos, so the element at
    // (pos + offset) within this segment sits at gid + offset.
    cvt.u64.u32 %r_seg64, %r_offset;
    add.u64 %r_seg64, %r_gid64, %r_seg64;
    mul.lo.u64 %r_addr, %r_seg64, %r_four;
    add.u64 %r_addr, %r_in, %r_addr;
    ld.global.f32 %r_b, [%r_addr];
    add.f32 %r_a, %r_a, %r_b;
    bra STORE;
COPY_ONLY:
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_in, %r_addr;
    ld.global.f32 %r_a, [%r_addr];
STORE:
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_out, %r_addr;
    st.global.f32 [%r_addr], %r_a;

DONE:
    ret;
}

.visible .entry sl_fp_segment_finish(
    .param .u64 p_keys,
    .param .u64 p_totals,
    .param .u64 p_starts,
    .param .u64 p_output,
    .param .u32 p_segments)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_segments;
    .reg .u32 %r_start;
    .reg .f32 %r_tot;
    .reg .f32 %r_out;
    .reg .u64 %r_keys;
    .reg .u64 %r_totals;
    .reg .u64 %r_starts;
    .reg .u64 %r_output;
    .reg .u64 %r_gid64;
    .reg .u64 %r_start64;
    .reg .u64 %r_key;
    .reg .u64 %r_four;
    .reg .u64 %r_eight;
    .reg .u64 %r_addr;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_segments, [p_segments];
    setp.ge.u32 %r_pred, %r_gid, %r_segments;
    @%r_pred bra DONE;

    ld.param.u64 %r_keys, [p_keys];
    ld.param.u64 %r_totals, [p_totals];
    ld.param.u64 %r_starts, [p_starts];
    ld.param.u64 %r_output, [p_output];

    cvt.u64.u32 %r_gid64, %r_gid;
    mov.u64 %r_eight, 8;
    mul.lo.u64 %r_addr, %r_gid64, %r_eight;
    add.u64 %r_addr, %r_keys, %r_addr;
    ld.global.u64 %r_key, [%r_addr];
    mov.u64 %r_four, 4;
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_starts, %r_addr;
    ld.global.u32 %r_start, [%r_addr];
    cvt.u64.u32 %r_start64, %r_start;
    mul.lo.u64 %r_addr, %r_start64, %r_four;
    add.u64 %r_addr, %r_totals, %r_addr;
    ld.global.f32 %r_tot, [%r_addr];
    mul.lo.u64 %r_addr, %r_key, %r_four;
    add.u64 %r_addr, %r_output, %r_addr;
    ld.global.f32 %r_out, [%r_addr];
    add.f32 %r_out, %r_out, %r_tot;
    st.global.f32 [%r_addr], %r_out;

DONE:
    ret;
}
// Plan D certified segment-plan execution: one thread per segment,
// mode semantics mirror fp_apply_plan_range in backends.cpp exactly
// (pure add/sub/compare sequences, so results are bitwise equal).
// Modes: 0 Sequential, 1 Tree, 2 Partial4, 3 Neumaier, 4 Fp64Accum.
.visible .entry sl_fp_seg_plan(
    .param .u64 p_deltas,
    .param .u64 p_order,
    .param .u64 p_starts,
    .param .u64 p_modes,
    .param .u64 p_dests,
    .param .u64 p_output,
    .param .u64 p_scratch,
    .param .u32 p_seg_count,
    .param .u64 p_begin,
    .param .u32 p_work_scale,
    .param .u32 p_use_deltas,
    .param .u32 p_dest_offset)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_count;
    .reg .u32 %r_b;
    .reg .u32 %r_e;
    .reg .u32 %r_k;
    .reg .u32 %r_kk;
    .reg .u32 %r_off;
    .reg .u32 %r_mode;
    .reg .u32 %r_lane;
    .reg .u32 %r_tmp32;
    .reg .u32 %r_stride;
    .reg .u32 %r_p;
    .reg .u32 %r_pe;
    .reg .u32 %r_len;
    .reg .u32 %r_destoff;
    .reg .s32 %r_dest;
    .reg .u32 %r_scale;
    .reg .u32 %r_iters;
    .reg .u32 %r_twenty;
    .reg .u32 %r_shift;
    .reg .u32 %r_use_deltas;
    .reg .b32 %r_sbits;
    .reg .f32 %r_x0;
    .reg .f32 %r_result;
    .reg .f32 %r_acc;
    .reg .f32 %r_a0;
    .reg .f32 %r_a1;
    .reg .f32 %r_a2;
    .reg .f32 %r_a3;
    .reg .f32 %r_sum;
    .reg .f32 %r_c;
    .reg .f32 %r_t;
    .reg .f32 %r_d;
    .reg .f32 %r_asum;
    .reg .f32 %r_ad;
    .reg .f32 %r_tmp1;
    .reg .f32 %r_tv0;
    .reg .f32 %r_tv1;
    .reg .f32 %r_scale_f;
    .reg .f64 %r_acc64;
    .reg .f64 %r_x0d;
    .reg .f64 %r_dd;
    .reg .u64 %r_deltas;
    .reg .u64 %r_order;
    .reg .u64 %r_starts;
    .reg .u64 %r_modes;
    .reg .u64 %r_dests;
    .reg .u64 %r_output;
    .reg .u64 %r_scratch;
    .reg .u64 %r_begin;
    .reg .u64 %r_gid64;
    .reg .u64 %r_k64;
    .reg .u64 %r_idx64;
    .reg .u64 %r_dest64;
    .reg .u64 %r_four;
    .reg .u64 %r_addr;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_delta;
    .reg .u64 %r_mul;
    .reg .u64 %r_addc;
    .reg .u64 %r_mask1023;
    .reg .u64 %r_zb64;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_count, [p_seg_count];
    setp.ge.u32 %r_pred, %r_gid, %r_count;
    @%r_pred bra DONE;

    ld.param.u64 %r_deltas, [p_deltas];
    ld.param.u64 %r_order, [p_order];
    ld.param.u64 %r_starts, [p_starts];
    ld.param.u64 %r_modes, [p_modes];
    ld.param.u64 %r_dests, [p_dests];
    ld.param.u64 %r_output, [p_output];
    ld.param.u64 %r_scratch, [p_scratch];
    ld.param.u64 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    ld.param.u32 %r_use_deltas, [p_use_deltas];
    ld.param.u32 %r_destoff, [p_dest_offset];
    mov.u64 %r_four, 4;

    cvt.u64.u32 %r_gid64, %r_gid;
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_starts, %r_addr;
    ld.global.u32 %r_b, [%r_addr];
    mov.u64 %r_tmp, 1;
    add.u64 %r_addr, %r_addr, %r_four;
    ld.global.u32 %r_e, [%r_addr];
    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_modes, %r_addr;
    ld.global.u32 %r_mode, [%r_addr];

    mul.lo.u64 %r_addr, %r_gid64, %r_four;
    add.u64 %r_addr, %r_dests, %r_addr;
    ld.global.s32 %r_dest, [%r_addr];
    cvt.u64.s32 %r_dest64, %r_dest;
    cvt.u64.u32 %r_idx64, %r_destoff;
    sub.u64 %r_dest64, %r_dest64, %r_idx64;
    mul.lo.u64 %r_addr, %r_dest64, %r_four;
    add.u64 %r_addr, %r_output, %r_addr;
    ld.global.f32 %r_x0, [%r_addr];
    mov.f32 %r_result, %r_x0;

    setp.eq.u32 %r_pred, %r_mode, 1;
    @%r_pred bra MODE_TREE;
    setp.eq.u32 %r_pred, %r_mode, 2;
    @%r_pred bra MODE_P4;
    setp.eq.u32 %r_pred, %r_mode, 3;
    @%r_pred bra MODE_NEU;
    setp.eq.u32 %r_pred, %r_mode, 4;
    @%r_pred bra MODE_FP64;
    setp.eq.u32 %r_pred, %r_mode, 0;
    @!%r_pred bra STORE;

MODE_SEQ:
    mov.f32 %r_acc, %r_x0;
    mov.u32 %r_k, %r_b;
SEQ_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_e;
    @%r_pred bra SEQ_DONE;
    cvt.u64.u32 %r_k64, %r_k;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_order, %r_addr;
    ld.global.u32 %r_off, [%r_addr];
    setp.eq.u32 %r_pred, %r_use_deltas, 0;
    @%r_pred bra DW_SEQ;
    cvt.u64.u32 %r_idx64, %r_off;
    mul.lo.u64 %r_addr, %r_idx64, %r_four;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.f32 %r_d, [%r_addr];
    bra DD_SEQ;
DW_SEQ:
    cvt.u64.u32 %r_x, %r_off;
    add.u64 %r_x, %r_x, %r_begin;
    add.u64 %r_x, %r_x, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_addc, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_kk, 0;
WL_SEQ:
    setp.ge.u32 %r_pred, %r_kk, %r_iters;
    @%r_pred bra WD_SEQ;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_addc;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_kk, %r_kk, 1;
    bra WL_SEQ;
WD_SEQ:
    and.b64 %r_delta, %r_x, %r_mask1023;
    cvt.rn.f32.u64 %r_d, %r_delta;
    mov.b32 %r_sbits, 0x3a800000;
    mov.f32 %r_scale_f, %r_sbits;
    mul.f32 %r_d, %r_d, %r_scale_f;
DD_SEQ:
    add.f32 %r_acc, %r_acc, %r_d;
    add.u32 %r_k, %r_k, 1;
    bra SEQ_LOOP;
SEQ_DONE:
    mov.f32 %r_result, %r_acc;
    bra STORE;

MODE_TREE:
    mov.u32 %r_k, %r_b;
TI_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_e;
    @%r_pred bra TI_DONE;
    cvt.u64.u32 %r_k64, %r_k;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_order, %r_addr;
    ld.global.u32 %r_off, [%r_addr];
    setp.eq.u32 %r_pred, %r_use_deltas, 0;
    @%r_pred bra DW_TREE;
    cvt.u64.u32 %r_idx64, %r_off;
    mul.lo.u64 %r_addr, %r_idx64, %r_four;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.f32 %r_d, [%r_addr];
    bra DD_TREE;
DW_TREE:
    cvt.u64.u32 %r_x, %r_off;
    add.u64 %r_x, %r_x, %r_begin;
    add.u64 %r_x, %r_x, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_addc, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_kk, 0;
WL_TREE:
    setp.ge.u32 %r_pred, %r_kk, %r_iters;
    @%r_pred bra WD_TREE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_addc;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_kk, %r_kk, 1;
    bra WL_TREE;
WD_TREE:
    and.b64 %r_delta, %r_x, %r_mask1023;
    cvt.rn.f32.u64 %r_d, %r_delta;
    mov.b32 %r_sbits, 0x3a800000;
    mov.f32 %r_scale_f, %r_sbits;
    mul.f32 %r_d, %r_d, %r_scale_f;
DD_TREE:
    cvt.u64.u32 %r_k64, %r_k;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_scratch, %r_addr;
    st.global.f32 [%r_addr], %r_d;
    add.u32 %r_k, %r_k, 1;
    bra TI_LOOP;
TI_DONE:
    sub.u32 %r_len, %r_e, %r_b;
    mov.u32 %r_stride, 1;
TR_OUTER:
    setp.ge.u32 %r_pred, %r_stride, %r_len;
    @%r_pred bra TR_DONE;
    mov.u32 %r_p, 0;
TR_INNER:
    add.u32 %r_pe, %r_p, %r_stride;
    setp.ge.u32 %r_pred, %r_pe, %r_len;
    @%r_pred bra TR_NEXT;
    add.u32 %r_tmp32, %r_b, %r_p;
    cvt.u64.u32 %r_k64, %r_tmp32;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_scratch, %r_addr;
    ld.global.f32 %r_tv0, [%r_addr];
    add.u32 %r_tmp32, %r_b, %r_pe;
    cvt.u64.u32 %r_k64, %r_tmp32;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_scratch, %r_addr;
    ld.global.f32 %r_tv1, [%r_addr];
    add.f32 %r_tv0, %r_tv0, %r_tv1;
    add.u32 %r_tmp32, %r_b, %r_p;
    cvt.u64.u32 %r_k64, %r_tmp32;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_scratch, %r_addr;
    st.global.f32 [%r_addr], %r_tv0;
    mov.u32 %r_tmp32, 2;
    mul.lo.u32 %r_tmp32, %r_tmp32, %r_stride;
    add.u32 %r_p, %r_p, %r_tmp32;
    bra TR_INNER;
TR_NEXT:
    add.u32 %r_stride, %r_stride, %r_stride;
    bra TR_OUTER;
TR_DONE:
    setp.eq.u32 %r_pred, %r_len, 0;
    @%r_pred bra STORE;
    cvt.u64.u32 %r_k64, %r_b;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_scratch, %r_addr;
    ld.global.f32 %r_tv0, [%r_addr];
    add.f32 %r_result, %r_x0, %r_tv0;
    bra STORE;

MODE_P4:
    mov.b32 %r_sbits, 0;
    mov.f32 %r_a0, %r_sbits;
    mov.f32 %r_a1, %r_sbits;
    mov.f32 %r_a2, %r_sbits;
    mov.f32 %r_a3, %r_sbits;
    mov.u32 %r_k, %r_b;
P4_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_e;
    @%r_pred bra P4_DONE;
    cvt.u64.u32 %r_k64, %r_k;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_order, %r_addr;
    ld.global.u32 %r_off, [%r_addr];
    setp.eq.u32 %r_pred, %r_use_deltas, 0;
    @%r_pred bra DW_P4;
    cvt.u64.u32 %r_idx64, %r_off;
    mul.lo.u64 %r_addr, %r_idx64, %r_four;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.f32 %r_d, [%r_addr];
    bra DD_P4;
DW_P4:
    cvt.u64.u32 %r_x, %r_off;
    add.u64 %r_x, %r_x, %r_begin;
    add.u64 %r_x, %r_x, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_addc, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_kk, 0;
WL_P4:
    setp.ge.u32 %r_pred, %r_kk, %r_iters;
    @%r_pred bra WD_P4;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_addc;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_kk, %r_kk, 1;
    bra WL_P4;
WD_P4:
    and.b64 %r_delta, %r_x, %r_mask1023;
    cvt.rn.f32.u64 %r_d, %r_delta;
    mov.b32 %r_sbits, 0x3a800000;
    mov.f32 %r_scale_f, %r_sbits;
    mul.f32 %r_d, %r_d, %r_scale_f;
DD_P4:
    sub.u32 %r_lane, %r_k, %r_b;
    mov.u32 %r_tmp32, 4;
    rem.u32 %r_lane, %r_lane, %r_tmp32;
    setp.eq.u32 %r_pred, %r_lane, 0;
    @%r_pred bra P4_A0;
    setp.eq.u32 %r_pred, %r_lane, 1;
    @%r_pred bra P4_A1;
    setp.eq.u32 %r_pred, %r_lane, 2;
    @%r_pred bra P4_A2;
    add.f32 %r_a3, %r_a3, %r_d;
    bra P4_NEXT;
P4_A0:
    add.f32 %r_a0, %r_a0, %r_d;
    bra P4_NEXT;
P4_A1:
    add.f32 %r_a1, %r_a1, %r_d;
    bra P4_NEXT;
P4_A2:
    add.f32 %r_a2, %r_a2, %r_d;
P4_NEXT:
    add.u32 %r_k, %r_k, 1;
    bra P4_LOOP;
P4_DONE:
    add.f32 %r_tv0, %r_a0, %r_a1;
    add.f32 %r_tv1, %r_a2, %r_a3;
    add.f32 %r_tv0, %r_tv0, %r_tv1;
    add.f32 %r_result, %r_x0, %r_tv0;
    bra STORE;

MODE_NEU:
    mov.b32 %r_sbits, 0;
    mov.f32 %r_sum, %r_sbits;
    mov.f32 %r_c, %r_sbits;
    mov.u32 %r_k, %r_b;
NEU_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_e;
    @%r_pred bra NEU_DONE;
    cvt.u64.u32 %r_k64, %r_k;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_order, %r_addr;
    ld.global.u32 %r_off, [%r_addr];
    setp.eq.u32 %r_pred, %r_use_deltas, 0;
    @%r_pred bra DW_NEU;
    cvt.u64.u32 %r_idx64, %r_off;
    mul.lo.u64 %r_addr, %r_idx64, %r_four;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.f32 %r_d, [%r_addr];
    bra DD_NEU;
DW_NEU:
    cvt.u64.u32 %r_x, %r_off;
    add.u64 %r_x, %r_x, %r_begin;
    add.u64 %r_x, %r_x, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_addc, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_kk, 0;
WL_NEU:
    setp.ge.u32 %r_pred, %r_kk, %r_iters;
    @%r_pred bra WD_NEU;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_addc;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_kk, %r_kk, 1;
    bra WL_NEU;
WD_NEU:
    and.b64 %r_delta, %r_x, %r_mask1023;
    cvt.rn.f32.u64 %r_d, %r_delta;
    mov.b32 %r_sbits, 0x3a800000;
    mov.f32 %r_scale_f, %r_sbits;
    mul.f32 %r_d, %r_d, %r_scale_f;
DD_NEU:
    add.f32 %r_t, %r_sum, %r_d;
    abs.f32 %r_asum, %r_sum;
    abs.f32 %r_ad, %r_d;
    setp.ge.f32 %r_pred, %r_asum, %r_ad;
    @%r_pred bra NEU_GE;
    sub.f32 %r_tmp1, %r_d, %r_t;
    add.f32 %r_tmp1, %r_tmp1, %r_sum;
    add.f32 %r_c, %r_c, %r_tmp1;
    bra NEU_NEXT;
NEU_GE:
    sub.f32 %r_tmp1, %r_sum, %r_t;
    add.f32 %r_tmp1, %r_tmp1, %r_d;
    add.f32 %r_c, %r_c, %r_tmp1;
NEU_NEXT:
    mov.f32 %r_sum, %r_t;
    add.u32 %r_k, %r_k, 1;
    bra NEU_LOOP;
NEU_DONE:
    add.f32 %r_tmp1, %r_sum, %r_c;
    add.f32 %r_result, %r_x0, %r_tmp1;
    bra STORE;

MODE_FP64:
    mov.u64 %r_zb64, 0;
    mov.b64 %r_acc64, %r_zb64;
    mov.u32 %r_k, %r_b;
F64_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_e;
    @%r_pred bra F64_DONE;
    cvt.u64.u32 %r_k64, %r_k;
    mul.lo.u64 %r_addr, %r_k64, %r_four;
    add.u64 %r_addr, %r_order, %r_addr;
    ld.global.u32 %r_off, [%r_addr];
    setp.eq.u32 %r_pred, %r_use_deltas, 0;
    @%r_pred bra DW_F64;
    cvt.u64.u32 %r_idx64, %r_off;
    mul.lo.u64 %r_addr, %r_idx64, %r_four;
    add.u64 %r_addr, %r_deltas, %r_addr;
    ld.global.f32 %r_d, [%r_addr];
    bra DD_F64;
DW_F64:
    cvt.u64.u32 %r_x, %r_off;
    add.u64 %r_x, %r_x, %r_begin;
    add.u64 %r_x, %r_x, 1;
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_addc, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask1023, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;
    mov.u32 %r_kk, 0;
WL_F64:
    setp.ge.u32 %r_pred, %r_kk, %r_iters;
    @%r_pred bra WD_F64;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_addc;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_kk, %r_kk, 1;
    bra WL_F64;
WD_F64:
    and.b64 %r_delta, %r_x, %r_mask1023;
    cvt.rn.f32.u64 %r_d, %r_delta;
    mov.b32 %r_sbits, 0x3a800000;
    mov.f32 %r_scale_f, %r_sbits;
    mul.f32 %r_d, %r_d, %r_scale_f;
DD_F64:
    cvt.f64.f32 %r_dd, %r_d;
    add.f64 %r_acc64, %r_acc64, %r_dd;
    add.u32 %r_k, %r_k, 1;
    bra F64_LOOP;
F64_DONE:
    cvt.f64.f32 %r_x0d, %r_x0;
    add.f64 %r_acc64, %r_x0d, %r_acc64;
    cvt.rn.f32.f64 %r_result, %r_acc64;

STORE:
    mul.lo.u64 %r_addr, %r_dest64, %r_four;
    add.u64 %r_addr, %r_output, %r_addr;
    st.global.f32 [%r_addr], %r_result;

DONE:
    ret;
}


)PTX";

// Vec4 conflict-free kernel (ISA 8.8 / sm_100 only: 256-bit
// ld.global.v4.u64 requires PTX ISA 8.8 and .target sm_100+).
// Loaded as a separate module when the device reports CC >= 10;
// host-verified contiguity precondition as for vec2. Verified by
// JIT + execution on an RTX 5090 (CC 12.0).
const char* kNvptxVec4KernelSource = R"PTX(
.version 8.8
.target sm_100
.address_size 64

.visible .entry sl_indirect_add_cf_vec4(
    .param .u64 p_output,
    .param .u32 p_work_scale,
    .param .u32 p_groups,
    .param .u32 p_begin)
{
    .reg .u32 %r_tid;
    .reg .u32 %r_cta;
    .reg .u32 %r_nt;
    .reg .u32 %r_gid;
    .reg .u32 %r_groups;
    .reg .u32 %r_begin;
    .reg .u32 %r_scale;
    .reg .u32 %r_iters;
    .reg .u32 %r_twenty;
    .reg .u32 %r_k;
    .reg .u32 %r_shift;
    .reg .u64 %r_output;
    .reg .u64 %r_i;
    .reg .u64 %r_x;
    .reg .u64 %r_tmp;
    .reg .u64 %r_32;
    .reg .u64 %r_addr;
    .reg .u64 %r_d0;
    .reg .u64 %r_d1;
    .reg .u64 %r_d2;
    .reg .u64 %r_d3;
    .reg .u64 %r_o0;
    .reg .u64 %r_o1;
    .reg .u64 %r_o2;
    .reg .u64 %r_o3;
    .reg .u64 %r_mul;
    .reg .u64 %r_add;
    .reg .u64 %r_mask;
    .reg .pred %r_pred;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_nt, %ntid.x;
    mad.lo.u32 %r_gid, %r_cta, %r_nt, %r_tid;

    ld.param.u32 %r_groups, [p_groups];
    setp.ge.u32 %r_pred, %r_gid, %r_groups;
    @%r_pred bra DONE;

    ld.param.u64 %r_output, [p_output];
    ld.param.u32 %r_begin, [p_begin];
    ld.param.u32 %r_scale, [p_work_scale];
    mov.u64 %r_mul, 1664525;
    mov.u64 %r_add, 1013904223;
    mov.u32 %r_shift, 13;
    mov.u64 %r_mask, 1023;
    mov.u32 %r_twenty, 20;
    mul.lo.u32 %r_iters, %r_scale, %r_twenty;

    cvt.u64.u32 %r_i, %r_begin;
    cvt.u64.u32 %r_tmp, %r_gid;
    mov.u64 %r_32, 4;
    mul.lo.u64 %r_tmp, %r_tmp, %r_32;
    add.u64 %r_i, %r_i, %r_tmp;

    add.u64 %r_x, %r_i, 1;
    mov.u32 %r_k, 0;
W0_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra W0_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra W0_LOOP;
W0_DONE:
    and.b64 %r_d0, %r_x, %r_mask;

    add.u64 %r_i, %r_i, 1;
    add.u64 %r_x, %r_i, 1;
    mov.u32 %r_k, 0;
W1_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra W1_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra W1_LOOP;
W1_DONE:
    and.b64 %r_d1, %r_x, %r_mask;

    add.u64 %r_i, %r_i, 1;
    add.u64 %r_x, %r_i, 1;
    mov.u32 %r_k, 0;
W2_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra W2_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra W2_LOOP;
W2_DONE:
    and.b64 %r_d2, %r_x, %r_mask;

    add.u64 %r_i, %r_i, 1;
    add.u64 %r_x, %r_i, 1;
    mov.u32 %r_k, 0;
W3_LOOP:
    setp.ge.u32 %r_pred, %r_k, %r_iters;
    @%r_pred bra W3_DONE;
    mul.lo.u64 %r_x, %r_x, %r_mul;
    add.u64 %r_x, %r_x, %r_add;
    shr.u64 %r_tmp, %r_x, %r_shift;
    xor.b64 %r_x, %r_x, %r_tmp;
    add.u32 %r_k, %r_k, 1;
    bra W3_LOOP;
W3_DONE:
    and.b64 %r_d3, %r_x, %r_mask;

    cvt.u64.u32 %r_tmp, %r_gid;
    mov.u64 %r_32, 32;
    mul.lo.u64 %r_addr, %r_tmp, %r_32;
    add.u64 %r_addr, %r_output, %r_addr;
    ld.global.v4.u64 {%r_o0, %r_o1, %r_o2, %r_o3}, [%r_addr];
    add.u64 %r_o0, %r_o0, %r_d0;
    add.u64 %r_o1, %r_o1, %r_d1;
    add.u64 %r_o2, %r_o2, %r_d2;
    add.u64 %r_o3, %r_o3, %r_d3;
    st.global.v4.u64 [%r_addr], {%r_o0, %r_o1, %r_o2, %r_o3};

DONE:
    griddepcontrol.launch_dependents;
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
        request.end > static_cast<long long>(request.index.size)) {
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
    if (request.output.empty()) {
        why = "NVPTX submission has an empty output buffer";
        return false;
    }
    out.dest_min = 0;
    out.span = static_cast<long long>(request.output.size);
    if (request.destination_span > 0) {
        out.dest_min = request.destination_min;
        out.span = request.destination_span;
        if (out.dest_min < 0 || out.span <= 0 ||
            out.dest_min + out.span >
                static_cast<long long>(request.output.size)) {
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
    CUdeviceptr delta_arr_ptr = 0;
    CUdeviceptr predicate_ptr = 0;
    std::size_t index_bytes = 0;
    std::size_t output_bytes = 0;
    std::size_t staging_bytes = 0;
    std::size_t dests_bytes = 0;
    std::size_t deltas_bytes = 0;
    std::size_t keys_bytes = 0;
    std::size_t delta_arr_bytes = 0;
    std::size_t predicate_bytes = 0;
    // Resident-mode cache keys (direct CF/atomic path): host
    // source pointer + length whose contents are already on the
    // device in this set. Valid only under the resident contract
    // (caller does not modify buffers between submits).
    const void* res_index_src = nullptr;
    std::size_t res_index_len = 0;
    const void* res_output_src = nullptr;
    long long res_dest_min = -1;
    std::size_t res_output_len = 0;
    const void* res_delta_src = nullptr;
    std::size_t res_delta_len = 0;
    const void* res_pred_src = nullptr;
    std::size_t res_pred_len = 0;
    bool res_pred_ones = false;
};

struct StagedPair {
    std::uint64_t dest;
    std::uint64_t delta;
};

// Host-side (dest, delta) pair formation shared by the sparse
// staged path and the TMA staged path: predicate-filtered,
// bounds-checked against [dest_min, dest_min+span), sorted by
// relative destination, split into parallel dest/delta arrays.
bool build_staged_pairs(const ExecutionRequest& request,
                        long long dest_min, long long span,
                        std::vector<StagedPair>& pairs,
                        std::vector<std::uint64_t>& dests,
                        std::vector<std::uint64_t>& deltas,
                        std::string& why) {
    pairs.reserve(static_cast<std::size_t>(request.end - request.begin));
    for (long long i = request.begin; i < request.end; ++i) {
        if (request.predicate &&
            request.predicate[static_cast<std::size_t>(i)] == 0) {
            continue;
        }
        const long long dest = static_cast<long long>(
            request.index[static_cast<std::size_t>(i)]);
        if (dest < dest_min || dest >= dest_min + span) {
            why = "NVPTX staged destination outside the authorised span";
            return false;
        }
        pairs.push_back(StagedPair{
            static_cast<std::uint64_t>(dest - dest_min),
            sl_iteration_delta(*request.requirements,
                               request.delta_array, i, 0)});
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const StagedPair& a, const StagedPair& b) {
                  return a.dest < b.dest;
              });
    dests.resize(pairs.size());
    deltas.resize(pairs.size());
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        dests[k] = pairs[k].dest;
        deltas[k] = pairs[k].delta;
    }
    return true;
}

struct PendingWork {
    std::size_t buffer_index = 0;
    CUstream stream = nullptr;
    SlDataSpan output;
    long long dest_min = 0;
    long long span = 0;
    bool copied_back = false;
};

// Cache key for graph-captured launch sequences: every input that
// determines the captured kernel launches (mode, buffer pointers,
// scalar parameters). Graphs are never evicted (destroying an exec
// with launches in flight would be illegal); the cache is bounded
// by the distinct shapes the executor submits and destroyed with
// the backend.
struct GraphKey {
    int mode = 0;  // 0 CF, 1 atomic, 2 staged dense, 3 staged sparse,
                   // 4 staged TMA tile
    CUdeviceptr index_ptr = 0;
    CUdeviceptr output_ptr = 0;
    CUdeviceptr staging_ptr = 0;
    CUdeviceptr dests_ptr = 0;
    CUdeviceptr deltas_ptr = 0;
    CUdeviceptr keys_ptr = 0;
    std::uint32_t work_scale = 0;
    std::uint32_t count = 0;
    std::uint64_t begin = 0;
    std::uint64_t dest_min = 0;
    std::uint64_t span = 0;
    std::uint64_t keys_count = 0;
    CUdeviceptr delta_arr_ptr = 0;
    CUdeviceptr predicate_ptr = 0;
    std::uint32_t delta_kind = 0;
    std::uint64_t delta_const = 0;
    std::uint32_t op = 0;
    std::uint32_t saturating = 0;
    std::uint32_t row_width = 1;
    std::uint64_t mask = ~0ULL;
    bool pdl = false;  // launched with programmatic stream serialization
    // Mode 4 (TMA tile) launch geometry.
    std::uint32_t cols = 0;
    std::uint32_t tiles_x = 0;
    std::uint32_t box_cols = 0;
    std::uint32_t box_rows = 0;
    std::uint32_t grid_tiles = 0;
    bool operator==(const GraphKey& o) const {
        return mode == o.mode && index_ptr == o.index_ptr &&
               output_ptr == o.output_ptr && staging_ptr == o.staging_ptr &&
               dests_ptr == o.dests_ptr && deltas_ptr == o.deltas_ptr &&
               keys_ptr == o.keys_ptr && work_scale == o.work_scale &&
               count == o.count && begin == o.begin &&
               dest_min == o.dest_min && span == o.span &&
               keys_count == o.keys_count && pdl == o.pdl &&
               delta_arr_ptr == o.delta_arr_ptr &&
               predicate_ptr == o.predicate_ptr &&
               delta_kind == o.delta_kind && delta_const == o.delta_const &&
               op == o.op && saturating == o.saturating &&
               row_width == o.row_width && mask == o.mask &&
                cols == o.cols && tiles_x == o.tiles_x &&
                box_cols == o.box_cols && box_rows == o.box_rows &&
                grid_tiles == o.grid_tiles;
    }
};

struct GraphKeyHash {
    std::size_t operator()(const GraphKey& k) const {
        std::size_t h = static_cast<std::size_t>(k.mode) + 1;
        auto mix = [&h](std::uint64_t v) {
            h ^= std::hash<std::uint64_t>{}(v + 0x9e3779b97f4a7c15ULL +
                                            (h << 6) + (h >> 2));
        };
        mix(k.index_ptr);
        mix(k.output_ptr);
        mix(k.staging_ptr);
        mix(k.dests_ptr);
        mix(k.deltas_ptr);
        mix(k.keys_ptr);
        mix(k.work_scale);
        mix(k.count);
        mix(k.begin);
        mix(k.dest_min);
        mix(k.span);
        mix(k.keys_count);
        mix(k.delta_arr_ptr);
        mix(k.predicate_ptr);
        mix(k.delta_kind);
        mix(k.delta_const);
        mix(k.op);
        mix(k.saturating);
        mix(k.row_width);
        mix(k.mask);
        mix(k.pdl ? 1 : 0);
        mix(k.cols);
        mix(k.tiles_x);
        mix(k.box_cols);
        mix(k.box_rows);
        mix(k.grid_tiles);
        return h;
    }
};

struct Kernels {
    CUfunction conflict_free = nullptr;
    CUfunction cf_vec2 = nullptr;
    CUfunction cf_vec4 = nullptr;  // second module; null unless CC >= 10
    CUfunction atomic = nullptr;
    CUfunction stage_add = nullptr;
    CUfunction stage_merge = nullptr;
    CUfunction stage_sparse_add = nullptr;
    CUfunction merge_sparse = nullptr;
    CUfunction stage_tma = nullptr;  // third module (TMA staged)
};

class NvptxBackend final : public ExecutionBackend {
public:
    enum class ComponentKind { CpuClass, NearMemoryClass };

    NvptxBackend(DriverApi api, CUmodule module, CUmodule vec4_module,
                 Kernels kernels, std::vector<CUstream> streams,
                 CUdevice device, bool use_managed, ComponentKind kind,
                 unsigned int block_size, bool graphs_enabled,
                 bool resident = false, CUmodule tma_module = nullptr)
        : api_(std::move(api)),
          module_(module),
          vec4_module_(vec4_module),
          tma_module_(tma_module),
          kernels_(kernels),
          streams_(std::move(streams)),
          device_(device),
          use_managed_(use_managed),
          kind_(kind),
          block_size_(block_size),
          graphs_enabled_(graphs_enabled),
          resident_(resident),
          cpu_component_(make_cpu_component()),
          near_memory_component_(make_near_memory_component()) {}

    ~NvptxBackend() override {
        if (api_.cuGraphExecDestroy) {
            for (auto& entry : graph_cache_) {
                api_.cuGraphExecDestroy(entry.second);
            }
        }
        graph_cache_.clear();
        if (api_.cuStreamDestroy) {
            for (CUstream stream : streams_) {
                if (stream) api_.cuStreamDestroy(stream);
            }
        }
        if (api_.cuModuleUnload && vec4_module_) {
            api_.cuModuleUnload(vec4_module_);
        }
        if (api_.cuModuleUnload && tma_module_) {
            api_.cuModuleUnload(tma_module_);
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
                if (set.delta_arr_ptr) api_.cuMemFree(set.delta_arr_ptr);
                if (set.predicate_ptr) api_.cuMemFree(set.predicate_ptr);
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
        const SemanticRequirements& req = *request.requirements;
        if (request.row_width < 1) {
            why = "NVPTX submission row width must be >= 1";
            return false;
        }
        if (request.mode == ScheduleMode::AtomicParallel &&
            (!(req.reduction_op == SemanticRequirements::ReductionOp::Add ||
               req.reduction_op == SemanticRequirements::ReductionOp::Sub ||
               req.reduction_op == SemanticRequirements::ReductionOp::Xor) ||
             req.value_width_bits < 64 || req.saturating)) {
            why = "NVPTX atomic backend requires add/sub/xor at 64-bit "
                  "non-saturating semantics";
            return false;
        }
        if (req.delta_kind == SemanticRequirements::DeltaKind::Array &&
            (request.delta_array == nullptr ||
             request.delta_array->size() <
                 static_cast<std::size_t>(request.end *
                                          request.row_width))) {
            why = "NVPTX submission delta array is missing or short";
            return false;
        }
        const std::size_t index_bytes =
            static_cast<std::size_t>(count) * sizeof(int);
        const std::size_t span_bytes =
            static_cast<std::size_t>(span) * sizeof(std::uint64_t);
        const std::size_t delta_arr_bytes =
            req.delta_kind == SemanticRequirements::DeltaKind::Array
                ? static_cast<std::size_t>(count * request.row_width) *
                      sizeof(std::uint64_t)
                : 0;
        const std::size_t predicate_bytes =
            static_cast<std::size_t>(count);

        std::size_t buffer_index = 0;
        if (!acquire_buffers(index_bytes, span_bytes, 0, 0, 0, 0,
                             delta_arr_bytes, predicate_bytes,
                             buffer_index, why)) {
            return false;
        }
        BufferSet& buffers = pool_[buffer_index];
        CUstream stream = next_stream();
        if (!quiesce_streams(why)) {
            release_buffers(buffer_index);
            return false;
        }
        // Resident reuse: skip copy-ins whose (source,length)
        // key matches what this buffer set already holds.
        const bool reuse_index =
            resident_ && buffers.res_index_src ==
                               request.index.data + request.begin &&
            buffers.res_index_len == index_bytes;
        const bool reuse_output =
            resident_ && buffers.res_output_src ==
                             request.output.data + dest_min &&
            buffers.res_dest_min == dest_min &&
            buffers.res_output_len == span_bytes;
        long long copied_bytes = 0;
        const CUresult copy_in =
            reuse_index
                ? kCudaSuccess
                : copy_to_device(buffers.index_ptr,
                                 request.index.data + request.begin,
                                 index_bytes, stream);
        if (!reuse_index) copied_bytes += static_cast<long long>(index_bytes);
        const CUresult copy_in2 =
            copy_in == kCudaSuccess
                ? (reuse_output
                       ? kCudaSuccess
                       : copy_to_device(buffers.output_ptr,
                                        request.output.data + dest_min,
                                        span_bytes, stream))
                : copy_in;
        if (!reuse_output && copy_in == kCudaSuccess) {
            copied_bytes += static_cast<long long>(span_bytes);
        }
        if (copy_in == kCudaSuccess) {
            buffers.res_index_src = request.index.data + request.begin;
            buffers.res_index_len = index_bytes;
        }
        if (copy_in2 == kCudaSuccess) {
            buffers.res_output_src = request.output.data + dest_min;
            buffers.res_dest_min = dest_min;
            buffers.res_output_len = span_bytes;
        }
        if (copy_in2 != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX host-to-device copy failed: " +
                  api_.error_string(copy_in2);
            return false;
        }
        CUresult copy_extra = kCudaSuccess;
        if (req.delta_kind == SemanticRequirements::DeltaKind::Array) {
            const void* delta_src =
                request.delta_array->data() +
                static_cast<std::size_t>(request.begin * request.row_width);
            const bool reuse_delta =
                resident_ && buffers.res_delta_src == delta_src &&
                buffers.res_delta_len == delta_arr_bytes;
            if (!reuse_delta) {
                copy_extra = copy_to_device(buffers.delta_arr_ptr, delta_src,
                                            delta_arr_bytes, stream);
                if (copy_extra == kCudaSuccess) {
                    buffers.res_delta_src = delta_src;
                    buffers.res_delta_len = delta_arr_bytes;
                }
            }
        }
        if (copy_extra == kCudaSuccess) {
            if (request.predicate) {
                const void* pred_src = request.predicate + request.begin;
                const bool reuse_pred =
                    resident_ && !buffers.res_pred_ones &&
                    buffers.res_pred_src == pred_src &&
                    buffers.res_pred_len == predicate_bytes;
                if (!reuse_pred) {
                    copy_extra = copy_to_device(buffers.predicate_ptr, pred_src,
                                                predicate_bytes, stream);
                    if (copy_extra == kCudaSuccess) {
                        buffers.res_pred_src = pred_src;
                        buffers.res_pred_len = predicate_bytes;
                        buffers.res_pred_ones = false;
                    }
                }
            } else {
                const bool reuse_ones =
                    resident_ && buffers.res_pred_ones &&
                    buffers.res_pred_len == predicate_bytes;
                if (!reuse_ones) {
                    const std::vector<unsigned char> ones(
                        static_cast<std::size_t>(count), 1);
                    copy_extra = copy_to_device(buffers.predicate_ptr,
                                                ones.data(), predicate_bytes,
                                                stream);
                    if (copy_extra == kCudaSuccess) {
                        buffers.res_pred_src = nullptr;
                        buffers.res_pred_len = predicate_bytes;
                        buffers.res_pred_ones = true;
                    }
                }
            }
        }
        if (copy_extra != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX delta/predicate copy failed: " +
                  api_.error_string(copy_extra);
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
        CUdeviceptr dev_deltas = buffers.delta_arr_ptr;
        CUdeviceptr dev_predicate = buffers.predicate_ptr;
        std::uint32_t gpu_delta_kind =
            static_cast<std::uint32_t>(req.delta_kind);
        std::uint64_t gpu_delta_const = req.delta_constant;
        std::uint32_t gpu_op =
            static_cast<std::uint32_t>(req.reduction_op);
        std::uint32_t gpu_sat = req.saturating ? 1u : 0u;
        std::uint32_t gpu_row =
            static_cast<std::uint32_t>(request.row_width);
        std::uint64_t gpu_mask =
            sl_width_mask(req.value_width_bits);
        void* args[] = {&dev_output,   &dev_index,  &work_scale,
                        &gpu_count,    &gpu_begin,  &gpu_dest_min,
                        &gpu_span,     &dev_deltas, &dev_predicate,
                        &gpu_delta_kind, &gpu_delta_const, &gpu_op,
                        &gpu_sat,      &gpu_row,    &gpu_mask};
        // Vectorized path: when the host verifies the slice is
        // contiguous (index[begin+i] == dest_min+i for all i), the
        // widest available vector kernel (vec4 where its module
        // loaded, else vec2) handles groups of iterations and the
        // scalar kernel covers the tail. Host verification is the
        // precondition; the vector kernels trust it.
        int vec_width = 0;  // 0 = scalar, 2 = vec2, 4 = vec4
        long long vec_count = 0;
        if (request.mode == ScheduleMode::ConflictFreeParallel &&
            count >= 2) {
            bool contiguous = true;
            for (long long i = 0; i < count; ++i) {
                if (static_cast<long long>(
                        request.index[static_cast<std::size_t>(
                            request.begin + i)]) != dest_min + i) {
                    contiguous = false;
                    break;
                }
            }
            const bool vec_ok =
                req.delta_kind == SemanticRequirements::DeltaKind::Work &&
                req.reduction_op == SemanticRequirements::ReductionOp::Add &&
                !req.saturating && req.value_width_bits >= 64 &&
                request.predicate == nullptr && request.row_width == 1;
            if (contiguous && vec_ok) {
                if (kernels_.cf_vec4 && count >= 4) {
                    vec_width = 4;
                    vec_count = (count / 4) * 4;
                } else {
                    vec_width = 2;
                    vec_count = (count / 2) * 2;
                }
            }
        }
        GraphKey graph_key;
        graph_key.mode = vec_width == 4 ? 5
                                        : vec_width == 2 ? 4
                                  : (request.mode ==
                                             ScheduleMode::AtomicParallel
                                         ? 1
                                         : 0);
        graph_key.index_ptr = dev_index;
        graph_key.output_ptr = dev_output;
        graph_key.work_scale = work_scale;
        graph_key.count = gpu_count;
        graph_key.begin = gpu_begin;
        graph_key.dest_min = gpu_dest_min;
        graph_key.span = gpu_span;
        graph_key.delta_arr_ptr = dev_deltas;
        graph_key.predicate_ptr = dev_predicate;
        graph_key.delta_kind = gpu_delta_kind;
        graph_key.delta_const = gpu_delta_const;
        graph_key.op = gpu_op;
        graph_key.saturating = gpu_sat;
        graph_key.row_width = gpu_row;
        graph_key.mask = gpu_mask;
        // PDL when a disjoint predecessor is still in flight on this
        // stream (the primary kernels trigger dependents near their
        // end; disjoint spans need no griddepcontrol.wait).
        const bool use_pdl =
            api_.cuLaunchKernelEx != nullptr &&
            stream_predecessor_disjoint(stream, dest_min, span);
        graph_key.pdl = use_pdl;
        std::uint32_t gpu_groups = static_cast<std::uint32_t>(
            vec_width > 0 ? vec_count / vec_width : 0);
        std::uint32_t gpu_tail_begin =
            static_cast<std::uint32_t>(request.begin + vec_count);
        std::uint32_t gpu_tail_count =
            static_cast<std::uint32_t>(count - vec_count);
        void* vec_args[] = {&dev_output, &work_scale, &gpu_groups,
                            &gpu_begin};
        // The scalar tail reads the index slice starting at
        // vec_count, so its index pointer must be offset (the CF
        // kernel indexes from the pointer it is given; begin only
        // shifts the work() iteration index).
        CUdeviceptr dev_index_tail =
            dev_index + static_cast<CUdeviceptr>(vec_count) * sizeof(int);
        void* tail_args[] = {&dev_output,   &dev_index_tail, &work_scale,
                             &gpu_tail_count, &gpu_tail_begin, &gpu_dest_min,
                             &gpu_span,     &dev_deltas,   &dev_predicate,
                             &gpu_delta_kind, &gpu_delta_const, &gpu_op,
                             &gpu_sat,      &gpu_row,      &gpu_mask};
        const CUresult launched = launch_or_graph(graph_key, stream, [&]() {
            auto do_launch = [&](CUfunction k, long long items, void** a) {
                return use_pdl ? launch_ex_pdl(k, items, stream, a)
                               : launch(k, items, stream, a);
            };
            if (vec_width > 0) {
                CUresult lr = do_launch(vec_width == 4 ? kernels_.cf_vec4
                                                       : kernels_.cf_vec2,
                                        vec_count / vec_width, vec_args);
                if (lr == kCudaSuccess && gpu_tail_count > 0) {
                    lr = do_launch(kernels_.conflict_free, count - vec_count,
                                   tail_args);
                }
                return lr;
            }
            return do_launch(kernel, count, args);
        });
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
        // Transferred = actual copy-ins + the copy-back span.
        stat_bytes_transferred_ +=
            copied_bytes + static_cast<long long>(span_bytes);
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
        const SemanticRequirements& req = *request.requirements;
        if (request.row_width != 1 ||
            !(req.reduction_op == SemanticRequirements::ReductionOp::Add ||
              req.reduction_op == SemanticRequirements::ReductionOp::Sub ||
              req.reduction_op == SemanticRequirements::ReductionOp::Xor)) {
            why = "NVPTX staged backend requires row_width=1 and "
                  "add/sub/xor semantics";
            return false;
        }
        if (req.delta_kind == SemanticRequirements::DeltaKind::Array &&
            (request.delta_array == nullptr ||
             request.delta_array->size() <
                 static_cast<std::size_t>(request.end))) {
            why = "NVPTX staged submission delta array is missing or short";
            return false;
        }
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

        // TMA tile path (Plan P production wiring): tensor-shaped
        // authorised spans (executor sets tensor_cols/rows for
        // ranked contracts) take the shared-memory tile kernel
        // when the TMA module loaded; everything else falls
        // through to the dense/sparse paths below unchanged.
        if (request.tensor_cols > 0 && request.tensor_rows > 0 &&
            request.tensor_cols * request.tensor_rows == span &&
            dest_min % request.tensor_cols == 0 && kernels_.stage_tma &&
            api_.has_tma_api() && !req.saturating &&
            req.value_width_bits == 64 &&
            (req.reduction_op == SemanticRequirements::ReductionOp::Add ||
             req.reduction_op == SemanticRequirements::ReductionOp::Sub ||
             req.reduction_op == SemanticRequirements::ReductionOp::Xor)) {
            return submit_staged_tma(request, token, why, resolved);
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
        const std::size_t delta_arr_bytes =
            req.delta_kind == SemanticRequirements::DeltaKind::Array
                ? static_cast<std::size_t>(count) * sizeof(std::uint64_t)
                : 0;
        const std::size_t predicate_bytes =
            static_cast<std::size_t>(count);
        if (!acquire_buffers(index_bytes, span_bytes, span_bytes, 0, 0, 0,
                             delta_arr_bytes, predicate_bytes,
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
                               request.index.data + request.begin,
                               index_bytes, stream);
        }
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.output_ptr,
                               request.output.data + dest_min, span_bytes,
                               stream);
        }
        if (r == kCudaSuccess &&
            req.delta_kind == SemanticRequirements::DeltaKind::Array) {
            r = copy_to_device(buffers.delta_arr_ptr,
                               request.delta_array->data() +
                                   static_cast<std::size_t>(request.begin),
                               delta_arr_bytes, stream);
        }
        if (r == kCudaSuccess) {
            if (request.predicate) {
                r = copy_to_device(buffers.predicate_ptr,
                                   request.predicate + request.begin,
                                   predicate_bytes, stream);
            } else {
                const std::vector<unsigned char> ones(
                    static_cast<std::size_t>(count), 1);
                r = copy_to_device(buffers.predicate_ptr, ones.data(),
                                   predicate_bytes, stream);
            }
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
        CUdeviceptr dev_deltas = buffers.delta_arr_ptr;
        CUdeviceptr dev_predicate = buffers.predicate_ptr;
        std::uint32_t gpu_delta_kind =
            static_cast<std::uint32_t>(req.delta_kind);
        std::uint64_t gpu_delta_const = req.delta_constant;
        std::uint32_t gpu_op =
            static_cast<std::uint32_t>(req.reduction_op);
        std::uint32_t gpu_sat = req.saturating ? 1u : 0u;
        std::uint64_t gpu_mask = sl_width_mask(req.value_width_bits);
        void* stage_args[] = {&dev_staging, &dev_index,   &work_scale,
                              &gpu_count,   &gpu_begin,   &gpu_dest_min,
                              &gpu_span,    &dev_deltas,  &dev_predicate,
                              &gpu_delta_kind, &gpu_delta_const, &gpu_op};
        GraphKey graph_key;
        graph_key.mode = 2;
        graph_key.index_ptr = dev_index;
        graph_key.output_ptr = dev_output;
        graph_key.staging_ptr = dev_staging;
        graph_key.work_scale = work_scale;
        graph_key.count = gpu_count;
        graph_key.begin = gpu_begin;
        graph_key.dest_min = gpu_dest_min;
        graph_key.span = gpu_span;
        graph_key.delta_arr_ptr = dev_deltas;
        graph_key.predicate_ptr = dev_predicate;
        graph_key.delta_kind = gpu_delta_kind;
        graph_key.delta_const = gpu_delta_const;
        graph_key.op = gpu_op;
        graph_key.saturating = gpu_sat;
        graph_key.row_width = 1;
        graph_key.mask = gpu_mask;
        r = launch_or_graph(graph_key, stream, [&]() {
            CUresult lr = launch(kernels_.stage_add, count, stream, stage_args);
            if (lr == kCudaSuccess) {
                void* merge_args[] = {&dev_staging, &dev_output, &gpu_span,
                                      &gpu_op, &gpu_sat, &gpu_mask};
                // PDL: merge may start as soon as stage_add triggers
                // dependents; it griddepcontrol.waits before reading
                // staging in-kernel.
                lr = launch_ex_pdl(kernels_.stage_merge, span, stream,
                                   merge_args);
            }
            return lr;
        });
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

    // TMA tile staged submission: host-sorted (dest,delta) pairs,
    // per-tile row-segment bounds computed host-side, output tile
    // loaded/stored via cp.async.bulk.tensor, deltas accumulated
    // with shared atomics in between. Semantics identical to the
    // dense staged path (output += sum of deltas per destination).
    bool submit_staged_tma(const ExecutionRequest& request,
                           CompletionToken& token, std::string& why,
                           const ResolvedNvptxRequest& resolved) {
        const long long count = resolved.count;
        const long long dest_min = resolved.dest_min;
        const long long span = resolved.span;
        const long long cols = request.tensor_cols;
        const long long rows = request.tensor_rows;
        const SemanticRequirements& req = *request.requirements;
        std::vector<StagedPair> pairs;
        std::vector<std::uint64_t> dests, deltas;
        if (!build_staged_pairs(request, dest_min, span, pairs, dests,
                                deltas, why)) {
            return false;
        }
        const long long box_cols = std::min(cols, 256LL);
        const long long box_rows =
            std::min(rows, std::max(1LL, 1024 / box_cols));
        const long long tiles_x = (cols + box_cols - 1) / box_cols;
        const long long tiles_y = (rows + box_rows - 1) / box_rows;
        const long long tiles = tiles_x * tiles_y;
        if (tiles <= 0 || tiles > (1LL << 20)) {
            return submit_staged_sparse(request, token, why, resolved);
        }
        // Per-tile row-segment bounds (packed lo|hi<<32), segments
        // in tile-major order matching the kernel's block layout.
        std::vector<std::uint64_t> bounds;
        bounds.reserve(static_cast<std::size_t>(tiles * box_rows));
        for (long long ty = 0; ty < tiles_y; ++ty) {
            for (long long tx = 0; tx < tiles_x; ++tx) {
                for (long long r = 0; r < box_rows; ++r) {
                    const long long y = ty * box_rows + r;
                    std::uint64_t lo = pairs.size(), hi = pairs.size();
                    if (y < rows) {
                        const std::uint64_t seg_lo =
                            static_cast<std::uint64_t>(y * cols +
                                                       tx * box_cols);
                        const std::uint64_t seg_hi = std::min<std::uint64_t>(
                            static_cast<std::uint64_t>(y * cols +
                                                       tx * box_cols +
                                                       box_cols),
                            static_cast<std::uint64_t>(span));
                        lo = static_cast<std::uint64_t>(
                            std::lower_bound(dests.begin(), dests.end(),
                                             seg_lo) -
                            dests.begin());
                        hi = static_cast<std::uint64_t>(
                            std::lower_bound(dests.begin(), dests.end(),
                                             seg_hi) -
                            dests.begin());
                    }
                    bounds.push_back(lo | (hi << 32));
                }
            }
        }
        const std::size_t span_bytes =
            static_cast<std::size_t>(span) * sizeof(std::uint64_t);
        const std::size_t dests_bytes =
            dests.size() * sizeof(std::uint64_t);
        const std::size_t deltas_bytes =
            deltas.size() * sizeof(std::uint64_t);
        const std::size_t bounds_bytes =
            bounds.size() * sizeof(std::uint64_t);
        std::size_t buffer_index = 0;
        if (!acquire_buffers(0, span_bytes, 128, dests_bytes, deltas_bytes,
                             bounds_bytes, 0, 0, buffer_index, why)) {
            return false;
        }
        BufferSet& buffers = pool_[buffer_index];
        CUstream stream = next_stream();
        if (!quiesce_streams(why)) {
            release_buffers(buffer_index);
            return false;
        }
        CUresult r = copy_to_device(buffers.dests_ptr, dests.data(),
                                    dests_bytes, stream);
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.deltas_ptr, deltas.data(),
                               deltas_bytes, stream);
        }
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.keys_ptr, bounds.data(), bounds_bytes,
                               stream);
        }
        if (r == kCudaSuccess) {
            r = copy_to_device(buffers.output_ptr,
                               request.output.data + dest_min, span_bytes,
                               stream);
        }
        // Tensormap for the device output slice (global address =
        // device buffer), staged in the first 128B of staging.
        alignas(64) unsigned char tm[128] = {};
        if (r == kCudaSuccess) {
            const std::uint64_t dims[2] = {static_cast<std::uint64_t>(cols),
                                           static_cast<std::uint64_t>(rows)};
            const std::uint64_t strides[1] = {
                static_cast<std::uint64_t>(cols) * sizeof(std::uint64_t)};
            const std::uint32_t box[2] = {static_cast<std::uint32_t>(box_cols),
                                          static_cast<std::uint32_t>(box_rows)};
            const std::uint32_t estrides[2] = {1, 1};
            r = api_.cuTensorMapEncodeTiled(
                tm, 4, 2, reinterpret_cast<void*>(buffers.output_ptr), dims,
                strides, box, estrides, 0, 0, 0, 0);
            if (r != kCudaSuccess) {
                release_buffers(buffer_index);
                why = "NVPTX TMA staged tensormap encode failed: " +
                      api_.error_string(r);
                return false;
            }
            r = copy_to_device(buffers.staging_ptr, tm, 128, stream);
        }
        if (r != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX TMA staged copy-in failed: " +
                  api_.error_string(r);
            return false;
        }
        std::uint64_t tma_g = buffers.staging_ptr;
        CUdeviceptr dev_dests = buffers.dests_ptr;
        CUdeviceptr dev_deltas = buffers.deltas_ptr;
        CUdeviceptr dev_bounds = buffers.keys_ptr;
        std::uint32_t gpu_cols = static_cast<std::uint32_t>(cols);
        std::uint32_t gpu_tiles_x = static_cast<std::uint32_t>(tiles_x);
        std::uint32_t gpu_box_cols = static_cast<std::uint32_t>(box_cols);
        std::uint32_t gpu_box_rows = static_cast<std::uint32_t>(box_rows);
        std::uint32_t gpu_op = static_cast<std::uint32_t>(req.reduction_op);
        void* tma_args[] = {&tma_g,     &dev_dests, &dev_deltas, &dev_bounds,
                            &gpu_cols,  &gpu_tiles_x, &gpu_box_cols,
                            &gpu_box_rows, &gpu_op};
        // Graph-capturable like the other staged paths: copy-ins
        // above already ran on the stream; the capture covers only
        // this kernel launch (tensormap lives in device staging).
        // Capture/instantiate failure disables graphs and falls
        // back to the direct launch (launch_or_graph contract).
        GraphKey graph_key;
        graph_key.mode = 4;
        graph_key.staging_ptr = tma_g;
        graph_key.output_ptr = buffers.output_ptr;
        graph_key.dests_ptr = dev_dests;
        graph_key.deltas_ptr = dev_deltas;
        graph_key.keys_ptr = dev_bounds;
        graph_key.count = static_cast<std::uint32_t>(count);
        graph_key.span = static_cast<std::uint64_t>(span);
        graph_key.op = gpu_op;
        graph_key.cols = static_cast<std::uint32_t>(cols);
        graph_key.tiles_x = gpu_tiles_x;
        graph_key.box_cols = gpu_box_cols;
        graph_key.box_rows = gpu_box_rows;
        graph_key.grid_tiles = static_cast<std::uint32_t>(tiles);
        r = launch_or_graph(graph_key, stream, [&]() {
            return api_.cuLaunchKernel(kernels_.stage_tma,
                                       static_cast<unsigned int>(tiles), 1,
                                       1, 256, 1, 1, 0, stream, tma_args,
                                       nullptr);
        });
        if (r != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX TMA staged kernel launch failed: " +
                  api_.error_string(r);
            return false;
        }
        register_pending(token, buffer_index, stream, request.output,
                         dest_min, span);
        ++stat_submissions_;
        stat_iterations_ += count;
        stat_bytes_transferred_ += static_cast<long long>(
            dests_bytes + deltas_bytes + bounds_bytes + 128 + 2 * span_bytes);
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
        std::vector<StagedPair> pairs;
        std::vector<std::uint64_t> dests, deltas;
        if (!build_staged_pairs(request, dest_min, span, pairs, dests,
                                deltas, why)) {
            return false;
        }
        std::vector<std::uint64_t> keys;
        keys.reserve(pairs.size());
        for (const StagedPair& pair : pairs) {
            if (keys.empty() || keys.back() != pair.dest) {
                keys.push_back(pair.dest);
            }
        }

        const std::size_t span_bytes =
            static_cast<std::size_t>(span) * sizeof(std::uint64_t);
        const std::size_t staging_bytes =
            keys.size() * sizeof(std::uint64_t);
        std::size_t buffer_index = 0;
        if (!acquire_buffers(0, span_bytes, staging_bytes,
                             dests.size() * sizeof(std::uint64_t),
                             deltas.size() * sizeof(std::uint64_t),
                             keys.size() * sizeof(std::uint64_t), 0, 0,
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
                               request.output.data + dest_min, span_bytes,
                               stream);
        }
        if (r != kCudaSuccess) {
            release_buffers(buffer_index);
            why = "NVPTX sparse staged copy-in failed: " +
                  api_.error_string(r);
            return false;
        }

        std::uint32_t gpu_op = static_cast<std::uint32_t>(
            request.requirements->reduction_op);
        std::uint32_t gpu_sat = request.requirements->saturating ? 1u : 0u;
        std::uint64_t gpu_mask =
            sl_width_mask(request.requirements->value_width_bits);
        std::uint64_t gpu_keys = static_cast<std::uint64_t>(keys.size());
        std::uint64_t gpu_count = static_cast<std::uint64_t>(count);
        CUdeviceptr dev_dests = buffers.dests_ptr;
        CUdeviceptr dev_deltas = buffers.deltas_ptr;
        CUdeviceptr dev_keys = buffers.keys_ptr;
        CUdeviceptr dev_staging = buffers.staging_ptr;
        CUdeviceptr dev_output = buffers.output_ptr;
        void* stage_args[] = {&dev_dests, &dev_deltas, &dev_keys,
                              &dev_staging, &gpu_keys,  &gpu_count};
        GraphKey graph_key;
        graph_key.mode = 3;
        graph_key.output_ptr = dev_output;
        graph_key.staging_ptr = dev_staging;
        graph_key.dests_ptr = dev_dests;
        graph_key.deltas_ptr = dev_deltas;
        graph_key.keys_ptr = dev_keys;
        graph_key.count = static_cast<std::uint32_t>(count);
        graph_key.span = static_cast<std::uint64_t>(span);
        graph_key.keys_count = gpu_keys;
        graph_key.op = gpu_op;
        graph_key.saturating = gpu_sat;
        graph_key.row_width = 1;
        graph_key.mask = gpu_mask;
        r = launch_or_graph(graph_key, stream, [&]() {
            CUresult lr =
                launch(kernels_.stage_sparse_add, count, stream, stage_args);
            if (lr == kCudaSuccess) {
                void* merge_args[] = {&dev_keys, &dev_staging, &dev_output,
                                      &gpu_keys, &gpu_op, &gpu_sat, &gpu_mask};
                lr = launch_ex_pdl(kernels_.merge_sparse,
                                   static_cast<long long>(keys.size()), stream,
                                   merge_args);
            }
            return lr;
        });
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
                          CUstream stream, SlDataSpan output, long long dest_min,
                          long long span) {
        const std::uint64_t id = next_id_++;
        pending_[id] = PendingWork{buffer_index, stream, output, dest_min,
                                   span, false};
        token.id = id;
        token.state = ExecutionCompletion::Pending;
    }

    CUresult launch(CUfunction kernel, long long items, CUstream stream,
                    void** args) {
        const unsigned int grid = static_cast<unsigned int>(
            (items + block_size_ - 1) / block_size_);
        return api_.cuLaunchKernel(kernel, grid, 1, 1, block_size_, 1, 1, 0,
                                   stream, args, nullptr);
    }

    // Programmatic Dependent Launch (PDL): launch via
    // cuLaunchKernelEx(config, fn, args) with
    // CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION=6 set,
    // so this kernel may start as soon as the primary kernel's
    // blocks execute griddepcontrol.launch_dependents. Falls back
    // to a plain launch when the entry point is unavailable or the
    // extended launch is rejected (a rejected launch did not
    // execute, so retrying directly is safe). Callers must ensure
    // the dependent kernel either does not read the primary's
    // outputs (disjoint spans, checked by stream_predecessor_disjoint)
    // or waits via griddepcontrol.wait in-kernel (merge kernels).
    CUresult launch_ex_pdl(CUfunction kernel, long long items,
                           CUstream stream, void** args) {
        if (!api_.cuLaunchKernelEx) {
            return launch(kernel, items, stream, args);
        }
        struct alignas(8) LaunchAttr {
            std::uint32_t id = 0;
            std::uint32_t pad = 0;
            std::uint64_t value[7] = {};
        };
        struct LaunchConfig {
            unsigned int gridX, gridY, gridZ;
            unsigned int blockX, blockY, blockZ;
            unsigned int sharedMemBytes;
            CUstream hStream;
            LaunchAttr* attrs;
            unsigned int numAttrs;
        };
        LaunchAttr attr{};
        attr.id = kCuLaunchAttributeProgrammaticStreamSerialization;
        attr.value[0] = 1;  // programmaticStreamSerializationAllowed
        LaunchConfig cfg{};
        cfg.gridX = static_cast<unsigned int>((items + block_size_ - 1) /
                                              block_size_);
        cfg.gridY = 1;
        cfg.gridZ = 1;
        cfg.blockX = block_size_;
        cfg.blockY = 1;
        cfg.blockZ = 1;
        cfg.sharedMemBytes = 0;
        cfg.hStream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        CUresult r = api_.cuLaunchKernelEx(&cfg, kernel, args, nullptr);
        if (r != kCudaSuccess) {
            return launch(kernel, items, stream, args);
        }
        return r;
    }

    // True when the stream has pending work whose destination span
    // is disjoint from [dest_min, dest_min+span) -- the precondition
    // for launching this submission early via PDL without a
    // griddepcontrol.wait (the kernels touch disjoint outputs).
    bool stream_predecessor_disjoint(CUstream stream, long long dest_min,
                                     long long span) {
        bool any = false;
        for (const auto& entry : pending_) {
            if (entry.second.stream != stream) continue;
            any = true;
            const long long b = entry.second.dest_min;
            const long long e = b + entry.second.span;
            if (dest_min < e && b < dest_min + span) return false;
        }
        return any;
    }

    // Execute launch_fn either directly (graphs disabled or capture
    // failed) or via a cached CUDA graph for this launch shape.
    // Capture/instantiate failures disable graphs permanently for
    // this backend and fall back to the direct launch, so graph
    // support can never break a submission that would otherwise work.
    CUresult launch_or_graph(const GraphKey& key, CUstream stream,
                             const std::function<CUresult()>& launch_fn) {
        if (!graphs_enabled_) return launch_fn();
        auto it = graph_cache_.find(key);
        if (it != graph_cache_.end()) {
            return api_.cuGraphLaunch(it->second, stream);
        }
        CUresult r = api_.cuStreamBeginCapture(stream, 0);
        if (r != kCudaSuccess) {
            graphs_enabled_ = false;
            return launch_fn();
        }
        r = launch_fn();
        CUgraph graph = nullptr;
        const CUresult end_r = api_.cuStreamEndCapture(stream, &graph);
        if (r != kCudaSuccess || end_r != kCudaSuccess) {
            if (graph) api_.cuGraphDestroy(graph);
            graphs_enabled_ = false;
            return launch_fn();
        }
        CUgraphExec exec = nullptr;
        CUgraphNode error_node = nullptr;
        char log_buffer[1024] = {};
        r = api_.cuGraphInstantiate(&exec, graph, &error_node, log_buffer,
                                    sizeof(log_buffer));
        api_.cuGraphDestroy(graph);
        if (r != kCudaSuccess) {
            graphs_enabled_ = false;
            return launch_fn();
        }
        graph_cache_[key] = exec;
        return api_.cuGraphLaunch(exec, stream);
    }

    bool alloc_buffer(std::size_t bytes, CUdeviceptr& ptr,
                      std::string& why) {
        CUresult r;
        if (use_managed_) {
            void* managed = nullptr;
            r = api_.cuMemAllocManaged(&managed, bytes, kCuMemAttachGlobal,
                                       0, nullptr);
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
                         std::size_t delta_arr_bytes,
                         std::size_t predicate_bytes,
                         std::size_t& out_index, std::string& why) {
        auto fits = [&](const BufferSet& set) {
            return set.index_bytes >= index_bytes &&
                   set.output_bytes >= span_bytes &&
                   set.staging_bytes >= staging_bytes &&
                   set.dests_bytes >= dests_bytes &&
                   set.deltas_bytes >= deltas_bytes &&
                   set.keys_bytes >= keys_bytes &&
                   set.delta_arr_bytes >= delta_arr_bytes &&
                   set.predicate_bytes >= predicate_bytes;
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
            !ensure_buffer(set.keys_ptr, set.keys_bytes, keys_bytes, why) ||
            !ensure_buffer(set.delta_arr_ptr, set.delta_arr_bytes,
                           delta_arr_bytes, why) ||
            !ensure_buffer(set.predicate_ptr, set.predicate_bytes,
                           predicate_bytes, why)) {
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
                static_cast<long long>(work.output.size)) {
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
            std::memcpy(work.output.data + work.dest_min,
                        reinterpret_cast<const void*>(buffers.output_ptr),
                        span_bytes);
            r = kCudaSuccess;
        } else {
            r = api_.cuMemcpyDtoH(work.output.data + work.dest_min,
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
    CUmodule vec4_module_ = nullptr;
    CUmodule tma_module_ = nullptr;
    Kernels kernels_;
    std::vector<CUstream> streams_;
    CUdevice device_ = 0;
    bool use_managed_ = false;
    ComponentKind kind_ = ComponentKind::CpuClass;
    unsigned int block_size_ = 256;
    bool graphs_enabled_ = false;
    bool resident_ = false;
    std::unordered_map<GraphKey, CUgraphExec, GraphKeyHash> graph_cache_;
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

// Defined after the factory below; declared here so the factory can
// select the sm_80 PTX variant for CC 8.x devices.
std::string select_ptx_source(const char* text, int device_major);

// Module loading: PTX JIT by default; when env SL_PTXAS names a
// ptxas binary, the PTX is first assembled to a device-arch
// cubin and loaded with cuModuleLoadData (any cubin failure
// falls back to PTX JIT). Returns false with `why` set only when
// both paths fail.
bool nvptx_load_module(DriverApi& api, const std::string& ptx_source,
                       int major, int minor, CUmodule* out,
                       std::string& why);

// TMA staged tile kernel (Plan P production wiring): one block
// per tensor tile; TMA-loads the output tile into shared memory
// (mbarrier-tracked), applies host-sorted (dest,delta) pairs
// whose destinations fall in the tile via shared atomics, then
// TMA-stores the tile back. Bounds per tile row-segment are
// host-computed (packed lo/hi u32 pairs). Ops: 0 add, 1 sub
// (negated delta), 2 xor. smem tile cap 1024 u64 (8 KiB).
const char kNvptxTmaStagedKernelSource[] = R"PTX(
.version 8.8
.target sm_90a
.address_size 64
.visible .entry sl_stage_tma(
    .param .u64 tma_g,
    .param .u64 dests_g,
    .param .u64 deltas_g,
    .param .u64 bounds_g,
    .param .u32 cols,
    .param .u32 tiles_x,
    .param .u32 box_cols,
    .param .u32 box_rows,
    .param .u32 op)
{
    .reg .b32 %r<32>;
    .reg .b64 %rd<20>;
    .reg .pred %p<10>;
    .shared .align 8 .b64 mbar;
    .shared .align 1024 .b64 smem[1024];

    ld.param.u64 %rd1, [tma_g];
    ld.param.u64 %rd2, [dests_g];
    ld.param.u64 %rd3, [deltas_g];
    ld.param.u64 %rd4, [bounds_g];
    ld.param.u32 %r20, [cols];
    ld.param.u32 %r21, [tiles_x];
    ld.param.u32 %r22, [box_cols];
    ld.param.u32 %r23, [box_rows];
    ld.param.u32 %r24, [op];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, smem;
    mov.u32 %r4, mbar;
    rem.u32 %r5, %r2, %r21;
    div.u32 %r6, %r2, %r21;
    mul.lo.u32 %r7, %r5, %r22;
    mul.lo.u32 %r8, %r6, %r23;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 mbarrier.init.shared::cta.b64 [%r4], 1;
    @%p1 fence.mbarrier_init.release.cluster;
    bar.sync 0;
    mul.lo.u32 %r9, %r22, %r23;
    shl.b32 %r9, %r9, 3;
    @%p1 mbarrier.arrive.expect_tx.shared::cta.b64 %rd5, [%r4], %r9;
    @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r7, %r8}], [%r4];
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r4], 0;
    @!%p2 bra WAIT;
    fence.proxy.async.shared::cta;
    cvt.u64.u32 %rd6, %r2;
    cvt.u64.u32 %rd7, %r23;
    mul.lo.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 3;
    add.u64 %rd4, %rd4, %rd6;
    mov.u32 %r10, 0;
    mov.u32 %r14, %ntid.x;
ROWLOOP:
    setp.ge.u32 %p3, %r10, %r23;
    @%p3 bra DONE_ROWS;
    cvt.u64.u32 %rd8, %r10;
    shl.b64 %rd8, %rd8, 3;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.u64 %rd10, [%rd9];
    mov.b64 %rd11, %rd10;
    shr.b64 %rd11, %rd11, 32;
    cvt.u32.u64 %r11, %rd10;
    cvt.u32.u64 %r12, %rd11;
    add.u32 %r13, %r11, %r1;
PAIRLOOP:
    setp.ge.u32 %p4, %r13, %r12;
    @%p4 bra NEXTROW;
    cvt.u64.u32 %rd12, %r13;
    shl.b64 %rd12, %rd12, 3;
    add.u64 %rd12, %rd2, %rd12;
    ld.global.u64 %rd13, [%rd12];
    cvt.u32.u64 %r15, %rd13;
    div.u32 %r16, %r15, %r20;
    mul.lo.u32 %r17, %r16, %r20;
    sub.u32 %r18, %r15, %r17;
    sub.u32 %r19, %r16, %r8;
    mul.lo.u32 %r19, %r19, %r22;
    sub.u32 %r27, %r18, %r7;
    add.u32 %r19, %r19, %r27;
    cvt.u64.u32 %rd14, %r13;
    shl.b64 %rd14, %rd14, 3;
    add.u64 %rd14, %rd3, %rd14;
    ld.global.u64 %rd15, [%rd14];
    mov.u32 %r28, smem;
    shl.b32 %r29, %r19, 3;
    add.u32 %r28, %r28, %r29;
    setp.eq.u32 %p5, %r24, 2;
    @%p5 bra DOXOR;
    setp.eq.u32 %p6, %r24, 1;
    @!%p6 bra DOADD;
    neg.u64 %rd15, %rd15;
DOADD:
    red.shared.add.u64 [%r28], %rd15;
    bra ADV;
DOXOR:
    red.shared.xor.u64 [%r28], %rd15;
ADV:
    add.u32 %r13, %r13, %r14;
    bra PAIRLOOP;
NEXTROW:
    add.u32 %r10, %r10, 1;
    bra ROWLOOP;
DONE_ROWS:
    bar.sync 0;
    fence.proxy.async.shared::cta;
    @%p1 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {%r7, %r8}], [%r3];
    @%p1 cp.async.bulk.commit_group;
    @%p1 cp.async.bulk.wait_group.read 0;
    ret;
}
)PTX";

std::unique_ptr<ExecutionBackend> make_nvptx_backend_of_kind(
    BackendKind kind, unsigned int stream_count, std::string& why,
    bool resident = false) {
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
    if (major < 8) {
        return fail("NVPTX backend requires compute capability >= 8.0 "
                    "for the embedded PTX (device is " +
                    std::to_string(major) + "." + std::to_string(minor) +
                    ")");
    }

    // Device-adaptive launch configuration: block size capped by
    // the device's per-block thread limit (256 unless the device
    // allows fewer); SM count recorded for the description.
    unsigned int block_size = 256;
    int sm_count = 0;
    if (api.cuDeviceGetAttribute) {
        int value = 0;
        if (api.cuDeviceGetAttribute(
                &value, kCuDeviceAttributeMaxThreadsPerBlock,
                device) == kCudaSuccess &&
            value >= 32) {
            block_size =
                static_cast<unsigned int>(std::min(value, 256));
        }
        if (api.cuDeviceGetAttribute(
                &value, kCuDeviceAttributeMultiprocessorCount,
                device) == kCudaSuccess) {
            sm_count = value;
        }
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

    // Load the embedded PTX (JIT, or cubin via SL_PTXAS) through
    // the shared helper so a JIT failure carries the driver's
    // ptxas diagnostic in `why`.
    CUmodule module = nullptr;
    const std::string ptx_source =
        select_ptx_source(kNvptxKernelSource, major);
    {
        std::string load_why;
        if (!nvptx_load_module(api, ptx_source, major, minor, &module,
                               load_why)) {
            return fail(load_why);
        }
    }
    Kernels kernels;
    const struct {
        const char* name;
        CUfunction* slot;
    } kernel_table[] = {
        {"sl_indirect_add_cf", &kernels.conflict_free},
        {"sl_indirect_add_cf_vec2", &kernels.cf_vec2},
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
    // Optional vec4 module (ISA 8.8 / sm_100): only attempted on
    // CC >= 10 devices; failure simply leaves cf_vec4 null (vec2
    // path remains available wherever contiguity is verified).
    CUmodule vec4_module = nullptr;
    if (major >= 10) {
        std::string vwhy;
        if (nvptx_load_module(api, kNvptxVec4KernelSource, major, minor,
                              &vec4_module, vwhy)) {
            if (api.cuModuleGetFunction(&kernels.cf_vec4, vec4_module,
                                        "sl_indirect_add_cf_vec4") !=
                kCudaSuccess) {
                kernels.cf_vec4 = nullptr;
            }
            if (!kernels.cf_vec4 && vec4_module) {
                api.cuModuleUnload(vec4_module);
                vec4_module = nullptr;
            }
        }
    }
    // Optional TMA staged module (sm_90a; retargeted to the
    // device 'a' variant on CC >= 10 like the probe kernel).
    // Failure leaves stage_tma null: staged submits fall back
    // to the dense/sparse paths.
    CUmodule tma_module = nullptr;
    if (major >= 9 && api.has_tma_api()) {
        std::string tma_src = kNvptxTmaStagedKernelSource;
        if (major >= 10) {
            const std::string from = ".target sm_90a";
            const std::size_t at = tma_src.find(from);
            if (at != std::string::npos) {
                tma_src.replace(at, from.size(),
                                ".target sm_" + std::to_string(major) +
                                    std::to_string(minor) + "a");
            }
        }
        std::string twhy;
        if (nvptx_load_module(api, tma_src, major, minor, &tma_module,
                              twhy)) {
            if (api.cuModuleGetFunction(&kernels.stage_tma, tma_module,
                                        "sl_stage_tma") != kCudaSuccess) {
                kernels.stage_tma = nullptr;
                api.cuModuleUnload(tma_module);
                tma_module = nullptr;
            }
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

    // CUDA-graph support probe: capture a no-op (count=0) launch of
    // the conflict-free kernel on the first stream, instantiate and
    // launch it once. Any failure leaves graphs disabled (direct
    // launches); SL_NVPTX_GRAPHS=0 forces that path. Captured
    // launches do not execute, and the count=0 launch is a no-op
    // even when replayed by the probe graph launch.
    bool graphs_enabled = false;
    {
        const char* env = std::getenv("SL_NVPTX_GRAPHS");
        const bool env_off = env && std::string(env) == "0";
        if (!env_off && api.has_graph_api() && !streams.empty()) {
            CUdeviceptr zero_ptr = 0;
            std::uint32_t zero32 = 0;
            std::uint32_t one32 = 1;
            std::uint64_t zero64 = 0;
            std::uint64_t all_ones = ~0ULL;
            // Full CF kernel parameter list (count=0: every thread
            // exits at the total guard before touching memory).
            void* zero_args[] = {&zero_ptr, &zero_ptr, &zero32, &zero32,
                                 &zero32,   &zero64,   &zero64,   &zero_ptr,
                                 &zero_ptr, &zero32,   &zero64,   &zero32,
                                 &zero32,   &one32,    &all_ones};
            CUresult pr =
                api.cuStreamBeginCapture(streams[0], 0);
            if (pr == kCudaSuccess) {
                pr = api.cuLaunchKernel(kernels.conflict_free, 1, 1, 1, 256,
                                        1, 1, 0, streams[0], zero_args,
                                        nullptr);
                CUgraph probe_graph = nullptr;
                const CUresult end_r =
                    api.cuStreamEndCapture(streams[0], &probe_graph);
                if (pr == kCudaSuccess && end_r == kCudaSuccess &&
                    probe_graph) {
                    CUgraphExec probe_exec = nullptr;
                    CUgraphNode error_node = nullptr;
                    char log_buffer[1024] = {};
                    pr = api.cuGraphInstantiate(&probe_exec, probe_graph,
                                                &error_node, log_buffer,
                                                sizeof(log_buffer));
                    api.cuGraphDestroy(probe_graph);
                    if (pr == kCudaSuccess && probe_exec) {
                        pr = api.cuGraphLaunch(probe_exec, streams[0]);
                        if (pr == kCudaSuccess) {
                            pr = api.cuStreamSynchronize(streams[0]);
                        }
                        api.cuGraphExecDestroy(probe_exec);
                        graphs_enabled = pr == kCudaSuccess;
                    }
                } else if (probe_graph) {
                    api.cuGraphDestroy(probe_graph);
                }
            }
        }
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
                          " allocations" +
                          (sm_count > 0
                               ? ", " + std::to_string(sm_count) + " SMs"
                               : std::string()) +
                          (graphs_enabled ? ", graphs" : ", direct launches") +
                          (api.cuLaunchKernelEx ? ", pdl" : "") +
                          (api.tma_encode_probe() ? ", tma=yes" : ", tma=no") +
                          (kernels.cf_vec4 ? ", vec4" : "") + ")";
    return std::unique_ptr<ExecutionBackend>(new NvptxBackend(
        std::move(api), module, vec4_module, kernels, std::move(streams),
        device, use_managed, kind, block_size, graphs_enabled, resident,
        tma_module));
}

// The embedded PTX targets sm_90 (compute capability 9.0). For
// CC 8.x devices the same PTX text is retargeted to sm_80 at load
// time (all instructions used are available there); the host driver
// JIT-compiles either form to the device architecture.
std::string select_ptx_source(const char* text, int device_major) {
    std::string source(text);
    if (device_major == 8) {
        const std::string from = ".target sm_90";
        const std::size_t at = source.find(from);
        if (at != std::string::npos) {
            source.replace(at, from.size(), ".target sm_80");
        }
    }
    return source;
}

std::string nvptx_temp_path(const char* tag) {
    static unsigned counter = 0;
    const std::string base =
        (std::filesystem::temp_directory_path() /
         ("sl_nvptx_" + std::string(tag) + "_" +
          std::to_string(counter++) + "_" +
          std::to_string(
              static_cast<unsigned long long>(std::time(nullptr)))))
            .string();
    return base;
}

bool nvptx_load_module(DriverApi& api, const std::string& ptx_source,
                       int major, int minor, CUmodule* out,
                       std::string& why) {
    std::string cubin_note;
    const char* ptxas_env = std::getenv("SL_PTXAS");
    if (ptxas_env && ptxas_env[0] != '\0' && api.cuModuleLoadData) {
        const std::string arch =
            "sm_" + std::to_string(major) + std::to_string(minor);
        std::string src = ptx_source;
        const std::size_t at = src.find(".target sm_");
        if (at == std::string::npos) {
            cubin_note = "no .target directive to retarget";
        } else {
            const std::size_t end =
                src.find_first_of(" \t\r\n", at + 10);
            src.replace(at + 8, end == std::string::npos
                                      ? std::string::npos
                                      : end - (at + 8),
                        arch);
            if (major >= 10) {
                // PTX ISA 8.0 does not support sm_100+ targets;
                // bump the .version directive (never downgrade).
                const std::string vtag = ".version ";
                const std::size_t vat = src.find(vtag);
                if (vat != std::string::npos) {
                    const std::size_t vstart = vat + vtag.size();
                    const std::size_t vend =
                        src.find_first_of(" \t\r\n", vstart);
                    const std::string cur =
                        src.substr(vstart, vend == std::string::npos
                                               ? std::string::npos
                                               : vend - vstart);
                    if (std::atof(cur.c_str()) < 8.8) {
                        src.replace(vstart, cur.size(), "8.8");
                    }
                }
            }
            const std::string ptx_path = nvptx_temp_path("in") + ".ptx";
            const std::string cub_path = nvptx_temp_path("out") + ".cubin";
            const std::string log_path = nvptx_temp_path("log") + ".txt";
            bool wrote = false;
            {
                std::ofstream out_file(ptx_path);
                out_file << src;
                wrote = out_file.good();
            }
            int rc = -1;
            if (wrote) {
                const std::string cmd = "'" + std::string(ptxas_env) +
                                        "' -arch=" + arch + " '" +
                                        ptx_path + "' -o '" + cub_path +
                                        "' 2>'" + log_path + "'";
                rc = std::system(cmd.c_str());
            }
            std::string log;
            {
                std::ifstream in_file(log_path);
                std::ostringstream ss;
                ss << in_file.rdbuf();
                log = ss.str();
            }
            std::string cubin_bytes;
            bool have_cubin = false;
            if (rc == 0 && wrote) {
                std::ifstream in_file(cub_path, std::ios::binary);
                std::ostringstream ss;
                ss << in_file.rdbuf();
                cubin_bytes = ss.str();
                have_cubin = !cubin_bytes.empty();
            }
            std::error_code ec;
            std::filesystem::remove(ptx_path, ec);
            std::filesystem::remove(cub_path, ec);
            std::filesystem::remove(log_path, ec);
            if (have_cubin) {
                const CUresult r =
                    api.cuModuleLoadData(out, cubin_bytes.c_str());
                if (r == kCudaSuccess) {
                    if (std::getenv("SL_NVPTX_DEBUG")) {
                        std::fprintf(stderr,
                                     "[nvptx] module loaded from cubin "
                                     "(ptxas -> %s, %zu bytes)\n",
                                     arch.c_str(), cubin_bytes.size());
                    }
                    why.clear();
                    return true;
                }
                cubin_note = "cuModuleLoadData failed: " +
                             api.error_string(r);
            } else {
                cubin_note = "ptxas failed rc=" + std::to_string(rc) +
                             (log.empty() ? "" : ": " + log);
            }
            if (std::getenv("SL_NVPTX_DEBUG")) {
                std::fprintf(stderr,
                             "[nvptx] cubin attempt failed (%s); "
                             "falling back to PTX JIT\n",
                             cubin_note.c_str());
            }
        }
    }
    char log_buffer[8192] = {};
    unsigned int log_bytes = sizeof(log_buffer);
    int options[] = {kCuJitErrorLogBuffer, kCuJitErrorLogBufferSizeBytes};
    void* values[] = {log_buffer, &log_bytes};
    const CUresult r =
        api.cuModuleLoadDataEx(out, ptx_source.c_str(), 2, options, values);
    if (r != kCudaSuccess) {
        why = "NVPTX module load (JIT) failed: " + api.error_string(r);
        if (log_buffer[0] != '\0') {
            why += ": ";
            why += log_buffer;
        }
        if (!cubin_note.empty()) {
            why += " [cubin attempt: " + cubin_note + "]";
        }
        return false;
    }
    why.clear();
    return true;
}

}  // namespace

std::unique_ptr<ExecutionBackend> make_nvptx_backend(std::string& why) {
    return make_nvptx_backend_of_kind(NvptxBackend::ComponentKind::CpuClass,
                                      1, why);
}

// Resident mode: repeated submits with identical host buffers
// skip the host-to-device copy-ins (index/output/delta/
// predicate). Contract (mirrors the Metal resident backend):
// the caller must not modify those buffers between submits on
// the same backend instance; use a fresh backend or different
// buffers otherwise. Direct CF/atomic path only (staged path
// always copies). Copy-back on completion is unaffected.
std::unique_ptr<ExecutionBackend> make_nvptx_resident_backend(
    std::string& why) {
    return make_nvptx_backend_of_kind(NvptxBackend::ComponentKind::CpuClass,
                                      1, why, true);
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

// Reproducible FP indirect update (mirrors
// run_metal_fp_reproducible in metal_backend.mm): partials are
// gathered into (destination, iteration) order and reduced by
// fixed-shape pairwise tree rounds on device, so the association --
// and every rounded result -- depends only on segment lengths.
// FP resident cache (Plan P): module + functions + grow-only
// allocations reused across submits on one backend instance.
// All copy-ins still happen per submit (sound under arbitrary
// host mutation); only JIT load and alloc/free churn is cached.
struct FpDeviceCache {
    DriverApi api;
    bool api_loaded = false;
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUfunction seg = nullptr, partial = nullptr, gather = nullptr,
               tree = nullptr, finish = nullptr;
    bool ok = false;
    bool use_managed = true;
    bool probed = false;
    CUdeviceptr bufs[20] = {};
    std::size_t caps[20] = {};
    void release_all() {
        if (api.cuMemFree) {
            for (CUdeviceptr p : bufs) {
                if (p) api.cuMemFree(p);
            }
        }
        for (auto& p : bufs) p = 0;
        for (auto& c : caps) c = 0;
        if (api.cuModuleUnload && module) api.cuModuleUnload(module);
        module = nullptr;
        seg = partial = gather = tree = finish = nullptr;
        if (api.cuDevicePrimaryCtxRelease && context) {
            api.cuDevicePrimaryCtxRelease(device);
        }
        context = nullptr;
        if (api_loaded) api.close();
        api_loaded = false;
        ok = probed = false;
    }
};

inline CUdeviceptr fp_cache_buffer(FpDeviceCache& cache, int slot,
                                   std::size_t bytes, CUresult& r) {
    CUdeviceptr& ptr = cache.bufs[slot];
    std::size_t& cap = cache.caps[slot];
    if (ptr && cap >= bytes) {
        r = kCudaSuccess;
        return ptr;
    }
    if (ptr && cache.api.cuMemFree) cache.api.cuMemFree(ptr);
    ptr = 0;
    cap = 0;
    if (cache.use_managed) {
        void* managed = nullptr;
        r = cache.api.cuMemAllocManaged(&managed, bytes, kCuMemAttachGlobal,
                                        0, nullptr);
        ptr = reinterpret_cast<CUdeviceptr>(managed);
    } else {
        r = cache.api.cuMemAlloc(&ptr, bytes);
    }
    if (r == kCudaSuccess) cap = bytes;
    return ptr;
}

bool run_nvptx_fp_reproducible(const int* index_data,
                               std::size_t index_count,
                               float* output_data, std::size_t output_size,
                               int work_scale, std::string& why,
                               FpDeviceCache* cache) {
    // Span-native, in place: reads the touched output slice from
    // output_data and writes updated values back to the same
    // buffer (no host-side temp copies).
    if (!output_data || output_size == 0) {
        why = "FP reproducible run has an empty output buffer";
        return false;
    }
    if (index_count == 0) {
        why.clear();
        return true;
    }
    if (index_count > 0xffffffffULL) {
        why = "FP reproducible run exceeds the 32-bit dispatch limit";
        return false;
    }
    long long dest_min = static_cast<long long>(output_size);
    long long dest_max = -1;
    for (std::size_t i = 0; i < index_count; ++i) {
        const int dest = index_data[i];
        if (dest < 0 ||
            dest >= static_cast<long long>(output_size)) {
            why = "FP reproducible destination outside the output";
            return false;
        }
        dest_min = std::min(dest_min, static_cast<long long>(dest));
        dest_max = std::max(dest_max, static_cast<long long>(dest));
    }
    const long long span = dest_max - dest_min + 1;

    // Canonical order: sort (destination, iteration) pairs so each
    // destination's slice is summed in iteration order.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> pairs;
    pairs.reserve(index_count);
    for (std::size_t i = 0; i < index_count; ++i) {
        pairs.emplace_back(
            static_cast<std::uint64_t>(index_data[i] - dest_min),
            static_cast<std::uint32_t>(i));
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> order;
    std::vector<std::uint32_t> seg_starts;
    std::vector<std::uint32_t> seg_of;
    std::vector<std::uint32_t> pos_in_seg;
    std::vector<std::uint32_t> seg_lens;
    order.reserve(pairs.size());
    seg_of.reserve(pairs.size());
    pos_in_seg.reserve(pairs.size());
    for (const auto& [dest, iter] : pairs) {
        if (keys.empty() || keys.back() != dest) {
            keys.push_back(dest);
            seg_starts.push_back(static_cast<std::uint32_t>(order.size()));
            seg_lens.push_back(0);
        }
        seg_of.push_back(static_cast<std::uint32_t>(keys.size() - 1));
        pos_in_seg.push_back(seg_lens.back());
        ++seg_lens.back();
        order.push_back(iter);
    }
    seg_starts.push_back(static_cast<std::uint32_t>(order.size()));
    std::uint32_t max_segment = 0;
    for (std::uint32_t len : seg_lens) {
        max_segment = std::max(max_segment, len);
    }

    DriverApi local_api;
    if (cache) {
        if (!cache->api_loaded) {
            if (!cache->api.load_all(why)) {
                why = "NVPTX backend unavailable: " + why;
                return false;
            }
            cache->api_loaded = true;
        }
    } else if (!local_api.load_all(why)) {
        why = "NVPTX backend unavailable: " + why;
        return false;
    }
    DriverApi& api = cache ? cache->api : local_api;
    CUmodule module = nullptr;
    CUstream stream = nullptr;
    CUdevice device = 0;
    std::vector<CUdeviceptr> allocs;
    auto cleanup = [&]() {
        if (api.cuStreamDestroy && stream) api.cuStreamDestroy(stream);
        stream = nullptr;
        if (cache) return;  // cached module/allocs/context persist
        if (api.cuMemFree) {
            for (CUdeviceptr ptr : allocs) {
                if (ptr) api.cuMemFree(ptr);
            }
        }
        allocs.clear();
        if (api.cuModuleUnload && module) api.cuModuleUnload(module);
        module = nullptr;
        if (api.cuDevicePrimaryCtxRelease) {
            api.cuDevicePrimaryCtxRelease(device);
        }
        api.close();
    };
    auto fail = [&](const std::string& text) {
        why = text;
        cleanup();
        return false;
    };

    CUresult r = api.cuInit(0);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP cuInit failed: " + api.error_string(r));
    }
    int device_count = 0;
    r = api.cuDeviceGetCount(&device_count);
    if (r != kCudaSuccess || device_count < 1) {
        return fail("NVPTX FP: no CUDA device visible");
    }
    r = api.cuDeviceGet(&device, 0);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP cuDeviceGet failed: " + api.error_string(r));
    }
    int major = 0, minor = 0;
    api.cuDeviceComputeCapability(&major, &minor, device);
    if (major < 8) {
        return fail("NVPTX FP requires compute capability >= 8.0 "
                    "(device is " +
                    std::to_string(major) + "." + std::to_string(minor) +
                    ")");
    }
    CUcontext context = nullptr;
    if (cache && cache->context) {
        context = cache->context;
        device = cache->device;
    } else {
        r = api.cuDevicePrimaryCtxRetain(&context, device);
        if (r != kCudaSuccess) {
            return fail("NVPTX FP context retain failed: " +
                        api.error_string(r));
        }
        if (cache) {
            cache->context = context;
            cache->device = device;
        }
    }
    r = api.cuCtxSetCurrent(context);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP context set failed: " + api.error_string(r));
    }

    CUfunction fp_partial = nullptr, fp_gather = nullptr, fp_tree = nullptr,
               fp_finish = nullptr;
    if (cache && cache->ok) {
        module = cache->module;
        fp_partial = cache->partial;
        fp_gather = cache->gather;
        fp_tree = cache->tree;
        fp_finish = cache->finish;
    } else {
        const std::string ptx_source =
            select_ptx_source(kNvptxFpKernelSource, major);
        {
            std::string load_why;
            if (!nvptx_load_module(api, ptx_source, major, minor, &module,
                                   load_why)) {
                return fail(load_why);
            }
        }
        const struct {
            const char* name;
            CUfunction* slot;
        } fp_table[] = {{"sl_fp_partial", &fp_partial},
                        {"sl_fp_gather", &fp_gather},
                        {"sl_fp_tree_round", &fp_tree},
                        {"sl_fp_segment_finish", &fp_finish}};
        for (const auto& entry : fp_table) {
            r = api.cuModuleGetFunction(entry.slot, module, entry.name);
            if (r != kCudaSuccess) {
                return fail(std::string("NVPTX FP kernel lookup failed for ") +
                            entry.name + ": " + api.error_string(r));
            }
        }
        if (cache) {
            cache->module = module;
            cache->partial = fp_partial;
            cache->gather = fp_gather;
            cache->tree = fp_tree;
            cache->finish = fp_finish;
            cache->ok = true;
        }
    }
    r = api.cuStreamCreate(&stream, kCuStreamNonBlocking);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP stream creation failed: " +
                    api.error_string(r));
    }

    bool use_managed = true;
    if (cache && cache->probed) {
        use_managed = cache->use_managed;
    } else {
        CUdeviceptr probe_ptr = 0;
        if (api.cuMemAlloc(&probe_ptr, 8) == kCudaSuccess) {
            use_managed = false;
            if (api.cuMemFree) api.cuMemFree(probe_ptr);
        }
        if (cache) {
            cache->use_managed = use_managed;
            cache->probed = true;
        }
    }
    int cache_slot = 0;
    auto alloc = [&](std::size_t bytes, CUdeviceptr& ptr) {
        if (cache) {
            ptr = fp_cache_buffer(*cache, cache_slot++, bytes, r);
            return r;
        }
        if (use_managed) {
            void* managed = nullptr;
            r = api.cuMemAllocManaged(&managed, bytes, kCuMemAttachGlobal, 0,
                                      nullptr);
            ptr = reinterpret_cast<CUdeviceptr>(managed);
        } else {
            r = api.cuMemAlloc(&ptr, bytes);
        }
        if (r == kCudaSuccess) allocs.push_back(ptr);
        return r;
    };
    auto copy_in = [&](CUdeviceptr dst, const void* src, std::size_t bytes) {
        if (use_managed) {
            std::memcpy(reinterpret_cast<void*>(dst), src, bytes);
            return kCudaSuccess;
        }
        return api.cuMemcpyHtoDAsync(dst, src, bytes, stream);
    };
    auto launch = [&](CUfunction kernel, long long items, void** args) {
        const unsigned int grid =
            static_cast<unsigned int>((items + 255) / 256);
        return api.cuLaunchKernel(kernel, grid, 1, 1, 256, 1, 1, 0, stream,
                                  args, nullptr);
    };

    const std::size_t count = index_count;
    CUdeviceptr d_partials = 0, d_order = 0, d_keys = 0, d_starts = 0,
                d_output = 0, d_sorted_a = 0, d_sorted_b = 0, d_seg_of = 0,
                d_pos = 0, d_lens = 0;
    const struct {
        std::size_t bytes;
        CUdeviceptr* slot;
    } alloc_table[] = {
        {count * sizeof(float), &d_partials},
        {count * sizeof(std::uint32_t), &d_order},
        {keys.size() * sizeof(std::uint64_t), &d_keys},
        {seg_starts.size() * sizeof(std::uint32_t), &d_starts},
        {static_cast<std::size_t>(span) * sizeof(float), &d_output},
        {count * sizeof(float), &d_sorted_a},
        {count * sizeof(float), &d_sorted_b},
        {count * sizeof(std::uint32_t), &d_seg_of},
        {count * sizeof(std::uint32_t), &d_pos},
        {keys.size() * sizeof(std::uint32_t), &d_lens},
    };
    for (const auto& entry : alloc_table) {
        r = alloc(entry.bytes, *entry.slot);
        if (r != kCudaSuccess) {
            return fail("NVPTX FP buffer allocation failed: " +
                        api.error_string(r));
        }
    }

    r = copy_in(d_order, order.data(), order.size() * sizeof(std::uint32_t));
    if (r == kCudaSuccess) {
        r = copy_in(d_keys, keys.data(), keys.size() * sizeof(std::uint64_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_starts, seg_starts.data(),
                    seg_starts.size() * sizeof(std::uint32_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_seg_of, seg_of.data(),
                    seg_of.size() * sizeof(std::uint32_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_pos, pos_in_seg.data(),
                    pos_in_seg.size() * sizeof(std::uint32_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_lens, seg_lens.data(),
                    seg_lens.size() * sizeof(std::uint32_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_output, output_data + dest_min,
                    static_cast<std::size_t>(span) * sizeof(float));
    }
    if (r != kCudaSuccess) {
        return fail("NVPTX FP copy-in failed: " + api.error_string(r));
    }

    std::uint32_t gpu_work_scale =
        static_cast<std::uint32_t>(std::max(0, work_scale));
    std::uint32_t gpu_count = static_cast<std::uint32_t>(count);
    std::uint32_t gpu_segments = static_cast<std::uint32_t>(keys.size());
    {
        void* args[] = {&d_partials, &gpu_work_scale, &gpu_count};
        r = launch(fp_partial, static_cast<long long>(count), args);
    }
    if (r == kCudaSuccess) {
        void* args[] = {&d_order, &d_partials, &d_sorted_a, &gpu_count};
        r = launch(fp_gather, static_cast<long long>(count), args);
    }
    CUdeviceptr current = d_sorted_a;
    CUdeviceptr next_buffer = d_sorted_b;
    for (std::uint32_t offset = 1;
         r == kCudaSuccess && offset < max_segment; offset <<= 1) {
        std::uint32_t gpu_offset = offset;
        void* args[] = {&current,    &next_buffer, &d_seg_of, &d_pos,
                        &d_lens,     &gpu_offset,  &gpu_count};
        r = launch(fp_tree, static_cast<long long>(count), args);
        std::swap(current, next_buffer);
    }
    if (r == kCudaSuccess) {
        void* args[] = {&d_keys, &current, &d_starts, &d_output,
                        &gpu_segments};
        r = launch(fp_finish, static_cast<long long>(keys.size()), args);
    }
    if (r != kCudaSuccess) {
        return fail("NVPTX FP kernel launch failed: " +
                    api.error_string(r));
    }
    r = api.cuStreamSynchronize(stream);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP stream did not complete: " +
                    api.error_string(r));
    }

    if (use_managed) {
        std::memcpy(output_data + dest_min,
                    reinterpret_cast<const void*>(d_output),
                    static_cast<std::size_t>(span) * sizeof(float));
    } else {
        r = api.cuMemcpyDtoH(output_data + dest_min, d_output,
                              static_cast<std::size_t>(span) * sizeof(float));
        if (r != kCudaSuccess) {
            return fail("NVPTX FP copy-out failed: " + api.error_string(r));
        }
    }
    cleanup();
    why.clear();
    return true;
}


// Certified segment-plan execution on NVPTX (Plan D counterpart):
// one thread per segment runs the plan mode with the same
// association as the CPU kernels, so results are bitwise equal
// where the mode is implemented here (all modes are).
bool run_nvptx_fp_plan(const std::vector<float>* deltas, long long begin,
                       long long end, int work_scale,
                       const FpSegmentPlan& plan, float* output_data,
                       std::size_t output_size, std::string& why,
                       FpDeviceCache* cache = nullptr) {
    // Span-native, in place (see run_nvptx_fp_reproducible).
    if (!output_data || output_size == 0) {
        why = "NVPTX FP plan run has an empty output buffer";
        return false;
    }
    if (plan.seg_starts.size() != plan.seg_dest.size() + 1 ||
        plan.seg_mode.size() != plan.seg_dest.size()) {
        why = "malformed FP segment plan";
        return false;
    }
    if (plan.seg_dest.empty()) {
        why.clear();
        return true;
    }
    if (deltas && (begin < 0 || end < begin ||
                   static_cast<std::size_t>(end) > deltas->size())) {
        why = "NVPTX FP plan delta range out of bounds";
        return false;
    }
    long long dest_min = static_cast<long long>(output_size);
    long long dest_max = -1;
    for (int d : plan.seg_dest) {
        if (d < 0 || d >= static_cast<long long>(output_size)) {
            why = "NVPTX FP plan destination outside the output";
            return false;
        }
        dest_min = std::min(dest_min, static_cast<long long>(d));
        dest_max = std::max(dest_max, static_cast<long long>(d));
    }
    const long long span = dest_max - dest_min + 1;

    DriverApi local_api;
    if (cache) {
        if (!cache->api_loaded) {
            if (!cache->api.load_all(why)) {
                why = "NVPTX backend unavailable: " + why;
                return false;
            }
            cache->api_loaded = true;
        }
    } else if (!local_api.load_all(why)) {
        why = "NVPTX backend unavailable: " + why;
        return false;
    }
    DriverApi& api = cache ? cache->api : local_api;
    CUmodule module = nullptr;
    CUstream stream = nullptr;
    CUdevice device = 0;
    std::vector<CUdeviceptr> allocs;
    auto cleanup = [&]() {
        if (api.cuStreamDestroy && stream) api.cuStreamDestroy(stream);
        stream = nullptr;
        if (cache) return;  // cached module/allocs/context persist
        if (api.cuMemFree) {
            for (CUdeviceptr ptr : allocs) {
                if (ptr) api.cuMemFree(ptr);
            }
        }
        allocs.clear();
        if (api.cuModuleUnload && module) api.cuModuleUnload(module);
        module = nullptr;
        if (api.cuDevicePrimaryCtxRelease) {
            api.cuDevicePrimaryCtxRelease(device);
        }
        api.close();
    };
    auto fail = [&](const std::string& text) {
        why = text;
        cleanup();
        return false;
    };

    CUresult r = api.cuInit(0);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP cuInit failed: " + api.error_string(r));
    }
    int device_count = 0;
    r = api.cuDeviceGetCount(&device_count);
    if (r != kCudaSuccess || device_count < 1) {
        return fail("NVPTX FP: no CUDA device visible");
    }
    r = api.cuDeviceGet(&device, 0);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP cuDeviceGet failed: " + api.error_string(r));
    }
    int major = 0, minor = 0;
    api.cuDeviceComputeCapability(&major, &minor, device);
    if (major < 8) {
        return fail("NVPTX FP requires compute capability >= 8.0 "
                    "(device is " +
                    std::to_string(major) + "." + std::to_string(minor) +
                    ")");
    }
    CUcontext context = nullptr;
    if (cache && cache->context) {
        context = cache->context;
        device = cache->device;
    } else {
        r = api.cuDevicePrimaryCtxRetain(&context, device);
        if (r != kCudaSuccess) {
            return fail("NVPTX FP context retain failed: " +
                        api.error_string(r));
        }
        if (cache) {
            cache->context = context;
            cache->device = device;
        }
    }
    r = api.cuCtxSetCurrent(context);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP context set failed: " + api.error_string(r));
    }

    CUfunction fp_seg = nullptr;
    if (cache && cache->ok) {
        module = cache->module;
        fp_seg = cache->seg;
    } else {
        const std::string ptx_source =
            select_ptx_source(kNvptxFpKernelSource, major);
        {
            std::string load_why;
            if (!nvptx_load_module(api, ptx_source, major, minor, &module,
                                   load_why)) {
                return fail(load_why);
            }
        }
        r = api.cuModuleGetFunction(&fp_seg, module, "sl_fp_seg_plan");
        if (r != kCudaSuccess) {
            return fail("NVPTX FP plan kernel lookup failed: " +
                        api.error_string(r));
        }
        if (cache) {
            cache->module = module;
            cache->seg = fp_seg;
            cache->ok = true;
        }
    }
    r = api.cuStreamCreate(&stream, kCuStreamNonBlocking);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP stream creation failed: " +
                    api.error_string(r));
    }

    bool use_managed = true;
    if (cache && cache->probed) {
        use_managed = cache->use_managed;
    } else {
        CUdeviceptr probe_ptr = 0;
        if (api.cuMemAlloc(&probe_ptr, 8) == kCudaSuccess) {
            use_managed = false;
            if (api.cuMemFree) api.cuMemFree(probe_ptr);
        }
        if (cache) {
            cache->use_managed = use_managed;
            cache->probed = true;
        }
    }
    int cache_slot = 0;
    auto alloc = [&](std::size_t bytes, CUdeviceptr& ptr) {
        if (cache) {
            ptr = fp_cache_buffer(*cache, cache_slot++, bytes, r);
            return r;
        }
        if (use_managed) {
            void* managed = nullptr;
            r = api.cuMemAllocManaged(&managed, bytes, kCuMemAttachGlobal, 0,
                                      nullptr);
            ptr = reinterpret_cast<CUdeviceptr>(managed);
        } else {
            r = api.cuMemAlloc(&ptr, bytes);
        }
        if (r == kCudaSuccess) allocs.push_back(ptr);
        return r;
    };
    auto copy_in = [&](CUdeviceptr dst, const void* src, std::size_t bytes) {
        if (use_managed) {
            std::memcpy(reinterpret_cast<void*>(dst), src, bytes);
            return kCudaSuccess;
        }
        return api.cuMemcpyHtoDAsync(dst, src, bytes, stream);
    };
    auto launch = [&](CUfunction kernel, long long items, void** args) {
        const unsigned int grid =
            static_cast<unsigned int>((items + 255) / 256);
        return api.cuLaunchKernel(kernel, grid, 1, 1, 256, 1, 1, 0, stream,
                                  args, nullptr);
    };
    cache_slot = 10;
    std::vector<std::uint32_t> modes;
    modes.reserve(plan.seg_mode.size());
    for (FpMode mode : plan.seg_mode) {
        modes.push_back(static_cast<std::uint32_t>(mode));
    }
    const std::size_t delta_count =
        deltas ? static_cast<std::size_t>(end - begin) : 0;
    CUdeviceptr d_deltas = 0, d_order = 0, d_starts = 0, d_modes = 0,
                d_dests = 0, d_output = 0, d_scratch = 0;
    const struct {
        std::size_t bytes;
        CUdeviceptr* slot;
    } alloc_table[] = {
        {(delta_count ? delta_count : 1) * sizeof(float), &d_deltas},
        {plan.order.size() * sizeof(std::uint32_t), &d_order},
        {plan.seg_starts.size() * sizeof(std::uint32_t), &d_starts},
        {modes.size() * sizeof(std::uint32_t), &d_modes},
        {plan.seg_dest.size() * sizeof(int), &d_dests},
        {static_cast<std::size_t>(span) * sizeof(float), &d_output},
        {(plan.order.size() ? plan.order.size() : 1) * sizeof(float),
         &d_scratch},
    };
    for (const auto& entry : alloc_table) {
        r = alloc(entry.bytes, *entry.slot);
        if (r != kCudaSuccess) {
            return fail("NVPTX FP plan buffer allocation failed: " +
                        api.error_string(r));
        }
    }
    if (r == kCudaSuccess && deltas && delta_count) {
        r = copy_in(d_deltas, deltas->data() + begin,
                    delta_count * sizeof(float));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_order, plan.order.data(),
                    plan.order.size() * sizeof(std::uint32_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_starts, plan.seg_starts.data(),
                    plan.seg_starts.size() * sizeof(std::uint32_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_modes, modes.data(),
                    modes.size() * sizeof(std::uint32_t));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_dests, plan.seg_dest.data(),
                    plan.seg_dest.size() * sizeof(int));
    }
    if (r == kCudaSuccess) {
        r = copy_in(d_output, output_data + dest_min,
                    static_cast<std::size_t>(span) * sizeof(float));
    }
    if (r != kCudaSuccess) {
        return fail("NVPTX FP plan copy-in failed: " + api.error_string(r));
    }
    std::uint32_t gpu_work_scale =
        static_cast<std::uint32_t>(std::max(0, work_scale));
    std::uint32_t gpu_segs =
        static_cast<std::uint32_t>(plan.seg_dest.size());
    std::uint64_t gpu_begin = static_cast<std::uint64_t>(begin);
    std::uint32_t gpu_use_deltas = deltas ? 1u : 0u;
    std::uint32_t gpu_dest_offset = static_cast<std::uint32_t>(dest_min);
    {
        void* args[] = {&d_deltas,  &d_order,    &d_starts, &d_modes,
                        &d_dests,   &d_output,   &d_scratch, &gpu_segs,
                        &gpu_begin, &gpu_work_scale, &gpu_use_deltas,
                        &gpu_dest_offset};
        r = launch(fp_seg, static_cast<long long>(gpu_segs), args);
    }
    if (r != kCudaSuccess) {
        return fail("NVPTX FP plan kernel launch failed: " +
                    api.error_string(r));
    }
    r = api.cuStreamSynchronize(stream);
    if (r != kCudaSuccess) {
        return fail("NVPTX FP plan stream did not complete: " +
                    api.error_string(r));
    }
    if (use_managed) {
        std::memcpy(output_data + dest_min,
                    reinterpret_cast<const void*>(d_output),
                    static_cast<std::size_t>(span) * sizeof(float));
    } else {
        r = api.cuMemcpyDtoH(output_data + dest_min, d_output,
                             static_cast<std::size_t>(span) * sizeof(float));
        if (r != kCudaSuccess) {
            return fail("NVPTX FP plan copy-out failed: " +
                        api.error_string(r));
        }
    }
    cleanup();
    why.clear();
    return true;
}

// TMA tile-copy probe kernel (sm_90a): 16 blocks copy a
// 4x1024 UINT64 tensor in 256-element (2 KiB) tiles through
// shared memory with an mbarrier-tracked cp.async.bulk.tensor
// load and a bulk-group TMA store. Proves the shared-memory
// TMA data path end to end (encode -> param -> async bulk
// copy); production staged requests are flat spans, so wiring
// this into the staged backend needs a shape-bearing request
// (see HANDOFF).
const char kNvptxTmaKernelSource[] = R"PTX(
.version 8.8
.target sm_90a
.address_size 64
.visible .entry sl_tma_tile_copy(
    .param .u64 tma_src_g,
    .param .u64 tma_dst_g)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<16>;
    .reg .pred %p<8>;
    .shared .align 8 .b64 mbar;
    .shared .align 256 .b64 smem[256];

    ld.param.u64 %rd1, [tma_src_g];
    ld.param.u64 %rd2, [tma_dst_g];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, smem;
    mov.u32 %r4, mbar;
    mov.u32 %r6, 2048;
    div.u32 %r5, %r2, 4;
    rem.u32 %r7, %r2, 4;
    mul.lo.u32 %r8, %r7, 256;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 mbarrier.init.shared::cta.b64 [%r4], 1;
    @%p1 fence.mbarrier_init.release.cluster;
    bar.sync 0;
    @%p1 mbarrier.arrive.expect_tx.shared::cta.b64 %rd3, [%r4], %r6;
    @%p1 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r8, %r5}], [%r4];
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r4], 0;
    @!%p2 bra WAIT;
    fence.proxy.async.shared::cta;
    @%p1 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd2, {%r8, %r5}], [%r3];
    @%p1 cp.async.bulk.commit_group;
    @%p1 cp.async.bulk.wait_group.read 0;
    ret;
}
)PTX";




bool nvptx_tma_tile_copy_probe(std::string& why) {
    DriverApi api;
    if (!api.load_all(why)) {
        why = "NVPTX TMA unavailable: " + why;
        return false;
    }
    struct Guard {
        DriverApi api;
        CUmodule module = nullptr;
        CUstream stream = nullptr;
        CUdevice device = 0;
        std::vector<CUdeviceptr> allocs;
        ~Guard() {
            if (api.cuMemFree) {
                for (CUdeviceptr p : allocs) {
                    if (p) api.cuMemFree(p);
                }
            }
            if (api.cuStreamDestroy && stream) api.cuStreamDestroy(stream);
            if (api.cuModuleUnload && module) api.cuModuleUnload(module);
            if (api.cuDevicePrimaryCtxRelease) {
                api.cuDevicePrimaryCtxRelease(device);
            }
            api.close();
        }
    } guard;
    guard.api = api;
    DriverApi& api_ref = guard.api;
    CUresult r = api_ref.cuInit(0);
    if (r != kCudaSuccess) {
        why = "NVPTX TMA unavailable: cuInit failed: " +
              api_ref.error_string(r);
        return false;
    }
    int count = 0;
    r = api_ref.cuDeviceGetCount(&count);
    if (r != kCudaSuccess || count < 1) {
        why = "NVPTX TMA unavailable: no CUDA device visible";
        return false;
    }
    r = api_ref.cuDeviceGet(&guard.device, 0);
    if (r != kCudaSuccess) {
        why = "NVPTX TMA unavailable: cuDeviceGet failed: " +
              api_ref.error_string(r);
        return false;
    }
    int major = 0, minor = 0;
    api_ref.cuDeviceComputeCapability(&major, &minor, guard.device);
    if (major < 9) {
        why = "NVPTX TMA unavailable: requires compute capability "
              ">= 9.0 (device is " +
              std::to_string(major) + "." + std::to_string(minor) + ")";
        return false;
    }
    CUcontext context = nullptr;
    r = api_ref.cuDevicePrimaryCtxRetain(&context, guard.device);
    if (r != kCudaSuccess) {
        why = "NVPTX TMA unavailable: context retain failed: " +
              api_ref.error_string(r);
        return false;
    }
    r = api_ref.cuCtxSetCurrent(context);
    if (r != kCudaSuccess) {
        why = "NVPTX TMA unavailable: context set failed: " +
              api_ref.error_string(r);
        return false;
    }
    if (!api_ref.has_tma_api()) {
        why = "NVPTX TMA unavailable: cuTensorMapEncodeTiled missing";
        return false;
    }
    bool use_managed = true;
    CUdeviceptr probe_ptr = 0;
    if (api_ref.cuMemAlloc(&probe_ptr, 8) == kCudaSuccess) {
        use_managed = false;
        if (api_ref.cuMemFree) api_ref.cuMemFree(probe_ptr);
    }
    auto alloc = [&](std::size_t bytes, CUdeviceptr& ptr) {
        if (use_managed) {
            void* managed = nullptr;
            r = api_ref.cuMemAllocManaged(&managed, bytes,
                                          kCuMemAttachGlobal, 0, nullptr);
            ptr = reinterpret_cast<CUdeviceptr>(managed);
        } else {
            r = api_ref.cuMemAlloc(&ptr, bytes);
        }
        if (r == kCudaSuccess) guard.allocs.push_back(ptr);
        return r;
    };
    constexpr std::size_t kElems = 4096;
    const std::uint64_t dims[2] = {1024, 4};
    const std::uint64_t strides[1] = {1024 * sizeof(std::uint64_t)};
    const std::uint32_t box[2] = {256, 1};
    const std::uint32_t estrides[2] = {1, 1};
    CUdeviceptr d_src = 0, d_dst = 0;
    if (alloc(kElems * sizeof(std::uint64_t), d_src) != kCudaSuccess ||
        alloc(kElems * sizeof(std::uint64_t), d_dst) != kCudaSuccess) {
        why = "NVPTX TMA probe buffer allocation failed: " +
              api_ref.error_string(r);
        return false;
    }
    alignas(64) unsigned char tm_src[128] = {};
    alignas(64) unsigned char tm_dst[128] = {};
    {
        const CUresult enc_src = api_ref.cuTensorMapEncodeTiled(
            tm_src, 4, 2, reinterpret_cast<void*>(d_src), dims, strides,
            box, estrides, 0, 0, 0, 0);
        const CUresult enc_dst = api_ref.cuTensorMapEncodeTiled(
            tm_dst, 4, 2, reinterpret_cast<void*>(d_dst), dims, strides,
            box, estrides, 0, 0, 0, 0);
        if (enc_src != kCudaSuccess || enc_dst != kCudaSuccess) {
            why = "NVPTX TMA unavailable: tensormap encode failed (src=" +
                  std::to_string(enc_src) + " dst=" +
                  std::to_string(enc_dst) + " addr=" +
                  std::to_string(d_src) + ")";
            return false;
        }
    }
    // Stage the tensormaps in device memory (64B-aligned
    // allocations) and pass their addresses as kernel params.
    CUdeviceptr d_tm_src = 0, d_tm_dst = 0;
    if (alloc(128, d_tm_src) != kCudaSuccess ||
        alloc(128, d_tm_dst) != kCudaSuccess) {
        why = "NVPTX TMA probe tensormap allocation failed: " +
              api_ref.error_string(r);
        return false;
    }
    if (use_managed) {
        std::memcpy(reinterpret_cast<void*>(d_tm_src), tm_src, 128);
        std::memcpy(reinterpret_cast<void*>(d_tm_dst), tm_dst, 128);
    } else {
        r = api_ref.cuMemcpyHtoDAsync(d_tm_src, tm_src, 128, nullptr);
        if (r != kCudaSuccess) {
            why = "NVPTX TMA probe tensormap copy-in failed: " +
                  api_ref.error_string(r);
            return false;
        }
        r = api_ref.cuMemcpyHtoDAsync(d_tm_dst, tm_dst, 128, nullptr);
        if (r != kCudaSuccess) {
            why = "NVPTX TMA probe tensormap copy-in failed: " +
                  api_ref.error_string(r);
            return false;
        }
    }
    const std::uint64_t tm_src_dev = static_cast<std::uint64_t>(d_tm_src);
    const std::uint64_t tm_dst_dev = static_cast<std::uint64_t>(d_tm_dst);

    // Fill source (managed memory, host-side before launch).
    std::vector<std::uint64_t> expected(kElems);
    for (std::size_t i = 0; i < kElems; ++i) {
        expected[i] = static_cast<std::uint64_t>(i * 3 + 1);
    }
    if (use_managed) {
        std::memcpy(reinterpret_cast<void*>(d_src), expected.data(),
                    kElems * sizeof(std::uint64_t));
        std::memset(reinterpret_cast<void*>(d_dst), 0,
                    kElems * sizeof(std::uint64_t));
    } else {
        r = api_ref.cuMemcpyHtoDAsync(d_src, expected.data(),
                                      kElems * sizeof(std::uint64_t),
                                      nullptr);
        if (r != kCudaSuccess) {
            why = "NVPTX TMA probe copy-in failed: " +
                  api_ref.error_string(r);
            return false;
        }
    }
    {
        // sm_90a PTX cannot JIT to future architectures; on
        // CC >= 10 retarget to the device's 'a' variant.
        std::string tma_ptx = kNvptxTmaKernelSource;
        if (major >= 10) {
            const std::string from = ".target sm_90a";
            const std::size_t at = tma_ptx.find(from);
            if (at != std::string::npos) {
                tma_ptx.replace(at, from.size(),
                                ".target sm_" + std::to_string(major) +
                                    std::to_string(minor) + "a");
            }
        }
        std::string load_why;
        if (!nvptx_load_module(api_ref, tma_ptx, major, minor,
                               &guard.module, load_why)) {
            why = "NVPTX TMA probe module load failed: " + load_why;
            return false;
        }
    }
    CUfunction kernel = nullptr;
    r = api_ref.cuModuleGetFunction(&kernel, guard.module,
                                    "sl_tma_tile_copy");
    if (r != kCudaSuccess) {
        why = "NVPTX TMA probe kernel lookup failed: " +
              api_ref.error_string(r);
        return false;
    }
    r = api_ref.cuStreamCreate(&guard.stream, kCuStreamNonBlocking);
    if (r != kCudaSuccess) {
        why = "NVPTX TMA probe stream creation failed: " +
              api_ref.error_string(r);
        return false;
    }
    void* args[] = {const_cast<std::uint64_t*>(&tm_src_dev),
                    const_cast<std::uint64_t*>(&tm_dst_dev)};
    r = api_ref.cuLaunchKernel(kernel, 16, 1, 1, 128, 1, 1, 0,
                               guard.stream, args, nullptr);
    if (r != kCudaSuccess) {
        why = "NVPTX TMA probe launch failed: " + api_ref.error_string(r);
        return false;
    }
    r = api_ref.cuStreamSynchronize(guard.stream);
    if (r != kCudaSuccess) {
        why = "NVPTX TMA probe stream did not complete: " +
              api_ref.error_string(r);
        return false;
    }
    std::vector<std::uint64_t> got(kElems, 0);
    if (use_managed) {
        std::memcpy(got.data(), reinterpret_cast<const void*>(d_dst),
                    kElems * sizeof(std::uint64_t));
    } else {
        r = api_ref.cuMemcpyDtoH(got.data(), d_dst,
                                 kElems * sizeof(std::uint64_t));
        if (r != kCudaSuccess) {
            why = "NVPTX TMA probe copy-out failed: " +
                  api_ref.error_string(r);
            return false;
        }
    }
    if (got != expected) {
        why = "NVPTX TMA tile copy mismatch (first bad index " +
              std::to_string([&] {
                  for (std::size_t i = 0; i < kElems; ++i) {
                      if (got[i] != expected[i]) return i;
                  }
                  return kElems;
              }()) +
              ")";
        return false;
    }
    why.clear();
    return true;
}

namespace {

// Synchronous FloatExecutionBackend over run_nvptx_fp_reproducible,
// mirroring MetalFpBackend in metal_backend.mm: submit runs the
// reproducible segmented-tree reduction to completion before
// returning Completed, so the leased executor's submit/wait
// protocol needs no async FP path.
class NvptxFpBackend final : public FloatExecutionBackend {
public:
    explicit NvptxFpBackend(bool resident = false) : resident_(resident) {}
    ~NvptxFpBackend() { cache_.release_all(); }
    const Component& component() const override {
        static Component relaxed = [] {
            Component cpu = make_cpu_component();
            cpu.name = "nvptx_fp";
            cpu.numerical_mode = "relaxed";
            cpu.reduction_semantics =
                SemanticRequirements::ReductionSemantics::
                    FloatingPointRelaxed;
            cpu.guaranteed = RequiresBounds | RequiresReductionAddition |
                             RequiresFloatingPointRelaxed;
            return cpu;
        }();
        return relaxed;
    }
    // Plan D capabilities: all certified modes are implemented
    // (sl_fp_seg_plan mirrors the CPU associations exactly; pure
    // add/sub sequences, so no FMA-contraction divergence).
    // fp_bitwise_deterministic is claimed only on the strength of
    // the memcmp tests in nvptx_tests (test_fp_plan_*).
    bool supports_fp64_accum() const override { return true; }
    bool supports_fp_partial4() const override { return true; }
    bool supports_fp_tree() const override { return true; }
    bool fp_bitwise_deterministic() const override { return true; }
    bool submit_fp(const FpExecutionRequest& request, CompletionToken& token,
                   std::string& why) override {
        token = CompletionToken{};
        if (!request.requirements || !request.index || !request.output ||
            request.begin < 0 || request.end < request.begin ||
            request.end > static_cast<long long>(request.index.size)) {
            why = "invalid FP execution request";
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        if (request.plan) {
            // Certified segment-plan execution (Plan D): per-segment
            // mode kernels on GPU, bitwise-equal to the CPU plan
            // execution (tested). Caller deltas are honoured.
            if (!run_nvptx_fp_plan(request.deltas, request.begin,
                                   request.end,
                                   request.requirements->work_scale,
                                   *request.plan, request.output.data,
                                   request.output.size, why,
                                   &cache_)) {
                token.state = ExecutionCompletion::Failed;
                return false;
            }
            token.state = ExecutionCompletion::Completed;
            return true;
        }
        if (!run_nvptx_fp_reproducible(
                request.index.data + static_cast<std::size_t>(request.begin),
                static_cast<std::size_t>(request.end - request.begin),
                request.output.data, request.output.size,
                request.requirements->work_scale, why,
                &cache_)) {
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        token.state = ExecutionCompletion::Completed;
        return true;
    }
    ExecutionCompletion poll_fp(CompletionToken& token,
                                std::string&) override {
        return token.state;
    }
    bool wait_fp(CompletionToken& token, std::string& why) override {
        if (token.state != ExecutionCompletion::Completed) {
            why = "synchronous NVPTX FP request did not complete";
            return false;
        }
        return true;
    }

private:
    bool resident_ = false;
    FpDeviceCache cache_;
};

}  // namespace

std::unique_ptr<FloatExecutionBackend> make_nvptx_fp_backend(
    std::string& why) {
    // Probe full availability (driver load, device CC >= 8.0, PTX JIT)
    // by constructing and discarding a uint64 backend; the FP path
    // re-probes per call inside run_nvptx_fp_reproducible.
    std::unique_ptr<ExecutionBackend> probe = make_nvptx_backend(why);
    if (!probe) return nullptr;
    probe.reset();
    why.clear();
    return std::unique_ptr<FloatExecutionBackend>(new NvptxFpBackend());
}

// Resident FP variant: caches module + allocations across
// submits on this instance (copy-ins still happen per submit).
std::unique_ptr<FloatExecutionBackend> make_nvptx_fp_resident_backend(
    std::string& why) {
    std::unique_ptr<ExecutionBackend> probe = make_nvptx_backend(why);
    if (!probe) return nullptr;
    probe.reset();
    why.clear();
    return std::unique_ptr<FloatExecutionBackend>(new NvptxFpBackend(true));
}

#else  // !__linux__

// The driver-API implementation above is Linux-only (dlopen-based
// libcuda loading). Other platforms build this stub, mirroring
// metal_backend_stub.cpp: the factories report unavailable and the
// tests SKIP.

std::unique_ptr<ExecutionBackend> make_nvptx_backend(std::string& why) {
    why = "NVPTX backend requires Linux or Windows with libcuda "
          "(run on Linux, WSL2, a GPU-enabled Docker container, or "
          "native Windows)";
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

std::unique_ptr<ExecutionBackend> make_nvptx_resident_backend(
    std::string& why) {
    return make_nvptx_backend(why);
}

bool query_nvptx_backend_stats(ExecutionBackend*, NvptxBackendStats&) {
    return false;
}

bool run_nvptx_fp_reproducible(const int*, std::size_t, float*,
                               std::size_t, int, std::string& why,
                               FpDeviceCache*) {
    why = "NVPTX backend unavailable: requires Linux with libcuda "
          "(run on Linux, WSL2, or a GPU-enabled Docker container)";
    return false;
}

bool nvptx_tma_tile_copy_probe(std::string& why) {
    why = "NVPTX TMA unavailable: requires Linux with libcuda";
    return false;
}

std::unique_ptr<FloatExecutionBackend> make_nvptx_fp_backend(
    std::string& why) {
    why = "NVPTX backend unavailable: requires Linux or Windows with "
          "libcuda (run on Linux, WSL2, a GPU-enabled Docker "
          "container, or native Windows)";
    return nullptr;
}

std::unique_ptr<FloatExecutionBackend> make_nvptx_fp_resident_backend(
    std::string& why) {
    return make_nvptx_fp_backend(why);
}

std::string nvptx_backend_description() {
    return std::string();
}

#endif  // __linux__
