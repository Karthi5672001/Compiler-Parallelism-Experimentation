// V6.1/V7.0: narrow Metal accelerator adapter.
//
// Scope is deliberately small:
//   * ConflictFreeParallel windows and integer AtomicParallel
//     windows only; one indirect update per thread,
//     A[index[i]] += work(i);
//   * the shaders reproduce work() exactly (64-bit LCG, & 1023);
//   * submission is asynchronous and completion is only reported by
//     wait() after the command buffer finishes and the touched
//     output span has been copied back.
//
// V7.0 changes over V6.1:
//   * persistent shared-memory buffers are cached across submissions
//     (grow-only), so a submission copies only the index slice and
//     the destination span the executor authorised -- never all of A;
//   * both kernels bounds-guard every destination against that span
//     (defence in depth on top of the certificate);
//   * integer atomic windows run with device atomics. This is exact
//     only because the reduction is integer-modular addition, which
//     is commutative and associative; floating-point atomics would
//     not be (and are refused by the permission layer upstream);
//   * compiled pipeline states are cached per device across factory
//     calls, so repeated make_metal_backend() does not recompile.
//
// The adapter is a mechanism for plans whose component class is CPU.
// The scheduler, certificate and lease still decide legality and
// eligibility; whether this backend or the CPU backend executes a
// given batch is the executor's cost-aware mechanism choice (see
// accelerator_is_profitable in execution.cpp). This file only
// performs authorised work. It is compiled only on Apple platforms;
// metal_backend_stub.cpp provides the fallback for other targets.

// Carbon (pulled in by Foundation) declares a typedef named
// `Component`; rename it while importing the platform headers so it
// cannot collide with semantic_leases::Component.
#define Component CarbonComponent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#undef Component

#include "semantic_leases.hpp"

#if defined(__APPLE__)

#include <cstring>
#include <unordered_map>

namespace {

const char* kShaderSource = R"METAL(
#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

// Common parameters:
//   buffer(0) index      -- the [begin, begin+count) slice
//   buffer(1) output     -- A[dest_min, dest_min+span), this slice only
//   buffer(2) work_scale -- copied from SemanticRequirements
//   buffer(3) count      -- iterations in this submission
//   buffer(4) begin      -- first global iteration index
//   buffer(5) dest_min   -- first destination covered by buffer(1)
//   buffer(6) span       -- destinations covered by buffer(1)
//
// Must match work(i, work_scale) in execution.cpp exactly.
static inline ulong sl_work(ulong i, uint work_scale) {
    ulong x = i + 1;
    for (uint k = 0; k < 20u * work_scale; ++k) {
        x = x * 1664525 + 1013904223;
        x ^= (x >> 13);
    }
    return x & 1023;
}

// Apple GPUs expose only 32-bit device atomics, so each 64-bit
// element is updated as a (lo, hi) pair of atomic_uint words: add
// the low word, then add the high word plus the carry out of the
// low addition. The lo adds serialise on the lo word and each wrap
// contributes exactly one carry, so the pair ends at initial +
// sum(deltas) mod 2^64 regardless of interleaving. The intermediate
// torn pair is never observed: copy-back runs only after the
// command-buffer completion barrier.
static inline void sl_atomic_add_pair(device atomic_uint* words,
                                      ulong local, ulong delta) {
    const uint lo_delta = uint(delta & 0xffffffff);
    const uint hi_delta = uint(delta >> 32);
    // Explicit relaxed forms: the implicit-order overloads are not
    // visible on every Metal SDK (observed on hosted CI runners).
    // Relaxed suffices: the pair proof needs only per-word atomic
    // RMW serialisation, and copy-back runs after the completion
    // barrier.
    const uint old_lo = metal::atomic_fetch_add_explicit(
        &words[2 * local], lo_delta, metal::memory_order_relaxed);
    const uint carry =
        (lo_delta != 0 && old_lo > 0xffffffffu - lo_delta) ? 1u : 0u;
    metal::atomic_fetch_add_explicit(&words[2 * local + 1], hi_delta + carry,
                                     metal::memory_order_relaxed);
}

// XOR variant of the pair decomposition (no carry, so the two
// 32-bit words are independent).
static inline void sl_atomic_xor_pair(device atomic_uint* words,
                                      ulong local, ulong delta) {
    metal::atomic_fetch_xor_explicit(
        &words[2 * local], uint(delta & 0xffffffff),
        metal::memory_order_relaxed);
    metal::atomic_fetch_xor_explicit(
        &words[2 * local + 1], uint(delta >> 32),
        metal::memory_order_relaxed);
}

// One update step (mirrors sl_apply_op in semantic_leases.hpp).
// op: 0 add, 1 sub, 2 xor, 3 min, 4 max, 5 overwrite.
static inline ulong sl_apply(ulong cur, ulong delta, uint op,
                             uint saturating, ulong mask) {
    ulong result = cur;
    switch (op) {
        case 0:
            result = saturating ? (mask - cur < delta ? mask : cur + delta)
                                : cur + delta;
            break;
        case 1:
            result = saturating ? (cur > delta ? cur - delta : 0) : cur - delta;
            break;
        case 2:
            result = cur ^ delta;
            break;
        case 3:
            result = min(cur, delta);
            break;
        case 4:
            result = max(cur, delta);
            break;
        default:
            result = delta;
            break;
    }
    return result & mask;
}

// Delta selection shared by the kernels: kind 0 = work(), 1 =
// constant, 2 = per-thread buffer (flat gid).
static inline ulong sl_pick_delta(uint kind, ulong delta_const,
                                  device const ulong* deltas,
                                  uint flat_gid, ulong i,
                                  uint work_scale) {
    return kind == 0 ? sl_work(i, work_scale)
                     : (kind == 1 ? delta_const : deltas[flat_gid]);
}

// Direct kernels share parameters:
//   0 index, 1 output slice, 2 work_scale, 3 count, 4 begin,
//   5 dest_min, 6 span, 7 deltas, 8 predicate (per iteration),
//   9 delta_kind, 10 delta_const, 11 op, 12 saturating,
//   13 row_width, 14 width mask
kernel void sl_indirect_add(device const int* index [[buffer(0)]],
                            device ulong* output [[buffer(1)]],
                            constant uint& work_scale [[buffer(2)]],
                            constant uint& count [[buffer(3)]],
                            constant uint& begin [[buffer(4)]],
                            constant ulong& dest_min [[buffer(5)]],
                            constant ulong& span [[buffer(6)]],
                            device const ulong* deltas [[buffer(7)]],
                            device const uchar* predicate [[buffer(8)]],
                            constant uint& delta_kind [[buffer(9)]],
                            constant ulong& delta_const [[buffer(10)]],
                            constant uint& op [[buffer(11)]],
                            constant uint& saturating [[buffer(12)]],
                            constant uint& row_width [[buffer(13)]],
                            constant ulong& mask [[buffer(14)]],
                            uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(count) * ulong(row_width);
    if (gid >= total) return;
    const uint iter = gid / row_width;
    if (predicate[iter] == 0) return;
    const ulong dest = ulong(index[iter]) * ulong(row_width) +
                       ulong(gid % row_width);
    const ulong local = dest - dest_min;
    if (local >= span) return;  // outside the authorised span
    const ulong delta = sl_pick_delta(delta_kind, delta_const, deltas, gid,
                                      ulong(begin) + ulong(iter), work_scale);
    output[local] = sl_apply(output[local], delta, op, saturating, mask);
}

kernel void sl_indirect_add_atomic(device const int* index [[buffer(0)]],
                                   device atomic_uint* output [[buffer(1)]],
                                   constant uint& work_scale [[buffer(2)]],
                                   constant uint& count [[buffer(3)]],
                                   constant uint& begin [[buffer(4)]],
                                   constant ulong& dest_min [[buffer(5)]],
                                   constant ulong& span [[buffer(6)]],
                                   device const ulong* deltas [[buffer(7)]],
                                   device const uchar* predicate [[buffer(8)]],
                                   constant uint& delta_kind [[buffer(9)]],
                                   constant ulong& delta_const [[buffer(10)]],
                                   constant uint& op [[buffer(11)]],
                                   constant uint& saturating [[buffer(12)]],
                                   constant uint& row_width [[buffer(13)]],
                                   constant ulong& mask [[buffer(14)]],
                                   uint gid [[thread_position_in_grid]]) {
    (void)saturating;
    (void)mask;  // host rejects saturating/sub-64 atomic submits
    const ulong total = ulong(count) * ulong(row_width);
    if (gid >= total) return;
    const uint iter = gid / row_width;
    if (predicate[iter] == 0) return;
    const ulong dest = ulong(index[iter]) * ulong(row_width) +
                       ulong(gid % row_width);
    const ulong local = dest - dest_min;
    if (local >= span) return;  // outside the authorised span
    const ulong delta = sl_pick_delta(delta_kind, delta_const, deltas, gid,
                                      ulong(begin) + ulong(iter), work_scale);
    if (op == 2) {
        sl_atomic_xor_pair(output, local, delta);
    } else {
        // sub == add of the two's-complement negation.
        sl_atomic_add_pair(output, local, op == 1 ? (0UL - delta) : delta);
    }
}

// Staged execution: accumulate into a zeroed dense staging buffer
// (same atomic-pair decomposition), then a merge kernel applies
// the staging span to the output slice. Mirrors the CPU
// near-memory model's dense strategy on device. Row width is 1
// here (host rejects row-vector staged submits).
kernel void sl_stage_add(device const int* index [[buffer(0)]],
                         device atomic_uint* staging [[buffer(1)]],
                         constant uint& work_scale [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         constant uint& begin [[buffer(4)]],
                         constant ulong& dest_min [[buffer(5)]],
                         constant ulong& span [[buffer(6)]],
                         device const ulong* deltas [[buffer(7)]],
                         device const uchar* predicate [[buffer(8)]],
                         constant uint& op [[buffer(9)]],
                         constant uint& delta_kind [[buffer(10)]],
                         constant ulong& delta_const [[buffer(11)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    if (predicate[gid] == 0) return;
    const ulong local = ulong(index[gid]) - dest_min;
    if (local >= span) return;
    const ulong delta = sl_pick_delta(delta_kind, delta_const, deltas, gid,
                                      ulong(begin) + ulong(gid), work_scale);
    if (op == 2) {
        sl_atomic_xor_pair(staging, local, delta);
    } else {
        sl_atomic_add_pair(staging, local, op == 1 ? (0UL - delta) : delta);
    }
}

kernel void sl_stage_merge(device const ulong* staging [[buffer(0)]],
                           device ulong* output [[buffer(1)]],
                           constant ulong& span [[buffer(2)]],
                           constant uint& op [[buffer(3)]],
                           constant uint& saturating [[buffer(4)]],
                           constant ulong& mask [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= span) return;
    output[gid] = sl_apply(output[gid], staging[gid], op, saturating, mask);
}

// Sparse staging (wide destination spans): the host supplies
// per-iteration (destination, delta) pairs and the sorted distinct
// destination keys. Each thread binary-searches its destination in
// the key table and atomic-adds into the compact staging array;
// the merge kernel then scatters staging back to the output slice.
kernel void sl_stage_sparse(device const ulong* dests [[buffer(0)]],
                            device const ulong* deltas [[buffer(1)]],
                            device const ulong* keys [[buffer(2)]],
                            device atomic_uint* staging [[buffer(3)]],
                            constant ulong& key_count [[buffer(4)]],
                            constant ulong& count [[buffer(5)]],
                            constant uint& op [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const ulong dest = dests[gid];
    ulong lo = 0;
    ulong hi = key_count;
    while (lo < hi) {
        const ulong mid = lo + (hi - lo) / 2;
        if (keys[mid] < dest) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo >= key_count || keys[lo] != dest) return;
    if (op == 2) {
        sl_atomic_xor_pair(staging, lo, deltas[gid]);
    } else {
        sl_atomic_add_pair(staging, lo,
                           op == 1 ? (0UL - deltas[gid]) : deltas[gid]);
    }
}

kernel void sl_merge_sparse(device const ulong* keys [[buffer(0)]],
                            device const ulong* staging [[buffer(1)]],
                            device ulong* output [[buffer(2)]],
                            constant ulong& key_count [[buffer(3)]],
                            constant uint& op [[buffer(4)]],
                            constant uint& saturating [[buffer(5)]],
                            constant ulong& mask [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= key_count) return;
    output[keys[gid]] = sl_apply(output[keys[gid]], staging[gid], op,
                                 saturating, mask);
}

// Reproducible FP: partials per iteration (no atomics), gathered
// into (destination, iteration) sorted order, then a fixed-shape
// pairwise tree reduction per destination segment (rounds at
// offsets 1, 2, 4, ... combining positions pos and pos+offset for
// pos % (2*offset) == 0). The association depends only on segment
// lengths -- never on thread scheduling or thread count -- so runs
// are bitwise reproducible. The finish kernel adds each segment
// total into the initial output value.
kernel void sl_fp_partial(device const int* index [[buffer(0)]],
                          device float* partials [[buffer(1)]],
                          constant uint& work_scale [[buffer(2)]],
                          constant uint& count [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    partials[gid] = float(sl_work(ulong(gid), work_scale)) * 0.0009765625f;
}

kernel void sl_fp_gather(device const uint* order [[buffer(0)]],
                         device const float* partials [[buffer(1)]],
                         device float* sorted [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    sorted[gid] = partials[order[gid]];
}

kernel void sl_fp_tree_round(device const float* in [[buffer(0)]],
                             device float* out [[buffer(1)]],
                             device const uint* seg_of [[buffer(2)]],
                             device const uint* pos_in_seg [[buffer(3)]],
                             device const uint* seg_lens [[buffer(4)]],
                             constant uint& offset [[buffer(5)]],
                             constant uint& count [[buffer(6)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const uint pos = pos_in_seg[gid];
    if ((pos % (2 * offset)) == 0 && pos + offset < seg_lens[seg_of[gid]]) {
        out[gid] = in[gid] + in[gid + offset];
    } else {
        out[gid] = in[gid];
    }
}

kernel void sl_fp_segment_finish(device const ulong* keys [[buffer(0)]],
                                 device const float* totals [[buffer(1)]],
                                 device const uint* seg_starts [[buffer(2)]],
                                 device float* output [[buffer(3)]],
                                 constant uint& seg_count [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= seg_count) return;
    output[keys[gid]] += totals[seg_starts[gid]];
}

// Plan D Phase 4: per-segment certified modes (host-sorted deltas).
// One thread per segment. mode 2 = Partial4, mode 3 = Neumaier;
// association mirrors the CPU kernels exactly (bitwise parity).
kernel void sl_fp_seg_partial(device const float* sorted [[buffer(0)]],
                            device const uint* seg_starts [[buffer(1)]],
                            device const uint* seg_modes [[buffer(2)]],
                            device float* partials [[buffer(3)]],
                            constant uint& seg_count [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= seg_count) return;
    const uint b = seg_starts[gid];
    const uint e = seg_starts[gid + 1];
    if (seg_modes[gid] == 2) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k = b; k < e; ++k) {
            const float d = sorted[k];
            const uint p = (k - b) & 3u;
            if (p == 0) a0 += d;
            else if (p == 1) a1 += d;
            else if (p == 2) a2 += d;
            else a3 += d;
        }
        partials[gid * 4 + 0] = a0;
        partials[gid * 4 + 1] = a1;
        partials[gid * 4 + 2] = a2;
        partials[gid * 4 + 3] = a3;
    } else {
        float sum = 0.0f, c = 0.0f;
        for (uint k = b; k < e; ++k) {
            const float d = sorted[k];
            const float t = sum + d;
            if (fabs(sum) >= fabs(d)) c += (sum - t) + d;
            else c += (d - t) + sum;
            sum = t;
        }
        partials[gid * 4 + 0] = sum;
        partials[gid * 4 + 1] = c;
        partials[gid * 4 + 2] = 0.0f;
        partials[gid * 4 + 3] = 0.0f;
    }
}

kernel void sl_fp_seg_combine(device const float* partials [[buffer(0)]],
                              device const uint* seg_modes [[buffer(1)]],
                              device const ulong* keys [[buffer(2)]],
                              device float* output [[buffer(3)]],
                              constant uint& seg_count [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= seg_count) return;
    float total = 0.0f;
    if (seg_modes[gid] == 2) {
        total = (partials[gid * 4 + 0] + partials[gid * 4 + 1]) +
                (partials[gid * 4 + 2] + partials[gid * 4 + 3]);
    } else {
        total = partials[gid * 4 + 0] + partials[gid * 4 + 1];
    }
    output[keys[gid]] += total;
}

)METAL";

struct PendingWork {
    id<MTLCommandBuffer> command = nil;
    id<MTLBuffer> index_buffer = nil;
    id<MTLBuffer> output_buffer = nil;
    id<MTLBuffer> scale_buffer = nil;
    id<MTLBuffer> staging_buffer = nil;
    SlDataSpan output;
    long long dest_min = 0;
    long long span = 0;
    bool copied_back = false;
    // Sparse staging buffers (retained for in-flight submissions).
    id<MTLBuffer> dests_buffer = nil;
    id<MTLBuffer> deltas_buffer = nil;
    id<MTLBuffer> keys_buffer = nil;
    id<MTLBuffer> predicate_buffer = nil;
    id<MTLBuffer> direct_deltas_buffer = nil;
};

// Shared request validation + destination-span resolution for every
// Metal submission path (direct, dense staged, sparse staged).
struct ResolvedMetalRequest {
    long long count = 0;
    long long dest_min = 0;
    long long span = 0;
};

std::uint32_t metal_op_code(SemanticRequirements::ReductionOp op) {
    switch (op) {
        case SemanticRequirements::ReductionOp::Sub: return 1;
        case SemanticRequirements::ReductionOp::Xor: return 2;
        case SemanticRequirements::ReductionOp::Min: return 3;
        case SemanticRequirements::ReductionOp::Max: return 4;
        case SemanticRequirements::ReductionOp::Overwrite: return 5;
        default: return 0;
    }
}

std::uint32_t metal_delta_kind_code(SemanticRequirements::DeltaKind kind) {
    switch (kind) {
        case SemanticRequirements::DeltaKind::Constant: return 1;
        case SemanticRequirements::DeltaKind::Array: return 2;
        default: return 0;
    }
}

bool resolve_metal_request(const ExecutionRequest& request,
                           ResolvedMetalRequest& out, std::string& why) {
    if (!request.requirements || !request.index || !request.output) {
        why = "Metal submission is missing a request buffer";
        return false;
    }
    if (request.begin < 0 || request.end < request.begin ||
        request.end > static_cast<long long>(request.index.size)) {
        why = "Metal submission range is outside the index buffer";
        return false;
    }
    out.count = request.end - request.begin;
    if (out.count <= 0) {
        why = "Metal submission has an empty iteration range";
        return false;
    }
    if (out.count > 0xffffffffLL) {
        why = "Metal submission exceeds the 32-bit dispatch limit";
        return false;
    }
    if (request.output.empty()) {
        why = "Metal submission has an empty output buffer";
        return false;
    }
    // Resolve the destination span this submission may touch. The
    // executor passes the certificate span (or the union span of a
    // conflict-free batch); a zero span means the caller authorised
    // the whole output (direct submissions).
    out.dest_min = 0;
    out.span = static_cast<long long>(request.output.size);
    if (request.destination_span > 0) {
        out.dest_min = request.destination_min;
        out.span = request.destination_span;
        if (out.dest_min < 0 || out.span <= 0 ||
            out.dest_min + out.span >
                static_cast<long long>(request.output.size)) {
            why = "Metal submission destination span is outside "
                  "the output buffer";
            return false;
        }
    }
    return true;
}

class MetalBackend final : public ExecutionBackend {
public:
    enum class ComponentKind { CpuClass, NearMemoryClass };

    MetalBackend(id<MTLDevice> device, id<MTLCommandQueue> queue,
                 id<MTLComputePipelineState> cf_pipeline,
                 id<MTLComputePipelineState> atomic_pipeline,
                 id<MTLComputePipelineState> stage_pipeline,
                 id<MTLComputePipelineState> merge_pipeline,
                 id<MTLComputePipelineState> stage_sparse_pipeline,
                 id<MTLComputePipelineState> merge_sparse_pipeline,
                 ComponentKind kind,
                 id<MTLCommandQueue> extra_queue = nil,
                 bool resident = false)
        : device_(device),
          queue_(queue),
          cf_pipeline_(cf_pipeline),
          atomic_pipeline_(atomic_pipeline),
          stage_pipeline_(stage_pipeline),
          merge_pipeline_(merge_pipeline),
          stage_sparse_pipeline_(stage_sparse_pipeline),
          merge_sparse_pipeline_(merge_sparse_pipeline),
          resident_mode_(resident),
          kind_(kind) {
        queues_.push_back(queue_);
        if (extra_queue) queues_.push_back(extra_queue);
    }

    void backend_stats(long long& submissions, long long& iterations,
                     long long& bytes_transferred) const {
        submissions = stat_submissions_;
        iterations = stat_iterations_;
        bytes_transferred = stat_bytes_transferred_;
    }

    const Component& component() const override {
        // The plan and lease describe the component class this
        // adapter was built for; Metal is the mechanism performing
        // the authorised work.
        if (kind_ == ComponentKind::NearMemoryClass) {
            static const Component near_memory = make_near_memory_component();
            return near_memory;
        }
        static const Component cpu = make_cpu_component();
        return cpu;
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
            why = "Metal backend only executes conflict-free and "
                  "integer-atomic windows";
            return false;
        }
        if (request.mode == ScheduleMode::NearMemoryStaged) {
            return submit_staged(request, token, why);
        }
        ResolvedMetalRequest resolved;
        if (!resolve_metal_request(request, resolved, why)) return false;
        const long long count = resolved.count;
        const long long dest_min = resolved.dest_min;
        const long long span = resolved.span;
        const SemanticRequirements& req = *request.requirements;
        if (request.row_width < 1) {
            why = "Metal submission row width must be >= 1";
            return false;
        }
        if (request.mode == ScheduleMode::AtomicParallel &&
            (!(req.reduction_op == SemanticRequirements::ReductionOp::Add ||
               req.reduction_op == SemanticRequirements::ReductionOp::Sub ||
               req.reduction_op == SemanticRequirements::ReductionOp::Xor) ||
             req.value_width_bits < 64 || req.saturating)) {
            why = "Metal atomic backend requires add/sub/xor at 64-bit "
                  "non-saturating semantics";
            return false;
        }
        if (req.delta_kind == SemanticRequirements::DeltaKind::Array &&
            (request.delta_array == nullptr ||
             request.delta_array->size() <
                 static_cast<std::size_t>(request.end *
                                          request.row_width))) {
            why = "Metal submission delta array is missing or short";
            return false;
        }

        @autoreleasepool {
            const std::size_t index_bytes =
                static_cast<std::size_t>(count) * sizeof(int);
            id<MTLBuffer> index_buffer = ensure_index_buffer(index_bytes);
            id<MTLBuffer> output_buffer =
                ensure_output_buffer(static_cast<std::size_t>(span));
            if (!scale_buffer_ || !pending_.empty()) {
                scale_buffer_ = [device_ newBufferWithLength:sizeof(std::uint32_t)
                                                     options:MTLResourceStorageModeShared];
            }
            if (!index_buffer || !output_buffer || !scale_buffer_) {
                why = "Metal buffer allocation failed";
                return false;
            }

            // Copy in only the authorised slices. The buffers use
            // Shared storage (directly CPU-writable and coherent;
            // on Apple Silicon this is unified memory we map once,
            // not a fresh allocation per submission). Cached buffers
            // are recopied on every submission, so interleaved CPU
            // windows between GPU batches can never go stale.
            const bool skip_index =
                resident_mode_ && resident_index_valid_ &&
                resident_index_.data == request.index.data &&
                resident_index_.size == request.index.size &&
                resident_begin_ == request.begin &&
                resident_end_ == request.end && pending_.empty();
            if (!skip_index) {
                std::memcpy(index_buffer.contents,
                            request.index.data + request.begin,
                            index_bytes);
            }

            const std::size_t span_bytes =
                static_cast<std::size_t>(span) * sizeof(std::uint64_t);
            const bool skip_output =
                resident_mode_ && resident_output_valid_ &&
                resident_output_.data == request.output.data &&
                resident_output_.size == request.output.size &&
                resident_dest_min_ == dest_min &&
                resident_span_ == span && pending_.empty();
            if (!skip_output) {
                std::memcpy(output_buffer.contents,
                            request.output.data + dest_min, span_bytes);
            }

            const std::uint32_t work_scale = static_cast<std::uint32_t>(
                std::max(0, request.requirements->work_scale));
            std::memcpy(scale_buffer_.contents, &work_scale,
                        sizeof(work_scale));

            id<MTLBuffer> deltas_buffer = nil;
            if (req.delta_kind == SemanticRequirements::DeltaKind::Array) {
                deltas_buffer = [device_ newBufferWithBytes:
                    request.delta_array->data() +
                        static_cast<std::size_t>(request.begin *
                                                 request.row_width)
                    length:static_cast<std::size_t>(
                               count * request.row_width) *
                               sizeof(std::uint64_t)
                    options:MTLResourceStorageModeShared];
            } else {
                deltas_buffer = [device_ newBufferWithLength:sizeof(std::uint64_t)
                                                     options:MTLResourceStorageModeShared];
            }
            id<MTLBuffer> predicate_buffer = nil;
            if (request.predicate) {
                predicate_buffer = [device_ newBufferWithBytes:
                    request.predicate + request.begin
                    length:static_cast<std::size_t>(count)
                    options:MTLResourceStorageModeShared];
            } else {
                std::vector<unsigned char> ones(
                    static_cast<std::size_t>(count), 1);
                predicate_buffer = [device_ newBufferWithBytes:ones.data()
                    length:ones.size()
                    options:MTLResourceStorageModeShared];
            }
            if (!deltas_buffer || !predicate_buffer) {
                why = "Metal buffer allocation failed";
                return false;
            }

            id<MTLCommandBuffer> command = [next_queue() commandBuffer];
            id<MTLComputeCommandEncoder> encoder =
                [command computeCommandEncoder];
            if (!command || !encoder) {
                why = "Metal command encoding failed";
                return false;
            }

            id<MTLComputePipelineState> pipeline =
                request.mode == ScheduleMode::AtomicParallel
                    ? atomic_pipeline_
                    : cf_pipeline_;
            const std::uint32_t gpu_count =
                static_cast<std::uint32_t>(count);
            const std::uint32_t gpu_begin =
                static_cast<std::uint32_t>(request.begin);
            const std::uint64_t gpu_dest_min =
                static_cast<std::uint64_t>(dest_min);
            const std::uint64_t gpu_span = static_cast<std::uint64_t>(span);
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:index_buffer offset:0 atIndex:0];
            [encoder setBuffer:output_buffer offset:0 atIndex:1];
            [encoder setBuffer:scale_buffer_ offset:0 atIndex:2];
            [encoder setBytes:&gpu_count
                       length:sizeof(gpu_count)
                       atIndex:3];
            [encoder setBytes:&gpu_begin
                       length:sizeof(gpu_begin)
                       atIndex:4];
            [encoder setBytes:&gpu_dest_min
                       length:sizeof(gpu_dest_min)
                       atIndex:5];
            [encoder setBytes:&gpu_span
                       length:sizeof(gpu_span)
                       atIndex:6];
            [encoder setBuffer:deltas_buffer offset:0 atIndex:7];
            [encoder setBuffer:predicate_buffer offset:0 atIndex:8];
            const std::uint32_t gpu_delta_kind =
                metal_delta_kind_code(req.delta_kind);
            const std::uint64_t gpu_delta_const = req.delta_constant;
            const std::uint32_t gpu_op = metal_op_code(req.reduction_op);
            const std::uint32_t gpu_saturating = req.saturating ? 1u : 0u;
            const std::uint32_t gpu_row =
                static_cast<std::uint32_t>(request.row_width);
            const std::uint64_t gpu_mask =
                sl_width_mask(req.value_width_bits);
            [encoder setBytes:&gpu_delta_kind
                       length:sizeof(gpu_delta_kind)
                       atIndex:9];
            [encoder setBytes:&gpu_delta_const
                       length:sizeof(gpu_delta_const)
                       atIndex:10];
            [encoder setBytes:&gpu_op
                       length:sizeof(gpu_op)
                       atIndex:11];
            [encoder setBytes:&gpu_saturating
                       length:sizeof(gpu_saturating)
                       atIndex:12];
            [encoder setBytes:&gpu_row
                       length:sizeof(gpu_row)
                       atIndex:13];
            [encoder setBytes:&gpu_mask
                       length:sizeof(gpu_mask)
                       atIndex:14];

            NSUInteger width = std::min<NSUInteger>(
                pipeline.maxTotalThreadsPerThreadgroup, 256);
            if (width == 0) width = 1;
            const NSUInteger total_threads =
                static_cast<NSUInteger>(count) *
                static_cast<NSUInteger>(request.row_width);
            const NSUInteger groups =
                (total_threads + width - 1) / width;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [encoder endEncoding];
            [command commit];

            const std::uint64_t id = next_id_++;
            pending_[id] = PendingWork{command, index_buffer, output_buffer,
                                       scale_buffer_, nil, request.output,
                                       dest_min, span, false, nil, nil, nil,
                                       predicate_buffer, deltas_buffer};
            ++stat_submissions_;
            stat_iterations_ += count;
            stat_bytes_transferred_ += static_cast<long long>(
                (skip_index ? 0 : index_bytes) +
                (skip_output ? span_bytes : 2 * span_bytes) +
                (req.delta_kind == SemanticRequirements::DeltaKind::Array
                     ? static_cast<std::size_t>(count * request.row_width) *
                           sizeof(std::uint64_t)
                     : 0) +
                static_cast<std::size_t>(count));
            if (resident_mode_) {
                resident_output_ = request.output;
                resident_dest_min_ = dest_min;
                resident_span_ = span;
                resident_output_valid_ = true;
                resident_index_ = request.index;
                resident_begin_ = request.begin;
                resident_end_ = request.end;
                resident_index_valid_ = true;
            }
            token.id = id;
            token.state = ExecutionCompletion::Pending;
        }
        return true;
    }

    // Exactly-once span copy-back, shared by poll() and wait() so a
    // caller that polls to completion observes the final output
    // without needing a separate wait() call.
    bool copy_back_span(PendingWork& work, std::string& why) {
        if (work.copied_back) return true;
        if (work.dest_min < 0 || work.span <= 0 ||
            work.dest_min + work.span >
                static_cast<long long>(work.output.size)) {
            why = "Metal output span is no longer valid";
            return false;
        }
        const std::size_t span_bytes =
            static_cast<std::size_t>(work.span) * sizeof(std::uint64_t);
        std::memcpy(work.output.data + work.dest_min,
                    work.output_buffer.contents, span_bytes);
        work.copied_back = true;
        return true;
    }

    ExecutionCompletion poll(CompletionToken& token,
                             std::string& why) override {
        auto it = pending_.find(token.id);
        if (it == pending_.end()) {
            why = "unknown Metal completion token";
            return ExecutionCompletion::Failed;
        }
        switch (it->second.command.status) {
            case MTLCommandBufferStatusCompleted:
                // Copy back here too: poll()==Completed now implies
                // the host output is final (was wait-only before).
                return copy_back_span(it->second, why)
                           ? ExecutionCompletion::Completed
                           : ExecutionCompletion::Failed;
            case MTLCommandBufferStatusError:
                return ExecutionCompletion::Failed;
            default:
                return ExecutionCompletion::Pending;
        }
    }

    bool wait(CompletionToken& token, std::string& why) override {
        auto it = pending_.find(token.id);
        if (it == pending_.end()) {
            why = "unknown Metal completion token";
            return false;
        }

        PendingWork work = it->second;
        [work.command waitUntilCompleted];

        if (work.command.status != MTLCommandBufferStatusCompleted) {
            why = "Metal command buffer did not complete";
            if (work.command.error) {
                why += ": ";
                why += work.command.error.localizedDescription.UTF8String;
            }
            pending_.erase(it);
            token.state = ExecutionCompletion::Failed;
            return false;
        }

        // Only a completed command buffer may modify the authorised
        // output. A failed or cancelled submission leaves A
        // untouched, and only the submitted span is copied back
        // (exactly once; poll() may already have done it).
        if (!copy_back_span(work, why)) {
            pending_.erase(it);
            token.state = ExecutionCompletion::Failed;
            return false;
        }
        pending_.erase(it);
        token.state = ExecutionCompletion::Completed;
        return true;
    }

private:
    // Staged submission (near-memory class only): zero a dense
    // staging span, accumulate with device atomics, then merge into
    // the output slice -- two dispatches in one command buffer with
    // a buffers-scope barrier between them. Copy-back in wait() is
    // identical to the direct kernels (output_buffer/dest_min/span).
    bool submit_staged(const ExecutionRequest& request,
                       CompletionToken& token, std::string& why) {
        ResolvedMetalRequest resolved;
        if (!resolve_metal_request(request, resolved, why)) return false;
        const long long count = resolved.count;
        const long long dest_min = resolved.dest_min;
        const long long span = resolved.span;
        const SemanticRequirements& req = *request.requirements;
        if (request.row_width != 1 ||
            !(req.reduction_op == SemanticRequirements::ReductionOp::Add ||
              req.reduction_op == SemanticRequirements::ReductionOp::Sub ||
              req.reduction_op == SemanticRequirements::ReductionOp::Xor)) {
            why = "Metal staged backend requires row_width=1 and "
                  "add/sub/xor semantics";
            return false;
        }
        if (req.delta_kind == SemanticRequirements::DeltaKind::Array &&
            (request.delta_array == nullptr ||
             request.delta_array->size() <
                 static_cast<std::size_t>(request.end))) {
            why = "Metal staged submission delta array is missing or short";
            return false;
        }
        // Dense staging allocates one uint64 per destination in the
        // span; refuse absurd spans instead of attempting a huge
        // allocation (the executor's dense rule keeps this path on
        // spans comparable to the iteration count).
        constexpr long long kMaxStagedSpan = 1LL << 26;
        if (span > kMaxStagedSpan) {
            why = "Metal staged span is too large for dense staging";
            return false;
        }

        // Wide spans go through the sparse path: compact staging
        // over the distinct destinations instead of one slot per
        // covered destination.
        const long long dense_limit = std::max(4096LL, 4 * count);
        if (span > dense_limit) {
            return submit_staged_sparse(request, token, why, dest_min,
                                        span);
        }

        @autoreleasepool {
            const std::size_t index_bytes =
                static_cast<std::size_t>(count) * sizeof(int);
            const std::size_t span_bytes =
                static_cast<std::size_t>(span) * sizeof(std::uint64_t);
            id<MTLBuffer> index_buffer = ensure_index_buffer(index_bytes);
            id<MTLBuffer> output_buffer =
                ensure_output_buffer(static_cast<std::size_t>(span));
            id<MTLBuffer> staging_buffer =
                ensure_staging_buffer(static_cast<std::size_t>(span));
            if (!scale_buffer_ || !pending_.empty()) {
                scale_buffer_ = [device_ newBufferWithLength:sizeof(std::uint32_t)
                                                     options:MTLResourceStorageModeShared];
            }
            if (!index_buffer || !output_buffer || !staging_buffer ||
                !scale_buffer_) {
                why = "Metal buffer allocation failed";
                return false;
            }
            std::memcpy(index_buffer.contents,
                        request.index.data + request.begin, index_bytes);
            std::memcpy(output_buffer.contents,
                        request.output.data + dest_min, span_bytes);
            std::memset(staging_buffer.contents, 0, span_bytes);
            const std::uint32_t work_scale = static_cast<std::uint32_t>(
                std::max(0, request.requirements->work_scale));
            std::memcpy(scale_buffer_.contents, &work_scale,
                        sizeof(work_scale));

            id<MTLBuffer> deltas_buffer = nil;
            if (req.delta_kind == SemanticRequirements::DeltaKind::Array) {
                deltas_buffer = [device_ newBufferWithBytes:
                    request.delta_array->data() +
                        static_cast<std::size_t>(request.begin *
                                                 request.row_width)
                    length:static_cast<std::size_t>(
                               count * request.row_width) *
                               sizeof(std::uint64_t)
                    options:MTLResourceStorageModeShared];
            } else {
                deltas_buffer = [device_ newBufferWithLength:sizeof(std::uint64_t)
                                                     options:MTLResourceStorageModeShared];
            }
            id<MTLBuffer> predicate_buffer = nil;
            if (request.predicate) {
                predicate_buffer = [device_ newBufferWithBytes:
                    request.predicate + request.begin
                    length:static_cast<std::size_t>(count)
                    options:MTLResourceStorageModeShared];
            } else {
                std::vector<unsigned char> ones(
                    static_cast<std::size_t>(count), 1);
                predicate_buffer = [device_ newBufferWithBytes:ones.data()
                    length:ones.size()
                    options:MTLResourceStorageModeShared];
            }
            if (!deltas_buffer || !predicate_buffer) {
                why = "Metal buffer allocation failed";
                return false;
            }

            id<MTLCommandBuffer> command = [next_queue() commandBuffer];
            if (!command) {
                why = "Metal command encoding failed";
                return false;
            }
            const std::uint32_t gpu_count =
                static_cast<std::uint32_t>(count);
            const std::uint32_t gpu_begin =
                static_cast<std::uint32_t>(request.begin);
            const std::uint64_t gpu_dest_min =
                static_cast<std::uint64_t>(dest_min);
            const std::uint64_t gpu_span = static_cast<std::uint64_t>(span);

            // Dispatch 1: accumulate into staging (atomics).
            id<MTLComputeCommandEncoder> stage_encoder =
                [command computeCommandEncoder];
            if (!stage_encoder) {
                why = "Metal command encoding failed";
                return false;
            }
            [stage_encoder setComputePipelineState:stage_pipeline_];
            [stage_encoder setBuffer:index_buffer offset:0 atIndex:0];
            [stage_encoder setBuffer:staging_buffer offset:0 atIndex:1];
            [stage_encoder setBuffer:scale_buffer_ offset:0 atIndex:2];
            [stage_encoder setBytes:&gpu_count
                             length:sizeof(gpu_count)
                             atIndex:3];
            [stage_encoder setBytes:&gpu_begin
                             length:sizeof(gpu_begin)
                             atIndex:4];
            [stage_encoder setBytes:&gpu_dest_min
                             length:sizeof(gpu_dest_min)
                             atIndex:5];
            [stage_encoder setBytes:&gpu_span
                             length:sizeof(gpu_span)
                             atIndex:6];
            [stage_encoder setBuffer:deltas_buffer offset:0 atIndex:7];
            [stage_encoder setBuffer:predicate_buffer offset:0 atIndex:8];
            const std::uint32_t gpu_op = metal_op_code(req.reduction_op);
            const std::uint32_t gpu_delta_kind =
                metal_delta_kind_code(req.delta_kind);
            const std::uint64_t gpu_delta_const = req.delta_constant;
            [stage_encoder setBytes:&gpu_op
                             length:sizeof(gpu_op)
                             atIndex:9];
            [stage_encoder setBytes:&gpu_delta_kind
                             length:sizeof(gpu_delta_kind)
                             atIndex:10];
            [stage_encoder setBytes:&gpu_delta_const
                             length:sizeof(gpu_delta_const)
                             atIndex:11];
            NSUInteger stage_width = std::min<NSUInteger>(
                stage_pipeline_.maxTotalThreadsPerThreadgroup, 256);
            if (stage_width == 0) stage_width = 1;
            const NSUInteger stage_groups =
                (static_cast<NSUInteger>(count) + stage_width - 1) /
                stage_width;
            [stage_encoder dispatchThreadgroups:MTLSizeMake(stage_groups, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(stage_width, 1, 1)];
            [stage_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [stage_encoder endEncoding];

            // Dispatch 2: merge staging into the output slice.
            id<MTLComputeCommandEncoder> merge_encoder =
                [command computeCommandEncoder];
            if (!merge_encoder) {
                why = "Metal command encoding failed";
                return false;
            }
            [merge_encoder setComputePipelineState:merge_pipeline_];
            [merge_encoder setBuffer:staging_buffer offset:0 atIndex:0];
            [merge_encoder setBuffer:output_buffer offset:0 atIndex:1];
            [merge_encoder setBytes:&gpu_span
                             length:sizeof(gpu_span)
                             atIndex:2];
            const std::uint32_t gpu_saturating = req.saturating ? 1u : 0u;
            const std::uint64_t gpu_mask =
                sl_width_mask(req.value_width_bits);
            [merge_encoder setBytes:&gpu_op
                             length:sizeof(gpu_op)
                             atIndex:3];
            [merge_encoder setBytes:&gpu_saturating
                             length:sizeof(gpu_saturating)
                             atIndex:4];
            [merge_encoder setBytes:&gpu_mask
                             length:sizeof(gpu_mask)
                             atIndex:5];
            NSUInteger merge_width = std::min<NSUInteger>(
                merge_pipeline_.maxTotalThreadsPerThreadgroup, 256);
            if (merge_width == 0) merge_width = 1;
            const NSUInteger merge_groups =
                (static_cast<NSUInteger>(span) + merge_width - 1) /
                merge_width;
            [merge_encoder dispatchThreadgroups:MTLSizeMake(merge_groups, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(merge_width, 1, 1)];
            [merge_encoder endEncoding];
            [command commit];

            const std::uint64_t id = next_id_++;
            pending_[id] = PendingWork{command, index_buffer, output_buffer,
                                       scale_buffer_, staging_buffer,
                                       request.output, dest_min, span, false,
                                       nil, nil, nil, predicate_buffer,
                                       deltas_buffer};
            ++stat_submissions_;
            stat_iterations_ += count;
            stat_bytes_transferred_ +=
                static_cast<long long>(index_bytes + 2 * span_bytes);
            token.id = id;
            token.state = ExecutionCompletion::Pending;
        }
        return true;
    }

    // Sparse staged submission for wide destination spans: the host
    // forms (destination, delta) pairs with the exact work()
    // arithmetic, sorts out the distinct keys, and the device then
    // binary-searches + atomic-accumulates into compact staging
    // before scattering back. Host preprocessing is O(n log n) in
    // the iteration count (near-memory windows are capped at 4096
    // iterations by component eligibility); the accumulation and
    // merge -- the contended parts -- stay on the device.
    bool submit_staged_sparse(const ExecutionRequest& request,
                              CompletionToken& token, std::string& why,
                              long long dest_min, long long span) {
        const long long count = request.end - request.begin;
        struct Pair {
            std::uint64_t dest;
            std::uint64_t delta;
        };
        std::vector<Pair> pairs;
        pairs.reserve(static_cast<std::size_t>(count));
        for (long long i = request.begin; i < request.end; ++i) {
            if (request.predicate &&
                request.predicate[static_cast<std::size_t>(i)] == 0) {
                continue;
            }
            const long long dest =
                static_cast<long long>(request.index[static_cast<std::size_t>(i)]);
            if (dest < dest_min || dest >= dest_min + span) {
                why = "Metal staged destination outside the authorised span";
                return false;
            }
            pairs.push_back(Pair{static_cast<std::uint64_t>(dest - dest_min),
                                 sl_iteration_delta(*request.requirements,
                                                    request.delta_array, i,
                                                    0)});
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

        @autoreleasepool {
            id<MTLBuffer> dests_buffer = ensure_u64_buffer(
                cached_dests_, cached_dests_elements_,
                static_cast<std::size_t>(count));
            id<MTLBuffer> deltas_buffer = ensure_u64_buffer(
                cached_deltas_, cached_deltas_elements_,
                static_cast<std::size_t>(count));
            id<MTLBuffer> keys_buffer = ensure_u64_buffer(
                cached_keys_, cached_keys_elements_, keys.size());
            id<MTLBuffer> staging_buffer =
                ensure_staging_buffer(keys.size());
            id<MTLBuffer> output_buffer =
                ensure_output_buffer(static_cast<std::size_t>(span));
            if (!dests_buffer || !deltas_buffer || !keys_buffer ||
                !staging_buffer || !output_buffer) {
                why = "Metal buffer allocation failed";
                return false;
            }
            std::memcpy(dests_buffer.contents, dests.data(),
                        dests.size() * sizeof(std::uint64_t));
            std::memcpy(deltas_buffer.contents, deltas.data(),
                        deltas.size() * sizeof(std::uint64_t));
            std::memcpy(keys_buffer.contents, keys.data(),
                        keys.size() * sizeof(std::uint64_t));
            std::memset(staging_buffer.contents, 0,
                        keys.size() * sizeof(std::uint64_t));
            const std::size_t span_bytes =
                static_cast<std::size_t>(span) * sizeof(std::uint64_t);
            std::memcpy(output_buffer.contents,
                        request.output.data + dest_min, span_bytes);

            id<MTLCommandBuffer> command = [next_queue() commandBuffer];
            if (!command) {
                why = "Metal command encoding failed";
                return false;
            }
            const std::uint64_t gpu_keys =
                static_cast<std::uint64_t>(keys.size());
            const std::uint64_t gpu_count =
                static_cast<std::uint64_t>(pairs.size());
            const std::uint32_t gpu_op =
                metal_op_code(request.requirements->reduction_op);

            id<MTLComputeCommandEncoder> stage_encoder =
                [command computeCommandEncoder];
            if (!stage_encoder) {
                why = "Metal command encoding failed";
                return false;
            }
            [stage_encoder setComputePipelineState:stage_sparse_pipeline_];
            [stage_encoder setBuffer:dests_buffer offset:0 atIndex:0];
            [stage_encoder setBuffer:deltas_buffer offset:0 atIndex:1];
            [stage_encoder setBuffer:keys_buffer offset:0 atIndex:2];
            [stage_encoder setBuffer:staging_buffer offset:0 atIndex:3];
            [stage_encoder setBytes:&gpu_keys
                             length:sizeof(gpu_keys)
                             atIndex:4];
            [stage_encoder setBytes:&gpu_count
                             length:sizeof(gpu_count)
                             atIndex:5];
            [stage_encoder setBytes:&gpu_op
                             length:sizeof(gpu_op)
                             atIndex:6];
            NSUInteger stage_width = std::min<NSUInteger>(
                stage_sparse_pipeline_.maxTotalThreadsPerThreadgroup, 256);
            if (stage_width == 0) stage_width = 1;
            const NSUInteger stage_groups =
                (static_cast<NSUInteger>(pairs.size()) + stage_width - 1) /
                stage_width;
            [stage_encoder dispatchThreadgroups:MTLSizeMake(stage_groups, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(stage_width, 1, 1)];
            [stage_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [stage_encoder endEncoding];

            id<MTLComputeCommandEncoder> merge_encoder =
                [command computeCommandEncoder];
            if (!merge_encoder) {
                why = "Metal command encoding failed";
                return false;
            }
            [merge_encoder setComputePipelineState:merge_sparse_pipeline_];
            [merge_encoder setBuffer:keys_buffer offset:0 atIndex:0];
            [merge_encoder setBuffer:staging_buffer offset:0 atIndex:1];
            [merge_encoder setBuffer:output_buffer offset:0 atIndex:2];
            [merge_encoder setBytes:&gpu_keys
                             length:sizeof(gpu_keys)
                             atIndex:3];
            const std::uint32_t gpu_saturating =
                request.requirements->saturating ? 1u : 0u;
            const std::uint64_t gpu_mask =
                sl_width_mask(request.requirements->value_width_bits);
            [merge_encoder setBytes:&gpu_op
                             length:sizeof(gpu_op)
                             atIndex:4];
            [merge_encoder setBytes:&gpu_saturating
                             length:sizeof(gpu_saturating)
                             atIndex:5];
            [merge_encoder setBytes:&gpu_mask
                             length:sizeof(gpu_mask)
                             atIndex:6];
            NSUInteger merge_width = std::min<NSUInteger>(
                merge_sparse_pipeline_.maxTotalThreadsPerThreadgroup, 256);
            if (merge_width == 0) merge_width = 1;
            const NSUInteger merge_groups =
                (static_cast<NSUInteger>(keys.size()) + merge_width - 1) /
                merge_width;
            [merge_encoder dispatchThreadgroups:MTLSizeMake(merge_groups, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(merge_width, 1, 1)];
            [merge_encoder endEncoding];
            [command commit];

            const std::uint64_t id = next_id_++;
            pending_[id] = PendingWork{command, nil, output_buffer, nil,
                                       staging_buffer, request.output,
                                       dest_min, span, false, dests_buffer,
                                       deltas_buffer, keys_buffer};
            ++stat_submissions_;
            stat_iterations_ += count;
            stat_bytes_transferred_ += static_cast<long long>(
                (dests.size() + deltas.size() + keys.size()) *
                    sizeof(std::uint64_t) +
                2 * span_bytes);
            token.id = id;
            token.state = ExecutionCompletion::Pending;
        }
        return true;
    }

    id<MTLBuffer> ensure_u64_buffer(__strong id<MTLBuffer>& cache,
                                    std::size_t& capacity_elements,
                                    std::size_t elements) {
        if (!cache || capacity_elements < elements || !pending_.empty()) {
            std::size_t capacity = 1;
            while (capacity < elements) capacity *= 2;
            id<MTLBuffer> buffer =
                [device_ newBufferWithLength:capacity * sizeof(std::uint64_t)
                                     options:MTLResourceStorageModeShared];
            if (!buffer) return nil;
            cache = buffer;
            capacity_elements = capacity;
        }
        return cache;
    }

    // Grow-only buffer caches. PendingWork retains the buffer it
    // uses, so replacing a cache entry never invalidates in-flight
    // work. The executor calls backends serially under the lease
    // ownership lock, so the caches need no synchronisation (same
    // contract the pending_ map has always relied on).
    id<MTLBuffer> ensure_index_buffer(std::size_t bytes) {
        if (!cached_index_ || cached_index_.length < bytes ||
            !pending_.empty()) {
            id<MTLBuffer> buffer = [device_ newBufferWithLength:bytes
                                                       options:MTLResourceStorageModeShared];
            if (!buffer) return nil;
            cached_index_ = buffer;
        }
        return cached_index_;
    }

    id<MTLBuffer> ensure_output_buffer(std::size_t elements) {
        if (!cached_output_ || cached_output_elements_ < elements ||
            !pending_.empty()) {
            // Fresh allocations (pipelining) size to the need, not
            // cached*2: doubling on every in-flight submit grows
            // capacity exponentially. Sequential growth still lands
            // on a pow2 >= elements via the loop below.
            std::size_t capacity = 1;
            while (capacity < elements) capacity *= 2;
            id<MTLBuffer> buffer =
                [device_ newBufferWithLength:capacity * sizeof(std::uint64_t)
                                     options:MTLResourceStorageModeShared];
            if (!buffer) return nil;
            cached_output_ = buffer;
            cached_output_elements_ = capacity;
        }
        return cached_output_;
    }

    id<MTLBuffer> ensure_staging_buffer(std::size_t elements) {
        if (!cached_staging_ || cached_staging_elements_ < elements ||
            !pending_.empty()) {
            std::size_t capacity = 1;
            while (capacity < elements) capacity *= 2;
            id<MTLBuffer> buffer =
                [device_ newBufferWithLength:capacity * sizeof(std::uint64_t)
                                     options:MTLResourceStorageModeShared];
            if (!buffer) return nil;
            cached_staging_ = buffer;
            cached_staging_elements_ = capacity;
        }
        return cached_staging_;
    }

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    // Multi-queue submissions (Tier-4/5): round-robin by submit
    // counter so independent batches can be in flight on different
    // queues at once. Single-queue instances always pick queue 0.
    std::vector<id<MTLCommandQueue>> queues_;
    std::size_t submit_counter_ = 0;
    id<MTLCommandQueue> next_queue() {
        return queues_[(submit_counter_++) % queues_.size()];
    }
    id<MTLComputePipelineState> cf_pipeline_ = nil;
    id<MTLComputePipelineState> atomic_pipeline_ = nil;
    id<MTLComputePipelineState> stage_pipeline_ = nil;
    id<MTLComputePipelineState> merge_pipeline_ = nil;
    id<MTLComputePipelineState> stage_sparse_pipeline_ = nil;
    id<MTLComputePipelineState> merge_sparse_pipeline_ = nil;
    long long stat_submissions_ = 0;
    long long stat_iterations_ = 0;
    long long stat_bytes_transferred_ = 0;
    bool resident_mode_ = false;
    bool resident_output_valid_ = false;
    SlDataSpan resident_output_;
    long long resident_dest_min_ = 0;
    long long resident_span_ = 0;
    bool resident_index_valid_ = false;
    SlIntSpan resident_index_;
    long long resident_begin_ = 0;
    long long resident_end_ = 0;
    id<MTLBuffer> cached_dests_ = nil;
    std::size_t cached_dests_elements_ = 0;
    id<MTLBuffer> cached_deltas_ = nil;
    std::size_t cached_deltas_elements_ = 0;
    id<MTLBuffer> cached_keys_ = nil;
    std::size_t cached_keys_elements_ = 0;
    ComponentKind kind_ = ComponentKind::CpuClass;
    id<MTLBuffer> cached_index_ = nil;
    id<MTLBuffer> cached_output_ = nil;
    std::size_t cached_output_elements_ = 0;
    id<MTLBuffer> cached_staging_ = nil;
    std::size_t cached_staging_elements_ = 0;
    id<MTLBuffer> scale_buffer_ = nil;
    std::uint64_t next_id_ = 1;
    std::unordered_map<std::uint64_t, PendingWork> pending_;
};

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device,
                                          id<MTLLibrary> library,
                                          const char* function_name,
                                          std::string& why) {
    id<MTLFunction> function =
        [library newFunctionWithName:[NSString stringWithUTF8String:function_name]];
    if (!function) {
        why = std::string("Metal shader entry point was not found: ") +
              function_name;
        return nil;
    }
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) {
        why = "Metal pipeline creation failed";
        if (error) {
            why += ": ";
            why += error.localizedDescription.UTF8String;
        }
        return nil;
    }
    return pipeline;
}

}  // namespace

namespace {

struct MetalPipelines {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> cf = nil;
    id<MTLComputePipelineState> atomic = nil;
    id<MTLComputePipelineState> stage = nil;
    id<MTLComputePipelineState> merge = nil;
    id<MTLComputePipelineState> stage_sparse = nil;
    id<MTLComputePipelineState> merge_sparse = nil;
    id<MTLComputePipelineState> fp_partial = nil;
    id<MTLComputePipelineState> fp_gather = nil;
    id<MTLComputePipelineState> fp_tree = nil;
    id<MTLComputePipelineState> fp_finish = nil;
    id<MTLComputePipelineState> fp_seg_partial = nil;
    id<MTLComputePipelineState> fp_seg_combine = nil;
};

// Load (or reuse the cached) pipeline set for the default device.
// Compiled pipelines are cached per device across factory calls:
// shader compilation is the expensive part, and several backends
// may be created over a process lifetime (tests, repeated runs).
// Keyed by registryID when available.
bool load_metal_pipelines(MetalPipelines& out, std::string& why) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            why = "no Metal device is available";
            return false;
        }
        static MetalPipelines cached;
        static std::uint64_t cached_registry_id = 0;
        const std::uint64_t registry_id = device.registryID;
        if (cached.device == device ||
            (cached.cf && cached_registry_id == registry_id &&
             registry_id != 0)) {
            out = cached;
            return true;
        }
        NSError* error = nil;
        id<MTLLibrary> library = [device
            newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                         options:nil
                           error:&error];
        if (!library) {
            why = "Metal shader compilation failed";
            if (error) {
                why += ": ";
                why += error.localizedDescription.UTF8String;
            }
            return false;
        }
        MetalPipelines loaded;
        loaded.device = device;
        loaded.cf = make_pipeline(device, library, "sl_indirect_add", why);
        if (!loaded.cf) return false;
        loaded.atomic = make_pipeline(device, library,
                                      "sl_indirect_add_atomic", why);
        if (!loaded.atomic) return false;
        loaded.stage = make_pipeline(device, library, "sl_stage_add", why);
        if (!loaded.stage) return false;
        loaded.merge = make_pipeline(device, library, "sl_stage_merge", why);
        if (!loaded.merge) return false;
        loaded.stage_sparse =
            make_pipeline(device, library, "sl_stage_sparse", why);
        if (!loaded.stage_sparse) return false;
        loaded.merge_sparse =
            make_pipeline(device, library, "sl_merge_sparse", why);
        if (!loaded.merge_sparse) return false;
        loaded.fp_partial =
            make_pipeline(device, library, "sl_fp_partial", why);
        if (!loaded.fp_partial) return false;
        loaded.fp_gather =
            make_pipeline(device, library, "sl_fp_gather", why);
        if (!loaded.fp_gather) return false;
        loaded.fp_tree =
            make_pipeline(device, library, "sl_fp_tree_round", why);
        if (!loaded.fp_tree) return false;
        loaded.fp_finish =
            make_pipeline(device, library, "sl_fp_segment_finish", why);
        if (!loaded.fp_finish) return false;
        loaded.fp_seg_partial =
            make_pipeline(device, library, "sl_fp_seg_partial", why);
        if (!loaded.fp_seg_partial) return false;
        loaded.fp_seg_combine =
            make_pipeline(device, library, "sl_fp_seg_combine", why);
        if (!loaded.fp_seg_combine) return false;
        cached = loaded;
        cached_registry_id = registry_id;
        out = loaded;
        return true;
    }
}

std::unique_ptr<ExecutionBackend> make_metal_backend_of_kind(
    MetalBackend::ComponentKind kind, std::string& why,
    int queue_count = 1, bool resident = false) {
    @autoreleasepool {
        MetalPipelines pipelines;
        if (!load_metal_pipelines(pipelines, why)) return nullptr;
        id<MTLCommandQueue> queue = [pipelines.device newCommandQueue];
        if (!queue) {
            why = "Metal command queue creation failed";
            return nullptr;
        }
        id<MTLCommandQueue> extra_queue = nil;
        if (queue_count > 1) {
            extra_queue = [pipelines.device newCommandQueue];
            if (!extra_queue) {
                why = "Metal command queue creation failed";
                return nullptr;
            }
        }
        why.clear();
        return std::unique_ptr<ExecutionBackend>(new MetalBackend(
            pipelines.device, queue, pipelines.cf, pipelines.atomic,
            pipelines.stage, pipelines.merge, pipelines.stage_sparse,
            pipelines.merge_sparse, kind, extra_queue, resident));
    }
}

}  // namespace

std::unique_ptr<ExecutionBackend> make_metal_backend(std::string& why) {
    return make_metal_backend_of_kind(MetalBackend::ComponentKind::CpuClass,
                                      why);
}

std::unique_ptr<ExecutionBackend> make_metal_staged_backend(
    std::string& why) {
    return make_metal_backend_of_kind(
        MetalBackend::ComponentKind::NearMemoryClass, why);
}

std::unique_ptr<ExecutionBackend> make_metal_pipelined_backend(
    std::string& why) {
    return make_metal_backend_of_kind(
        MetalBackend::ComponentKind::CpuClass, why,
        /*queue_count=*/2);
}

std::unique_ptr<ExecutionBackend> make_metal_resident_backend(
    std::string& why) {
    return make_metal_backend_of_kind(
        MetalBackend::ComponentKind::CpuClass, why,
        /*queue_count=*/1, /*resident=*/true);
}

// Span-native core (mirrors the NVPTX FP runners): operates
// in place on the caller's output span; no host temp copies of
// the index or output buffers. Only the touched destination
// span is written back from the device buffer.
static bool run_metal_fp_reproducible_span(const int* index,
                                           std::size_t index_count,
                                           float* output_data,
                                           std::size_t output_size,
                                           int work_scale,
                                           std::string& why) {
    @autoreleasepool {
        if (output_size == 0 || output_data == nullptr) {
            why = "FP reproducible run has an empty output buffer";
            return false;
        }
        if (index_count == 0) {
            why.clear();
            return true;
        }
        if (index == nullptr) {
            why = "FP reproducible run has a null index stream";
            return false;
        }
        if (index_count > 0xffffffffULL) {
            why = "FP reproducible run exceeds the 32-bit dispatch limit";
            return false;
        }
        long long dest_min = static_cast<long long>(output_size);
        long long dest_max = -1;
        for (std::size_t i = 0; i < index_count; ++i) {
            const int dest = index[i];
            if (dest < 0 ||
                dest >= static_cast<long long>(output_size)) {
                why = "FP reproducible destination outside the output";
                return false;
            }
            dest_min = std::min(dest_min, static_cast<long long>(dest));
            dest_max = std::max(dest_max, static_cast<long long>(dest));
        }
        const long long span = dest_max - dest_min + 1;

        // Canonical order: sort (destination, iteration) pairs so
        // each destination's slice is summed in iteration order.
        std::vector<std::pair<std::uint64_t, std::uint32_t>> pairs;
        pairs.reserve(index_count);
        for (std::size_t i = 0; i < index_count; ++i) {
            pairs.emplace_back(
                static_cast<std::uint64_t>(index[i] - dest_min),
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

        MetalPipelines pipelines;
        if (!load_metal_pipelines(pipelines, why)) return false;
        id<MTLCommandQueue> queue = [pipelines.device newCommandQueue];
        if (!queue) {
            why = "Metal command queue creation failed";
            return false;
        }
        const std::size_t count = index_count;
        id<MTLBuffer> index_buffer =
            [pipelines.device newBufferWithBytes:index
                                           length:count * sizeof(int)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> partials_buffer =
            [pipelines.device newBufferWithLength:count * sizeof(float)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> order_buffer =
            [pipelines.device newBufferWithBytes:order.data()
                                           length:order.size() * sizeof(std::uint32_t)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> keys_buffer =
            [pipelines.device newBufferWithBytes:keys.data()
                                           length:keys.size() * sizeof(std::uint64_t)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> starts_buffer =
            [pipelines.device newBufferWithBytes:seg_starts.data()
                                           length:seg_starts.size() * sizeof(std::uint32_t)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> output_buffer =
            [pipelines.device newBufferWithBytes:output_data + dest_min
                                           length:static_cast<std::size_t>(span) * sizeof(float)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> sorted_a =
            [pipelines.device newBufferWithLength:count * sizeof(float)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> sorted_b =
            [pipelines.device newBufferWithLength:count * sizeof(float)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> seg_of_buffer =
            [pipelines.device newBufferWithBytes:seg_of.data()
                                           length:seg_of.size() * sizeof(std::uint32_t)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> pos_buffer =
            [pipelines.device newBufferWithBytes:pos_in_seg.data()
                                           length:pos_in_seg.size() * sizeof(std::uint32_t)
                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> lens_buffer =
            [pipelines.device newBufferWithBytes:seg_lens.data()
                                           length:seg_lens.size() * sizeof(std::uint32_t)
                                          options:MTLResourceStorageModeShared];
        if (!index_buffer || !partials_buffer || !order_buffer ||
            !keys_buffer || !starts_buffer || !output_buffer ||
            !sorted_a || !sorted_b || !seg_of_buffer || !pos_buffer ||
            !lens_buffer) {
            why = "Metal buffer allocation failed";
            return false;
        }

        const std::uint32_t gpu_work_scale = static_cast<std::uint32_t>(
            std::max(0, work_scale));
        const std::uint32_t gpu_count = static_cast<std::uint32_t>(count);
        const std::uint32_t gpu_segments =
            static_cast<std::uint32_t>(keys.size());

        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) {
            why = "Metal command encoding failed";
            return false;
        }
        id<MTLComputeCommandEncoder> partial_encoder =
            [command computeCommandEncoder];
        if (!partial_encoder) {
            why = "Metal command encoding failed";
            return false;
        }
        [partial_encoder setComputePipelineState:pipelines.fp_partial];
        [partial_encoder setBuffer:index_buffer offset:0 atIndex:0];
        [partial_encoder setBuffer:partials_buffer offset:0 atIndex:1];
        [partial_encoder setBytes:&gpu_work_scale
                           length:sizeof(gpu_work_scale)
                           atIndex:2];
        [partial_encoder setBytes:&gpu_count
                           length:sizeof(gpu_count)
                           atIndex:3];
        NSUInteger width = std::min<NSUInteger>(
            pipelines.fp_partial.maxTotalThreadsPerThreadgroup, 256);
        if (width == 0) width = 1;
        const NSUInteger groups = (count + width - 1) / width;
        [partial_encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [partial_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [partial_encoder endEncoding];

        // Gather partials into sorted order.
        {
            id<MTLComputeCommandEncoder> gather_encoder =
                [command computeCommandEncoder];
            if (!gather_encoder) {
                why = "Metal command encoding failed";
                return false;
            }
            [gather_encoder setComputePipelineState:pipelines.fp_gather];
            [gather_encoder setBuffer:order_buffer offset:0 atIndex:0];
            [gather_encoder setBuffer:partials_buffer offset:0 atIndex:1];
            [gather_encoder setBuffer:sorted_a offset:0 atIndex:2];
            [gather_encoder setBytes:&gpu_count
                              length:sizeof(gpu_count)
                              atIndex:3];
            NSUInteger gather_width = std::min<NSUInteger>(
                pipelines.fp_gather.maxTotalThreadsPerThreadgroup, 256);
            if (gather_width == 0) gather_width = 1;
            const NSUInteger gather_groups =
                (count + gather_width - 1) / gather_width;
            [gather_encoder dispatchThreadgroups:MTLSizeMake(gather_groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(gather_width, 1, 1)];
            [gather_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [gather_encoder endEncoding];
        }
        // Fixed-shape pairwise tree rounds (offsets 1, 2, 4, ...),
        // ping-ponging between the two sorted buffers. The shape
        // depends only on segment lengths, so the association --
        // and hence every rounded result -- is identical for any
        // thread count or scheduling.
        id<MTLBuffer> current = sorted_a;
        id<MTLBuffer> next_buffer = sorted_b;
        for (std::uint32_t offset = 1; offset < max_segment;
             offset <<= 1) {
            id<MTLComputeCommandEncoder> round_encoder =
                [command computeCommandEncoder];
            if (!round_encoder) {
                why = "Metal command encoding failed";
                return false;
            }
            [round_encoder setComputePipelineState:pipelines.fp_tree];
            [round_encoder setBuffer:current offset:0 atIndex:0];
            [round_encoder setBuffer:next_buffer offset:0 atIndex:1];
            [round_encoder setBuffer:seg_of_buffer offset:0 atIndex:2];
            [round_encoder setBuffer:pos_buffer offset:0 atIndex:3];
            [round_encoder setBuffer:lens_buffer offset:0 atIndex:4];
            [round_encoder setBytes:&offset
                             length:sizeof(offset)
                             atIndex:5];
            [round_encoder setBytes:&gpu_count
                             length:sizeof(gpu_count)
                             atIndex:6];
            NSUInteger round_width = std::min<NSUInteger>(
                pipelines.fp_tree.maxTotalThreadsPerThreadgroup, 256);
            if (round_width == 0) round_width = 1;
            const NSUInteger round_groups =
                (count + round_width - 1) / round_width;
            [round_encoder dispatchThreadgroups:MTLSizeMake(round_groups, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(round_width, 1, 1)];
            [round_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [round_encoder endEncoding];
            std::swap(current, next_buffer);
        }
        // Finish: output[key] += segment total (one thread/segment).
        {
            id<MTLComputeCommandEncoder> finish_encoder =
                [command computeCommandEncoder];
            if (!finish_encoder) {
                why = "Metal command encoding failed";
                return false;
            }
            [finish_encoder setComputePipelineState:pipelines.fp_finish];
            [finish_encoder setBuffer:keys_buffer offset:0 atIndex:0];
            [finish_encoder setBuffer:current offset:0 atIndex:1];
            [finish_encoder setBuffer:starts_buffer offset:0 atIndex:2];
            [finish_encoder setBuffer:output_buffer offset:0 atIndex:3];
            [finish_encoder setBytes:&gpu_segments
                              length:sizeof(gpu_segments)
                              atIndex:4];
            NSUInteger finish_width = std::min<NSUInteger>(
                pipelines.fp_finish.maxTotalThreadsPerThreadgroup, 256);
            if (finish_width == 0) finish_width = 1;
            const NSUInteger finish_groups =
                (static_cast<NSUInteger>(keys.size()) + finish_width - 1) /
                finish_width;
            [finish_encoder dispatchThreadgroups:MTLSizeMake(finish_groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(finish_width, 1, 1)];
            [finish_encoder endEncoding];
        }
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            why = "Metal FP reproducible command buffer did not complete";
            if (command.error) {
                why += ": ";
                why += command.error.localizedDescription.UTF8String;
            }
            return false;
        }
        std::memcpy(output_data + dest_min, output_buffer.contents,
                    static_cast<std::size_t>(span) * sizeof(float));
        why.clear();
        return true;
    }
}

// Out-of-place public API: thin wrapper over the span-native
// core (result starts as a copy of initial, exactly as before).
bool run_metal_fp_reproducible(const std::vector<int>& index,
                               const std::vector<float>& initial,
                               std::vector<float>& result,
                               int work_scale, std::string& why) {
    if (initial.empty()) {
        why = "FP reproducible run has an empty output buffer";
        return false;
    }
    result = initial;
    return run_metal_fp_reproducible_span(
        index.data(), index.size(), result.data(), result.size(),
        work_scale, why);
}

std::unique_ptr<ExecutionBackend> make_metal_conflict_free_backend(
    std::string& why) {
    return make_metal_backend(why);
}

namespace {

// ASan container annotations poison the capacity tail of libc++
// vectors; the Metal driver then memcpys the valid [data, data+size)
// range from uninstrumented code and ASan reports a container
// overflow on the (valid) read. Unpoison exactly the valid range
// before handing it to the driver. No-op without ASan.
#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    include <sanitizer/asan_interface.h>
#  endif
#endif
inline void sl_asan_unpoison_container(const void* ptr, std::size_t bytes) {
#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
    if (ptr && bytes) {
        const char* begin = static_cast<const char*>(ptr);
        // (beg, end, old_mid, new_mid): mark [beg, end) valid.
        __sanitizer_annotate_contiguous_container(begin, begin + bytes,
                                                  begin, begin + bytes);
    }
#else
    (void)ptr;
    (void)bytes;
#endif
#else
    (void)ptr;
    (void)bytes;
#endif
}

// Plan D Phase 4: execute a certified segment plan on Metal.
// sorted_deltas are already in plan order; keys are absolute
// destinations; seg_modes use kernel codes (2=Partial4, 3=Neumaier).
// Span-native: reads caller spans directly and writes results
// back into the caller's output span in place (no host temp
// copies of the output/delta buffers).
bool run_metal_fp_plan(const float* sorted_deltas, std::size_t sorted_count,
                       const std::uint32_t* seg_starts,
                       std::size_t starts_count,
                       const std::uint32_t* seg_modes,
                       const std::uint64_t* keys, std::size_t seg_count_in,
                       float* output_data, std::size_t output_size,
                       std::string& why) {
    @autoreleasepool {
        if (output_size == 0 || output_data == nullptr) {
            why = "FP plan run has an empty output buffer";
            return false;
        }
        if (seg_count_in == 0) { why.clear(); return true; }
        MetalPipelines pipelines;
        if (!load_metal_pipelines(pipelines, why)) return false;
        id<MTLCommandQueue> queue = [pipelines.device newCommandQueue];
        if (!queue) {
            why = "Metal command queue creation failed";
            return false;
        }
        auto make_buf = [&](const void* data, std::size_t bytes) {
            if (data) sl_asan_unpoison_container(data, bytes);
            return data
                ? [pipelines.device newBufferWithBytes:data length:bytes
                        options:MTLResourceStorageModeShared]
                : [pipelines.device newBufferWithLength:bytes
                        options:MTLResourceStorageModeShared];
        };
        id<MTLBuffer> b_sorted = make_buf(sorted_deltas,
            sorted_count * sizeof(float));
        id<MTLBuffer> b_starts = make_buf(seg_starts,
            starts_count * sizeof(std::uint32_t));
        id<MTLBuffer> b_modes = make_buf(seg_modes,
            seg_count_in * sizeof(std::uint32_t));
        id<MTLBuffer> b_keys = make_buf(keys,
            seg_count_in * sizeof(std::uint64_t));
        id<MTLBuffer> b_out = make_buf(output_data,
            output_size * sizeof(float));
        id<MTLBuffer> b_scratch = make_buf(nullptr,
            seg_count_in * 4 * sizeof(float));
        if (!b_sorted || !b_starts || !b_modes || !b_keys || !b_out ||
            !b_scratch) {
            why = "Metal FP plan buffer allocation failed";
            return false;
        }
        const std::uint32_t seg_count =
            static_cast<std::uint32_t>(seg_count_in);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (!cmd) {
            why = "Metal FP plan command encoding failed";
            return false;
        }
        NSUInteger width = std::min<NSUInteger>(
            pipelines.fp_seg_partial.maxTotalThreadsPerThreadgroup, 256);
        if (width == 0) width = 1;
        const NSUInteger groups = (seg_count + width - 1) / width;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipelines.fp_seg_partial];
        [enc setBuffer:b_sorted offset:0 atIndex:0];
        [enc setBuffer:b_starts offset:0 atIndex:1];
        [enc setBuffer:b_modes offset:0 atIndex:2];
        [enc setBuffer:b_scratch offset:0 atIndex:3];
        [enc setBytes:&seg_count length:sizeof(seg_count) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc endEncoding];
        // Separate dispatch = hard materialisation boundary: the
        // combine tree below cannot be reassociated into the
        // partials kernel (observed otherwise: Apple compiler
        // regroups (a0+a1)+(a2+a3), breaking CPU bitwise parity).
        id<MTLComputeCommandEncoder> enc2 = [cmd computeCommandEncoder];
        [enc2 setComputePipelineState:pipelines.fp_seg_combine];
        [enc2 setBuffer:b_scratch offset:0 atIndex:0];
        [enc2 setBuffer:b_modes offset:0 atIndex:1];
        [enc2 setBuffer:b_keys offset:0 atIndex:2];
        [enc2 setBuffer:b_out offset:0 atIndex:3];
        [enc2 setBytes:&seg_count length:sizeof(seg_count) atIndex:4];
        [enc2 dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [enc2 endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            why = "Metal FP plan command buffer did not complete";
            if (cmd.error)
                why += ": " + std::string(
                    cmd.error.localizedDescription.UTF8String);
            return false;
        }
        std::memcpy(output_data, b_out.contents,
                    output_size * sizeof(float));
        why.clear();
        return true;
    }
}

class MetalFpBackend final : public FloatExecutionBackend {
public:
    const Component& component() const override {
        static Component relaxed = [] {
            Component cpu = make_cpu_component();
            cpu.name = "metal_fp";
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
    bool supports_fp_partial4() const override { return false; }
    bool supports_fp_tree() const override { return false; }
    bool fp_bitwise_deterministic() const override { return false; }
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
            // Plan D Phase 4: certified per-segment modes. Only
            // Partial4/Neumaier are supported on Metal (no fp64 in
            // MSL; executor preflight filters the ladder by
            // supports_fp64_accum()). Anything else fails closed.
            const FpSegmentPlan& plan = *request.plan;
            std::vector<std::uint32_t> modes;
            modes.reserve(plan.seg_dest.size());
            for (FpMode m : plan.seg_mode) {
                if (m == FpMode::Partial4) modes.push_back(2);
                else if (m == FpMode::Neumaier) modes.push_back(3);
                else {
                    why = "Metal FP plan mode unsupported";
                    token.state = ExecutionCompletion::Failed;
                    return false;
                }
            }
            std::vector<float> sorted;
            sorted.reserve(plan.order.size());
            for (std::uint32_t off : plan.order) {
                const long long i = request.begin + off;
                sorted.push_back(request.deltas
                    ? (*request.deltas)[static_cast<std::size_t>(i)]
                    : static_cast<float>(work(i, request.requirements->work_scale)) *
                          0.0009765625f);
            }
            std::vector<std::uint64_t> keys;
            keys.reserve(plan.seg_dest.size());
            for (int d : plan.seg_dest)
                keys.push_back(static_cast<std::uint64_t>(d));
            // Span-native: plan runner reads/writes caller spans
            // in place (sorted deltas/modes/keys are small derived
            // host arrays, not caller-buffer copies).
            if (!run_metal_fp_plan(sorted.data(), sorted.size(),
                                   plan.seg_starts.data(),
                                   plan.seg_starts.size(),
                                   modes.data(), keys.data(), keys.size(),
                                   request.output.data,
                                   request.output.size, why)) {
                token.state = ExecutionCompletion::Failed;
                return false;
            }
            token.state = ExecutionCompletion::Completed;
            return true;
        }
        // Span-native legacy path: no subindex/output temp copies.
        if (!run_metal_fp_reproducible_span(
                request.index.data +
                    static_cast<std::size_t>(request.begin),
                static_cast<std::size_t>(request.end - request.begin),
                request.output.data, request.output.size,
                request.requirements->work_scale, why)) {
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
            why = "synchronous Metal FP request did not complete";
            return false;
        }
        return true;
    }
};

}  // namespace

std::unique_ptr<FloatExecutionBackend> make_metal_fp_backend(
    std::string& why) {
    MetalPipelines pipelines;
    if (!load_metal_pipelines(pipelines, why)) return nullptr;
    why.clear();
    return std::unique_ptr<FloatExecutionBackend>(new MetalFpBackend());
}

std::string metal_backend_description() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return std::string();
        const char* name = device.name.UTF8String;
        return name ? std::string(name) : std::string();
    }
}

bool query_metal_backend_stats(ExecutionBackend* backend,
                               MetalBackendStats& out) {
    MetalBackend* metal = dynamic_cast<MetalBackend*>(backend);
    if (!metal) return false;
    metal->backend_stats(out.submissions, out.iterations,
                         out.bytes_transferred);
    return true;
}

#endif  // __APPLE__
