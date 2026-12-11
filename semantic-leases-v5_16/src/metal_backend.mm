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
#undef Component

#include "semantic_leases.hpp"

#if defined(__APPLE__)

#include <cstring>
#include <unordered_map>

namespace {

const char* kShaderSource = R"METAL(
#include <metal_stdlib>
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
    uint* lo_word = (uint*)&words[2 * local];
    uint* hi_word = (uint*)&words[2 * local + 1];
    const uint old_lo = atomic_fetch_add((device atomic_uint*)lo_word, lo_delta);
    const uint carry =
        (lo_delta != 0 && old_lo > 0xffffffffu - lo_delta) ? 1u : 0u;
    atomic_fetch_add((device atomic_uint*)hi_word, hi_delta + carry);
}

kernel void sl_indirect_add(device const int* index [[buffer(0)]],
                            device ulong* output [[buffer(1)]],
                            constant uint& work_scale [[buffer(2)]],
                            constant uint& count [[buffer(3)]],
                            constant uint& begin [[buffer(4)]],
                            constant ulong& dest_min [[buffer(5)]],
                            constant ulong& span [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const ulong local = ulong(index[gid]) - dest_min;
    if (local >= span) return;  // outside the authorised span
    const ulong i = ulong(begin) + ulong(gid);
    output[local] += sl_work(i, work_scale);
}

kernel void sl_indirect_add_atomic(device const int* index [[buffer(0)]],
                                   device atomic_uint* output [[buffer(1)]],
                                   constant uint& work_scale [[buffer(2)]],
                                   constant uint& count [[buffer(3)]],
                                   constant uint& begin [[buffer(4)]],
                                   constant ulong& dest_min [[buffer(5)]],
                                   constant ulong& span [[buffer(6)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const ulong local = ulong(index[gid]) - dest_min;
    if (local >= span) return;  // outside the authorised span
    const ulong i = ulong(begin) + ulong(gid);
    sl_atomic_add_pair(output, local, sl_work(i, work_scale));
}

// Staged execution: accumulate into a zeroed dense staging buffer
// (same atomic-pair decomposition), then a merge kernel adds the
// staging span into the output slice. This mirrors the CPU
// near-memory model's dense strategy on device.
kernel void sl_stage_add(device const int* index [[buffer(0)]],
                         device atomic_uint* staging [[buffer(1)]],
                         constant uint& work_scale [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         constant uint& begin [[buffer(4)]],
                         constant ulong& dest_min [[buffer(5)]],
                         constant ulong& span [[buffer(6)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const ulong local = ulong(index[gid]) - dest_min;
    if (local >= span) return;
    const ulong i = ulong(begin) + ulong(gid);
    sl_atomic_add_pair(staging, local, sl_work(i, work_scale));
}

kernel void sl_stage_merge(device const ulong* staging [[buffer(0)]],
                           device ulong* output [[buffer(1)]],
                           constant ulong& span [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= span) return;
    output[gid] += staging[gid];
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
    sl_atomic_add_pair(staging, lo, deltas[gid]);
}

kernel void sl_merge_sparse(device const ulong* keys [[buffer(0)]],
                            device const ulong* staging [[buffer(1)]],
                            device ulong* output [[buffer(2)]],
                            constant ulong& key_count [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= key_count) return;
    output[keys[gid]] += staging[gid];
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
)METAL";

struct PendingWork {
    id<MTLCommandBuffer> command = nil;
    id<MTLBuffer> index_buffer = nil;
    id<MTLBuffer> output_buffer = nil;
    id<MTLBuffer> scale_buffer = nil;
    id<MTLBuffer> staging_buffer = nil;
    Data* output = nullptr;
    long long dest_min = 0;
    long long span = 0;
    bool copied_back = false;
    // Sparse staging buffers (retained for in-flight submissions).
    id<MTLBuffer> dests_buffer = nil;
    id<MTLBuffer> deltas_buffer = nil;
    id<MTLBuffer> keys_buffer = nil;
};

// Shared request validation + destination-span resolution for every
// Metal submission path (direct, dense staged, sparse staged).
struct ResolvedMetalRequest {
    long long count = 0;
    long long dest_min = 0;
    long long span = 0;
};

bool resolve_metal_request(const ExecutionRequest& request,
                           ResolvedMetalRequest& out, std::string& why) {
    if (!request.requirements || !request.index || !request.output) {
        why = "Metal submission is missing a request buffer";
        return false;
    }
    if (request.begin < 0 || request.end < request.begin ||
        request.end > static_cast<long long>(request.index->size())) {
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
    if (request.output->empty()) {
        why = "Metal submission has an empty output buffer";
        return false;
    }
    // Resolve the destination span this submission may touch. The
    // executor passes the certificate span (or the union span of a
    // conflict-free batch); a zero span means the caller authorised
    // the whole output (direct submissions).
    out.dest_min = 0;
    out.span = static_cast<long long>(request.output->size());
    if (request.destination_span > 0) {
        out.dest_min = request.destination_min;
        out.span = request.destination_span;
        if (out.dest_min < 0 || out.span <= 0 ||
            out.dest_min + out.span >
                static_cast<long long>(request.output->size())) {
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
                 id<MTLCommandQueue> extra_queue = nil)
        : device_(device),
          queue_(queue),
          cf_pipeline_(cf_pipeline),
          atomic_pipeline_(atomic_pipeline),
          stage_pipeline_(stage_pipeline),
          merge_pipeline_(merge_pipeline),
          stage_sparse_pipeline_(stage_sparse_pipeline),
          merge_sparse_pipeline_(merge_sparse_pipeline),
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
            std::memcpy(index_buffer.contents,
                        request.index->data() + request.begin, index_bytes);

            const std::size_t span_bytes =
                static_cast<std::size_t>(span) * sizeof(std::uint64_t);
            std::memcpy(output_buffer.contents,
                        request.output->data() + dest_min, span_bytes);

            const std::uint32_t work_scale = static_cast<std::uint32_t>(
                std::max(0, request.requirements->work_scale));
            std::memcpy(scale_buffer_.contents, &work_scale,
                        sizeof(work_scale));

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

            NSUInteger width = std::min<NSUInteger>(
                pipeline.maxTotalThreadsPerThreadgroup, 256);
            if (width == 0) width = 1;
            const NSUInteger groups =
                (static_cast<NSUInteger>(count) + width - 1) / width;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [encoder endEncoding];
            [command commit];

            const std::uint64_t id = next_id_++;
            pending_[id] = PendingWork{command, index_buffer, output_buffer,
                                       scale_buffer_, nil, request.output,
                                       dest_min, span};
            ++stat_submissions_;
            stat_iterations_ += count;
            stat_bytes_transferred_ +=
                static_cast<long long>(index_bytes + 2 * span_bytes);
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
                static_cast<long long>(work.output->size())) {
            why = "Metal output span is no longer valid";
            return false;
        }
        const std::size_t span_bytes =
            static_cast<std::size_t>(work.span) * sizeof(std::uint64_t);
        std::memcpy(work.output->data() + work.dest_min,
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
                        request.index->data() + request.begin, index_bytes);
            std::memcpy(output_buffer.contents,
                        request.output->data() + dest_min, span_bytes);
            std::memset(staging_buffer.contents, 0, span_bytes);
            const std::uint32_t work_scale = static_cast<std::uint32_t>(
                std::max(0, request.requirements->work_scale));
            std::memcpy(scale_buffer_.contents, &work_scale,
                        sizeof(work_scale));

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
                                       request.output, dest_min, span};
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
            const long long dest =
                static_cast<long long>((*request.index)[static_cast<std::size_t>(i)]);
            if (dest < dest_min || dest >= dest_min + span) {
                why = "Metal staged destination outside the authorised span";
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
                        request.output->data() + dest_min, span_bytes);

            id<MTLCommandBuffer> command = [next_queue() commandBuffer];
            if (!command) {
                why = "Metal command encoding failed";
                return false;
            }
            const std::uint64_t gpu_keys =
                static_cast<std::uint64_t>(keys.size());
            const std::uint64_t gpu_count =
                static_cast<std::uint64_t>(count);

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
            NSUInteger stage_width = std::min<NSUInteger>(
                stage_sparse_pipeline_.maxTotalThreadsPerThreadgroup, 256);
            if (stage_width == 0) stage_width = 1;
            const NSUInteger stage_groups =
                (static_cast<NSUInteger>(count) + stage_width - 1) /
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
            std::size_t capacity = capacity_elements ? capacity_elements * 2
                                                     : elements;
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
            std::size_t capacity = cached_output_elements_ ? cached_output_elements_ * 2
                                                           : elements;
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
            std::size_t capacity = cached_staging_elements_
                                       ? cached_staging_elements_ * 2
                                       : elements;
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
        cached = loaded;
        cached_registry_id = registry_id;
        out = loaded;
        return true;
    }
}

std::unique_ptr<ExecutionBackend> make_metal_backend_of_kind(
    MetalBackend::ComponentKind kind, std::string& why,
    int queue_count = 1) {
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
            pipelines.merge_sparse, kind, extra_queue));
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

bool run_metal_fp_reproducible(const std::vector<int>& index,
                               const std::vector<float>& initial,
                               std::vector<float>& result,
                               int work_scale, std::string& why) {
    @autoreleasepool {
        if (initial.empty()) {
            why = "FP reproducible run has an empty output buffer";
            return false;
        }
        result = initial;
        if (index.empty()) {
            why.clear();
            return true;
        }
        if (index.size() > 0xffffffffULL) {
            why = "FP reproducible run exceeds the 32-bit dispatch limit";
            return false;
        }
        long long dest_min = initial.size();
        long long dest_max = -1;
        for (int dest : index) {
            if (dest < 0 ||
                dest >= static_cast<long long>(initial.size())) {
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
        pairs.reserve(index.size());
        for (std::size_t i = 0; i < index.size(); ++i) {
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
        const std::size_t count = index.size();
        id<MTLBuffer> index_buffer =
            [pipelines.device newBufferWithBytes:index.data()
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
            [pipelines.device newBufferWithBytes:initial.data() + dest_min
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
        std::memcpy(result.data() + dest_min, output_buffer.contents,
                    static_cast<std::size_t>(span) * sizeof(float));
        why.clear();
        return true;
    }
}

std::unique_ptr<ExecutionBackend> make_metal_conflict_free_backend(
    std::string& why) {
    return make_metal_backend(why);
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
