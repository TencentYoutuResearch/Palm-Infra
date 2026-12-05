#include "backends/metal/matmul_ops.h"

#include "backends/metal/buffer_pool.h"
#include "backends/metal/command_context.h"
#include "backends/metal/dispatch_tuning.h"
#include "backends/metal/pipeline_cache.h"
#include "backends/metal/resource_store.h"
#include "kernels/metal/metal_common.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include "runtime/backend.h"
#include <cstdio>
#include <cstdlib>

namespace {

id<MTLBuffer> buffer_of(const Tensor *tensor) {
  return tensor && tensor->device.buffer
             ? (__bridge id<MTLBuffer>)tensor->device.buffer
             : nil;
}

id<MTLBuffer> scales_buffer_of(const Tensor *tensor) {
  return tensor && tensor->device.scales_buffer
             ? (__bridge id<MTLBuffer>)tensor->device.scales_buffer
             : nil;
}

int element_stride(const Tensor &tensor, int dimension) {
  return static_cast<int>(tensor.stride[dimension] / tensor.element_size());
}

uint element_offset(const Tensor &tensor) {
  return static_cast<uint>(tensor.device.offset / tensor.element_size());
}

} // namespace

MetalMatmulOps::MetalMatmulOps(MetalPipelineCache *pipelines,
                               MetalBufferPool *pool,
                               MetalCommandContext *commands,
                               MetalResourceStore *resources)
    : pipelines_(pipelines), pool_(pool), commands_(commands),
      resources_(resources) {}

bool MetalMatmulOps::dispatch(const GraphNode &node,
                              const std::vector<const Tensor *> &inputs,
                              Tensor *output,
                              id<MTLComputeCommandEncoder> encoder,
                              bool has_tensor,
                              std::string &profile_label) const {
  const OpParams &params = node.params;
  id<MTLComputeCommandEncoder> enc = encoder;
  auto grid1d = [&](int n) {
    constexpr NSUInteger threads = 256;
    const MTLSize group_size = MTLSizeMake(threads, 1, 1);
    const MTLSize group_count =
        MTLSizeMake((static_cast<NSUInteger>(n) + threads - 1) / threads, 1, 1);
    [enc dispatchThreadgroups:group_count threadsPerThreadgroup:group_size];
  };

  switch (node.op_type) {
  case OpType::MATMUL:
  case OpType::GEMV_SPARSE_A: {
    if(inputs.size()<2 || !inputs[0] || !inputs[1] || !output)return false;
    const Tensor &A = *inputs[0];
    const Tensor &B = *inputs[1];
    Tensor &C = *output;
    // Mirror kernel_matmul_fp32 exactly: A is [K(inner), M], B is the weight
    // stored logically [N, K] with shape[0]=N, shape[1]=K and K contiguous
    // (row stride = K elements), C is [N(inner), M].
    MatmulParams p{};
    p.M = (int)A.shape[1];
    p.K = (int)A.shape[0];
    p.N = (int)B.shape[0];
    p.a_offset = element_offset(A);
    p.b_offset = element_offset(B);
    p.c_offset = element_offset(C);
    p.a_row_stride = element_stride(A, 1); // elements between rows of A (>= K)
    p.b_row_stride = (int)B.shape[1];      // K: elements between weight rows
    p.c_row_stride = element_stride(C, 1); // elements between rows of C (>= N)
    // fused activation: params.i32[0]=Activation (0 NONE, 1 SILU).
    int act = params.i32.size() > 0 ? params.i32[0] : 0;
    p.activation = (act >= 0 && act <= 4) ? act : 0;
    p.act_n_begin = params.i32.size() > 1 ? params.i32[1] : 0;
    p.act_n_len = params.i32.size() > 2 ? params.i32[2] : -1;
    auto cast_activation_to_f16 = [&]() -> id<MTLBuffer> {
      const size_t bytes = (size_t)p.M * (size_t)p.K * sizeof(uint16_t);
      void *handle = pool_->acquire(bytes);
      id<MTLBuffer> result = (__bridge id<MTLBuffer>)handle;
      commands_->pending_free.push_back({handle, bytes});
      id<MTLComputePipelineState> ps =
          pipelines_->pipeline("matmul_cast_f32_to_f16");
      [enc setComputePipelineState:ps];
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:result offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      grid1d((p.M * p.K + 3) / 4);
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      return result;
    };
    if(B.prec==Precision::FP32) {
      if(A.prec!=Precision::FP32 || C.prec!=Precision::FP32 || !A.device.buffer ||
         !B.device.buffer || !C.device.buffer || p.K<1 || p.M<1 || p.N<1 || B.shape[1]!=p.K)return false;
      const bool tiled=p.M>=8 && p.N>=16 && p.K>=32;
      p.b_offset=0;
      [enc setComputePipelineState:pipelines_->pipeline(tiled?"matmul_f32_tiled":"matmul_f32_reference")];
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(tiled?(p.N+31)/32:p.N,tiled?(p.M+15)/16:p.M,1)
          threadsPerThreadgroup:MTLSizeMake(tiled?128:32,1,1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      profile_label="MATMUL_FP32";return true;
    }
    if(B.prec!=Precision::FP16 && B.prec!=Precision::INT8 &&
       B.prec!=Precision::INT4 && B.prec!=Precision::NVFP4)return false;
    if (B.prec == Precision::NVFP4) {
      if (!A.device.buffer || !B.device.buffer || !B.device.scales_buffer ||
          !C.device.buffer || !B.nvfp4_row_scales || p.K % 16 || B.shape[1]!=p.K ||
          A.prec!=Precision::FP32 || C.prec!=Precision::FP32)
        return false;
      Nvfp4MatmulParams n{};n.M=p.M;n.N=p.N;n.K=p.K;
      n.pair_packed=B.nvfp4_q8_pair_data?1:0;
      n.a_row_stride=p.a_row_stride;n.c_row_stride=p.c_row_stride;
      const bool unaligned_globals=(B.device.scales_offset+size_t(n.N)*(n.K/16))%alignof(float)!=0;
      const bool tiled=!unaligned_globals && p.M>=(p.K>=1024?32:8) && p.N>=16 && p.K>=128;
      const bool qmv4=!unaligned_globals && !tiled && p.N>=4 && (p.K>=1024 || p.M>1);
      if(commands_->schedule_profile)
          commands_->record_schedule(tiled?"matmul.nvfp4.tiled":qmv4?"matmul.nvfp4.qmv":"matmul.nvfp4.reference",0);
      [enc setComputePipelineState:pipelines_->pipeline(unaligned_globals?"matmul_nvfp4_unaligned_f32":tiled?"matmul_nvfp4_tiled_f32":qmv4?"matmul_nvfp4_qmv4_f32":"matmul_nvfp4_f32")];
      [enc setBuffer:buffer_of(&A) offset:A.device.offset atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:scales_buffer_of(&B) offset:B.device.scales_offset atIndex:2];
      [enc setBuffer:scales_buffer_of(&B)
          offset:B.device.scales_offset+(unaligned_globals?0:size_t(n.N)*(n.K/16)) atIndex:3];
      [enc setBuffer:buffer_of(&C) offset:C.device.offset atIndex:4];
      [enc setBytes:&n length:sizeof(n) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(tiled?(n.N+31)/32:qmv4?(n.N+3)/4:n.N,tiled?(n.M+15)/16:n.M,1)
          threadsPerThreadgroup:MTLSizeMake(tiled?128:32,1,1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if(p.activation!=0 && p.act_n_len!=0) {
        [enc setComputePipelineState:pipelines_->pipeline("matmul_activation_range_f32")];
        [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        grid1d(p.M*p.N);
      }
      profile_label="NVFP4_MATMUL";
      return true;
    }

    // Decode graphs use M=1 throughout. Enable prefix submission only
    // after observing that invariant; large-M prefill benefits from one
    // command buffer and does not need CPU/GPU encoding overlap.
    if (p.M == 1)
      commands_->chunk_graph = true;

    if (p.M >= 2 && p.M <= 4 && p.N <= 512 && B.prec == Precision::FP16) {
      profile_label = "FP16_SMALL_M[M=" + std::to_string(p.M) +
                      ",N=" + std::to_string(p.N) +
                      ",K=" + std::to_string(p.K) + "]";
      MatmulParams small = p;
      small.b_offset = 0;
      const int nsg = std::min(mollm::metal::gemv_nsg_cap(), (p.K + 127) / 128);
      [enc setComputePipelineState:pipelines_->small_m(
                                       "gemv_small_m_f32a_f16b_f32c", p.M)];
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
      [enc setBytes:&small length:sizeof(small) atIndex:3];
      const NSUInteger groups = ((NSUInteger)p.N + nsg - 1) / nsg;
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
      break;
    }

    if (p.M >= 2 && p.M <= 4 && B.prec == Precision::INT8) {
      profile_label = "W8_SMALL_M[M=" + std::to_string(p.M) +
                      ",N=" + std::to_string(p.N) +
                      ",K=" + std::to_string(p.K) + "]";
      MatmulW8Params w{};
      w.M = p.M;
      w.N = p.N;
      w.K = p.K;
      w.a_offset = element_offset(A);
      w.c_offset = element_offset(C);
      w.a_row_stride = p.a_row_stride;
      w.c_row_stride = p.c_row_stride;
      w.activation = p.activation;
      w.act_n_begin = p.act_n_begin;
      w.act_n_len = p.act_n_len;
      w.group_size = (int)B.group_size;
      w.groups_per_row = (int)B.groups_per_row;
      const int nsg = std::min(mollm::metal::gemv_nsg_cap(), (p.K + 127) / 128);
      [enc setComputePipelineState:pipelines_->small_m(
                                       "gemv_w8_small_m_f32a_i8b_f32c", p.M)];
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
      [enc setBuffer:scales_buffer_of(&B)
              offset:B.device.scales_offset
             atIndex:4];
      [enc setBytes:&w length:sizeof(w) atIndex:3];
      const NSUInteger groups = ((NSUInteger)p.N + nsg - 1) / nsg;
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)];
      break;
    }

    if (p.M == 1 && B.prec == Precision::INT8) {
      profile_label = "W8_GEMV[N=" + std::to_string(p.N) +
                      ",K=" + std::to_string(p.K) + "]";
      // W8 decode: int8 weight x float activation, per-group weight scale.
      // Weight int8 + fp32 scales both live in the weight region; bind each
      // at its byte offset (scales offset relative to weight_base).
      MatmulW8Params w{};
      w.M = p.M;
      w.N = p.N;
      w.K = p.K;
      w.a_offset = element_offset(A);
      w.c_offset = element_offset(C);
      w.a_row_stride = p.a_row_stride;
      w.c_row_stride = p.c_row_stride;
      w.activation = p.activation;
      w.act_n_begin = p.act_n_begin;
      w.act_n_len = p.act_n_len;
      w.group_size = (int)B.group_size;
      w.groups_per_row = (int)B.groups_per_row;
      size_t scales_boff = B.device.scales_offset;
      const int NR0 = 2;
      const int NSG = std::min(mollm::metal::gemv_nsg_cap(), (p.K + 127) / 128);
      id<MTLComputePipelineState> ps =
          pipelines_->pipeline("gemv_w8_f32a_i8b_f32c");
      [enc setComputePipelineState:ps];
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
      [enc setBuffer:scales_buffer_of(&B) offset:scales_boff atIndex:4];
      [enc setBytes:&w length:sizeof(w) atIndex:3];
      [enc setThreadgroupMemoryLength:(NSUInteger)(NR0 * 32 * sizeof(float))
                              atIndex:0];
      NSUInteger tgc = ((NSUInteger)p.N + NR0 - 1) / NR0;
      [enc dispatchThreadgroups:MTLSizeMake(tgc, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)NSG, 1)];
      break;
    }
    if (p.M >= 2 && p.M <= 4 && B.prec == Precision::INT4) {
      profile_label = "W4_SMALL_M[M=" + std::to_string(p.M) +
                      ",N=" + std::to_string(p.N) +
                      ",K=" + std::to_string(p.K) + "]";
      MatmulW8Params w{};
      w.M = p.M;
      w.N = p.N;
      w.K = p.K;
      w.a_offset = element_offset(A);
      w.c_offset = element_offset(C);
      w.a_row_stride = p.a_row_stride;
      w.c_row_stride = p.c_row_stride;
      w.activation = p.activation;
      w.act_n_begin = p.act_n_begin;
      w.act_n_len = p.act_n_len;
      w.group_size = (int)B.group_size;
      w.groups_per_row = (int)B.groups_per_row;
      const size_t scales_boff = (size_t)p.N * (p.K / 2);
      const int NSG =
          std::min(mollm::metal::gemv_w4_nsg_cap(), (p.K / 2 + 63) / 64);
      id<MTLComputePipelineState> ps =
          pipelines_->small_m("gemv_w4_small_m_f32a_i4b_f32c", p.M);
      [enc setComputePipelineState:ps];
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
      [enc setBuffer:buffer_of(&B) offset:scales_boff atIndex:4];
      [enc setBytes:&w length:sizeof(w) atIndex:3];
      const NSUInteger rows_per_tg = (NSUInteger)std::max(1, NSG);
      const NSUInteger tgc = ((NSUInteger)p.N + rows_per_tg - 1) / rows_per_tg;
      [enc dispatchThreadgroups:MTLSizeMake(tgc, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * (NSUInteger)std::max(1, NSG),
                                            1, 1)];
      break;
    }
    if (p.M == 1 && B.prec == Precision::INT4) {
      profile_label = "W4_GEMV[N=" + std::to_string(p.N) +
                      ",K=" + std::to_string(p.K) + "]";
      // W4 decode: per-group symmetric int4 weight x float activation.
      MatmulW8Params w{};
      w.M = p.M;
      w.N = p.N;
      w.K = p.K;
      w.a_offset = element_offset(A);
      w.c_offset = element_offset(C);
      w.a_row_stride = p.a_row_stride;
      w.c_row_stride = p.c_row_stride;
      w.activation = p.activation;
      w.act_n_begin = p.act_n_begin;
      w.act_n_len = p.act_n_len;
      w.group_size = (int)B.group_size;
      w.groups_per_row = (int)B.groups_per_row;
      // Decoded W4 buffer layout: [ nibbles (N*K/2) | scales (N*gpr f32) ].
      size_t scales_boff = (size_t)p.N * (p.K / 2);
      constexpr int NR0 = 1;
      const int NSG =
          std::min(mollm::metal::gemv_w4_nsg_cap(), (p.K / 2 + 63) / 64);
      id<MTLComputePipelineState> ps = pipelines_->gemv_w4(NR0);
      [enc setComputePipelineState:ps];
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
      [enc setBuffer:buffer_of(&B) offset:scales_boff atIndex:4];
      [enc setBytes:&w length:sizeof(w) atIndex:3];

      NSUInteger rows_per_tg = (NSUInteger)NR0 * (NSUInteger)std::max(1, NSG);
      NSUInteger tgc = ((NSUInteger)p.N + rows_per_tg - 1) / rows_per_tg;
      [enc dispatchThreadgroups:MTLSizeMake(tgc, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * (NSUInteger)std::max(1, NSG),
                                            1, 1)];
      break;
    }
    if (p.M == 1) {
      profile_label = "MATMUL_FP16_GEMV";
      // GEMV v2: each threadgroup owns NR0=2 output rows; NSG simdgroups
      // split K and reduce via shmem, so large-K matmuls (down_proj K=9728)
      // get up to 4x32 lanes.
      constexpr bool gemv_old = false;
      constexpr int NR0 = 2;
      // Bind weight at BYTE offset (64-bit) to avoid uint32 element-offset
      // overflow for late weights in the 8.8GB region (esp. lm_head).
      MatmulParams pv = p;
      pv.b_offset = 0;
      [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
      [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
      [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
      [enc setBytes:&pv length:sizeof(pv) atIndex:3];
      id<MTLComputePipelineState> gemv2_ps =
          gemv_old ? nil : pipelines_->gemv2(NR0);
      if (gemv2_ps) {
        [enc setComputePipelineState:gemv2_ps];
        // Eight SIMD groups give the best cross-model decode throughput
        // on M5 Pro. The environment override keeps this tunable for
        // future GPU families.
        int nsg = std::min(mollm::metal::gemv_nsg_cap(), (p.K + 127) / 128);
        if (nsg < 1)
          nsg = 1;
        [enc setThreadgroupMemoryLength:(NSUInteger)(NR0 * 32 * sizeof(float))
                                atIndex:0];
        NSUInteger tgcount = ((NSUInteger)p.N + NR0 - 1) / NR0;
        [enc dispatchThreadgroups:MTLSizeMake(tgcount, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
      } else {
        id<MTLComputePipelineState> ps =
            pipelines_->pipeline("gemv_f32a_f16b_f32c");
        const NSUInteger rows_per_tg = 8; // 8*32 = 256 threads/tg
        [enc setComputePipelineState:ps];
        NSUInteger tgcount = ((NSUInteger)p.N + rows_per_tg - 1) / rows_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(tgcount, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(rows_per_tg * 32, 1, 1)];
      }
    } else if (B.prec == Precision::INT8) {
      // W8 prefill GEMM. Two paths:
      //  - W8A8 (opt-in, per-channel weights only): quantize activations
      //    per-token to int8, run int8xint8->int32 MMA, dequant at store.
      //  - W8A16 (default): cast the activation matrix once, dequant int8
      //    weight->half during staging, and use FP16-input tensor MMA with
      //    FP32 accumulation. Requires the tensor path.
#ifdef MOLLM_METAL_TENSOR
      static const bool w8a8 = (getenv("MOLLM_METAL_W8A8") != nullptr);
      if (has_tensor && w8a8 && B.groups_per_row == 1) {
        profile_label = "MATMUL_W8A8_GEMM";
        // --- W8A8: quantize A -> int8 scratch, then int8 MMA ----------
        size_t a_i8_bytes = (size_t)p.M * (size_t)p.K; // [M,K] contiguous
        size_t sa_bytes = (size_t)p.M * sizeof(float); // scale_a[M]
        void *a_i8_h = pool_->acquire(a_i8_bytes);
        void *sa_h = pool_->acquire(sa_bytes);
        id<MTLBuffer> a_i8 = (__bridge id<MTLBuffer>)a_i8_h;
        id<MTLBuffer> sa = (__bridge id<MTLBuffer>)sa_h;
        commands_->pending_free.push_back({a_i8_h, a_i8_bytes});
        commands_->pending_free.push_back({sa_h, sa_bytes});

        // 1) per-token activation quantization.
        {
          QuantActParams q{};
          q.M = p.M;
          q.K = p.K;
          q.a_offset = A.device.offset / sizeof(float); // A bound at 0
          q.a_row_stride = p.a_row_stride;
          id<MTLComputePipelineState> qps =
              pipelines_->pipeline("quantize_act_i8");
          [enc setComputePipelineState:qps];
          [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
          [enc setBuffer:a_i8 offset:0 atIndex:2];
          [enc setBuffer:sa offset:0 atIndex:4];
          [enc setBytes:&q length:sizeof(q) atIndex:3];
          const NSUInteger nsg = 8; // 8*32 = 256 threads/row
          [enc setThreadgroupMemoryLength:nsg * sizeof(float) atIndex:0];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)p.M, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        }
        // 2) int8xint8->int32 GEMM with dequant at store.
        {
          MatmulW8A8Params w{};
          w.M = p.M;
          w.N = p.N;
          w.K = p.K;
          w.c_offset = element_offset(C);
          w.c_row_stride = p.c_row_stride;
          w.activation = p.activation;
          w.act_n_begin = p.act_n_begin;
          w.act_n_len = p.act_n_len;
          size_t scales_boff = B.device.scales_offset;
          id<MTLComputePipelineState> ps =
              pipelines_->pipeline("gemm_w8a8_i8a_i8b_f32c");
          [enc setComputePipelineState:ps];
          [enc setBuffer:a_i8 offset:0 atIndex:0];
          [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
          [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
          [enc setBytes:&w length:sizeof(w) atIndex:3];
          [enc setBuffer:sa offset:0 atIndex:4];
          [enc setBuffer:scales_buffer_of(&B) offset:scales_boff atIndex:5];
          // NRB=64 (M) x NRA=64 (N) tile / threadgroup, 128 threads;
          // int32 accumulators staged in 64*64*4 = 16KB threadgroup.
          [enc setThreadgroupMemoryLength:64 * 64 * sizeof(int32_t) atIndex:0];
          MTLSize tgc = MTLSizeMake(((NSUInteger)p.M + 63) / 64,
                                    ((NSUInteger)p.N + 63) / 64, 1);
          [enc dispatchThreadgroups:tgc
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        break;
      }
      if (has_tensor) {
        profile_label = "MATMUL_W8A16_GEMM";
        MatmulW8Params w{};
        w.M = p.M;
        w.N = p.N;
        w.K = p.K;
        w.a_offset = 0;
        w.c_offset = element_offset(C);
        w.a_row_stride = p.a_row_stride;
        w.c_row_stride = p.c_row_stride;
        w.activation = p.activation;
        w.act_n_begin = p.act_n_begin;
        w.act_n_len = p.act_n_len;
        w.group_size = (int)B.group_size;
        w.groups_per_row = (int)B.groups_per_row;
        size_t scales_boff = B.device.scales_offset;
        id<MTLBuffer> ah = cast_activation_to_f16();
        w.a_row_stride = p.K;
        // M64 improves occupancy for the smaller projection shapes.
        // Very large gate/up or down projections amortize the larger
        // M128 cooperative accumulator and issue fewer threadgroups.
        const bool use_m128 = p.K >= 2560 && (p.N >= 8192 || p.K >= 8192);
        id<MTLComputePipelineState> ps =
            pipelines_->pipeline(use_m128 ? "gemm_tensor_w8_f16a_i8b_f32c"
                                          : "gemm_tensor_w8_f16a_i8b_f32c_m64");
        [enc setComputePipelineState:ps];
        [enc setBuffer:ah offset:0 atIndex:0];
        [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
        [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
        [enc setBuffer:scales_buffer_of(&B) offset:scales_boff atIndex:4];
        [enc setBytes:&w length:sizeof(w) atIndex:3];
        [enc setThreadgroupMemoryLength:64 * 32 * sizeof(uint16_t) atIndex:0];
        const NSUInteger m_tile = use_m128 ? 128 : 64;
        MTLSize tgc = MTLSizeMake(((NSUInteger)p.M + m_tile - 1) / m_tile,
                                  ((NSUInteger)p.N + 63) / 64, 1);
        [enc dispatchThreadgroups:tgc
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (w.activation != 0 && w.act_n_len != 0) {
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          id<MTLComputePipelineState> aps =
              pipelines_->pipeline("matmul_w8_activation_range_f32");
          [enc setComputePipelineState:aps];
          [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
          [enc setBytes:&w length:sizeof(w) atIndex:3];
          grid1d(p.M * p.N);
        }
      } else
#endif
      {
        fprintf(stderr,
                "MetalBackend: W8 GEMM requires tensor path (M5/A19+)\n");
        assert(false && "W8 GEMM needs tensor path");
      }
    } else if (B.prec == Precision::INT4) {
      // W4 prefill GEMM. W4A16 keeps activations in FP32 and unpacks
      // weights to half while staging for better numerical parity.
      // W4A8 quantizes activations and remains the throughput baseline.
#ifdef MOLLM_METAL_TENSOR
      if (has_tensor) {
        // Default balanced path: unactivated projections use half
        // tensor GEMM; fused gate/up projections use K64 activation
        // quantization for the entire output. K64 is closer to the CPU
        // reference than half staging while combining two K32 tensor
        // operations before each FP32 dequantization.
        const char *w4_mode = std::getenv("MOLLM_METAL_W4_PREFILL_MODE");
        const bool fast = w4_mode && std::strcmp(w4_mode, "fast") == 0;
        const bool accurate = w4_mode && std::strcmp(w4_mode, "accurate") == 0;
        const bool w4a16 = fast || (!accurate && p.activation == 0);
        if (w4a16) {
          profile_label = "MATMUL_W4A16_GEMM";
          if (commands_->profile) {
            profile_label += "[M=" + std::to_string(p.M) +
                             ",N=" + std::to_string(p.N) +
                             ",K=" + std::to_string(p.K) + "]";
          }
          MatmulW8Params w{};
          w.M = p.M;
          w.N = p.N;
          w.K = p.K;
          w.a_offset = 0;
          w.c_offset = element_offset(C);
          w.a_row_stride = p.a_row_stride;
          w.c_row_stride = p.c_row_stride;
          w.activation = p.activation;
          w.act_n_begin = p.act_n_begin;
          w.act_n_len = p.act_n_len;
          w.group_size = (int)B.group_size;
          w.groups_per_row = (int)B.groups_per_row;
          size_t scales_boff = (size_t)p.N * (p.K / 2);
          const bool use_m128 =
              std::min(p.N, p.K) >= 2560 && std::max(p.N, p.K) >= 4096;
          // Narrow output tiles expose enough workgroups for small batches.
          const bool medium_output=p.M<=64 && p.N>512 && p.N<=2048 &&
              w.group_size==32 && p.K>=1024;
          const int n_tile = (p.N <= 8 || (p.M <= 64 && p.N <= 512)) ? 8 :
              medium_output ? 32 : 64;
          const bool specialize_g128 = w.group_size == 128 && p.K % 128 == 0;
          id<MTLComputePipelineState> ps =
              pipelines_->w4a16(use_m128, specialize_g128, n_tile);
          [enc setComputePipelineState:ps];
          [enc setBuffer:buffer_of(&A) offset:A.device.offset atIndex:0];
          [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
          [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
          [enc setBytes:&w length:sizeof(w) atIndex:3];
          [enc setBuffer:buffer_of(&B) offset:scales_boff atIndex:4];
          const int staged_k = n_tile == 8 && !specialize_g128 ? 512 : 128;
          [enc setThreadgroupMemoryLength:n_tile * staged_k * sizeof(uint16_t)
                                  atIndex:0];
          MTLSize tgc = MTLSizeMake(((NSUInteger)p.M + (use_m128 ? 127 : 63)) /
                                        (use_m128 ? 128 : 64),
                                    ((NSUInteger)p.N + n_tile - 1) / n_tile, 1);
          [enc dispatchThreadgroups:tgc
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (w.activation != 0 && w.act_n_len != 0) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            id<MTLComputePipelineState> aps =
                pipelines_->pipeline("matmul_w8_activation_range_f32");
            [enc setComputePipelineState:aps];
            [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
            [enc setBytes:&w length:sizeof(w) atIndex:3];
            grid1d(p.M * p.N);
          }
          break;
        }
        size_t a_i8_bytes = (size_t)p.M * (size_t)p.K;
        const bool block32 = accurate;
        const bool block64 = !accurate && B.is_q4_g128_packed;
        profile_label = block32 ? "MATMUL_W4_BLOCK_GEMM"
                                : (block64 ? "MATMUL_W4_BLOCK64_GEMM"
                                           : "MATMUL_W4_GROUP128_GEMM");
        const int a_blocks =
            block32 ? (p.K + 31) / 32
                    : (block64 ? (p.K + 63) / 64 : (int)B.groups_per_row);
        size_t sa_bytes = (size_t)p.M * (size_t)a_blocks * sizeof(float);
        void *a_i8_h = pool_->acquire(a_i8_bytes);
        void *sa_h = pool_->acquire(sa_bytes);
        id<MTLBuffer> a_i8 = (__bridge id<MTLBuffer>)a_i8_h;
        id<MTLBuffer> sa = (__bridge id<MTLBuffer>)sa_h;
        commands_->pending_free.push_back({a_i8_h, a_i8_bytes});
        commands_->pending_free.push_back({sa_h, sa_bytes});

        // 1) per-token activation quantization -> int8 [M,K] + scale_a[M].
        {
          QuantActParams q{};
          q.M = p.M;
          q.K = p.K;
          q.a_offset = A.device.offset / sizeof(float);
          q.a_row_stride = p.a_row_stride;
          q.block_size = block32 ? 32 : (block64 ? 64 : (int)B.group_size);
          id<MTLComputePipelineState> qps = pipelines_->pipeline(
              block32 ? "quantize_act_i8_block32"
                      : (block64 ? "quantize_act_i8_block64"
                                 : "quantize_act_i8_blocks"));
          [enc setComputePipelineState:qps];
          [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
          [enc setBuffer:a_i8 offset:0 atIndex:2];
          [enc setBuffer:sa offset:0 atIndex:4];
          [enc setBytes:&q length:sizeof(q) atIndex:3];
          if (block32 || block64) {
            constexpr NSUInteger nsg = 4;
            const NSUInteger block_groups =
                ((NSUInteger)a_blocks + nsg - 1) / nsg;
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (NSUInteger)p.M * block_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
          } else {
            const NSUInteger nsg = 4;
            [enc setThreadgroupMemoryLength:nsg * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)p.M *
                                                      (NSUInteger)a_blocks,
                                                  1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
          }
        }
        // 2) int8 x per-group int4 GEMM with per-group dequant.
        {
          MatmulW4A8Params w{};
          w.M = p.M;
          w.N = p.N;
          w.K = p.K;
          w.c_offset = element_offset(C);
          w.c_row_stride = p.c_row_stride;
          w.activation = p.activation;
          w.act_n_begin = p.act_n_begin;
          w.act_n_len = p.act_n_len;
          w.group_size = (int)B.group_size;
          w.groups_per_row = (int)B.groups_per_row;
          char *native_ptr = (char *)B.q4_g128_data;
          void *native_buffer_handle = nullptr;
          size_t native_buffer_offset = 0;
          const bool native_bg128 =
              B.is_q4_g128_packed && native_ptr &&
              resources_->locate_weight(native_ptr, 1, native_buffer_handle,
                                        native_buffer_offset);
          // Decoded W4 buffer: [ nibbles (N*K/2) | scales (N*gpr f32) ].
          size_t scales_boff = (size_t)p.N * (p.K / 2);
          id<MTLComputePipelineState> ps = pipelines_->pipeline(
              block64 && native_bg128
                  ? (p.K <= 1024 ? "gemm_w4a8_block64_bg128_smallk_i8a_i4b_f32c"
                                 : "gemm_w4a8_block64_bg128_i8a_i4b_f32c")
                  : (block32 ? (native_bg128
                                    ? "gemm_w4a8_block32_bg128_i8a_i4b_f32c"
                                    : "gemm_w4a8_block32_i8a_i4b_f32c")
                             : (native_bg128 ? "gemm_w4a8_bg128_i8a_i4b_f32c"
                                             : "gemm_w4a8_i8a_i4b_f32c")));
          [enc setComputePipelineState:ps];
          [enc setBuffer:a_i8 offset:0 atIndex:0];
          if (native_bg128) {
            [enc setBuffer:(__bridge id<MTLBuffer>)native_buffer_handle
                    offset:native_buffer_offset
                   atIndex:1];
          } else {
            [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
          }
          [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
          [enc setBytes:&w length:sizeof(w) atIndex:3];
          [enc setBuffer:sa offset:0 atIndex:4];
          [enc setBuffer:buffer_of(&B) offset:scales_boff atIndex:5];
          const NSUInteger tile_m = 64;
          const NSUInteger tile_n = 16;
          const NSUInteger tg_mem =
              block64
                  ? (p.K <= 1024
                         ? 2 * tile_m * tile_n * sizeof(int32_t) + tile_n * 64
                         : tile_n * 64 / 2 + (tile_n + tile_m) * sizeof(float))
                  : 2 * tile_m * tile_n * sizeof(int32_t) +
                        (block32 ? tile_n * 32 : 0);
          [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
          MTLSize tgc = MTLSizeMake(((NSUInteger)p.M + tile_m - 1) / tile_m,
                                    ((NSUInteger)w.N + tile_n - 1) / tile_n, 1);
          [enc dispatchThreadgroups:tgc
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else
#endif
      {
        fprintf(stderr,
                "MetalBackend: W4 GEMM requires tensor path (M5/A19+)\n");
        assert(false && "W4 GEMM needs tensor path");
      }
    } else {
      // Tiled/tensor GEMM. Apply an optional fused graph activation as a
      // lightweight post-pass so activation-bearing FP16 nodes retain
      // the same high-throughput matrix path.
      // Weight buffer B bound at its 64-bit BYTE offset with
      // in-shader b_offset=0 to avoid uint32 element-offset overflow for
      // the 8.8GB weight region (incl. lm_head).
      // Default: 32x32 half-staged tile (acc[4]/sg). This is the OCCUPANCY
      // sweet spot on M5 Pro: larger tiles / more accumulators per
      // simdgroup (tested 64x32 -> 219 t/s, 32x64 acc[8] -> 226 t/s, TK=32
      // -> 357) all LOWER perf by reducing resident threadgroup count.
      // Apple GPUs favor many small threadgroups over deep register
      // blocking (opposite of NVIDIA).
      // Weight bound at 64-bit byte offset, b_offset=0.
      MatmulParams pt = p;
      pt.b_offset = 0;
#ifdef MOLLM_METAL_TENSOR
      if (has_tensor) {
        profile_label = "MATMUL_FP16_TENSOR";
        // Metal 4 tensor-API GEMM (fast path on M5/A19+): large-K
        // weights are staged in a 64-row tile and activations cast once
        // to an FP16 device tensor. Medium K uses direct device tensors.
        // grid: tgpig.y = N/64, tgpig.x = M/128.
        const bool direct_weights = p.K >= 512 && p.K <= 1024;
        id<MTLComputePipelineState> ps = pipelines_->pipeline(
            direct_weights ? "gemm_tensor_direct_f32a_f16b_f32c"
                           : "gemm_tensor_direct_f16a_f16b_f32c");
        // Bind A (activations) and B (weights) at their 64-bit byte
        // offsets; zero the in-shader element offsets accordingly.
        MatmulParams ptt = pt;
        ptt.a_offset = 0;
        ptt.b_offset = 0;
        id<MTLBuffer> activation_buffer = buffer_of(&A);
        NSUInteger activation_offset = A.device.offset;
        if (!direct_weights) {
          activation_buffer = cast_activation_to_f16();
          activation_offset = 0;
          ptt.a_row_stride = p.K;
        }
        [enc setComputePipelineState:ps];
        [enc setBuffer:activation_buffer offset:activation_offset atIndex:0];
        [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
        [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
        [enc setBytes:&ptt length:sizeof(ptt) atIndex:3];
        MTLSize tgc = MTLSizeMake(((NSUInteger)p.M + 127) / 128,
                                  ((NSUInteger)p.N + 63) / 64, 1);
        [enc dispatchThreadgroups:tgc
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else
#endif
      {
        profile_label = "MATMUL_FP16_TILED";
        id<MTLComputePipelineState> ps =
            pipelines_->pipeline("gemm_tiled_f32a_f16b_f32c");
        [enc setComputePipelineState:ps];
        [enc setBuffer:buffer_of(&A) offset:0 atIndex:0];
        [enc setBuffer:buffer_of(&B) offset:B.device.offset atIndex:1];
        [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
        [enc setBytes:&pt length:sizeof(pt) atIndex:3];
        // Half-staged tiles, TK=8: (32*8 + 32*8) halves = 1KB; the FP32
        // edge store scratch (256 floats = 1KB) reuses the region.
        [enc setThreadgroupMemoryLength:1024 atIndex:0];
        MTLSize tgc = MTLSizeMake(((NSUInteger)p.N + 31) / 32,
                                  ((NSUInteger)p.M + 31) / 32, 1);
        [enc dispatchThreadgroups:tgc
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      if (p.activation != 0 && p.act_n_len != 0) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        id<MTLComputePipelineState> aps =
            pipelines_->pipeline("matmul_activation_range_f32");
        [enc setComputePipelineState:aps];
        [enc setBuffer:buffer_of(&C) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        grid1d(p.M * p.N);
      }
    }
    if (commands_->profile) {
      profile_label += "[M=" + std::to_string(p.M) +
                       ",N=" + std::to_string(p.N) +
                       ",K=" + std::to_string(p.K) + "]";
    }
    return true;
  }

  default:
    return false;
  }

  return true; // Tuned fast paths above exit the switch with break.

}

bool MetalMatmulOps::dispatch_pair(const GraphNode& first,const GraphNode& second,
    const std::vector<const Tensor*>& a,const std::vector<const Tensor*>& b,
    Tensor* out_a,Tensor* out_b,id<MTLComputeCommandEncoder> enc,
    const MatmulPointwiseEpilogue* epilogues) const {
  if(first.op_type!=OpType::MATMUL || second.op_type!=OpType::MATMUL ||
     a.size()!=2 || b.size()!=2 || !a[0] || a[0]!=b[0] || !a[1] || !b[1] ||
     !out_a || !out_b)return false;
  const Tensor& x=*a[0];
  const int64_t rows=x.shape[1];
  const bool prefill=rows>=5 && rows<=512;
  if((rows!=1 && !prefill) || (prefill && epilogues))return false;
  if(x.prec!=Precision::FP32 || !x.device.buffer || !x.is_contiguous() ||
     x.shape[2]!=1 || x.shape[3]!=1 || x.shape[0]<1024 || x.shape[0]>INT_MAX)return false;
  const auto n0=a[1]->shape[0],n1=b[1]->shape[0];
  if(std::min(n0,n1)<1 || std::min(n0,n1)>8 ||
     std::max(n0,n1)<64 || std::max(n0,n1)>512)return false;
  const Tensor* weights[]={a[1],b[1]};Tensor* outputs[]={out_a,out_b};
  const GraphNode* nodes[]={&first,&second};MatmulW8Params p[2]{};
  for(int j=0;j<2;++j) {
    const Tensor& w=*weights[j];const Tensor& y=*outputs[j];
    if(w.prec!=Precision::INT4 || !w.device.buffer || w.device.offset!=0 ||
       w.shape[1]!=x.shape[0] || w.shape[2]!=1 || w.shape[3]!=1 ||
       (w.group_size!=32 && w.group_size!=64 && w.group_size!=128) ||
       x.shape[0]%w.group_size || w.groups_per_row!=size_t(x.shape[0]/w.group_size) ||
       y.prec!=Precision::FP32 || !y.device.buffer || !y.is_contiguous() ||
       y.shape[0]!=w.shape[0] || y.shape[1]!=rows || y.shape[2]!=1 || y.shape[3]!=1)return false;
    const size_t bytes=size_t(w.shape[0])*(size_t(w.shape[1])/2+size_t(w.groups_per_row)*4);
    if(bytes>buffer_of(&w).length)return false;
    for(const Tensor* input:{&x,weights[0],weights[1]})
      if(y.device.buffer==input->device.buffer)return false;
    if(out_a->device.buffer==out_b->device.buffer)return false;
    p[j].M=rows;p[j].N=w.shape[0];p[j].K=x.shape[0];
    p[j].a_offset=element_offset(x);p[j].c_offset=element_offset(y);
    p[j].a_row_stride=element_stride(x,1);p[j].c_row_stride=element_stride(y,1);
    const auto& args=nodes[j]->params.i32;
    const int act=args.empty()?0:args[0];p[j].activation=act>=0&&act<=4?act:0;
    p[j].act_n_begin=args.size()>1?args[1]:0;p[j].act_n_len=args.size()>2?args[2]:-1;
    p[j].group_size=w.group_size;p[j].groups_per_row=w.groups_per_row;
  }
  float scales[4]{};
  if(epilogues)for(int j=0;j<2;++j) {
    const auto& e=epilogues[j];
    if(p[j].activation || p[j].act_n_begin || p[j].act_n_len!=-1 ||
       (e.activation!=OpType::SILU && e.activation!=OpType::SIGMOID &&
        e.activation!=OpType::SIGMOID_EXACT) ||
       !std::isfinite(e.input_scale) || !std::isfinite(e.output_scale))return false;
    p[j].activation=e.activation==OpType::SILU?1:5;
    scales[j*2]=e.input_scale;scales[j*2+1]=e.output_scale;
  }
  if(prefill && (weights[0]->group_size!=weights[1]->group_size ||
       p[0].activation || p[1].activation))return false;
  const bool g128=p[0].group_size==128;
  auto pipeline=prefill ? pipelines_->w4a16(false,g128,8,true) :
      pipelines_->pipeline(epilogues?"gemv_w4_pair_scaled_activation":"gemv_w4_pair");
  const int nsg=std::min(mollm::metal::gemv_w4_nsg_cap(),int(pipeline.maxTotalThreadsPerThreadgroup/32));
  if(!pipeline || nsg<1 || (prefill && pipeline.maxTotalThreadsPerThreadgroup<128))return false;
  [enc setComputePipelineState:pipeline];[enc setBuffer:buffer_of(&x) offset:0 atIndex:0];
  for(int j=0;j<2;++j) {
    [enc setBuffer:buffer_of(weights[j]) offset:0 atIndex:j?5:1];
    [enc setBuffer:buffer_of(outputs[j]) offset:0 atIndex:j?6:2];
    [enc setBuffer:buffer_of(weights[j]) offset:size_t(p[j].N)*(p[j].K/2) atIndex:j?7:4];
  }
  [enc setBytes:p length:sizeof(p) atIndex:3];
  if(epilogues)[enc setBytes:scales length:sizeof(scales) atIndex:8];
  if(prefill) {
    [enc setThreadgroupMemoryLength:8*(g128?128:512)*sizeof(uint16_t) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((rows+63)/64,(n0+7)/8+(n1+7)/8,1)
        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  } else [enc dispatchThreadgroups:MTLSizeMake((n0+n1+nsg-1)/nsg,1,1)
      threadsPerThreadgroup:MTLSizeMake(32*nsg,1,1)];
  commands_->chunk_graph=true;return true;
}

bool MetalMatmulOps::dispatch_project_reduce(const GraphNode& up,const GraphNode& reduce,
    const std::vector<const Tensor*>& inputs,Tensor* output,id<MTLComputeCommandEncoder> encoder) const {
    if(up.op_type!=OpType::MATMUL || reduce.op_type!=OpType::GR_REDUCE ||
       up.out_prec!=Precision::FP32 || reduce.out_prec!=Precision::FP32 || inputs.size()!=3 || !output ||
       graph_params::get_i32(up.params,0,0)!=0 || graph_params::get_i32(up.params,1,0)!=0 ||
       graph_params::get_i32(up.params,2,-1)!=-1)return false;
    auto valid=[](const Tensor* t) {
        if(!t || t->prec!=Precision::FP32 || !t->device.buffer || t->device.offset%4 ||
           t->shape[0]<=0 || t->shape[0]>INT32_MAX || t->shape[1]!=1 || t->shape[2]!=1 || t->shape[3]!=1 ||
           t->stride[0]!=4 || t->stride[1]%4 || t->stride[1]/4>INT32_MAX || t->stride[1]<size_t(t->shape[0])*4)return false;
        auto b=buffer_of(t);return t->device.offset<=b.length && t->view_span_bytes()<=b.length-t->device.offset;
    };
    if(!valid(inputs[0]) || !valid(inputs[1]) || !valid(output) || !inputs[2])return false;
    const auto& x=*inputs[0];const auto& a=*inputs[1];const auto& w=*inputs[2];
    const int hidden=graph_params::get_i32(reduce.params,0,0),streams=graph_params::get_i32(reduce.params,1,4);
    if(hidden<=0 || streams<=0 || streams>16 || int64_t(hidden)*streams!=x.shape[0] ||
       output->shape[0]!=hidden || a.shape[0]%32 || a.device.offset%16 ||
       w.prec!=Precision::INT4 || !w.device.buffer || w.device.offset%16 || w.group_size!=32 ||
       w.groups_per_row!=a.shape[0]/32 || w.shape[0]!=x.shape[0] || w.shape[1]!=a.shape[0] ||
       w.shape[2]!=1 || w.shape[3]!=1 || int64_t(w.shape[0])*w.groups_per_row>INT32_MAX)return false;
    const size_t qbytes=size_t(w.shape[0])*w.shape[1]/2;
    if(qbytes>INT32_MAX)return false;
    const size_t bytes=qbytes+size_t(w.shape[0])*w.groups_per_row*4;
    auto weights=buffer_of(&w);
    if(w.device.offset>weights.length || bytes>weights.length-w.device.offset)return false;
    for(const auto* t:inputs)if(t->device.buffer==output->device.buffer &&
        t->device.offset<output->device.offset+output->view_span_bytes() &&
        output->device.offset<t->device.offset+(t==&w?bytes:t->view_span_bytes()))return false;
    W4ProjectReduceParams p{};p.up.M=1;p.up.N=w.shape[0];p.up.K=a.shape[0];
    p.up.group_size=32;p.up.groups_per_row=w.groups_per_row;p.up.a_row_stride=element_stride(a,1);
    p.reduce.hidden=hidden;p.reduce.streams=streams;p.reduce.rows=1;
    p.reduce.x_row_stride=element_stride(x,1);p.reduce.out_row_stride=element_stride(*output,1);
    auto pipeline=pipelines_->pipeline("w4_project_sigmoid_reduce");
    if(!pipeline || 128>pipeline.maxTotalThreadsPerThreadgroup)return false;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer_of(&x) offset:x.device.offset atIndex:0];
    [encoder setBuffer:buffer_of(&a) offset:a.device.offset atIndex:1];
    [encoder setBuffer:weights offset:w.device.offset atIndex:2];
    [encoder setBuffer:weights offset:w.device.offset+qbytes atIndex:3];
    [encoder setBuffer:buffer_of(output) offset:output->device.offset atIndex:4];
    [encoder setBytes:&p length:sizeof(p) atIndex:7];
    [encoder dispatchThreadgroups:MTLSizeMake((hidden+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    return true;
}
