#include "graph/execute.h"
#include "graph/moe_prediction.h"
#include "graph/hc_deferred_rms.h"
#include "runtime/backend.h"
#include "runtime/host_matmul_backend.h"
#include "core/bf16.h"
#include "core/tensor.h"
#include "runtime/trace.h"
#include <algorithm>
#include <unordered_set>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool device_reshape_borrows(const Backend* backend, const Tensor& source,
                                   const Tensor& target) {
    size_t strides[4];
    return source.is_contiguous() ||
        (backend && backend->reshape_view_strides(source, target, strides));
}

namespace {
class GraphOutputRecyclingScope {
public:
    explicit GraphOutputRecyclingScope(Backend* backend) : backend_(backend) {
        if (backend_) previous_ = backend_->set_graph_output_recycling(true);
    }
    ~GraphOutputRecyclingScope() {
        if (backend_) backend_->set_graph_output_recycling(previous_);
    }

    GraphOutputRecyclingScope(const GraphOutputRecyclingScope&) = delete;
    GraphOutputRecyclingScope& operator=(const GraphOutputRecyclingScope&) = delete;

private:
    Backend* backend_;
    bool previous_ = false;
};
}

// ---------------------------------------------------------------------------
// DimExpr evaluation — substitute runtime seq_len into a symbolic dim expr.
// ---------------------------------------------------------------------------

bool initialize_execution_frame(const Graph& source, Graph& frame,
                                const std::vector<uint32_t>& private_inputs) {
    const size_t count = source.nodes.size();
    if (&source == &frame || count == 0 || source.runtime.tensors.size() != count ||
        !frame.nodes.empty() || !frame.runtime.tensors.empty() || !frame.runtime.weights.empty() ||
        !frame.graph_inputs.empty() || !frame.graph_outputs.empty() || !frame.metadata.empty() ||
        frame.runtime.pool.pool_bytes() != 0) return false;
    std::vector<uint8_t> seen(count, 0), input(count, 0), private_input(count, 0);
    for (const auto& node : source.nodes) {
        if (node.id >= count || seen[node.id]) return false;
        // Consumers must follow all their producers, even when IDs are not
        // in execution order. Tensor storage is still indexed by ID.
        for (uint32_t dependency : node.inputs)
            if (dependency >= count || !seen[dependency]) return false;
        seen[node.id] = 1;
        input[node.id] = node.op_type == OpType::INPUT;
    }
    for (uint32_t id : source.graph_inputs)
        if (id >= count || !input[id]) return false;
    for (uint32_t id : source.graph_outputs) if (id >= count) return false;
    for (uint32_t id : private_inputs) {
        if (id >= count || !input[id] || private_input[id]) return false;
        private_input[id] = 1;
    }
    // Validate everything before touching the destination. No mapped file or
    // pool is copied; all weight/quantization sidecars remain source-owned.
    frame.nodes = source.nodes;
    frame.graph_inputs = source.graph_inputs;
    frame.graph_outputs = source.graph_outputs;
    frame.metadata = source.metadata;
    frame.runtime.tensors.resize(count);
    for (const auto& node : source.nodes) {
        if (node.op_type == OpType::CONSTANT || (input[node.id] && !private_input[node.id]))
            frame.runtime.tensors[node.id] = source.runtime.tensors[node.id];
        else
            frame.runtime.tensors[node.id] = Tensor::create(node.out_prec, MemoryType::NONE,
                node.out_shape[0], node.out_shape[1], node.out_shape[2], node.out_shape[3]);
    }
    return true;
}

static inline int64_t eval_dim(const DimExpr& e, int64_t out_shape_val,
                                int64_t seq_val, int64_t batch_val) {
    switch (e.kind) {
        case DIM_SEQ:   return seq_val;
        case DIM_MUL:   return (int64_t)e.coeff * seq_val;
        case DIM_ADD:   return (int64_t)e.coeff + seq_val;
        case DIM_BATCH: return batch_val;
        case DIM_DIV:
            if (e.coeff <= 0 || seq_val % e.coeff != 0) {
                std::fprintf(
                    stderr,
                    "execute_graph: sequence length %lld is not divisible "
                    "by dynamic shape divisor %d\n",
                    static_cast<long long>(seq_val), e.coeff);
                return 0;
            }
            return seq_val / e.coeff;
        case DIM_CONST:
        default:        return out_shape_val;
    }
}

// ---------------------------------------------------------------------------
// prepare_execution
// ---------------------------------------------------------------------------

void reset_profile_stats(ExecContext& ctx) {
    ctx.profile_stats.clear();
    if (!ctx.graph) return;

    const auto& nodes = ctx.graph->nodes;
    ctx.profile_stats.resize(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        ctx.profile_stats[i].node_id = nodes[i].id;
        ctx.profile_stats[i].op_type = nodes[i].op_type;
        ctx.profile_stats[i].calls = 0;
        ctx.profile_stats[i].total_ns = 0;
    }
}

static void submit_hash_route(const MoePredictionTarget& target, bool demand_priority) {
    schedule_moe_hash_cross_layer_prefetch(
        *target.token_ids, *target.token_to_experts,
        target.gate_up->expert_source, target.down->expert_source,
        target.num_experts, target.top_k, demand_priority);
}

// Bound the scheduling window and never cross an unknown/stateful operation.
static bool projection_pair_pure(OpType op) {
    switch(op) {
    case OpType::INPUT: case OpType::CONSTANT: case OpType::MATMUL:
    case OpType::ADD: case OpType::MUL: case OpType::SILU: case OpType::SIGMOID:
    case OpType::RMS_NORM: case OpType::GROUP_RMS_NORM: case OpType::GR_REDUCE:
    case OpType::RESHAPE: case OpType::SLICE: case OpType::PERMUTE: case OpType::CONTIGUOUS:
        return true;
    default:return false;
    }
}

static std::vector<int32_t> projection_pairs(const Graph& graph,
        const std::vector<int32_t>& up_reduce) {
    const auto& nodes=graph.nodes;
    std::unordered_set<uint32_t> constants;
    for(const auto& node:nodes)if(node.op_type==OpType::CONSTANT)constants.insert(node.id);
    std::vector<int32_t> pairs(nodes.size(),-1);std::vector<uint8_t> claimed(nodes.size(),0);
    auto eligible=[&](size_t i) {
        const auto& node=nodes[i];
        return !claimed[i] && (i>=up_reduce.size() || up_reduce[i]<0) &&
            node.op_type==OpType::MATMUL && node.out_prec==Precision::FP32 &&
            node.inputs.size()==2 && constants.count(node.inputs[1]);
    };
    for(size_t p=0;p<nodes.size();++p) {
        if(!eligible(p))continue;
        for(size_t c=p+1;c<nodes.size() && c<=p+32;++c) {
            if(!projection_pair_pure(nodes[c].op_type))break;
            if(!eligible(c) || nodes[p].inputs[0]!=nodes[c].inputs[0])continue;
            pairs[p]=static_cast<int32_t>(c);claimed[p]=claimed[c]=1;break;
        }
    }
    return pairs;
}

// Only cross constant metadata: every omitted value has one consumer and is
// unexposed. Keep original IDs and release queues even when outputs arrive early.
static std::vector<ExecContext::ProjectionEpiloguePlan> projection_epilogues(
        const Graph& graph,const std::vector<size_t>& consumers,
        const std::vector<int32_t>& reduce,const std::vector<int32_t>& pointwise) {
    const auto& nodes=graph.nodes;
    std::vector<ExecContext::ProjectionEpiloguePlan> plans(nodes.size());
    auto private_value=[&](const GraphNode& n) {
        return n.id<consumers.size() && consumers[n.id]==1 &&
            std::find(graph.graph_outputs.begin(),graph.graph_outputs.end(),n.id)==graph.graph_outputs.end();
    };
    auto same_shape=[](const GraphNode& a,const GraphNode& b) {
        for(int d=0;d<4;++d)if(a.out_shape[d]!=b.out_shape[d] ||
            a.dim_expr[d].kind!=b.dim_expr[d].kind || a.dim_expr[d].coeff!=b.dim_expr[d].coeff)return false;
        return a.out_prec==Precision::FP32 && b.out_prec==Precision::FP32;
    };
    auto scalar=[&](const GraphNode& mul,uint32_t value) {
        if(mul.op_type!=OpType::MUL || mul.inputs.size()!=2)return UINT32_MAX;
        const int slot=mul.inputs[0]==value?1:mul.inputs[1]==value?0:-1;
        if(slot<0)return UINT32_MAX;
        const uint32_t id=mul.inputs[slot];
        auto it=std::find_if(nodes.begin(),nodes.end(),[&](const GraphNode& n){return n.id==id;});
        if(it==nodes.end() || it->op_type!=OpType::CONSTANT || it->out_prec!=Precision::FP32)return UINT32_MAX;
        for(int d=0;d<4;++d)if(it->out_shape[d]!=1 || it->dim_expr[d].kind!=DIM_CONST)return UINT32_MAX;
        return id;
    };
    for(size_t p=0;p<nodes.size();++p) {
        if(nodes[p].op_type!=OpType::MATMUL || !private_value(nodes[p]))continue;
        size_t m=p+1;while(m<nodes.size() && nodes[m].op_type==OpType::CONSTANT)++m;
        if(m+1>=nodes.size() || !same_shape(nodes[p],nodes[m]) || !private_value(nodes[m]))continue;
        const uint32_t pre=scalar(nodes[m],nodes[p].id);if(pre==UINT32_MAX)continue;
        const size_t a=m+1;const auto& act=nodes[a];
        if((act.op_type!=OpType::SILU && act.op_type!=OpType::SIGMOID && act.op_type!=OpType::SIGMOID_EXACT) ||
           act.inputs.size()!=1 || act.inputs[0]!=nodes[m].id || !same_shape(nodes[m],act) ||
           (a+1<reduce.size() && reduce[a+1]==int32_t(a)))continue;
        auto& plan=plans[p];plan.end=a;plan.activation=a;plan.input_scale=pre;
        size_t end=a+1;while(end<nodes.size() && nodes[end].op_type==OpType::CONSTANT)++end;
        if(end==nodes.size() || !private_value(act) || !same_shape(act,nodes[end]) ||
           (end+1<pointwise.size() && pointwise[end+1]==int32_t(end)))continue;
        const uint32_t post=scalar(nodes[end],act.id);if(post==UINT32_MAX)continue;
        plan.end=end;plan.output_scale=post;
    }
    return plans;
}

void prepare_execution(ExecContext& ctx, bool prepare_backend_plan) {
    auto& nodes = ctx.graph->nodes;
    const size_t N = nodes.size();
    ctx.emulate_bf16_activations = std::any_of(
        nodes.begin(), nodes.end(),
        [](const GraphNode& node) {
            return node.op_type == OpType::DSV4_COMPRESSOR ||
                   node.op_type == OpType::DSV4_INDEXER ||
                   node.op_type == OpType::DSV4_SPARSE_ATTN;
        });
    ctx.release_queue.assign(N, {});
    ctx.node_index_by_id.assign(ctx.graph->runtime.tensors.size(), -1);
    ctx.resolved_inputs.assign(N, {});
    for (size_t i = 0; i < N; ++i) {
        ctx.node_index_by_id[nodes[i].id] = static_cast<int>(i);
        auto& resolved = ctx.resolved_inputs[i];
        resolved.reserve(nodes[i].inputs.size());
        for (uint32_t input_id : nodes[i].inputs)
            resolved.push_back(&ctx.graph->runtime.tensors[input_id]);
    }
    prepare_moe_predictions(ctx);
    ctx.sigmoid_gr_reduce_producers.assign(N, -1);
    ctx.sigmoid_gr_reduce_inputs.assign(N, {});
    ctx.sigmoid_gr_reduce_release_queue.assign(N, {});
    std::vector<size_t> consumers(ctx.graph->runtime.tensors.size(), 0);
    for (const auto& node : nodes)
        for (uint32_t id : node.inputs)
            if (id < consumers.size()) ++consumers[id];
    for (size_t i = 1; i < N; ++i) {
        const auto& sigmoid = nodes[i - 1];
        const auto& reduce = nodes[i];
        if (sigmoid.op_type != OpType::SIGMOID || sigmoid.inputs.size() != 1 ||
            sigmoid.out_prec != Precision::FP32 || reduce.op_type != OpType::GR_REDUCE ||
            reduce.inputs.size() != 2 || reduce.inputs[1] != sigmoid.id ||
            sigmoid.id >= consumers.size() || consumers[sigmoid.id] != 1 ||
            sigmoid.inputs[0] >= consumers.size() ||
            std::find(ctx.graph->graph_outputs.begin(), ctx.graph->graph_outputs.end(),
                sigmoid.id) != ctx.graph->graph_outputs.end()) continue;
        ctx.sigmoid_gr_reduce_producers[i] = static_cast<int32_t>(i - 1);
        ctx.sigmoid_gr_reduce_inputs[i] = {
            &ctx.graph->runtime.tensors[reduce.inputs[0]],
            &ctx.graph->runtime.tensors[sigmoid.inputs[0]]};
    }
    ctx.mul_activation_producers.clear();ctx.mul_activation_release_queue.clear();
    if(ctx.backend && ctx.backend->supports_mul_activation_fusion()) {
        ctx.mul_activation_producers.assign(N,-1);ctx.mul_activation_release_queue.resize(N);
        for(size_t c=1;c<N;++c) {
            const auto& mul=nodes[c-1];const auto& act=nodes[c];
            if(mul.op_type!=OpType::MUL || mul.inputs.size()!=2 || mul.out_prec!=Precision::FP32 ||
               (act.op_type!=OpType::SILU && act.op_type!=OpType::SIGMOID && act.op_type!=OpType::SIGMOID_EXACT) ||
               act.inputs.size()!=1 || act.inputs[0]!=mul.id || act.out_prec!=Precision::FP32 ||
               mul.id>=consumers.size() || consumers[mul.id]!=1 ||
               std::find(ctx.graph->graph_outputs.begin(),ctx.graph->graph_outputs.end(),mul.id)!=ctx.graph->graph_outputs.end() ||
               (c+1<N && ctx.sigmoid_gr_reduce_producers[c+1]==int32_t(c)))continue;
            bool same=true;for(int d=0;d<4;++d)same &= mul.out_shape[d]==act.out_shape[d] &&
                mul.dim_expr[d].kind==act.dim_expr[d].kind && mul.dim_expr[d].coeff==act.dim_expr[d].coeff;
            if(same)ctx.mul_activation_producers[c]=static_cast<int32_t>(c-1);
        }
    }
    if(ctx.backend && ctx.backend->supports_mul_activation_scale_fusion() && ctx.mul_activation_producers.size()==N) {
        for(size_t c=1;c+1<N;++c) {
            if(ctx.mul_activation_producers[c]<0 || nodes[c].op_type==OpType::MUL)continue;
            size_t end=c+1;while(end<N && nodes[end].op_type==OpType::CONSTANT)++end;
            if(end==N)continue;
            const auto& act=nodes[c];const auto& post=nodes[end];
            if(post.op_type!=OpType::MUL || post.inputs.size()!=2 || post.out_prec!=Precision::FP32 || act.id>=consumers.size() ||
               consumers[act.id]!=1 || std::find(ctx.graph->graph_outputs.begin(),ctx.graph->graph_outputs.end(),act.id)!=ctx.graph->graph_outputs.end() ||
               (end+1<N && ctx.mul_activation_producers[end+1]==int32_t(end)))continue;
            int slot=post.inputs[0]==act.id?1:post.inputs[1]==act.id?0:-1;if(slot<0)continue;
            auto scalar=std::find_if(nodes.begin(),nodes.end(),[&](const GraphNode& n){return n.id==post.inputs[slot];});
            if(scalar==nodes.end() || scalar->op_type!=OpType::CONSTANT || scalar->out_prec!=Precision::FP32)continue;
            bool same=true;
            for(int d=0;d<4;++d)same &= scalar->out_shape[d]==1 && scalar->dim_expr[d].kind==DIM_CONST &&
                act.out_shape[d]==post.out_shape[d] && act.dim_expr[d].kind==post.dim_expr[d].kind &&
                act.dim_expr[d].coeff==post.dim_expr[d].coeff;
            if(same)ctx.mul_activation_producers[end]=ctx.mul_activation_producers[c];
        }
    }
    ctx.hc_up_reduce_producers.assign(N,-1);
    ctx.hc_up_reduce_consumers.assign(N,-1);
    ctx.hc_up_reduce_inputs.assign(N,{});
    ctx.hc_up_reduce_release_queue.assign(N,{});
    const HcUpGraphIndex hc_up_index(*ctx.graph);
    for(size_t c=2;c<N;++c){
        if(nodes[c].op_type!=OpType::GR_REDUCE)continue;
        const auto* up=hc_up_reduce_producer(*ctx.graph,nodes[c],hc_up_index);
        if(!up)continue;
        ctx.hc_up_reduce_producers[c]=static_cast<int32_t>(c-2);
        ctx.hc_up_reduce_consumers[c-2]=static_cast<int32_t>(c);
        ctx.hc_up_reduce_inputs[c]={&ctx.graph->runtime.tensors[nodes[c].inputs[0]],
            &ctx.graph->runtime.tensors[up->inputs[0]],&ctx.graph->runtime.tensors[up->inputs[1]]};
    }
    ctx.matmul_pair_consumers.clear();
    if(ctx.backend && ctx.backend->supports_matmul_pair_fusion())
        ctx.matmul_pair_consumers=projection_pairs(*ctx.graph,ctx.hc_up_reduce_consumers);
    ctx.projection_epilogues.clear();
    if(ctx.backend && ctx.backend->supports_matmul_pair_epilogue_fusion())
        ctx.projection_epilogues=projection_epilogues(*ctx.graph,consumers,
            ctx.sigmoid_gr_reduce_producers,ctx.mul_activation_producers);
    ctx.gr_inject_rms_producers.assign(N, -1);
    ctx.gr_inject_rms_consumers.assign(N, -1);
    ctx.gr_inject_rms_inputs.assign(N, {});
    ctx.gr_inject_rms_release_queue.assign(N, {});
    ctx.moe_gr_inject_rms_producers.assign(N,-1);
    ctx.moe_gr_inject_rms_consumers.assign(N,-1);
    ctx.moe_gr_inject_rms_release_queue.assign(N,{});
    for (size_t p = 0; p < N; ++p) {
        const auto& inject = nodes[p];
        if (inject.op_type != OpType::GR_INJECT || inject.inputs.size() != 3 ||
            inject.out_prec != Precision::FP32) continue;
        size_t c = p + 1;
        while (c < N && (nodes[c].op_type == OpType::INPUT ||
                         nodes[c].op_type == OpType::CONSTANT)) ++c;
        if (c == N) continue;
        const auto& rms = nodes[c];
        if (rms.op_type != OpType::GROUP_RMS_NORM || rms.inputs.size() != 2 ||
            rms.inputs[0] != inject.id || rms.out_prec != Precision::FP32 ||
            rms.inputs[1] >= consumers.size() ||
            std::any_of(inject.inputs.begin(), inject.inputs.end(),
                [&](uint32_t id) { return id >= consumers.size(); })) continue;
        ctx.gr_inject_rms_producers[c] = static_cast<int32_t>(p);
        ctx.gr_inject_rms_consumers[p] = static_cast<int32_t>(c);
        for (uint32_t id : inject.inputs)
            ctx.gr_inject_rms_inputs[c].push_back(&ctx.graph->runtime.tensors[id]);
        ctx.gr_inject_rms_inputs[c].push_back(&ctx.graph->runtime.tensors[rms.inputs[1]]);
        if(const auto* moe=hc_moe_inject_producer(*ctx.graph,inject,rms,hc_up_index)){
            const auto m=hc_up_index.position.at(moe->id);
            ctx.moe_gr_inject_rms_producers[c]=static_cast<int32_t>(m);
            ctx.moe_gr_inject_rms_consumers[m]=static_cast<int32_t>(c);
        }
    }
    reset_profile_stats(ctx);
    if (ctx.backend && prepare_backend_plan) ctx.backend->prepare_graph(*ctx.graph);

    // Stateful/cache-mutating graphs need a stronger storage dependency model:
    // SDPA updates KV cache, GDN/SHORTCONV update recurrent state, and their
    // inputs may alias persistent engine storage. Keep them on end-of-call
    // cleanup until TensorStorage/storage-id tracking replaces pointer-based
    // borrowed-view inference.
    std::vector<uint32_t> protected_stateful_nodes;
    for (const auto& node : nodes) {
        if (node.op_type == OpType::SDPA_MLA_ABSORB ||
            node.op_type == OpType::HY4_INDEXER) {
            // These CPU kernels copy updates into input 7 and never make
            // their output alias that state. A persistent INPUT is excluded
            // from the release queue, so ordinary intermediate liveness is
            // safe. Keep other state layouts and device execution conservative.
            if (!ctx.backend || ctx.backend->is_device_resident() ||
                node.inputs.size() <= 7 || node.inputs[7] >= nodes.size() ||
                nodes[node.inputs[7]].op_type != OpType::INPUT)
                return;
            continue;
        }
        if (node.op_type == OpType::SDPA || node.op_type == OpType::SDPA_MLA ||
            node.op_type == OpType::QSA_SDPA || node.op_type == OpType::QSA_INDEXER ||
            node.op_type == OpType::GATED_DELTANET_PREFILL ||
            node.op_type == OpType::GATED_DELTANET_DECODE ||
            node.op_type == OpType::GATED_DELTANET_CONV_DECODE ||
            node.op_type == OpType::SHORTCONV ||
            node.op_type == OpType::RMS_NORM_ROPE ||
            node.op_type == OpType::QK_RMS_NORM_ROPE ||
            node.op_type == OpType::ADD_RMS_NORM ||
            node.op_type == OpType::DSV4_COMPRESSOR ||
            node.op_type == OpType::DSV4_INDEXER ||
            node.op_type == OpType::DSV41_COMPRESS_KV ||
            node.op_type == OpType::DSV41_INDEX ||
            node.op_type == OpType::DSV4_SPARSE_ATTN ||
            node.op_type == OpType::PLE_LOOKUP ||
            node.op_type == OpType::ENGRAM_LOOKUP ||
            node.op_type == OpType::PLE_DILATED_CONV) {
            if (!ctx.conservative_stateful_liveness) return;
            protected_stateful_nodes.push_back(node.id);
        }
    }

    uint32_t max_id = 0;
    for (const auto& node : nodes) max_id = std::max(max_id, node.id);
    const size_t M = (size_t)max_id + 1;

    std::vector<int> last_use(M, -1);
    const auto& node_index = ctx.node_index_by_id;
    std::vector<uint8_t> keep(M, 0);

    auto is_view_like = [&](OpType op) {
        return op == OpType::RESHAPE || op == OpType::PERMUTE ||
               op == OpType::SLICE ||
               (op == OpType::CONTIGUOUS &&
                (ctx.conservative_stateful_liveness ||
                 (ctx.backend && ctx.backend->is_device_resident())));
    };

    for (size_t i = 0; i < N; ++i) {
        const auto& node = nodes[i];
        // Dead materialized outputs can be released at their creation.
        last_use[node.id] = std::max(last_use[node.id], static_cast<int>(i));
        for (uint32_t input_id : node.inputs)
            if (input_id < M)
                last_use[input_id] = std::max(last_use[input_id], static_cast<int>(i));
    }
    for (uint32_t output_id : ctx.graph->graph_outputs)
        if (output_id < M) keep[output_id] = 1;

    // Propagate lifetime through EVERY link, in reverse topological order.
    // RESHAPE can materialize, so an intermediate view may itself own storage;
    // jumping straight to the original root would release that owner early.
    // Retaining intermediate metadata also lets runtime cleanup distinguish
    // borrowed reshapes from materialized ones after the last consumer.
    for (size_t i = N; i-- > 0;) {
        const auto& node = nodes[i];
        if (!is_view_like(node.op_type) || node.inputs.empty()) continue;
        const uint32_t source = node.inputs[0];
        if (source >= M) continue;
        last_use[source] = std::max(last_use[source], last_use[node.id]);
    }

    // By default do not infer ownership for state/cache-mutating operators. Retain
    // their outputs AND input storage owners for the entire call, including
    // producers reached through view chains. This intentionally over-retains.
    // Diagnostic exception: explicit backend contracts classify mutable state
    // inputs and read-only operands/independent output. Unknown fails closed.
    const GraphOutputRecyclingScope planning_scope(
        ctx.stateful_readonly_last_use ? ctx.backend : nullptr);
    for (uint32_t id : protected_stateful_nodes) {
        const auto& stateful=nodes[node_index[id]];
        const uint64_t mutable_inputs=ctx.stateful_readonly_last_use && ctx.backend
            ? ctx.backend->independent_stateful_mutable_inputs(stateful) : UINT64_MAX;
        if(mutable_inputs != UINT64_MAX && stateful.inputs.size() < 64 &&
           (mutable_inputs >> stateful.inputs.size()) == 0) {
            for (size_t index = 0; index < stateful.inputs.size() && index < 64; ++index) {
                if (!(mutable_inputs & (uint64_t(1) << index))) continue;
                const uint32_t input=stateful.inputs[index];
                if(input<M) {
                    keep[input]=1;
                }
            }
            continue; // Other inputs and independent output use normal last-use.
        } // Missing/invalid contract fails closed to existing over-retention.
        keep[id] = 1;
        for (uint32_t input : nodes[node_index[id]].inputs) {
            if (input >= M) continue;
            keep[input] = 1;
        }
    }

    {
        // A possible view can also materialize (notably RESHAPE of a strided
        // SLICE/PERMUTE). Its descendants may therefore borrow intermediate
        // storage, not just the root. Propagate retention along
        // EVERY immediate view edge, backwards through the topological graph.
        // Root-only propagation can free a materialized reshape while a later
        // permute still refers to it. Lifetimes were propagated above.
        for (size_t i = N; i-- > 0;) {
            const auto& node = nodes[i];
            if (!is_view_like(node.op_type) || node.inputs.empty()) continue;
            const uint32_t parent = node.inputs[0];
            if (parent >= M) continue;
            if (keep[node.id]) keep[parent] = 1;
        }
    }

    for (const auto& node : nodes) {
        if (node.id >= M) continue;
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT) continue;
        if (keep[node.id]) continue;

        const int rel_at = last_use[node.id];
        if (rel_at >= 0 && (size_t)rel_at < ctx.release_queue.size()) {
            ctx.release_queue[rel_at].push_back(node.id);
        }
    }
    for (size_t i = 1; i < N; ++i) {
        if (ctx.sigmoid_gr_reduce_producers[i] < 0) continue;
        auto& fused = ctx.sigmoid_gr_reduce_release_queue[i];
        fused = ctx.release_queue[i - 1];
        fused.insert(fused.end(), ctx.release_queue[i].begin(), ctx.release_queue[i].end());
        std::sort(fused.begin(), fused.end());
        fused.erase(std::unique(fused.begin(), fused.end()), fused.end());
    }
    for(size_t c=1;c<ctx.mul_activation_producers.size();++c) {
        const int32_t p=ctx.mul_activation_producers[c];if(p<0)continue;
        auto& fused=ctx.mul_activation_release_queue[c];
        for(size_t j=size_t(p);j<=c;++j)
            fused.insert(fused.end(),ctx.release_queue[j].begin(),ctx.release_queue[j].end());
        std::sort(fused.begin(),fused.end());fused.erase(std::unique(fused.begin(),fused.end()),fused.end());
    }
    for(size_t c=2;c<N;++c){
        const int32_t p=ctx.hc_up_reduce_producers[c];if(p<0)continue;
        auto& fused=ctx.hc_up_reduce_release_queue[c];
        for(size_t j=static_cast<size_t>(p);j<=c;++j)
            fused.insert(fused.end(),ctx.release_queue[j].begin(),ctx.release_queue[j].end());
        std::sort(fused.begin(),fused.end());
        fused.erase(std::unique(fused.begin(),fused.end()),fused.end());
    }
    for (size_t c = 0; c < N; ++c) {
        const int32_t p = ctx.gr_inject_rms_producers[c];
        if (p < 0) continue;
        auto& fused = ctx.gr_inject_rms_release_queue[c];
        for (size_t j = static_cast<size_t>(p); j <= c; ++j)
            fused.insert(fused.end(), ctx.release_queue[j].begin(), ctx.release_queue[j].end());
        std::sort(fused.begin(), fused.end());
        fused.erase(std::unique(fused.begin(), fused.end()), fused.end());
    }
    for(size_t c=0;c<N;++c){const int32_t m=ctx.moe_gr_inject_rms_producers[c];if(m<0)continue;
        auto& fused=ctx.moe_gr_inject_rms_release_queue[c];
        for(size_t j=static_cast<size_t>(m);j<=c;++j)
            fused.insert(fused.end(),ctx.release_queue[j].begin(),ctx.release_queue[j].end());
        std::sort(fused.begin(),fused.end());fused.erase(std::unique(fused.begin(),fused.end()),fused.end());}
}

// ---------------------------------------------------------------------------
// inject_runtime_shapes
//
// Fills INPUT tensors' actual shapes (substituting runtime_seq_len for any
// dim tagged DynamicKind::SEQ) and patches stateful op parameters with the
// number of real tokens. This keeps recurrent state unchanged by static
// padding in GDN, ShortConv, and PLE.
//
// Called once before execute_graph() by the engine. After this call:
//   - INPUT tensors have their runtime shape filled in
//   - Downstream tensors are filled during execute_graph() dispatch
//   - stateful op params are set so kernels can skip padding positions
//
// In DYNAMIC mode (static_padded=false): runtime_seq_len is the actual token
// count and the graph executes with that seq_len — no padding.
// In STATIC_PADDED mode (static_padded=true): the graph executes with
// padded_seq_len, but stateful ops still need to know runtime_seq_len (the
// real token count) to skip padding positions.
// ---------------------------------------------------------------------------

void inject_runtime_shapes(ExecContext& ctx) {
    auto& nodes  = ctx.graph->nodes;
    auto& tensors = ctx.graph->runtime.tensors;
    const int seq_val = ctx.static_padded ? ctx.padded_seq_len : ctx.runtime_seq_len;
    const int n_real  = ctx.runtime_seq_len;  // always the real token count

    // Phase 1: INPUT tensors' actual shape.
    // Engine fills INPUT tensor data + shape before calling execute_graph;
    // for dynamic dims we override the shape[dim] with the evaluated DimExpr.
    for (auto& n : nodes) {
        if (n.op_type != OpType::INPUT) continue;
        auto& t = tensors[n.id];
        for (int d = 0; d < 4; d++) {
            if (n.dim_expr[d].is_dynamic()) {
                t.shape[d] = eval_dim(n.dim_expr[d], n.out_shape[d], seq_val, n_real);
            }
        }
        t.compute_strides();
    }

    // Phase 2: patch stateful op n_real_tokens + seq_len.
    // In STATIC_PADDED mode (current): graph runs at graph_seq_len (build-time
    // seq_len = 256). Stateful kernels read seq_len from params.i32[3] (GDN)
    // and need it to stay at build-time value so they iterate the full padded
    // range, but skip padding positions via n_real_tokens (params.i32[6]).
    // In DYNAMIC mode (future): runtime_seq_len replaces both seq_len and
    // n_real_tokens in params, kernels iterate only the real tokens.
    if (n_real <= 0) return;
    const bool patch_seq_len = !ctx.static_padded;  // DYNAMIC mode only
    for (auto& n : nodes) {
        if (n.op_type == OpType::RWKV7) {
            if(n.params.i32.size()<=3) n.params.i32.resize(4,0);
            n.params.i32[3]=n_real;
            if(patch_seq_len && n.params.i32.size()>2) n.params.i32[2]=n_real;
        } else if (n.op_type == OpType::RWKV_TOKEN_SHIFT) {
            if(n.params.i32.size()<=2) n.params.i32.resize(3,0);
            n.params.i32[2]=n_real;
            if(patch_seq_len && n.params.i32.size()>1) n.params.i32[1]=n_real;
        } else if (n.op_type == OpType::GATED_DELTANET_PREFILL) {
            if (n.params.i32.size() <= 6) n.params.i32.resize(7, 0);
            n.params.i32[6] = n_real;  // n_real_tokens (skip padding positions)
            if (patch_seq_len && n.params.i32.size() > 3) {
                n.params.i32[3] = n_real;  // seq_len = n_real in DYNAMIC mode
            }
        } else if (n.op_type == OpType::SHORTCONV) {
            if (n.params.i32.size() <= 1) n.params.i32.resize(2, 0);
            n.params.i32[1] = n_real;
            // SHORTCONV reads seq_len from input tensor shape (x.shape[1]),
            // which is set by the engine to graph_seq_len (padding mode) or
            // n_real (dynamic mode).
        } else if (n.op_type == OpType::PLE_LOOKUP) {
            if (n.params.i32.size() <= 7) n.params.i32.resize(8, 0);
            n.params.i32[7] = n_real;
        } else if (n.op_type == OpType::PLE_DILATED_CONV) {
            if (n.params.i32.size() <= 2) n.params.i32.resize(3, 0);
            n.params.i32[2] = n_real;
        }
    }
}


// ---------------------------------------------------------------------------
// execute_graph — pure executor, no shape inference
//
// With the multi-graph architecture, all shapes are static at graph-build
// time.  The prefill graph is built with seq_len=N, the decode graph with
// seq_len=1.  The only runtime-dynamic element is the KV cache, which uses
// embedded CacheMetadata for past_len tracking.
// ---------------------------------------------------------------------------

static void execute_graph_impl(ExecContext& ctx, int stop_after_node_index,
                               int first_node_index, bool segmented, int materialized_moe = -1) {
    auto& nodes  = ctx.graph->nodes;
    auto& tensors = ctx.graph->runtime.tensors;
    auto* pool   = ctx.pool;
    ctx.execution_failed = false;
    if (!ctx.backend) {
        std::fprintf(stderr, "execute_graph: no backend configured\n");
        ctx.execution_failed = true;
        return;
    }
    ctx.backend->clear_dispatch_error();
    ctx.backend->begin_execution();
    if (ctx.moe_backend && ctx.moe_backend != ctx.backend)
        ctx.moe_backend->begin_execution();
    // Device-resident backends (Metal) keep intermediates in device buffers,
    // so borrowed-view detection can't rely on host-pointer equality; classify
    // views by op type instead, and skip the host owner-id assertions.
    const bool device_resident = ctx.backend && ctx.backend->is_device_resident();

    // Compute seq_val once for dynamic shape injection.
    // In DYNAMIC mode this = runtime_seq_len; in STATIC_PADDED mode = padded_seq_len.
    const int seq_val = ctx.static_padded ? ctx.padded_seq_len : ctx.runtime_seq_len;
    const bool has_dynamic = (seq_val > 0);
    if (ctx.conservative_stateful_liveness && ctx.conservative_liveness_seq_limit > 0 &&
        seq_val > ctx.conservative_liveness_seq_limit) {
        std::fprintf(stderr, "execute_graph: conservative liveness diagnostic sequence cap exceeded\n");
        ctx.execution_failed = true;
        return;
    }
    const bool fusion_range = (!segmented && stop_after_node_index < 0) ||
        (segmented && ctx.segment_fusions_enabled);
    auto within_segment = [&](int consumer) {
        return stop_after_node_index < 0 || consumer <= stop_after_node_index;
    };
    const bool gate_fusion_enabled = ctx.backend->supports_sigmoid_gr_reduce_fusion() &&
        (fusion_range || (!segmented && ctx.backend->supports_prefix_fusion(OpType::SIGMOID))) &&
        !ctx.profile_enabled && !ctx.emulate_bf16_activations &&
        !mollm_trace::enabled() && !getenv("MOLLM_DUMP_NODES") &&
        ctx.sigmoid_gr_reduce_producers.size() == nodes.size();
    const bool mul_activation_enabled=ctx.backend->supports_mul_activation_fusion() &&
        (fusion_range || (!segmented && ctx.backend->supports_prefix_fusion(OpType::MUL))) &&
        !ctx.profile_enabled && !ctx.emulate_bf16_activations &&
        !mollm_trace::enabled() && !getenv("MOLLM_DUMP_NODES") &&
        ctx.mul_activation_producers.size()==nodes.size();
    int32_t pending_mul=-1;
    int32_t pending_sigmoid = -1;
    const bool hc_up_enabled=ctx.backend->supports_hc_up_reduce_fusion()&&
        (fusion_range || (!segmented && ctx.backend->supports_prefix_fusion(OpType::MATMUL)))&&
        !ctx.profile_enabled&&!ctx.emulate_bf16_activations&&
        !mollm_trace::enabled()&&!getenv("MOLLM_DUMP_NODES")&&
        ctx.hc_up_reduce_consumers.size()==nodes.size();
    const bool matmul_pair_enabled=ctx.backend->supports_matmul_pair_fusion() &&
        !ctx.matmul_backend && !ctx.moe_backend &&
        (fusion_range || (!segmented && ctx.backend->supports_prefix_fusion(OpType::MATMUL))) &&
        !ctx.profile_enabled && !ctx.emulate_bf16_activations &&
        !mollm_trace::enabled() && !getenv("MOLLM_DUMP_NODES") &&
        ctx.matmul_pair_consumers.size()==nodes.size();
    const bool paired_epilogue_enabled=matmul_pair_enabled &&
        ctx.backend->supports_matmul_pair_epilogue_fusion() && ctx.projection_epilogues.size()==nodes.size();
    std::vector<uint8_t> paired_done(matmul_pair_enabled?nodes.size():0,0);
    int32_t pending_up=-1;
    const bool inject_rms_enabled = ctx.backend->supports_gr_inject_rms_fusion() &&
        (fusion_range || (!segmented && ctx.backend->supports_prefix_fusion(OpType::GR_INJECT))) && !ctx.profile_enabled && !ctx.emulate_bf16_activations &&
        !mollm_trace::enabled() && !getenv("MOLLM_DUMP_NODES") &&
        ctx.gr_inject_rms_consumers.size() == nodes.size();
    int32_t pending_inject = -1;
    const bool moe_inject_enabled=inject_rms_enabled&&!segmented&&
        ctx.backend->supports_moe_gr_inject_rms_fusion()&&
        ctx.moe_gr_inject_rms_consumers.size()==nodes.size();
    int32_t pending_moe=-1;
    const bool hc_pre_norm_enabled = fusion_range && !segmented && ctx.emulate_bf16_activations &&
        !ctx.profile_enabled && !getenv("MOLLM_DUMP_NODES") && ctx.backend->supports_hc_pre_norm_fusion();
    const bool moe_hc_post_enabled = fusion_range && !segmented && ctx.emulate_bf16_activations &&
        !ctx.moe_backend && !ctx.profile_enabled && !getenv("MOLLM_DUMP_NODES") &&
        ctx.backend->supports_moe_hc_post_fusion();
    size_t fused_branch_op = nodes.size();
    const bool same_shape_workspace =
        ctx.reuse_same_shape_workspace &&
        ctx.workspace_shape_valid &&
        ctx.workspace_runtime_seq_len == ctx.runtime_seq_len &&
        ctx.workspace_runtime_batch == ctx.runtime_batch &&
        ctx.workspace_static_padded == ctx.static_padded &&
        ctx.workspace_padded_seq_len == ctx.padded_seq_len;
    const bool reuse_workspace =
        (ctx.reuse_static_workspace && !has_dynamic) ||
        (has_dynamic && same_shape_workspace);
    const GraphOutputRecyclingScope recycling_scope(
        !reuse_workspace && ctx.stateful_readonly_last_use ? ctx.backend : nullptr);

    const std::vector<uint32_t> empty_release_batch;
    if (first_node_index == 0) {
    // Reset non-INPUT/CONSTANT tensor state before execution. Borrowed views
    // must always be cleared because their source storage may be overwritten
    // or released between calls. Materialized tensors are released by default;
    // fully static graphs may opt into keeping them as reusable workspace.
    //
    // IMPORTANT: only release buffers owned by materialized ops. View ops
    // (zero-copy RESHAPE/PERMUTE/SLICE) borrow data from their inputs;
    // releasing their borrowed pointer would double-free the real owner.
    // INPUT/CONSTANT tensors keep their data (set by engine / load-time,
    // e.g. cache_k/cache_v which are mmap'd or load-time allocated).
    auto is_always_borrowed_view_op = [](OpType op) {
        return op == OpType::PERMUTE || op == OpType::SLICE;
    };
    // First classify borrowed views while all producer pointers are still
    // intact. View chains are common; mutating an earlier view before
    // classifying a later one would lose the pointer equality evidence.
    std::vector<uint8_t> borrowed_view(nodes.size(), 0);
    for (size_t i = 0; i < nodes.size(); i++) {
        auto& node = nodes[i];
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT) continue;
        auto& t = tensors[node.id];

        bool borrowed = is_always_borrowed_view_op(node.op_type);
        if (node.op_type == OpType::RESHAPE && !node.inputs.empty()) {
            const Tensor& src = tensors[node.inputs[0]];
            // On a device backend the output host pointer may be a device alias
            // (or null), so host pointer equality is unreliable.
            // Match dispatch's exact layout predicate, including opted-in
            // strided views; classify before clearing any producer metadata.
            borrowed = device_resident ? device_reshape_borrows(ctx.backend, src, t)
                                       : t.shares_storage_with(src);
        } else if (node.op_type == OpType::CONTIGUOUS &&
                   !node.inputs.empty()) {
            const Tensor& src = tensors[node.inputs[0]];
            borrowed = device_resident && src.is_contiguous();
        }
        borrowed_view[node.id] = borrowed ? 1 : 0;
    }

    // Clear borrowed views without releasing their borrowed pointer.
    for (size_t i = 0; i < nodes.size(); i++) {
        auto& node = nodes[i];
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT) continue;
        if (!borrowed_view[node.id]) continue;
        auto& t = tensors[node.id];
        t.data = nullptr;
        t.mem_type = MemoryType::NONE;
        t.owner_id = 0;
        t.storage_id = 0;
    }

    if (!reuse_workspace) {
        // Then release materialized outputs. Borrowed views were nulled above,
        // so RESHAPE only reaches this path when it actually materialized a
        // buffer.
        for (size_t i = 0; i < nodes.size(); i++) {
            auto& node = nodes[i];
            if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT) continue;
            if (borrowed_view[node.id]) continue;
            auto& t = tensors[node.id];
            if (t.data && t.mem_type == MemoryType::POOLED && t.nbytes() > 0) {
                if (!device_resident && t.owner_id != 0 && t.owner_id != pool->id()) {
                    std::fprintf(stderr,
                                 "execute_graph: owner mismatch before release for node %u (%p owner=%u pool=%u)\n",
                                 node.id, t.data, t.owner_id, pool->id());
                    assert(false && "execute_graph owner mismatch");
                    ctx.execution_failed = true;
                    return;
                }
                ctx.backend->free_output(t, pool);
            }
            t.data = nullptr;
            t.device.buffer = nullptr;
            t.device.offset = 0;
            t.mem_type = MemoryType::NONE;
            t.owner_id = 0;
            t.storage_id = 0;
        }
    }

    // The first hash-routed layer does not need an activation-based
    // prediction: its exact expert set is known from the decode token before
    // the graph starts. Queue it here; later hash layers are already covered
    // by the ordinary one-layer-ahead scheduler, and eagerly queueing all of
    // them would delay the layer-0 reads that are on the critical path.
    if (ctx.moe_hash_cross_layer_prefetch && ctx.first_hash_target >= 0)
        submit_hash_route(ctx.moe_prediction_targets[ctx.first_hash_target], true);

    } // Only a fresh pass clears tensors and schedules initial prefetch.

    for (size_t i = static_cast<size_t>(first_node_index); i < nodes.size(); i++) {
        auto& node = nodes[i];

        // skip inputs / constants — data is pre-set by the caller
        if (node.op_type == OpType::INPUT || node.op_type == OpType::CONSTANT) {
            if (stop_after_node_index >= 0 && static_cast<int>(i) >= stop_after_node_index)
                break;
            continue;
        }

        auto& out = tensors[node.id];
        auto start_time = std::chrono::steady_clock::time_point();
        if (ctx.profile_enabled && node.id < ctx.profile_stats.size()) {
            start_time = std::chrono::steady_clock::now();
        }

        // initialise output shape from node definition.
        // Dynamic dims evaluated against runtime seq_val via DimExpr.
        //
        // For zero-copy ops (RESHAPE/PERMUTE/SLICE) we must NOT skip this step
        // entirely in DYNAMIC mode: the dispatch reads output->shape[d] for the
        // dynamic dims, and skipping would leave stale values from the previous
        // execute_graph() call. Only skip when the graph is fully STATIC
        // (has_dynamic == false) — then shapes are constants and reuse is safe.
        //
        // When out.data is already set (zero-copy view inheriting from input),
        // we still must update shape[d] for dynamic dims, but we must NOT call
        // compute_strides() unconditionally — the dispatch path will handle
        // strides itself (see RESHAPE dispatch).
        bool skip_init = (node.op_type == OpType::RESHAPE ||
                          node.op_type == OpType::PERMUTE ||
                          node.op_type == OpType::SLICE)
                         && out.data != nullptr
                         && !has_dynamic;
        if (!skip_init) {
            // Always update dynamic dims via eval_dim, even for zero-copy views.
            // For static dims, fall back to build-time literal.
            bool any_dynamic = false;
            for (int d = 0; d < 4; d++) {
                if (has_dynamic && node.dim_expr[d].is_dynamic()) {
                    out.shape[d] = eval_dim(node.dim_expr[d], node.out_shape[d],
                                            seq_val, ctx.runtime_batch);
                    any_dynamic = true;
                } else {
                    out.shape[d] = node.out_shape[d];
                }
            }
            out.prec     = node.out_prec;
            // For zero-copy views with dynamic dims, defer stride computation
            // to dispatch (which knows whether to inherit from src or
            // materialise). Computing strides here with the new (correct)
            // shape would overwrite the inherited contiguous layout.
            if (!(any_dynamic && out.data != nullptr &&
                  (node.op_type == OpType::RESHAPE ||
                   node.op_type == OpType::PERMUTE ||
                   node.op_type == OpType::SLICE))) {
                out.compute_strides();
            }
        }

        // collect inputs before allocation so zero-copy views can avoid
        // acquiring a buffer they will immediately overwrite with borrowed data.
        const std::vector<const Tensor*>& inputs = ctx.resolved_inputs[i];
        if(paired_epilogue_enabled && !paired_done[i] &&
           inputs.size()==2 && inputs[0] && inputs[0]->shape[1]==1 &&
           inputs[0]->shape[2]==1 && inputs[0]->shape[3]==1) {
            const int32_t partner=ctx.matmul_pair_consumers[i];
            if(partner>=0 && within_segment(partner)) {
                const auto& first=ctx.projection_epilogues[i];
                const auto& second=ctx.projection_epilogues[partner];
                if(first.end>=0 && second.end>=0 && within_segment(first.end) && within_segment(second.end)) {
                    MatmulPointwiseEpilogue epilogues[2]{};
                    const ExecContext::ProjectionEpiloguePlan* plans[]={&first,&second};
                    bool ready=true;
                    for(int j=0;j<2;++j) {
                        const auto& plan=*plans[j];auto& e=epilogues[j];
                        e.activation=nodes[plan.activation].op_type;
                        auto read=[&](uint32_t id,float& value) {
                            if(id==UINT32_MAX){value=1.f;return true;}
                            const auto& t=tensors[id];
                            if(!t.data || t.prec!=Precision::FP32 || t.nelements()!=1)return false;
                            std::memcpy(&value,t.data,sizeof(value));return std::isfinite(value);
                        };
                        ready &= read(plan.input_scale,e.input_scale) && read(plan.output_scale,e.output_scale);
                    }
                    Tensor* outputs[]={&tensors[nodes[first.end].id],&tensors[nodes[second.end].id]};
                    bool fresh[2]{};
                    for(int j=0;ready && j<2;++j) {
                        auto& t=*outputs[j];const auto& def=nodes[plans[j]->end];
                        for(int d=0;d<4;++d)t.shape[d]=eval_dim(def.dim_expr[d],def.out_shape[d],seq_val,ctx.runtime_batch);
                        t.prec=def.out_prec;t.compute_strides();
                        if(!t.data) {
                            ready=t.nbytes()>0 && ctx.backend->alloc_output(t,t.nbytes(),pool);
                            fresh[j]=ready;
                        }
                    }
                    const bool fused=ready && ctx.backend->dispatch_matmul_pair_epilogue(node,nodes[partner],
                        inputs,ctx.resolved_inputs[partner],epilogues[0],epilogues[1],outputs[0],outputs[1],ctx.thread_pool);
                    if(fused) {
                        for(auto range:{std::pair<size_t,size_t>{i,size_t(first.end)},
                                        std::pair<size_t,size_t>{size_t(partner),size_t(second.end)}})
                            for(size_t n=range.first;n<=range.second;++n)
                                if(nodes[n].op_type!=OpType::CONSTANT)paired_done[n]=1;
                    } else {
                        for(int j=0;j<2;++j)if(fresh[j]) {
                            auto& t=*outputs[j];ctx.backend->free_output(t,pool);
                            t.data=nullptr;t.device={};t.mem_type=MemoryType::NONE;
                            t.owner_id=0;t.storage_id=0;
                        }
                    }
                    if(ctx.backend->dispatch_failed()){ctx.execution_failed=true;return;}
                }
            }
        }
        const bool projection_done=matmul_pair_enabled && paired_done[i];
        const bool fused_consumer = pending_sigmoid >= 0 &&
            i == static_cast<size_t>(pending_sigmoid) + 1;
        const bool hc_up_consumer=pending_up>=0&&ctx.hc_up_reduce_producers[i]==pending_up;
        const bool defer_up=!projection_done&&hc_up_enabled&&ctx.hc_up_reduce_consumers[i]>=0&&
            within_segment(ctx.hc_up_reduce_consumers[i])&&
            out.shape[1]>=ctx.backend->hc_up_reduce_min_rows()&&out.shape[1]<=ctx.backend->hc_up_reduce_max_rows();
        const bool defer_sigmoid = !projection_done && ((pending_up>=0&&i==size_t(pending_up)+1)||
            (gate_fusion_enabled && i + 1 < nodes.size() &&
            within_segment(int(i + 1)) &&
            ctx.sigmoid_gr_reduce_producers[i + 1] == static_cast<int32_t>(i) &&
            out.shape[1] >= ctx.backend->fusion_min_rows(OpType::SIGMOID)));
        const bool mul_activation_consumer=pending_mul>=0 &&
            ctx.mul_activation_producers[i]==pending_mul;
        size_t scaled_consumer=i+1;
        if(mul_activation_consumer && node.op_type!=OpType::MUL)
            while(scaled_consumer<nodes.size() && nodes[scaled_consumer].op_type==OpType::CONSTANT)++scaled_consumer;
        const bool defer_mul_activation=mul_activation_consumer && node.op_type!=OpType::MUL &&
            scaled_consumer<nodes.size() && within_segment(int(scaled_consumer)) && ctx.mul_activation_producers[scaled_consumer]==pending_mul;
        const bool defer_mul=!projection_done && mul_activation_enabled && i+1<nodes.size() &&
            within_segment(int(i+1)) && ctx.mul_activation_producers[i+1]==int32_t(i) &&
            out.shape[1]>=ctx.backend->fusion_min_rows(OpType::MUL);
        const bool inject_rms_consumer = pending_inject >= 0 &&
            ctx.gr_inject_rms_producers[i] == pending_inject;
        const bool defer_inject = inject_rms_enabled &&
            ctx.gr_inject_rms_consumers[i] >= 0 &&
            within_segment(ctx.gr_inject_rms_consumers[i]) &&
            out.shape[1] >= ctx.backend->fusion_min_rows(OpType::GR_INJECT);
        const bool defer_moe=moe_inject_enabled&&ctx.moe_gr_inject_rms_consumers[i]>=0&&
            within_segment(ctx.moe_gr_inject_rms_consumers[i])&&out.shape[1]>=16&&out.shape[1]<=2048;

        // Static device graphs rebuild hundreds of zero-copy projection views
        // on every decode token. Handle the metadata-only cases directly in
        // the executor instead of crossing the virtual backend boundary. A
        // non-contiguous RESHAPE still goes through the backend because it
        // needs a materialization kernel.
        bool inline_zero_copy_view = false;
        if (device_resident && !has_dynamic && inputs.size() == 1 &&
            inputs[0]) {
            const Tensor& src = *inputs[0];
            if (node.op_type == OpType::RESHAPE && src.is_contiguous()) {
                const int64_t shape[4] = {
                    out.shape[0], out.shape[1], out.shape[2], out.shape[3]
                };
                out = src;
                for (int d = 0; d < 4; ++d) out.shape[d] = shape[d];
                out.compute_strides();
                out.device.buffer = src.device.buffer;
                out.device.offset = src.device.offset;
                inline_zero_copy_view = true;
            } else if (node.op_type == OpType::PERMUTE) {
                const int axis[4] = {
                    graph_params::get_i32(node.params, 0, 0),
                    graph_params::get_i32(node.params, 1, 1),
                    graph_params::get_i32(node.params, 2, 2),
                    graph_params::get_i32(node.params, 3, 3),
                };
                Tensor view = src;
                for (int d = 0; d < 4; ++d) {
                    view.shape[axis[d]] = src.shape[d];
                    view.stride[axis[d]] = src.stride[d];
                }
                out = view;
                out.device.buffer = src.device.buffer;
                out.device.offset = src.device.offset;
                inline_zero_copy_view = true;
            } else if (node.op_type == OpType::SLICE) {
                const int dim =
                    graph_params::get_i32(node.params, 0, 0);
                const int offset =
                    graph_params::get_i32(node.params, 1, 0);
                const int size = graph_params::get_i32(
                    node.params, 2, (int)src.shape[dim]);
                out = src;
                out.device.buffer = src.device.buffer;
                const size_t byte_offset =
                    (size_t)offset * src.stride[dim];
                if (src.data)
                    out.data = static_cast<uint8_t*>(src.data) + byte_offset;
                out.device.offset = src.device.offset + byte_offset;
                out.shape[dim] = size;
                inline_zero_copy_view = true;
            } else if (node.op_type == OpType::CONTIGUOUS &&
                       src.is_contiguous()) {
                const int64_t shape[4] = {
                    out.shape[0], out.shape[1],
                    out.shape[2], out.shape[3],
                };
                out = src;
                for (int d = 0; d < 4; ++d) out.shape[d] = shape[d];
                out.compute_strides();
                out.device.buffer = src.device.buffer;
                out.device.offset = src.device.offset;
                inline_zero_copy_view = true;
            }
        }

        // allocate output if needed
        if (out.data == nullptr && !projection_done && !defer_sigmoid && !defer_up && !defer_mul && !defer_mul_activation) {
            size_t nbytes = out.nbytes();
            bool needs_allocation = true;
            if (node.op_type == OpType::PERMUTE || node.op_type == OpType::SLICE) {
                needs_allocation = false;
            } else if (node.op_type == OpType::RESHAPE) {
                needs_allocation = !(inputs.size() >= 1 && inputs[0] &&
                    (inputs[0]->is_contiguous() || (device_resident &&
                     device_reshape_borrows(ctx.backend, *inputs[0], out))));
            } else if (node.op_type == OpType::CONTIGUOUS) {
                needs_allocation =
                    !(device_resident && !has_dynamic &&
                      inputs.size() >= 1 && inputs[0] &&
                      inputs[0]->is_contiguous());
            }
            if (nbytes > 0) {
                if (needs_allocation) {
                    // alloc_output() sets out.data/mem_type/owner_id/storage_id.
                    // Default (CPU) impl is the old host BufferPool path;
                    // a device backend allocates an MTLBuffer and records it in
                    // out.device.buffer.
                    void* buf = ctx.backend->alloc_output(out, nbytes, pool);
                    if (!buf) {
                        fprintf(stderr, "execute: pool acquire failed for node %u (%zu bytes)\n",
                                node.id, nbytes);
                        ctx.execution_failed = true;
                        return;
                    }
                }
            }
        }

        const MoePredictionTarget* post_norm_prediction = nullptr;
        if (!ctx.next_moe_target.empty() &&
            ctx.next_moe_target[i] >= 0 && !inputs.empty() && inputs[0] &&
            inputs[0]->shape[1] == 1) {
            const auto& target = ctx.moe_prediction_targets[ctx.next_moe_target[i]];
            if (ctx.moe_hash_cross_layer_prefetch && target.has_hash_route()) {
                submit_hash_route(target, false);
            } else if (ctx.moe_cross_layer_prefetch && device_resident && target.gated_residual) {
                // A fused norm may be the first operation to produce the carry.
                post_norm_prediction = &target;
            } else if (ctx.moe_cross_layer_prefetch) {
                schedule_moe_cross_layer_prefetch(*inputs[0], target, *ctx.backend);
                if (ctx.backend->dispatch_failed()) {
                    ctx.execution_failed = true;
                    return;
                }
            }
        }

        // Dispatch is the useful unit in a trace: it captures one graph op
        // (matmul, attention, MoE, norm, ...) without recording allocator and
        // liveness bookkeeping as fake compute work.
        const uint64_t trace_start = mollm_trace::now_ns();
        bool round_output = false;
        if (ctx.emulate_bf16_activations) {
            round_output = node.op_type == OpType::RMS_NORM || node.op_type == OpType::MOE ||
                node.op_type == OpType::HC_POST || node.op_type == OpType::HC_HEAD ||
                node.op_type == OpType::DSV4_SPARSE_ATTN || node.op_type == OpType::DSV4_GROUPED_LINEAR;
            if (node.op_type == OpType::MATMUL && inputs.size() >= 2 && inputs[1])
                round_output = inputs[1]->prec == Precision::FP8_E4M3 ||
                               inputs[1]->prec == Precision::MXFP4;
        }
        if (i == fused_branch_op) round_output = false;
        bool round_ok = true;
        if (node.op_type == OpType::DSV41_CANDIDATE_BUFFER) {
            if (out.prec != Precision::RAW_U8 || !out.data ||
                !ctx.backend->zero_tensor(out, out.nbytes())) {
                ctx.execution_failed = true;
                return;
            }
        } else if (static_cast<int>(i) != materialized_moe && i != fused_branch_op &&
            !(matmul_pair_enabled && paired_done[i]) && !inline_zero_copy_view && !defer_sigmoid && !defer_up && !defer_mul && !defer_mul_activation && !defer_inject && !defer_moe) {
            bool delegated = false;
            if (hc_pre_norm_enabled && node.op_type == OpType::HC_PRE && out.shape[1] == 1 &&
                graph_params::get_i32(node.params, 3, 0) && i + 2 < nodes.size()) {
                const auto& slice = nodes[i + 1];
                const auto& norm = nodes[i + 2];
                // The immediately following feature view exposes exactly the
                // reduced prefix. Its other consumers still see those values.
                if (slice.op_type == OpType::SLICE && slice.inputs.size() == 1 && slice.inputs[0] == node.id &&
                    graph_params::get_i32(slice.params, 0, -1) == 0 &&
                    graph_params::get_i32(slice.params, 1, -1) == 0 &&
                    graph_params::get_i32(slice.params, 2, -1) == graph_params::get_i32(node.params, 0, 0) &&
                    norm.op_type == OpType::RMS_NORM && norm.inputs.size() == 2 && norm.inputs[0] == slice.id &&
                    norm.inputs[1] != node.id && norm.inputs[1] != slice.id) {
                    auto& normalized = tensors[norm.id];
                    for (int d = 0; d < 4; ++d)
                        normalized.shape[d] = eval_dim(norm.dim_expr[d], norm.out_shape[d], seq_val, ctx.runtime_batch);
                    normalized.prec = norm.out_prec;
                    normalized.compute_strides();
                    const auto* weight = ctx.resolved_inputs[i + 2][1];
                    if (weight && (normalized.data || (normalized.nbytes() > 0 &&
                                       ctx.backend->alloc_output(normalized, normalized.nbytes(), pool)))) {
                        delegated = ctx.backend->dispatch_hc_pre_norm(node, norm, inputs, *weight, out, normalized);
                        if (delegated) fused_branch_op = i + 2;
                    }
                }
            }
            if (moe_hc_post_enabled && node.op_type == OpType::MOE && out.shape[1] == 1 &&
                i + 1 < nodes.size()) {
                const auto& post = nodes[i + 1];
                if (post.op_type == OpType::HC_POST && post.inputs.size() == 3 && post.inputs[0] == node.id &&
                    post.inputs[1] != node.id && post.inputs[2] != node.id &&
                    graph_params::get_i32(post.params, 2, 0)) {
                    auto& next = tensors[post.id];
                    for (int d = 0; d < 4; ++d)
                        next.shape[d] = eval_dim(post.dim_expr[d], post.out_shape[d], seq_val, ctx.runtime_batch);
                    next.prec = post.out_prec;
                    next.compute_strides();
                    if (next.data || (next.nbytes() > 0 && ctx.backend->alloc_output(next, next.nbytes(), pool))) {
                        delegated = ctx.backend->dispatch_moe_hc_post(node, post, inputs,
                            ctx.resolved_inputs[i + 1], out, next, ctx.thread_pool);
                        if (delegated) {
                            fused_branch_op = i + 1;
                            round_output = false;
                        }
                    }
                }
            }
            const int32_t partner=matmul_pair_enabled?ctx.matmul_pair_consumers[i]:-1;
            if(partner>=0 && within_segment(partner) && inputs.size()==2 && inputs[0] &&
               ctx.backend->supports_matmul_pair_rows(inputs[0]->shape[1]) &&
               inputs[0]->shape[2]==1 && inputs[0]->shape[3]==1) {
                const auto& other=nodes[partner];auto& other_out=tensors[other.id];
                for(int d=0;d<4;++d)
                    other_out.shape[d]=eval_dim(other.dim_expr[d],other.out_shape[d],seq_val,ctx.runtime_batch);
                other_out.prec=other.out_prec;other_out.compute_strides();
                // Early allocation is optional: a later allocation may succeed
                // after intervening temporaries reach their original last use.
                const bool ready=other_out.data || (other_out.nbytes()>0 &&
                    ctx.backend->alloc_output(other_out,other_out.nbytes(),pool));
                if(ready) {
                    delegated=ctx.backend->dispatch_matmul_pair(node,other,inputs,
                        ctx.resolved_inputs[partner],&out,&other_out,ctx.thread_pool);
                    if(delegated)paired_done[partner]=1;
                }
            }
            if(mul_activation_consumer) {
                const bool scaled=node.op_type==OpType::MUL;
                const auto& act=scaled?nodes[size_t(pending_mul)+1]:node;
                Tensor* activation_out=&out;
                if(scaled) {
                    const auto* scale=inputs[node.inputs[0]==act.id?1:0];
                    delegated=ctx.backend->dispatch_mul_activation_scale(nodes[pending_mul],act,
                        ctx.resolved_inputs[pending_mul],*scale,&out,ctx.thread_pool);
                    if(!delegated && !ctx.backend->dispatch_failed()) {
                        activation_out=&tensors[act.id];
                        if(!activation_out->data && activation_out->nbytes()>0 &&
                           !ctx.backend->alloc_output(*activation_out,activation_out->nbytes(),pool)) {
                            ctx.execution_failed=true;return;
                        }
                    }
                }
                const bool pair_done=!delegated && !ctx.backend->dispatch_failed() &&
                    ctx.backend->dispatch_mul_activation(nodes[pending_mul],act,
                        ctx.resolved_inputs[pending_mul],activation_out,ctx.thread_pool);
                if(!scaled)delegated=pair_done;
                if(!delegated && !pair_done && !ctx.backend->dispatch_failed()) {
                    auto& product=tensors[nodes[pending_mul].id];
                    if(!product.data && product.nbytes()>0 &&
                       !ctx.backend->alloc_output(product,product.nbytes(),pool)) {
                        ctx.execution_failed=true;return;
                    }
                    ctx.backend->dispatch(nodes[pending_mul],ctx.resolved_inputs[pending_mul],&product,ctx.thread_pool);
                    if(scaled && !ctx.backend->dispatch_failed())
                        ctx.backend->dispatch(act,ctx.resolved_inputs[size_t(pending_mul)+1],activation_out,ctx.thread_pool);
                }
            }
            if(hc_up_consumer){
                delegated=ctx.backend->dispatch_hc_up_reduce(nodes[pending_up],node,
                    ctx.hc_up_reduce_inputs[i],&out,ctx.thread_pool);
                if(!delegated&&!ctx.backend->dispatch_failed()){
                    auto& up=tensors[nodes[pending_up].id];
                    if(!up.data&&up.nbytes()>0&&!ctx.backend->alloc_output(up,up.nbytes(),pool)){
                        ctx.execution_failed=true;return;
                    }
                    ctx.backend->dispatch(nodes[pending_up],ctx.resolved_inputs[pending_up],&up,ctx.thread_pool);
                }
            }
            if (inject_rms_consumer) {
                auto& carry = tensors[nodes[pending_inject].id];
                if(pending_moe>=0){
                    auto& branch=tensors[nodes[pending_moe].id];
                    delegated=ctx.backend->dispatch_moe_gr_inject_rms(nodes[pending_moe],nodes[pending_inject],node,
                        ctx.resolved_inputs[pending_moe],ctx.gr_inject_rms_inputs[i],&branch,&carry,&out,ctx.thread_pool);
                    if(!delegated&&!ctx.backend->dispatch_failed())
                        ctx.backend->dispatch(nodes[pending_moe],ctx.resolved_inputs[pending_moe],&branch,ctx.thread_pool);
                }
                if(!delegated&&!ctx.backend->dispatch_failed())delegated = ctx.backend->dispatch_gr_inject_rms(
                    nodes[pending_inject], node, ctx.gr_inject_rms_inputs[i],
                    &carry, &out, ctx.thread_pool);
                if (!delegated && !ctx.backend->dispatch_failed())
                    ctx.backend->dispatch(nodes[pending_inject],
                        ctx.resolved_inputs[pending_inject], &carry, ctx.thread_pool);
            }
            if (fused_consumer&&!delegated&&!ctx.backend->dispatch_failed()) {
                delegated = ctx.backend->dispatch_sigmoid_gr_reduce(
                    node, ctx.sigmoid_gr_reduce_inputs[i], &out, ctx.thread_pool);
                if (!delegated && !ctx.backend->dispatch_failed()) {
                    // A backend may reject a dynamic shape. Materialize the
                    // deferred gate before ordinary consumer dispatch.
                    auto& gate = tensors[nodes[pending_sigmoid].id];
                    if (!gate.data && gate.nbytes() > 0 &&
                        !ctx.backend->alloc_output(gate, gate.nbytes(), pool)) {
                        std::fprintf(stderr, "execute: deferred sigmoid allocation failed\n");
                        ctx.execution_failed = true;
                        return;
                    }
                    ctx.backend->dispatch(nodes[pending_sigmoid],
                        ctx.resolved_inputs[pending_sigmoid], &gate, ctx.thread_pool);
                }
            }
            if (ctx.moe_backend && node.op_type == OpType::MOE &&
                out.shape[1] == 1) {
                bool success = false;
                delegated = ctx.moe_backend->dispatch_host_moe(
                    node, inputs, &out, ctx.thread_pool, success);
                if (delegated && !success) {
                    std::fprintf(
                        stderr,
                        "execute: routed-MoE accelerator failed at node %u\n",
                        node.id);
                    ctx.execution_failed = true;
                    return;
                }
            }
            if (!delegated && !ctx.backend->dispatch_failed() && ctx.matmul_backend &&
                node.op_type == OpType::MATMUL) {
                const auto result = ctx.matmul_backend->dispatch(
                    node, inputs, &out, ctx.thread_pool);
                if (result == HostMatmulResult::Failed) {
                    std::fprintf(stderr,
                        "execute: host matmul accelerator failed at node %u\n",
                        node.id);
                    ctx.execution_failed = true;
                    return;
                }
                delegated = result == HostMatmulResult::Completed;
            }
            if (!delegated && !ctx.backend->dispatch_failed()) {
                if (round_output) {
                    round_ok = ctx.backend->dispatch_bf16(node, inputs, out, ctx.thread_pool);
                    round_output = false;
                } else {
                    ctx.backend->dispatch(node, inputs, &out, ctx.thread_pool);
                }
            }
        }
        if (ctx.backend->dispatch_failed()) {
            std::fprintf(
                stderr, "execute: backend rejected node %u (%s)\n",
                node.id, op_type_name(node.op_type));
            ctx.execution_failed = true;
            return;
        }
        if (!round_ok || (round_output && !ctx.backend->round_to_bf16(out))) {
            std::fprintf(stderr, "execute: backend failed BF16 boundary for node %u (%s)\n",
                         node.id, op_type_name(node.op_type));
            ctx.execution_failed = true;
            return;
        }
        if (trace_start != 0) {
            const std::string args =
                "{\"graph\":\"" + std::string(ctx.trace_label ? ctx.trace_label : "graph") +
                "\",\"node\":" + std::to_string(node.id) +
                ",\"shape\":[" + std::to_string(out.shape[0]) + "," +
                std::to_string(out.shape[1]) + "," + std::to_string(out.shape[2]) + "," +
                std::to_string(out.shape[3]) + "]}";
            mollm_trace::record_duration("graph", op_type_name(node.op_type), trace_start,
                                         mollm_trace::now_ns(), args);
        }

        // The selected norm has now dispatched. Its input still owns live
        // storage until the release queue below. copy_to_host also resolves
        // compact device carries and the provider can decline before any copy.
        if (post_norm_prediction) {
            schedule_moe_cross_layer_prefetch(*inputs[0], *post_norm_prediction, *ctx.backend);
            if (ctx.backend->dispatch_failed()) {
                ctx.execution_failed = true;
                return;
            }
        }

        // Node dumping is an opt-in diagnostic.  Do not probe the process
        // environment for every graph node in normal inference.
        static const bool dump_nodes_enabled = getenv("MOLLM_DUMP_NODES") != nullptr;
        // Raw dumps additionally cover INT32 nodes, because the DSA indexer's
        // output is exactly what a selection mismatch would show up in.
        static const char* raw_dump_dir = getenv("MOLLM_DUMP_TENSORS");
        static const char* raw_dump_op = getenv("MOLLM_DUMP_TENSOR_OP");
        static const bool raw_dump_device_fp32 =
            getenv("MOLLM_DUMP_TENSOR_DEVICE_F32") != nullptr;
        const bool matches_dump_op = !raw_dump_op ||
            std::strcmp(raw_dump_op, op_type_name(node.op_type)) == 0;
        if (raw_dump_dir && *raw_dump_dir && matches_dump_op && out.data &&
            (out.prec == Precision::FP32 || out.prec == Precision::INT32)) {
            char rpath[1024];
            snprintf(rpath, sizeof(rpath), "%s/raw_%03u_op_%d.%s",
                     raw_dump_dir, node.id, (int)node.op_type,
                     out.prec == Precision::INT32 ? "i32" : "f32");
            if (FILE* rfp = fopen(rpath, "wb")) {
                const void* src = out.data;
                std::vector<int32_t> host_i32;
                std::vector<float> host_fp32;
                if (device_resident) {
                    if (out.prec == Precision::FP32 &&
                        (raw_dump_op || raw_dump_device_fp32) && out.is_contiguous()) {
                        host_fp32.resize(static_cast<size_t>(out.nelements()));
                        src = ctx.backend->copy_to_host(out, host_fp32.data(),
                            host_fp32.size() * sizeof(float)) ? host_fp32.data() : nullptr;
                    } else if (out.prec == Precision::INT32) {
                        host_i32.resize(
                            static_cast<size_t>(out.nelements()));
                        ctx.backend->copy_to_host(
                            out, host_i32.data(),
                            host_i32.size() * sizeof(int32_t));
                        src = host_i32.data();
                    } else {
                        src = nullptr;
                    }
                }
                if (src) {
                    fwrite(src, out.prec == Precision::INT32
                                    ? sizeof(int32_t) : sizeof(float),
                           static_cast<size_t>(out.nelements()), rfp);
                }
                fclose(rfp);
                snprintf(rpath, sizeof(rpath), "%s/raw_%03u_op_%d.shape",
                         raw_dump_dir, node.id, (int)node.op_type);
                if (FILE* sp = fopen(rpath, "w")) {
                    fprintf(sp, "%lld %lld %lld %lld\n",
                            (long long)out.shape[0], (long long)out.shape[1],
                            (long long)out.shape[2], (long long)out.shape[3]);
                    fclose(sp);
                }
            }
        }
        static const bool dump_first_row = getenv("MOLLM_DUMP_FIRST_ROW") != nullptr;
        static const bool dump_node_hash = getenv("MOLLM_DUMP_NODE_HASH") != nullptr;
        static const int dump_row_offset = [] {
            const char* value = getenv("MOLLM_DUMP_ROW_OFFSET");
            if (!value) return 0;
            char* end = nullptr;
            long parsed = std::strtol(value, &end, 10);
            return end != value && !*end && parsed >= 0 && parsed <= 65535
                ? static_cast<int>(parsed) : 0;
        }();
        static const int dump_first_row_max_seq = [] {
            const char* value = getenv("MOLLM_DUMP_FIRST_ROW_MAX_SEQ");
            if (!value) return 4;
            char* end = nullptr;
            long parsed = std::strtol(value, &end, 10);
            return end != value && !*end && parsed > 0 && parsed <= 65535 ? static_cast<int>(parsed) : 4;
        }();
        static const int dump_node_limit = [] {
            const char* value = getenv("MOLLM_DUMP_NODE_LIMIT");
            if (!value) return -1;
            char* end = nullptr;
            long parsed = std::strtol(value, &end, 10);
            return end != value && !*end && parsed >= 0 && parsed <= 1000000 ? static_cast<int>(parsed) : -1;
        }();
        if (dump_nodes_enabled && (dump_node_limit < 0 || node.id <= dump_node_limit) &&
            (!dump_first_row || ctx.runtime_seq_len <= dump_first_row_max_seq) &&
            (!dump_first_row || dump_row_offset < out.shape[1]) &&
            out.data && out.prec == Precision::FP32) {
            std::vector<float> host_dump;
            const float* d = out.ptr<float>();
            if (device_resident) {
                if (!out.is_contiguous()) {
                    std::fprintf(
                        stderr, "NODE %u op=%d non-contiguous device "
                        "output omitted\n",
                        node.id, static_cast<int>(node.op_type));
                    d = nullptr;
                } else {
                    host_dump.resize(
                        static_cast<size_t>(dump_first_row && node.op_type != OpType::SHORTCONV
                            ? out.shape[0] : out.nelements()));
                    if (!ctx.backend->copy_to_host(
                            out, host_dump.data(),
                            host_dump.size() * sizeof(float),
                            dump_first_row && node.op_type != OpType::SHORTCONV
                                ? size_t(dump_row_offset) * out.stride[1] : 0)) {
                        ctx.execution_failed = true;
                        return;
                    }
                    d = host_dump.data();
                }
            }
            if (d && dump_first_row &&
                (!device_resident || node.op_type == OpType::SHORTCONV))
                d += node.op_type == OpType::SHORTCONV ? dump_row_offset
                    : size_t(dump_row_offset) * out.stride[1] / sizeof(float);
            if (d) {
                double sum = 0.0, sum_sq = 0.0;
                float max_abs = 0.0f;
                uint64_t hash = 14695981039346656037ull;
                // Compare one selected token of the first outer slice.
                // ShortConv has a special dim-major physical layout.
                // Other outer slices and omitted strided views are not covered.
                const int64_t dump_count = dump_first_row ? out.shape[0] : out.nelements();
                for (int64_t j = 0; j < dump_count; ++j) {
                    const int64_t index = dump_first_row && node.op_type == OpType::SHORTCONV
                        ? j * out.shape[1] : j;
                    sum += d[index];
                    sum_sq += (double)d[index] * d[index];
                    max_abs = std::max(max_abs, std::fabs(d[index]));
                    uint32_t bits;
                    std::memcpy(&bits, d + index, sizeof(bits));
                    for (int byte = 0; byte < 4; ++byte) {
                        hash ^= (bits >> (byte * 8)) & 255;
                        hash *= 1099511628211ull;
                    }
                }
                const int64_t sample_stride = dump_first_row && node.op_type == OpType::SHORTCONV
                    ? out.shape[1] : 1;
                fprintf(stderr, "NODE %u op=%d shape=%lld,%lld,%lld,%lld  "
                        "%.5f %.5f %.5f sum=%.9g sq=%.9g max=%.9g\n",
                        node.id, (int)node.op_type,
                        (long long)out.shape[0], (long long)out.shape[1],
                        (long long)out.shape[2], (long long)out.shape[3],
                         d[0], dump_count>1?d[sample_stride]:0,
                         dump_count>2?d[2*sample_stride]:0, sum, sum_sq, max_abs);
                if (dump_first_row)
                    fprintf(stderr, "ROW graph=%s node=%u op=%s count=%lld hash=%016llx row=%d\n",
                            ctx.trace_label, node.id, op_type_name(node.op_type),
                            (long long)dump_count, static_cast<unsigned long long>(hash), dump_row_offset);
                else if (dump_node_hash)
                    fprintf(stderr, "HASH graph=%s node=%u op=%s count=%lld hash=%016llx\n",
                            ctx.trace_label, node.id, op_type_name(node.op_type),
                            (long long)dump_count, static_cast<unsigned long long>(hash));
            }
        }
        // Release completed tensors. Classify borrowed views before mutating
        // any producer in this release batch; a producer and its view can have
        // the same last-use node.
        const auto& rels = reuse_workspace || defer_sigmoid || defer_up || defer_mul || defer_mul_activation || defer_inject || defer_moe ||
            (pending_moe>=0&&!inject_rms_consumer) ? empty_release_batch :
            (hc_up_consumer ? ctx.hc_up_reduce_release_queue[i] :
             inject_rms_consumer&&pending_moe>=0 ? ctx.moe_gr_inject_rms_release_queue[i] :
             inject_rms_consumer ? ctx.gr_inject_rms_release_queue[i] :
             fused_consumer ? ctx.sigmoid_gr_reduce_release_queue[i] :
             mul_activation_consumer ? ctx.mul_activation_release_queue[i] : ctx.release_queue[i]);
        std::vector<uint8_t> rel_borrowed(rels.size(), 0);
        for (size_t r = 0; r < rels.size(); r++) {
            uint32_t rel_id = rels[r];
            const auto& producer = nodes[ctx.node_index_by_id[rel_id]];
            auto op = producer.op_type;
            if (op == OpType::SLICE || op == OpType::PERMUTE) {
                rel_borrowed[r] = 1;
            } else if (op == OpType::RESHAPE && !producer.inputs.empty()) {
                auto& t = tensors[rel_id];
                const Tensor& src = tensors[producer.inputs[0]];
                rel_borrowed[r] = (device_resident ? device_reshape_borrows(ctx.backend, src, t)
                                                   : t.shares_storage_with(src)) ? 1 : 0;
            } else if (op == OpType::CONTIGUOUS &&
                       !producer.inputs.empty()) {
                const Tensor& src =
                    tensors[producer.inputs[0]];
                rel_borrowed[r] =
                    device_resident && src.is_contiguous() ? 1 : 0;
            }
        }

        for (size_t r = 0; r < rels.size(); r++) {
            uint32_t rel_id = rels[r];
            if (!segmented && static_cast<int>(i) == stop_after_node_index && rel_id == node.id)
                continue;
            auto& t = tensors[rel_id];
            auto op = nodes[ctx.node_index_by_id[rel_id]].op_type;
            if (op == OpType::INPUT || op == OpType::CONSTANT)
                continue;
            if (!rel_borrowed[r] && t.data && t.mem_type == MemoryType::POOLED && t.nbytes() > 0) {
                if (!device_resident && t.owner_id != 0 && t.owner_id != pool->id()) {
                    std::fprintf(stderr,
                                 "execute_graph: owner mismatch in release_queue for node %u (%p owner=%u pool=%u)\n",
                                 rel_id, t.data, t.owner_id, pool->id());
                    assert(false && "execute_graph release_queue owner mismatch");
                    ctx.execution_failed = true;
                    return;
                }
                ctx.backend->free_output(t, pool);
            } else if (!rel_borrowed[r]) {
                continue;
            }
            t.data = nullptr;
            t.device.buffer = nullptr;
            t.device.offset = 0;
            t.mem_type = MemoryType::NONE;
            t.owner_id = 0;
            t.storage_id = 0;
        }

        if(defer_mul)pending_mul=static_cast<int32_t>(i);
        else if(mul_activation_consumer && !defer_mul_activation)pending_mul=-1;
        if (defer_sigmoid) pending_sigmoid = static_cast<int32_t>(i);
        else if (fused_consumer) pending_sigmoid = -1;
        if(defer_up)pending_up=static_cast<int32_t>(i);
        else if(hc_up_consumer)pending_up=-1;
        if (defer_inject) pending_inject = static_cast<int32_t>(i);
        else if (inject_rms_consumer) pending_inject = -1;
        if(defer_moe)pending_moe=static_cast<int32_t>(i);
        else if(inject_rms_consumer)pending_moe=-1;
        if (ctx.profile_enabled && node.id < ctx.profile_stats.size()) {
            auto end_time = std::chrono::steady_clock::now();
            auto elapsed_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
            auto& stat = ctx.profile_stats[node.id];
            stat.calls += 1;
            stat.total_ns += elapsed_ns;
        }
        if (stop_after_node_index >= 0 &&
            static_cast<int>(i) >= stop_after_node_index)
            break;
    }

    if (ctx.reuse_same_shape_workspace && has_dynamic &&
        (!segmented || stop_after_node_index == static_cast<int>(nodes.size()) - 1)) {
        ctx.workspace_shape_valid = true;
        ctx.workspace_runtime_seq_len = ctx.runtime_seq_len;
        ctx.workspace_runtime_batch = ctx.runtime_batch;
        ctx.workspace_static_padded = ctx.static_padded;
        ctx.workspace_padded_seq_len = ctx.padded_seq_len;
    }
}

void execute_graph(ExecContext& ctx, int stop_after_node_index) {
    ctx.segment_next = -1;
    execute_graph_impl(ctx, stop_after_node_index, 0, false);
}

static bool validate_graph_segment(ExecContext& ctx, int first, int end) {
    auto reject = [&] {
        std::fprintf(stderr, "execute_graph_segment: invalid range or suspended execution identity\n");
        ctx.execution_failed = true;
    };
    if (!ctx.graph || !ctx.pool || !ctx.backend || first < 0 || end <= first ||
        static_cast<size_t>(end) > ctx.graph->nodes.size()) {
        reject(); return false;
    }
    if (first == 0) {
        if (ctx.segment_next > 0) { reject(); return false; }
        ctx.segment_graph = ctx.graph; ctx.segment_pool = ctx.pool;
        ctx.segment_backend = ctx.backend; ctx.segment_moe_backend = ctx.moe_backend;
        ctx.segment_seq = ctx.runtime_seq_len; ctx.segment_batch = ctx.runtime_batch;
        ctx.segment_static_padded = ctx.static_padded;
        ctx.segment_fusions_identity = ctx.segment_fusions_enabled;
        ctx.segment_padded_seq = ctx.padded_seq_len;
    } else if (ctx.segment_next != first || ctx.segment_graph != ctx.graph ||
               ctx.segment_pool != ctx.pool || ctx.segment_backend != ctx.backend ||
               ctx.segment_moe_backend != ctx.moe_backend ||
               ctx.segment_seq != ctx.runtime_seq_len || ctx.segment_batch != ctx.runtime_batch ||
               ctx.segment_static_padded != ctx.static_padded ||
               ctx.segment_fusions_identity != ctx.segment_fusions_enabled ||
               ctx.segment_padded_seq != ctx.padded_seq_len || ctx.execution_failed) {
        reject(); return false;
    }
    return true;
}

void execute_graph_segment(ExecContext& ctx, int first, int end) {
    if (!validate_graph_segment(ctx, first, end)) return;
    execute_graph_impl(ctx, end - 1, first, true);
    ctx.segment_next = ctx.execution_failed || static_cast<size_t>(end) == ctx.graph->nodes.size()
        ? -1 : end;
}

int execute_graph_moe_pair(ExecContext& a, ExecContext& b, int index) {
    auto reject = [&] {
        std::fprintf(stderr, "execute_graph_moe_pair: unsupported frame/node identity\n");
        a.execution_failed = b.execution_failed = true;
        return -1;
    };
    if (&a == &b || a.graph == b.graph || index <= 0 || a.backend != b.backend ||
        !a.backend || a.moe_backend || b.moe_backend || a.static_padded || b.static_padded ||
        a.profile_enabled || b.profile_enabled || a.thread_pool != b.thread_pool ||
        a.emulate_bf16_activations != b.emulate_bf16_activations ||
        a.runtime_seq_len < 1 || a.runtime_seq_len > 1024 ||
        b.runtime_seq_len < 1 || b.runtime_seq_len > 1024 ||
        !validate_graph_segment(a, index, index + 1) ||
        !validate_graph_segment(b, index, index + 1)) return reject();
    const auto& na = a.graph->nodes[index]; const auto& nb = b.graph->nodes[index];
    if (na.op_type != OpType::MOE || nb.op_type != OpType::MOE || na.id != nb.id ||
        na.inputs != nb.inputs || na.params.i32 != nb.params.i32 ||
        na.params.f32 != nb.params.f32 || na.params.str != nb.params.str ||
        na.out_prec != nb.out_prec || a.resolved_inputs.size() <= size_t(index) ||
        b.resolved_inputs.size() <= size_t(index)) return reject();
    for (int d = 0; d < 4; ++d)
        if (na.out_shape[d] != nb.out_shape[d] || na.dim_expr[d].kind != nb.dim_expr[d].kind ||
            na.dim_expr[d].coeff != nb.dim_expr[d].coeff) return reject();
    for (ExecContext* c : {&a, &b}) {
        const auto& n = c->graph->nodes[index]; auto& out = c->graph->runtime.tensors[n.id];
        if (out.data || out.device.buffer) return reject();
        for (int d = 0; d < 4; ++d)
            out.shape[d] = eval_dim(n.dim_expr[d], n.out_shape[d], c->runtime_seq_len, c->runtime_batch);
        out.prec = n.out_prec; out.compute_strides();
        if (!out.nbytes() || !c->backend->alloc_output(out, out.nbytes(), c->pool)) return reject();
    }
    a.backend->clear_dispatch_error(); a.backend->begin_execution();
    const bool merged = a.backend->dispatch_moe_pair(na, a.resolved_inputs[index],
        b.resolved_inputs[index], &a.graph->runtime.tensors[na.id], &b.graph->runtime.tensors[nb.id],
        a.thread_pool);
    if (a.backend->dispatch_failed()) return reject();
    for (ExecContext* c : {&a, &b}) {
        execute_graph_impl(*c, index, index, true, merged ? index : -1);
        c->segment_next = c->execution_failed || size_t(index + 1) == c->graph->nodes.size()
            ? -1 : index + 1;
        if (c->execution_failed || c->backend->dispatch_failed()) return reject();
    }
    return merged ? 1 : 0;
}
