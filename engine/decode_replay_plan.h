#pragma once

#include "graph/graph.h"
#include <algorithm>
#include <unordered_map>

namespace mollm::detail {

// Conservative one-token replay proof. Every mutable INPUT must be either
// backed up or a known append-only KV cache; no view/unknown consumer may
// expose that storage to another writer. Unsupported operators keep ordinary
// demand decode. This is independent of model names and weight formats.
inline bool decode_replay_states_covered(const Graph& graph,
        const std::vector<Tensor*>& recurrent, const std::vector<Tensor*>& append_only) {
    const auto& tensors=graph.runtime.tensors;
    if(tensors.size()!=graph.nodes.size())return false;
    struct Range {size_t begin,end;int kind;};
    std::unordered_map<void*,std::vector<Range>> ranges;
    auto add=[&](const std::vector<Tensor*>& states,int kind) {
        for(auto* state:states)if(state && state->view_span_bytes()) {
            if(!state->device.buffer || state->device.offset>SIZE_MAX-state->view_span_bytes())return false;
            auto& list=ranges[state->device.buffer];
            const Range next{state->device.offset,state->device.offset+state->view_span_bytes(),kind};
            if(std::none_of(list.begin(),list.end(),[&](const Range& r){return r.begin==next.begin && r.end==next.end && r.kind==kind;}))list.push_back(next);
        }
        return true;
    };
    if(!add(recurrent,1) || !add(append_only,2))return false;
    std::vector<int> kinds(tensors.size(),0);
    std::vector<const Tensor*> roots(tensors.size(),nullptr);
    for(size_t i=0;i<graph.nodes.size();++i) {
        const auto& node=graph.nodes[i];const auto& tensor=tensors[i];
        if(node.id!=i || std::any_of(node.inputs.begin(),node.inputs.end(),[&](uint32_t id){return id>=i;}))return false;
        if(node.op_type==OpType::INPUT) {
            if(node.params.str.empty())return false;
            const auto& name=node.params.str[0];
            if(name=="hidden" || name=="mask" || name=="cos" || name=="sin" ||
               name=="token_ids" || name=="position" || name=="n_tokens") {
                if(tensor.device.buffer && ranges.count(tensor.device.buffer))return false;
                continue;
            }
            const auto found=ranges.find(tensor.device.buffer);
            if(found==ranges.end())return false;
            for(const auto& r:found->second)
                if(tensor.device.offset==r.begin && tensor.view_span_bytes()==r.end-r.begin){kinds[i]=r.kind;roots[i]=&tensor;}
            if(!kinds[i])return false;
        } else if((node.op_type==OpType::RESHAPE || node.op_type==OpType::PERMUTE) &&
                  !node.inputs.empty() && kinds[node.inputs[0]]==2) {
            // KV views must preserve the metadata header address. A replay
            // overwrites only the appended row and rewinds that same header.
            const Tensor* root=roots[node.inputs[0]];roots[i]=root;kinds[i]=2;
            if(tensor.device.buffer && (tensor.device.buffer!=root->device.buffer ||
               tensor.device.offset!=root->device.offset || tensor.view_span_bytes()>root->view_span_bytes()))return false;
            if(!tensor.device.buffer && tensor.data)return false;
        } else if(tensor.device.buffer && tensor.view_span_bytes()) {
            const auto found=ranges.find(tensor.device.buffer);
            if(found!=ranges.end())for(const auto& r:found->second) {
                if(tensor.device.offset>SIZE_MAX-tensor.view_span_bytes() ||
                   (tensor.device.offset<r.end && r.begin<tensor.device.offset+tensor.view_span_bytes()))return false;
            }
        }
    }
    for(const auto& node:graph.nodes) {
        std::vector<std::pair<size_t,int>> state_operands;
        switch(node.op_type) {
        case OpType::GATED_DELTANET_PREFILL:case OpType::GATED_DELTANET_DECODE:state_operands={{7,1}};break;
        case OpType::GATED_DELTANET_CONV_DECODE:state_operands={{7,1},{9,1}};break;
        case OpType::SHORTCONV:case OpType::PLE_DILATED_CONV:state_operands={{2,1}};break;
        case OpType::PLE_LOOKUP:state_operands={{1,1}};break;
        case OpType::SDPA:state_operands={{4,2},{5,2}};break;
        case OpType::RESHAPE:case OpType::PERMUTE:
            if(kinds[node.id]==2)state_operands={{0,2}};
            break;
        case OpType::INPUT:case OpType::CONSTANT:case OpType::MATMUL:case OpType::MATMUL_BATCH:
        case OpType::RMS_NORM:case OpType::LAYER_NORM:case OpType::ADD_RMS_NORM:
        case OpType::RMS_NORM_ROPE:case OpType::QK_RMS_NORM_ROPE:case OpType::GROUP_RMS_NORM:
        case OpType::SILU:case OpType::GELU:case OpType::TANH:case OpType::ROTARY_EMBED:
        case OpType::CONCAT:case OpType::SLICE:
        case OpType::TILE:case OpType::CONTIGUOUS:case OpType::ADD:case OpType::MUL:
        case OpType::SIGMOID:case OpType::EXP:case OpType::SOFTPLUS:case OpType::SIGMOID_EXACT:
        case OpType::EXP_EXACT:case OpType::SWIGLU:case OpType::SIGMOID_MUL:
        case OpType::MOE:case OpType::HC_PRE:case OpType::HC_POST:case OpType::HC_HEAD:
        case OpType::HC_PRE_ID:case OpType::HC_POST_ID:case OpType::HC_HEAD_ID:
        case OpType::GR_REDUCE:case OpType::GR_INJECT:case OpType::PLE_GATE:break;
        default:return false;
        }
        for(const auto& operand:state_operands)
            if(operand.first>=node.inputs.size() || kinds[node.inputs[operand.first]]!=operand.second)return false;
        for(size_t i=0;i<node.inputs.size();++i)if(kinds[node.inputs[i]] &&
            std::none_of(state_operands.begin(),state_operands.end(),[&](const auto& p){return p.first==i;}))return false;
    }
    return true;
}

} // namespace mollm::detail
