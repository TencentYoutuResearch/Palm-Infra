#include "engine/decode_replay_plan.h"
#include <cstdio>

int main() {
    int failures=0;
    auto check=[&](bool ok,const char* why){if(!ok){std::fprintf(stderr,"FAIL %s\n",why);++failures;}};
    Graph graph;graph.nodes.reserve(5);graph.runtime.tensors.reserve(5);graph.nodes.resize(4);graph.runtime.tensors.resize(4);
    for(size_t i=0;i<4;++i)graph.nodes[i].id=uint32_t(i);
    graph.nodes[0].op_type=OpType::INPUT;graph.nodes[0].params.str={"hidden"};
    graph.nodes[1].op_type=OpType::CONSTANT;
    graph.nodes[2].op_type=OpType::INPUT;graph.nodes[2].params.str={"state"};
    graph.nodes[3].op_type=OpType::SHORTCONV;graph.nodes[3].inputs={0,1,2};
    float storage[16]{};
    auto& state=graph.runtime.tensors[2];state=Tensor::create(Precision::FP32,MemoryType::EXTERNAL,16,1,1,1,storage);
    state.device.buffer=storage;
    auto covered=[&]{return mollm::detail::decode_replay_states_covered(graph,{&state},{});};
    check(covered(),"known recurrent writer is covered");
    check(!mollm::detail::decode_replay_states_covered(graph,{},{}),"unknown persistent input is rejected");
    check(!mollm::detail::decode_replay_states_covered(graph,{}, {&state}),"recurrent writer cannot use KV rewind coverage");
    graph.nodes[3].op_type=OpType::ADD;
    check(!covered(),"unrecognized state consumer cannot mutate protected storage");
    graph.nodes[3].op_type=OpType::RWKV7;
    check(!covered(),"unqualified writer keeps ordinary decode");
    graph.nodes[3].op_type=OpType::SHORTCONV;graph.nodes[3].inputs={0,1};
    check(!covered(),"missing declared state operand is rejected");graph.nodes[3].inputs={0,1,2};
    graph.runtime.tensors[1]=state;
    check(!covered(),"constant alias of protected state is rejected");graph.runtime.tensors[1]={};
    graph.runtime.tensors[3]=state;
    check(!covered(),"output alias of protected state is rejected");graph.runtime.tensors[3]={};
    graph.nodes[3].inputs[0]=3;
    check(!covered(),"non-topological/self input is rejected");graph.nodes[3].inputs[0]=0;
    graph.nodes[3].op_type=OpType::PLE_LOOKUP;graph.nodes[3].inputs={0,2,1};
    check(covered(),"PLE history is covered as recurrent storage");
    graph.nodes[3].op_type=OpType::SDPA;graph.nodes[3].inputs={0,0,0,0,2,2};
    check(mollm::detail::decode_replay_states_covered(graph,{}, {&state}),"append-only KV inputs can use length rewind");
    check(!covered(),"KV append cannot be misclassified as a recurrent-only operand");
    graph.nodes.resize(5);graph.runtime.tensors.resize(5);graph.nodes[4]=graph.nodes[3];
    graph.nodes[4].id=4;graph.nodes[4].inputs={0,0,0,0,3,3};
    graph.nodes[3].op_type=OpType::RESHAPE;graph.nodes[3].inputs={2};
    check(mollm::detail::decode_replay_states_covered(graph,{}, {&state}),"unmaterialized KV reshape preserves rewind proof");
    graph.runtime.tensors[3]=state;
    check(mollm::detail::decode_replay_states_covered(graph,{}, {&state}),"materialized KV reshape preserves the same header");
    graph.runtime.tensors[3].device.offset=4;
    check(!mollm::detail::decode_replay_states_covered(graph,{}, {&state}),"KV view cannot move the metadata header");
    graph.runtime.tensors[3]={};graph.nodes[3].op_type=OpType::SLICE;
    check(!mollm::detail::decode_replay_states_covered(graph,{}, {&state}),"unqualified KV slicing keeps ordinary decode");
    graph.nodes.resize(4);graph.runtime.tensors.resize(4);
    graph.nodes[3].inputs={0,0,0,0,2,2};
    graph.nodes[3].op_type=OpType::QSA_INDEXER;
    check(!mollm::detail::decode_replay_states_covered(graph,{}, {&state}),"unsupported append writer is rejected");
    return failures?1:0;
}
