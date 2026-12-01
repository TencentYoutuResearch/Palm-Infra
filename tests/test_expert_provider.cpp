#include "runtime/expert_provider.h"
#include "runtime/expert_prediction.h"
#include "backends/cpu/backend.h"
#include "graph/execute.h"
#include "core/quant_layouts.h"
#include "runtime/threading.h"
#include "kernels/cpu/moe/moe.h"

#include <array>
#include <cmath>
#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* label) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); ++failures; }
}

// Deliberately has no SSD descriptors, package files, or cache implementation.
class MemoryExperts final : public ExpertProvider {
public:
    ExpertSource gate_source, down_source;
    std::array<int, 2> pins{};
    int released = 0;
    int finished = 0;
    bool streaming = false;
    bool lose_readiness = false;
    bool fail_second = false;
    bool delay_first = false;
    bool second_consumed = false;
    std::vector<int> delivery_order;
    float gate_weights[2][2] = {{1, 2}, {2, 1}};
    float down_weights[2] = {1, 3};

    MemoryExperts() {
        gate_source.provider = down_source.provider = this;
        gate_source.layer = down_source.layer = 0;
    }
    uint64_t prediction_epoch = 0;
    std::function<void()> prediction;
    uint64_t hint_epoch = 0;
    std::vector<int> hints;
    uint64_t prefetch_epoch(const ExpertSource*, const ExpertSource*, size_t, bool) const override {
        return prediction_epoch;
    }
    bool schedule_prediction(std::function<void()> task) override {
        prediction = std::move(task);
        return true;
    }
    void hint_experts(const ExpertSource*, const ExpertSource*, uint64_t epoch,
                      const std::vector<int>& ids, const std::vector<float>&, bool) override {
        hints = ids;
        hint_epoch = epoch;
    }
    bool borrow(const ExpertSource* gate, const ExpertSource* down, int expert,
                ExpertLease& lease, bool wait) override {
        lease.reset();
        if (gate != &gate_source || down != &down_source || expert < 0 || expert > 1)
            return false;
        if (expert == 1 && (fail_second || (!wait && lose_readiness))) return false;
        // Model expert 0 arriving only after the ready batch using expert 1 finishes.
        if (delay_first && expert == 0 && !second_consumed) return false;
        if (delay_first) delivery_order.push_back(expert);
        ++pins[expert];
        Tensor gu = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                    2, 1, 1, 1, gate_weights[expert]);
        Tensor dw = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                    1, 1, 1, 1, &down_weights[expert]);
        lease = ExpertLease(*this, &pins[expert], gu, dw);
        return true;
    }
    bool request_many(const ExpertSource*, const ExpertSource*,
                      const std::vector<int>&) override { return true; }
    bool retain_for_next_forward(const ExpertSource*, const ExpertSource*,
                                 const std::vector<int>&, bool) override { return true; }
    size_t resident_count(const ExpertSource*, const ExpertSource*,
                          const std::vector<int>&) const override { return streaming ? 1 : 2; }
    bool contains(const ExpertSource*, const ExpertSource*, int) const override { return true; }
    bool is_ready(const ExpertSource*, const ExpertSource*, int expert) const override {
        return !delay_first || expert == 1 || second_consumed;
    }
    bool evict(const ExpertSource*, const ExpertSource*, int) override { return false; }
private:
    void release_consumed_lease(void* token, uint64_t) noexcept override {
        ++finished;
        release_lease(token);
    }
    void release_lease(void* token) noexcept override {
        if (token == &pins[1]) second_consumed = true;
        --*static_cast<int*>(token);
        ++released;
    }
};

// Delay the worker until after the producer's graph descriptors are gone.
void test_prediction_snapshot() {
    MemoryExperts provider;
    class SharedDevice : public CPUBackend {
    public:
        bool is_device_resident() const override { return true; }
        void synchronize_for_host_read() override { ++syncs; }
        int syncs = 0;
    } device;
    float value = 1;
    float weights[] = {-1, 1};
    {
        Tensor input = Tensor::create(Precision::FP32, MemoryType::EXTERNAL, 1, 1, 1, 1, &value);
        Tensor router = Tensor::create(Precision::FP32, MemoryType::EXTERNAL, 2, 1, 1, 1, weights);
        Tensor gate, down;
        gate.moe_ssd_source = &provider.gate_source;
        down.moe_ssd_source = &provider.down_source;
        MoePredictionTarget target;
        target.gate_up = &gate;
        target.down = &down;
        target.router = &router;
        target.hidden_size = 1;
        target.num_experts = 2;
        target.top_k = 1;
        schedule_moe_cross_layer_prefetch(input, target, device);
        check(!provider.prediction && device.syncs == 0,
              "ineligible target needs no activation transfer");
        provider.prediction_epoch = 41;
        schedule_moe_cross_layer_prefetch(input, target, device);
    }
    value = -1;
    provider.prediction_epoch = 42;
    check(device.syncs == 1 && provider.prediction != nullptr, "eligible target captures one snapshot");
    if (provider.prediction) provider.prediction();
    check(provider.hints == std::vector<int>{1} && provider.hint_epoch == 41,
          "a deferred hint uses the captured activation and originating pass");
}

void test_gated_residual_prediction() {
    MemoryExperts provider;
    CPUBackend cpu;
    constexpr int hidden_width = 16, wide = hidden_width * 2;
    std::array<float, wide> residual, gamma, router;
    std::array<Q4B8G32Block, wide / 8> down{}, up{};
    std::function<void()> host_prediction;
    float gain = 1;
    for (int i = 0; i < wide; ++i) {
        residual[i] = router[i] = i < hidden_width ? -1.f : 1.f;
        gamma[i] = down[i / 8].scales[i % 8] = up[i / 8].scales[i % 8] = 1;
        down[i / 8].q[i % 8][hidden_width / 2] = 1;
        up[i / 8].q[i % 8][0] = i < hidden_width ? 0x08 : 0x07; // signed -8 or +7
    }
    {
        Graph graph;
        auto node = [&](OpType op, std::vector<uint32_t> inputs, int cols, int rows,
                        std::vector<int32_t> params, float* data = nullptr) {
            auto& n = graph.nodes.emplace_back();
            n.id = static_cast<uint32_t>(graph.nodes.size() - 1);
            n.op_type = op;
            n.inputs = std::move(inputs);
            n.params.i32 = std::move(params);
            n.out_shape[0] = cols;
            n.out_shape[1] = rows;
            graph.runtime.tensors.push_back(Tensor::create(
                Precision::FP32, MemoryType::EXTERNAL, cols, rows, 1, 1, data));
            return n.id;
        };
        auto x = node(OpType::INPUT, {}, wide, 1, {}, residual.data());
        auto g = node(OpType::CONSTANT, {}, wide, 1, {}, gamma.data());
        auto r = node(OpType::CONSTANT, {}, 2, hidden_width, {}, router.data());
        auto gu = node(OpType::CONSTANT, {}, 1, 1, {});
        auto dw = node(OpType::CONSTANT, {}, 1, 1, {});
        graph.runtime.tensors[gu].moe_ssd_source = &provider.gate_source;
        graph.runtime.tensors[dw].moe_ssd_source = &provider.down_source;
        auto source_norm = node(OpType::GROUP_RMS_NORM, {x,g}, wide, 1, {hidden_width});
        auto source_hidden = node(OpType::GR_REDUCE, {source_norm,x}, hidden_width, 1, {hidden_width,2});
        auto previous = node(OpType::MOE, {source_hidden,r,gu,dw}, hidden_width, 1, {hidden_width,2,1});
        // Logical FP16 graph matrices can arrive from the package as packed INT4.
        auto matrix = [&](Q4B8G32Block* data) {
            auto id = node(OpType::CONSTANT, {}, wide, wide, {});
            graph.nodes[id].out_prec = Precision::FP16;
            auto& t = graph.runtime.tensors[id];
            t = Tensor::create(Precision::INT4, MemoryType::EXTERNAL, wide, wide, 1, 1, data);
            t.is_q4_g32_packed = true;
            t.q4_g32_data = data;
            t.group_size = 32;
            t.groups_per_row = 1;
            return id;
        };
        auto w_down = matrix(down.data());
        auto scale = node(OpType::CONSTANT, {}, 1, 1, {}, &gain);
        auto w_up = matrix(up.data());
        auto norm = node(OpType::GROUP_RMS_NORM, {x,g}, wide, 1, {hidden_width});
        auto low = node(OpType::MATMUL, {norm,w_down}, wide, 1, {});
        auto mul = node(OpType::MUL, {low,scale}, wide, 1, {});
        auto silu = node(OpType::SILU, {mul}, wide, 1, {});
        auto logits = node(OpType::MATMUL, {silu,w_up}, wide, 1, {});
        auto gates = node(OpType::SIGMOID, {logits}, wide, 1, {});
        auto hidden = node(OpType::GR_REDUCE, {norm,gates}, hidden_width, 1, {hidden_width,2});
        node(OpType::MOE, {hidden,r,gu,dw}, hidden_width, 1, {hidden_width,2,1});

        ExecContext ctx;
        ctx.backend = &cpu;
        ctx.graph = &graph;
        ctx.moe_cross_layer_prefetch = true;
        prepare_execution(ctx, false);
        check(ctx.next_moe_target[source_norm] == 1 && ctx.next_moe_target[previous] < 0 &&
              ctx.moe_prediction_targets[1].gated_residual != nullptr,
              "matched gated residual uses the earlier decode activation");
        provider.prediction_epoch = 9;
        schedule_moe_cross_layer_prefetch(graph.runtime.tensors[x], ctx.moe_prediction_targets[1], cpu);
        host_prediction = std::move(provider.prediction);

        auto fallback = [&] {
            prepare_execution(ctx, false);
            return ctx.next_moe_target[previous] == 1 && ctx.next_moe_target[source_norm] < 0 &&
                   !ctx.moe_prediction_targets[1].gated_residual;
        };
        graph.runtime.tensors[w_down].q4_g32_data = nullptr;
        check(fallback(), "gate matrix missing its packed backing falls back");
        graph.runtime.tensors[w_down].q4_g32_data = down.data();
        graph.nodes[scale].op_type = OpType::INPUT;
        check(fallback(), "mutable target gate inputs fall back to direct route prediction");
        graph.nodes[scale].op_type = OpType::CONSTANT;
        graph.nodes[source_hidden].params.i32[1] = 4;
        check(fallback(), "incompatible residual layouts fall back to direct route prediction");
        graph.nodes[source_hidden].params.i32[1] = 2;
        graph.nodes[gates].op_type = OpType::EXP;
        check(fallback(), "unrecognized target gate operation falls back to direct route prediction");
        graph.nodes[gates].op_type = OpType::SIGMOID;
        class Device : public CPUBackend {
        public:
            bool readback = false;
            const Tensor* completed_norm_input = nullptr;
            int copies = 0;
            bool is_device_resident() const override { return true; }
            bool supports_residual_prediction_readback() const override { return readback; }
            void dispatch(const GraphNode& node, const std::vector<const Tensor*>& inputs,
                          Tensor* output, ThreadPool* pool) override {
                CPUBackend::dispatch(node, inputs, output, pool);
                if (node.op_type == OpType::GROUP_RMS_NORM) completed_norm_input = inputs.front();
            }
            bool copy_to_host(const Tensor& source, void* dst, size_t bytes, size_t off) override {
                ++copies;
                check(&source == completed_norm_input, "device snapshots raw carry after norm dispatch");
                return Backend::copy_to_host(source, dst, bytes, off);
            }
        } device;
        ctx.backend = &device;
        check(fallback(), "device without residual readback keeps the single hidden-vector prediction");
        device.readback = true;
        ctx.pool = &graph.runtime.pool;
        prepare_execution(ctx, false);
        provider.prediction_epoch = 0;
        execute_graph(ctx, source_norm);
        check(!ctx.execution_failed && device.copies == 0 && !provider.prediction,
              "ineligible device target completes norm without a prediction readback");
        device.completed_norm_input = nullptr;
        provider.prediction_epoch = 10;
        execute_graph(ctx, source_norm);
        check(!ctx.execution_failed && device.copies == 1 && provider.prediction,
              "eligible device target takes one post-norm snapshot");
    }
    for (auto& value : residual) value = -value;
    if (host_prediction) host_prediction();
    check(provider.hint_epoch == 9 && provider.hints == std::vector<int>{1},
          "host target gate projects the captured residual after graph teardown");
    if (provider.prediction) provider.prediction();
    check(provider.hint_epoch == 10 && provider.hints == std::vector<int>{1},
          "device target gate projects the captured residual after graph teardown");
}

void run_case(bool threaded, bool readiness_changed, bool read_failed, bool delay_first = false,
              bool streaming = false) {
    MemoryExperts provider;
    provider.lose_readiness = readiness_changed;
    provider.fail_second = read_failed;
    provider.delay_first = delay_first;
    provider.streaming = streaming;
    float x = 1, router_values[2] = {0, 0}, result = 0;
    Tensor input = Tensor::create(Precision::FP32, MemoryType::EXTERNAL, 1, 1, 1, 1, &x);
    Tensor router = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                   2, 1, 1, 1, router_values);
    Tensor gate = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                 2, 2, 1, 1, nullptr);
    Tensor down = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                 2, 1, 1, 1, nullptr);
    gate.moe_ssd_source = &provider.gate_source;
    down.moe_ssd_source = &provider.down_source;
    Tensor output = Tensor::create(Precision::FP32, MemoryType::EXTERNAL,
                                   1, 1, 1, 1, &result);
    ThreadPool pool(2);
    bool ok = kernel_qwen3_moe({&input, &router, &gate, &down}, output,
                               threaded ? &pool : nullptr,
                               1, 2, 2, 1, 0, 0, true, false);
    check(ok == !read_failed, "MoE propagates provider success or read failure");
    if (ok) {
        check(provider.finished == (threaded && !streaming ? 2 : 0),
              "only a non-streaming CPU decode batch confirms its final weight use");
        const float expected = 1.f / (1.f + std::exp(-1.f)) +
                               3.f / (1.f + std::exp(-2.f));
        check(std::fabs(result - expected) < 2e-3f,
              "memory provider matches analytical two-expert output");
    }
    check(provider.pins[0] == 0 && provider.pins[1] == 0,
          "success, partial batch and read failure all release their leases");
    if (delay_first)
        check(provider.delivery_order == std::vector<int>({1, 0}),
              "ready expert executes before the earlier pending expert");
    if (threaded && readiness_changed && !read_failed)
        check(provider.released == 2,
              "readiness change preserves valid delivery and retries only the missing expert");
}
}  // namespace

int main() {
    test_prediction_snapshot();
    test_gated_residual_prediction();
    run_case(false, false, false);
    run_case(true, false, false);
    run_case(true, true, false);
    run_case(true, true, true);
    run_case(true, false, false, true);
    run_case(true, false, false, false, true);
    if (!failures) std::puts("All expert provider tests passed!");
    return failures ? 1 : 0;
}
