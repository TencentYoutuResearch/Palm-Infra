#include "runtime/expert_provider.h"
#include "runtime/expert_prediction.h"
#include "backends/cpu/backend.h"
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
                          const std::vector<int>&) const override { return 2; }
    bool contains(const ExpertSource*, const ExpertSource*, int) const override { return true; }
    bool is_ready(const ExpertSource*, const ExpertSource*, int expert) const override {
        return !delay_first || expert == 1 || second_consumed;
    }
    bool evict(const ExpertSource*, const ExpertSource*, int) override { return false; }
private:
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

void run_case(bool threaded, bool readiness_changed, bool read_failed, bool delay_first = false) {
    MemoryExperts provider;
    provider.lose_readiness = readiness_changed;
    provider.fail_second = read_failed;
    provider.delay_first = delay_first;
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
    run_case(false, false, false);
    run_case(true, false, false);
    run_case(true, true, false);
    run_case(true, true, true);
    run_case(true, false, false, true);
    if (!failures) std::puts("All expert provider tests passed!");
    return failures ? 1 : 0;
}
