#pragma once

#include "storage/range_transport.h"

namespace mollm {

// Two replicas in package-offset space. The table maps each nonempty batch
// size to a local payload measured in eighths of one equal-sized expert.
// The caller supplies a device/model calibration. Larger batches (prefill)
// are scheduled in windows of the largest calibrated size.
class DualSourceTransport final : public RangeTransport,
                                  public std::enable_shared_from_this<DualSourceTransport> {
public:
    static std::shared_ptr<DualSourceTransport> create(std::shared_ptr<RangeTransport> remote,
        std::shared_ptr<RangeTransport> local, size_t expert_bytes, std::vector<unsigned> local_eighths);
    uint64_t size() const override { return remote_->size(); }
    const char* kind() const override { return "dual-source"; }
    size_t slot_file_alignment() const override { return local_->direct_alignment(); }
    bool register_destination(void* base, size_t len, std::unique_ptr<DestinationRegistration>& token) override;
    std::unique_ptr<RangeReadQueue> open_read_queue(size_t depth) override;
    uint64_t local_payload_bytes() const { return local_payload_.load(); }
    uint64_t split_reads() const { return splits_.load(); }

private:
    class Queue;
    DualSourceTransport(std::shared_ptr<RangeTransport> remote, std::shared_ptr<RangeTransport> local,
                        size_t bytes, std::vector<unsigned> table);
    ReadResult do_read(uint64_t offset, void* dst, size_t bytes) override;
    std::shared_ptr<RangeTransport> remote_, local_;
    size_t expert_bytes_;
    std::vector<unsigned> local_eighths_;
    std::atomic<uint64_t> local_payload_{0}, splits_{0};
};

} // namespace mollm
