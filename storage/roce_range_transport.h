#pragma once
#include "storage/range_transport.h"

struct ibv_qp;

namespace mollm {

// One immutable remote MR, one blocking RDMA READ at a time. The caller
// establishes the RC connection, grants exclusive use of its QP and send CQ,
// and keeps the PD, CQ and connection alive via the supplied shared owner.
std::shared_ptr<RangeTransport> make_roce_transport(std::shared_ptr<ibv_qp> qp,
                                                    uint64_t remote_address,
                                                    uint32_t remote_key,
                                                    uint64_t bytes);
class RoceRangeTransport : public RangeTransport {
public:
    virtual uint64_t path_bytes(unsigned path) const = 0;
};

// Two exclusive RC QPs and send CQs addressing the same MR. Each QP and peer
// must support at least two outstanding reads. The queue accepts up to two
// registered destinations. Blocking callers share the same hardware window.
std::shared_ptr<RoceRangeTransport> make_striped_roce_transport(std::shared_ptr<ibv_qp> first,
    std::shared_ptr<ibv_qp> second, uint64_t remote_address, uint32_t remote_key, uint64_t bytes);
}  // namespace mollm
