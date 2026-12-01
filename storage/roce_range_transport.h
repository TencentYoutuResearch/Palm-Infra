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
}  // namespace mollm
