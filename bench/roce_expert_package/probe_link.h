#pragma once
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Link {
    ibv_context* ctx{};
    ibv_pd* pd{};
    ibv_cq* cq{};
    ibv_qp* qp{};
    ibv_mr* mr{};
    ibv_gid gid{};
    ibv_port_attr port{};
    int gid_index{};

    bool borrowed_pd = false;

    ~Link() {
        if (qp) ibv_destroy_qp(qp);
        if (mr) ibv_dereg_mr(mr);
        if (cq) ibv_destroy_cq(cq);
        if (pd && !borrowed_pd) ibv_dealloc_pd(pd);
        if (ctx && !borrowed_pd) ibv_close_device(ctx);
    }

    void open(const char* name, int index, void* data, size_t bytes, bool server, unsigned depth = 1) {
        gid_index = index;
        int count = 0;
        auto devices = ibv_get_device_list(&count);
        for (int i = 0; i < count; ++i)
            if (!strcmp(ibv_get_device_name(devices[i]), name)) ctx = ibv_open_device(devices[i]);
        if (devices) ibv_free_device_list(devices);
        require(ctx && !ibv_query_port(ctx, 1, &port) && !ibv_query_gid(ctx, 1, index, &gid), "device/port/GID");
        pd = ibv_alloc_pd(ctx);
        require(pd, "allocate PD");
        mr = ibv_reg_mr(pd, data, bytes, server ? IBV_ACCESS_REMOTE_READ : IBV_ACCESS_LOCAL_WRITE);
        require(mr, "register memory (check memlock)");
        create_qp(server, depth);
    }

    // Both responder GIDs belong to one device. Share its PD so both QPs
    // can read the same registered model with the same rkey.
    void open_responder_in(Link& owner, int index) {
        ctx = owner.ctx;
        pd = owner.pd;
        borrowed_pd = true;
        port = owner.port;
        gid_index = index;
        require(!ibv_query_gid(ctx, 1, index, &gid), "second responder GID");
        create_qp(true, 1);
    }

    void create_qp(bool server, unsigned depth) {
        cq = ibv_create_cq(ctx, depth + 1, nullptr, nullptr, 0);
        require(cq, "create CQ");
        ibv_qp_init_attr init{};
        init.qp_type = IBV_QPT_RC;
        init.send_cq = init.recv_cq = cq;
        init.cap = {depth, 1, 1, 1, 0};
        qp = ibv_create_qp(pd, &init);
        require(qp, "create QP");
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT;
        a.port_num = 1;
        a.qp_access_flags = server ? IBV_ACCESS_REMOTE_READ : 0;
        require(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS), "QP INIT");
    }

    void connect(unsigned depth = 1) {
        char address[INET6_ADDRSTRLEN];
        require(inet_ntop(AF_INET6, &gid, address, sizeof address), "format GID");
        std::cout << qp->qp_num << ' ' << address << ' ' << port.active_mtu << std::endl;
        unsigned peer_qp;
        std::string peer_gid;
        int mtu;
        require(bool(std::cin >> peer_qp >> peer_gid >> mtu), "peer endpoint");
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = static_cast<ibv_mtu>(std::min(mtu, int(port.active_mtu)));
        a.dest_qp_num = peer_qp;
        a.max_dest_rd_atomic = depth;
        a.min_rnr_timer = 12;
        a.ah_attr.port_num = 1;
        a.ah_attr.is_global = 1;
        a.ah_attr.grh.sgid_index = gid_index;
        a.ah_attr.grh.hop_limit = 1;
        require(inet_pton(AF_INET6, peer_gid.c_str(), &a.ah_attr.grh.dgid) == 1, "parse GID");
        require(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER), "QP RTR");
        a.qp_state = IBV_QPS_RTS;
        a.timeout = 14;
        a.retry_cnt = 3;
        a.max_rd_atomic = depth;
        require(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                               IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC), "QP RTS");
    }
};
