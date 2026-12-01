// Serve a pinned payload or the expert pages of a full model package.
#include "probe_link.h"
#include "expert_model.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char** argv) try {
    require(argc == 2 || (argc == 3 && (std::string(argv[2]) == "--experts" || std::string(argv[2]) == "--describe")),
            "usage: serve file [--experts|--describe]");
    int fd = open(argv[1], O_RDONLY);
    struct stat st{};
    require(fd >= 0 && fstat(fd, &st) == 0 && st.st_size > 0, "open payload");
    ExpertModel model;
    const bool all_experts = argc == 3;
    if (all_experts) model.map_file(fd, st.st_size);
    const size_t bytes = all_experts ? model.size : size_t(st.st_size);
    void* data = all_experts ? model.base : mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    require(data != MAP_FAILED, "map payload");
    if (all_experts && std::string(argv[2]) == "--describe") {
        std::cout << st.st_size << ' ' << model.experts << ' ' << model.spans.size() << ' '
                  << model.payload << ' ' << bytes << std::endl;
        return 0;
    }
    {
        Link link;
        link.open("rocep65s0f0", 3, data, bytes, true);
        const bool dual = argc == 3 && std::getenv("MOLLM_ROCE_DUAL");
        link.connect(dual ? 4 : 1);
        Link second;
        if (dual) {
            second.open_responder_in(link, 5);
            second.connect(4);
        }
        std::cout << reinterpret_cast<uintptr_t>(data) << ' ' << link.mr->rkey << ' ' << bytes << std::endl;
        if (all_experts) {
            std::cout << st.st_size << ' ' << model.spans.size() << '\n';
            for (const auto& s : model.spans)
                std::cout << s.offset << ' ' << s.length << ' ' << s.packed << '\n';
            std::cout.flush();
            std::cerr << "expert_regions=" << model.spans.size() << " experts=" << model.experts
                      << " payload_bytes=" << model.payload << " registered_bytes=" << bytes << '\n';
        }
        std::string ack;
        require(bool(std::cin >> ack) && ack == "loaded", "unexpected model-load handshake");
        require(std::system("ping -q -c2 -i0.2 -W2 10.200.0.1 >&2") == 0,
                "post-load reverse link probe");
        if (dual) require(std::system("ping -q -c2 -i0.2 -W2 10.200.0.5 >&2") == 0, "second reverse link probe");
        std::cout << "ready" << std::endl;
        require(bool(std::cin >> ack) && ack == "done", "client disconnected");
    }
    if (!all_experts) munmap(data, bytes);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
