#pragma once
#include "json.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

// Map the file pages of all paired expert weights into one virtual address range.
// Ordinary verbs registration pins these pages. File contents are never repacked on disk.
struct ExpertModel {
    struct Span { uint64_t offset, length, packed; };
    std::vector<Span> spans;
    uint64_t size = 0, payload = 0, experts = 0;
    void* base = MAP_FAILED;
    ~ExpertModel() { if (base != MAP_FAILED) munmap(base, size); }

    void map_file(int fd, uint64_t file_size) {
        struct Header { uint32_t magic, version; uint64_t fields[15]; } h{};
        static_assert(sizeof(h) == 128);
        require(pread(fd, &h, sizeof(h), 0) == sizeof(h) &&
                h.magic == 0x4d4c4f4d && h.version == 1, "package header");
        const auto meta_off = h.fields[0], meta_len = h.fields[1], weights = h.fields[10];
        require(meta_off <= file_size && meta_len <= file_size - meta_off &&
                meta_len <= std::numeric_limits<ssize_t>::max() && weights <= file_size, "package sections");
        std::string text(meta_len, '\0');
        require(pread(fd, text.data(), text.size(), meta_off) == ssize_t(meta_len), "package metadata");
        const auto metadata = nlohmann::json::parse(text);
        const auto& storage = metadata.at("moe_expert_storage");
        require(storage.at("layout") == "expert_pair_v2" && !storage.at("layers").empty(), "expected paired experts");
        for (const auto& layer : storage.at("layers")) {
            const auto& gate = layer.at("gate_up");
            const auto& down = layer.at("down");
            const uint64_t off = gate.at("weight_offset"), data = gate.at("data_offset");
            const uint64_t stride = gate.at("expert_stride"), count = layer.at("num_experts");
            const uint64_t weight_size = gate.at("weight_size");
            require(down.at("weight_offset") == off && down.at("expert_stride") == stride &&
                    off <= file_size - weights && weight_size <= file_size - weights - off &&
                    data <= weight_size && count && stride && count <= (weight_size-data)/stride,
                    "invalid expert section");
            spans.push_back({weights + off + data, count * stride, 0});
            experts += count;
        }
        std::sort(spans.begin(), spans.end(), [](auto a, auto b){ return a.offset < b.offset; });
        const uint64_t page = sysconf(_SC_PAGESIZE);
        uint64_t prev_end = 0;
        for (auto& s : spans) {
            require(s.offset >= prev_end, "overlapping expert regions");
            prev_end = s.offset + s.length;
            const uint64_t prefix = s.offset % page;
            const uint64_t mapped = (prefix + s.length + page - 1) / page * page;
            require(mapped <= std::numeric_limits<size_t>::max()-size, "expert MR overflow");
            s.packed = size + prefix;
            size += mapped;
            payload += s.length;
        }
        base = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(base != MAP_FAILED, "reserve expert mapping");
        for (const auto& s : spans) {
            const uint64_t prefix = s.offset % page;
            void* slot = static_cast<char*>(base) + s.packed - prefix;
            require(mmap(slot, prefix + s.length, PROT_READ, MAP_SHARED | MAP_FIXED,
                         fd, s.offset-prefix) == slot, "map expert file pages");
        }
    }
};
