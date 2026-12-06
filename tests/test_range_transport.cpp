// Ranged-read transports and an expert cache served from memory instead of a file.
#include "storage/range_transport.h"
#include "storage/dual_source_transport.h"
#include "storage/moe_expert_cache/cache.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

std::vector<uint8_t> pattern(size_t bytes) {
    std::vector<uint8_t> data(bytes);
    for (size_t i = 0; i < bytes; ++i) data[i] = static_cast<uint8_t>((i * 131 + (i >> 8) * 17 + 7) & 255);
    return data;
}

// Every transport must return exactly the object's bytes for any range.
void check_reads(mollm::RangeTransport& transport, const std::vector<uint8_t>& expected, const char* what) {
    check(transport.size() == expected.size(), what);
    std::vector<uint8_t> out(expected.size(), 0);
    check(transport.read(0, out.data(), out.size()) && out == expected, what);
    for (const auto range : {std::pair<size_t, size_t>{0, 1}, {1, 4095}, {4096, 4096}, {5000, 12345},
                             {expected.size() - 1, 1}, {expected.size(), 0}}) {
        std::vector<uint8_t> part(range.second, 0xee);
        check(transport.read(range.first, part.data(), part.size()) &&
              (part.empty() || !std::memcmp(part.data(), expected.data() + range.first, part.size())), what);
    }
    // One contiguous range delivered into three buffers, one of them empty.
    std::vector<uint8_t> a(100), b, c(3000);
    check(transport.read_segments(777, {{a.data(), a.size()}, {b.data(), 0}, {c.data(), c.size()}}) &&
          !std::memcmp(a.data(), expected.data() + 777, a.size()) &&
          !std::memcmp(c.data(), expected.data() + 877, c.size()), what);
    check(transport.read_segments(0, {}), what);
    // Concurrent readers see the same bytes.
    std::vector<std::thread> readers;
    std::vector<int> ok(8, 0);
    for (int t = 0; t < 8; ++t)
        readers.emplace_back([&, t] {
            std::vector<uint8_t> local(2048);
            bool good = true;
            for (int i = 0; i < 64; ++i) {
                const size_t offset = (static_cast<size_t>(t) * 4099 + static_cast<size_t>(i) * 257) %
                    (expected.size() - local.size());
                good = good && transport.read(offset, local.data(), local.size()) &&
                    !std::memcmp(local.data(), expected.data() + offset, local.size());
            }
            ok[t] = good;
        });
    for (auto& reader : readers) reader.join();
    for (int good : ok) check(good != 0, what);
}

MoeExpertTensorSpec spec(const char* name, uint64_t offset) {
    MoeExpertTensorSpec out;
    out.weight_ref = name;
    out.layer = 0;
    out.num_experts = 3;
    out.rows = 1;
    out.cols = 2;
    out.precision = Precision::FP16;
    out.data_offset = offset;
    out.data_bytes = 2 * sizeof(uint16_t);
    return out;
}

// The cache hands out the same expert payloads whichever transport serves the package.
bool borrow_all(MoeExpertCache& cache, const uint16_t* package) {
    auto* gate = cache.find_source("g");
    auto* down = cache.find_source("d");
    if (!gate || !down) return false;
    bool good = true;
    for (int expert = 0; expert < 3; ++expert) {
        ExpertLease lease;
        good = good && cache.borrow(gate, down, expert, lease) &&
            !std::memcmp(lease.gate_up.data, package + expert * 2, 2 * sizeof(uint16_t)) &&
            !std::memcmp(lease.down.data, package + 6 + expert * 2, 2 * sizeof(uint16_t));
    }
    return good;
}

// Two independently queued file handles stand in for replicas. Compare every
// payload byte, including a split and a whole local expert at an unaligned
// file offset. The ten logical slots exceed either child queue's depth.
void check_dual_queue(const std::string& path, const std::vector<uint8_t>& reference,
                      const std::shared_ptr<mollm::FileRangeTransport>& disk) {
    auto remote = mollm::FileRangeTransport::open(path, mollm::FileReadMode::Direct);
    const size_t page = disk->direct_alignment();
    const size_t bytes = 16 * page;
    auto dual = mollm::DualSourceTransport::create(remote, disk, bytes, {0, 0, 4, 12});
    auto queue = dual ? dual->open_read_queue(10) : nullptr;
    check(bool(queue), "open two-source queue");
    if (!queue) return;
    void* raw = nullptr;
    check(posix_memalign(&raw, page, 3 * (bytes + 2 * page)) == 0, "aligned dual-source slots");
    if (!raw) return;
    std::unique_ptr<void, decltype(&std::free)> allocation(raw, &std::free);
    auto* base = static_cast<uint8_t*>(raw);
    const size_t ids[]{9, 7, 3};
    const size_t offsets[]{page, 30 * page, 60 * page + 128};
    const auto before = disk->stats();
    check(queue->can_dispatch_hint(), "idle replicas have room for an advisory read");
    size_t outstanding = 0;
    for (size_t i = 0; i < 3; ++i) {
        const size_t prefix = offsets[i] % page;
        auto* payload = base + i * (bytes + 2 * page) + prefix;
        std::memset(payload, 0, bytes);
        if (i == 2) {
            check(!queue->can_dispatch_hint(), "logical room does not imply a free remote slot");
            check(!queue->submit_expert(ids[i], offsets[i], payload, bytes, i, 3, 0, page),
                  "reject local read without prefix padding");
        }
        const bool ok = queue->submit_expert(ids[i], offsets[i], payload, bytes, i, 3, prefix, page);
        check(ok && !queue->submit(ids[i], offsets[i], payload, bytes), "dual source owns logical slot");
        outstanding += ok;
    }
    bool seen[10]{};
    const std::atomic<bool> active{true};
    while (outstanding) {
        --outstanding;
        const auto c = queue->wait_for_completion(active);
        check(c.ok && c.slot < 10 && !seen[c.slot], "one completion per logical expert");
        if (c.slot < 10) seen[c.slot] = true;
    }
    for (size_t i = 0; i < 3; ++i) {
        const auto* payload = base + i * (bytes + 2 * page) + offsets[i] % page;
        check(seen[ids[i]] && !std::memcmp(payload, reference.data() + offsets[i], bytes),
              "source fragments reconstruct the original expert");
    }
    const auto physical = disk->stats().since(before);
    check(queue->can_dispatch_hint(), "draining the source restores advisory capacity");
    check(dual->split_reads() == 1 && dual->local_payload_bytes() == 3 * bytes / 2 &&
          dual->stats().transferred_bytes == 3 * bytes && !dual->stats().failures &&
          physical.direct_file_bytes == 3 * bytes / 2 + page && !physical.buffered_file_bytes &&
          dual->stats().direct_file_bytes == physical.direct_file_bytes,
          "combined logical payload and direct alignment overhead are accounted separately");

    // An unaligned prefix is rejected by the stand-in remote file queue. The
    // logical failure must still drain its accepted local suffix before reuse.
    const bool accepted = queue->submit_expert(9, offsets[2], base + 128, bytes, 1, 2, 128, page);
    check(accepted, "split enters the logical queue even if a child rejects its part");
    if (accepted) {
        const auto failed = queue->wait();
        check(!failed.ok && failed.slot == 9 && dual->stats().failures == 1 &&
              disk->stats().inflight == 0, "failed split drains its sibling");
        const bool reused = queue->submit(9, offsets[0], base, bytes);
        check(reused && queue->wait().ok && !std::memcmp(base, reference.data() + offsets[0], bytes),
              "completed failed slot can serve a new expert");
    }
}

}  // namespace

int main() {
    const std::vector<uint8_t> object = pattern(64 * 1024 + 123);
    const std::string path = "/tmp/mollm_test_range_transport_" + std::to_string(getpid()) + ".bin";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(object.data()), static_cast<std::streamsize>(object.size()));
    }

    auto file = mollm::FileRangeTransport::open(path);
    check(file != nullptr, "open file transport");
    if (file) {
        check(!std::strcmp(file->kind(), "file"), "file transport kind");
        check_reads(*file, object, "file transport reads");
        uint8_t byte = 0;
        check(!file->read(object.size(), &byte, 1), "file read past the end fails");
        const auto before_partial = file->stats();
        check(!file->read_segments(object.size() - 1, {{&byte, 1}, {&byte, 1}}), "file segments past the end fail");
        const auto partial = file->stats().since(before_partial);
        check(partial.completed == 1 && partial.failures == 1 && partial.transferred_bytes == 1 &&
              partial.buffered_file_bytes == 1 && partial.direct_file_bytes == 0,
              "failed buffered readv counts the prefix actually returned");
    }
    check(mollm::FileRangeTransport::open(path + ".missing") == nullptr, "missing file is rejected");
    if (file) check(file->direct_alignment() == 0, "default file transport has no direct path");

    // Direct reads need a filesystem that supports them, so use the working
    // directory and not /tmp, which is often tmpfs. The object's size is not
    // a multiple of the block size, which exercises the short last block.
    {
        const std::string local = "mollm_test_range_transport_direct_" + std::to_string(getpid()) + ".bin";
        const std::vector<uint8_t> large = pattern((size_t{3} << 20) + 1234);
        {
            std::ofstream out(local, std::ios::binary);
            out.write(reinterpret_cast<const char*>(large.data()), static_cast<std::streamsize>(large.size()));
        }
        auto direct = mollm::FileRangeTransport::open(local, mollm::FileReadMode::Direct);
        if (!direct || !direct->direct_alignment()) {
            std::printf("direct reads are not available here; skipping that part\n");
        } else {
            const size_t unit = direct->direct_alignment();
            check(!std::strcmp(direct->kind(), "file-direct"), "direct transport kind");
            // Unaligned callers still get correct bytes, through the page cache.
            check_reads(*direct, large, "direct transport serves unaligned reads");
            check(direct->direct_reads() == 0 && direct->cached_reads() > 0, "unaligned reads use the page cache");
            // Aligned offset, length and destination go to the device.
            void* raw = nullptr;
            check(posix_memalign(&raw, unit, 64 * unit) == 0, "aligned buffer");
            auto* aligned = static_cast<uint8_t*>(raw);
            check(direct->read(8 * unit, aligned, 16 * unit) && direct->direct_reads() == 1 &&
                  !std::memcmp(aligned, large.data() + 8 * unit, 16 * unit), "aligned read takes the direct path");
            // An aligned read may run past the end by less than one unit.
            const auto before_tail = direct->stats();
            const size_t last = large.size() / unit * unit;
            std::memset(aligned, 0xee, 2 * unit);
            check(direct->read(last, aligned, unit) && direct->direct_reads() == 2 &&
                  !std::memcmp(aligned, large.data() + last, large.size() - last),
                  "aligned read of the short last block");
            check(direct->read(last - unit, aligned, 2 * unit) &&
                  !std::memcmp(aligned, large.data() + last - unit, large.size() - last + unit),
                  "aligned read ending past the end");
            const auto tail = direct->stats().since(before_tail);
            check(tail.completed == 2 && tail.direct_file_bytes == unit + 2 * (large.size() - last) &&
                  tail.transferred_bytes == tail.direct_file_bytes && tail.buffered_file_bytes == 0,
                  "O_DIRECT short final blocks count only bytes returned");
            const uint64_t before = direct->direct_reads();
            check(direct->read(8 * unit, aligned + 1, unit) && direct->read(8 * unit + 1, aligned, unit) &&
                  direct->read(8 * unit, aligned, unit - 1) && direct->direct_reads() == before,
                  "any misalignment falls back to the page cache");
            if (auto queue = direct->open_read_queue(2)) {
                check(queue->max_depth() == 2, "AIO reports its open depth");
                check_dual_queue(local, large, direct);
                check(queue->supports_worker_decode_poll() && !queue->prefers_active_decode(),
                      "native AIO offers worker polling and keeps the ready consumer blocking");
                const auto baseline = direct->stats();
                const bool a = queue->submit(0, 0, aligned, unit);
                const bool b = queue->submit(1, last, aligned + unit, unit);
                check(a && b && !queue->submit(0, unit, aligned, unit) &&
                      !queue->submit(2, unit, aligned, unit), "AIO slots stay owned until reaped");
                const auto busy = direct->stats().since(baseline);
                check(busy.inflight == 2 && busy.inflight_bytes == 2 * unit && busy.active_ns > 0,
                      "overlapping reads are visible to a phase snapshot");
                unsigned seen = 0;
                std::atomic<bool> poll{true};
                for (int i = 0; i < int(a) + int(b); ++i) {
                    const auto done = queue->wait_for_completion(poll);
                    poll.store(false);
                    check(done.ok && done.slot < 2, "both direct reads complete");
                    if (done.slot < 2) seen |= 1u << done.slot;
                }
                const auto finished = direct->stats().since(baseline);
                check(seen == 3 && !std::memcmp(aligned, large.data(), unit) &&
                      !std::memcmp(aligned + unit, large.data() + last, large.size() - last),
                      "AIO delivers a full block and the short EOF block to the right slots");
                check(!finished.inflight && finished.completed == 2 && finished.failures == 0 &&
                      finished.direct_file_bytes == unit + large.size() - last &&
                      finished.buffered_file_bytes == 0 && finished.active_ns >= busy.active_ns,
                      "AIO counts physical bytes and overlapping active time");
                check(queue->submit(0, unit, aligned, unit), "completed slot can be reused");
                queue.reset();
                check(!std::memcmp(aligned, large.data() + unit, unit) && !direct->stats().inflight,
                      "destroying the queue drains an accepted read");
            }
            std::free(raw);

            // An expert cache on a direct transport reads every payload from
            // the device into its final buffer, at offsets inside blocks.
            MoeExpertTensorSpec gate = spec("g", 5000);
            MoeExpertTensorSpec down = spec("d", 5000 + 3 * 70000);
            gate.cols = down.cols = 35000;
            gate.data_bytes = down.data_bytes = 35000 * sizeof(uint16_t);
            MoeExpertCache cache;
            check(cache.open(direct, 16 * 70000, 2, false, false) && cache.add_source(gate) &&
                  cache.add_source(down), "open a cache on a direct transport");
            const uint64_t cached_before = direct->cached_reads();
            const uint64_t direct_before = direct->direct_reads();
            bool good = true;
            for (int round = 0; round < 2; ++round)
                for (int expert = 0; expert < 3; ++expert) {
                    ExpertLease lease;
                    good = good && cache.borrow(cache.find_source("g"), cache.find_source("d"), expert, lease) &&
                        !std::memcmp(lease.gate_up.data, large.data() + 5000 + expert * 70000, 70000) &&
                        !std::memcmp(lease.down.data, large.data() + 5000 + (3 + expert) * 70000, 70000);
                }
            check(good, "direct cache hands out the package bytes");
            check(direct->direct_reads() == direct_before + 6 && direct->cached_reads() == cached_before,
                  "every cache read took the direct path exactly once");

            // NVFP4 keeps a tensor's scales right after its data. Each tensor
            // is then one direct read into one allocation, not two.
            MoeExpertTensorSpec fp4_gate, fp4_down;
            for (MoeExpertTensorSpec* tensor : {&fp4_gate, &fp4_down}) {
                tensor->layer = 1;
                tensor->num_experts = 2;
                tensor->rows = 16;
                tensor->cols = 64;
                tensor->precision = Precision::NVFP4;
                tensor->group_size = 16;
                tensor->groups_per_row = 4;
                tensor->data_bytes = 16 * 64 / 2;
                tensor->scales_bytes = 16 * 64 / 16 + 16 * 4;
                tensor->expert_stride = tensor->data_bytes + tensor->scales_bytes;
            }
            fp4_gate.weight_ref = "fg";
            fp4_down.weight_ref = "fd";
            fp4_gate.data_offset = 123457;
            fp4_gate.scales_offset = fp4_gate.data_offset + fp4_gate.data_bytes;
            fp4_down.data_offset = 777001;
            fp4_down.scales_offset = fp4_down.data_offset + fp4_down.data_bytes;
            const bool added = cache.add_source(fp4_gate) && cache.add_source(fp4_down);
            if (!added) {
                std::printf("this build rejects the NVFP4 fixture geometry; skipping the shared-read part\n");
            } else {
                const uint64_t before_fp4 = direct->direct_reads();
                bool fp4_good = true;
                for (int expert = 0; expert < 2; ++expert) {
                    ExpertLease lease;
                    const size_t stride = fp4_gate.expert_stride;
                    fp4_good = fp4_good &&
                        cache.borrow(cache.find_source("fg"), cache.find_source("fd"), expert, lease) &&
                        !std::memcmp(lease.gate_up.data, large.data() + 123457 + expert * stride, fp4_gate.data_bytes) &&
                        !std::memcmp(lease.gate_up.nvfp4_scales,
                                     large.data() + 123457 + expert * stride + fp4_gate.data_bytes, 16 * 4) &&
                        !std::memcmp(lease.down.data, large.data() + 777001 + expert * stride, fp4_down.data_bytes) &&
                        !std::memcmp(lease.down.nvfp4_scales,
                                     large.data() + 777001 + expert * stride + fp4_down.data_bytes, 16 * 4);
                }
                check(fp4_good, "direct cache hands out NVFP4 data and scales from one read");
                check(direct->direct_reads() == before_fp4 + 4 && direct->cached_reads() == cached_before,
                      "an NVFP4 expert costs two direct reads");
            }

            // The v2 storage lays out all four components at one offset even
            // for unaligned starts. Verify eviction and reuse of the same slot.
            fp4_down.data_offset = fp4_gate.scales_offset + fp4_gate.scales_bytes;
            fp4_down.scales_offset = fp4_down.data_offset + fp4_down.data_bytes;
            const size_t pair_size = 2 * (fp4_gate.data_bytes + fp4_gate.scales_bytes);
            fp4_gate.expert_stride = fp4_down.expert_stride = pair_size;
            MoeExpertCache packed;
            const bool opened = packed.open(direct, pair_size, 2, false, false, true) &&
                packed.add_source(fp4_gate) && packed.add_source(fp4_down);
            check(opened, "register packed NVFP4 expert pair");
            const uint64_t before_pair = direct->direct_reads();
            for (int expert : {1, 0, 1}) {
                ExpertLease lease;
                const auto* bytes = large.data() + fp4_gate.data_file_offset(expert);
                check(opened && packed.borrow(packed.find_source("fg"), packed.find_source("fd"), expert, lease) &&
                      !std::memcmp(lease.gate_up.data, bytes, fp4_gate.data_bytes) &&
                      !std::memcmp(lease.gate_up.nvfp4_scales, bytes + fp4_gate.data_bytes, fp4_gate.scales_bytes) &&
                      !std::memcmp(lease.down.data, bytes + pair_size / 2, fp4_down.data_bytes) &&
                      !std::memcmp(lease.down.nvfp4_scales, bytes + pair_size / 2 + fp4_down.data_bytes,
                                   fp4_down.scales_bytes), "recycled slot contains the complete expert");
            }
            check(direct->direct_reads() == before_pair + 3 && direct->cached_reads() == cached_before,
                  "one direct device read per packed expert miss");
            if (auto queue = direct->open_read_queue(1)) {
                alignas(4096) uint8_t block[4096];
                const auto baseline = direct->stats();
                check(truncate(local.c_str(), 0) == 0, "truncate fixture to test an unexpected EOF");
                const bool submitted = queue->submit(0, 0, block, sizeof(block));
                const std::atomic<bool> poll{true};
                check(submitted && !queue->wait_for_completion(poll).ok, "polled AIO reports unexpected EOF");
                check(direct->stats().since(baseline).failures == 1 && !direct->stats().inflight,
                      "failed completion retires the slot and the transport gauge");
                auto* g = packed.find_source("fg");
                auto* d = packed.find_source("fd");
                const bool admitted = opened && packed.request_many(g, d, {2});
                check(admitted && packed.ready_queue(g, d, {2})->take(true).status == ExpertBatchStatus::Failed,
                      "a failed queued read wakes the expert consumer");

            }

        }
        unlink(local.c_str());
    }

    mollm::MemoryRangeTransport memory(object.data(), object.size());
    check(!std::strcmp(memory.kind(), "memory"), "memory transport kind");
    check_reads(memory, object, "memory transport reads");
    memory.set_latency_sample_period(1);
    const auto baseline = memory.stats();
    uint8_t parts[2];
    check(memory.read_segments(0, {{parts, 1}, {parts + 1, 1}}), "metered segmented read");
    std::vector<uint8_t> large_read(object.size());
    check(memory.read(0, large_read.data(), large_read.size()), "metered multi-block read");
    memory.set_latency_sample_period(0);
    check(memory.read(0, parts, 1), "read with latency sampling disabled");
    const auto measured = memory.stats().since(baseline);
    check(measured.completed == 3 && measured.transferred_bytes == object.size() + 3 &&
          !measured.direct_file_bytes && !measured.buffered_file_bytes && measured.inflight == 0 &&
          measured.inflight_bytes == 0 && measured.latency[0].samples == 1 &&
          measured.latency[1].samples == 1 && measured.at >= baseline.at,
          "segment counts, size buckets and byte totals are independent of sampling");
    uint8_t byte = 0;
    check(!memory.read(object.size(), &byte, 1) && !memory.read(UINT64_MAX, &byte, 1) &&
          !memory.read(1, &byte, SIZE_MAX), "memory read past the end fails");
    check(memory.profile().planes == 1, "default profile has one plane");

    // The owner keeps the bytes alive for as long as the transport exists.
    auto owned = std::make_shared<std::vector<uint8_t>>(object);
    std::weak_ptr<std::vector<uint8_t>> watch = owned;
    {
        mollm::MemoryRangeTransport holder(owned->data(), owned->size(), owned);
        owned.reset();
        check(!watch.expired(), "memory transport holds its owner");
        std::vector<uint8_t> out(16);
        check(holder.read(100, out.data(), out.size()) && !std::memcmp(out.data(), object.data() + 100, 16),
              "memory transport reads through its owner");
    }
    check(watch.expired(), "memory transport releases its owner");

    // Expert cache: gate payloads at byte 0, down payloads at byte 12.
    uint16_t package[12];
    for (int i = 0; i < 12; ++i) package[i] = static_cast<uint16_t>(0x3c00 + i * 257);
    const std::string package_path = path + ".package";
    {
        std::ofstream out(package_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(package), sizeof(package));
    }
    {
        MoeExpertCache from_file;
        check(from_file.open(package_path, 24, 1, false, false) &&
              from_file.add_source(spec("g", 0)) && from_file.add_source(spec("d", 12)) &&
              borrow_all(from_file, package), "cache served from a file");
    }
    {
        MoeExpertCache from_memory;
        check(from_memory.open(std::make_shared<mollm::MemoryRangeTransport>(package, sizeof(package)),
                               24, 1, false, false) &&
              from_memory.add_source(spec("g", 0)) && from_memory.add_source(spec("d", 12)) &&
              borrow_all(from_memory, package), "cache served from memory");
        from_memory.reset_stats();
        check(borrow_all(from_memory, package) && from_memory.stats().transport.completed == 0,
              "cache hits produce no transport traffic after a phase reset");
        // A source that reaches past the transport's object is rejected.
        check(!from_memory.add_source(spec("past", 24)), "source beyond the transport is rejected");
    }
    {
        MoeExpertCache closed;
        check(!closed.open(std::shared_ptr<mollm::RangeTransport>(), 24, 1, false, false),
              "null transport is rejected");
        check(!closed.open(package_path + ".missing", 24, 1, false, false), "missing package is rejected");
        check(!closed.add_source(spec("g", 0)), "sources need an open cache");
    }

    unlink(path.c_str());
    unlink(package_path.c_str());
    if (failures) return 1;
    std::printf("range transports and transport-backed expert cache pass\n");
    return 0;
}
