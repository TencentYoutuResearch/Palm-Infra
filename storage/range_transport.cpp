#include "storage/range_transport.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

namespace mollm {

TransportStats TransportStats::since(const TransportStats& earlier) const {
    TransportStats delta = *this;
    delta.active_ns -= earlier.active_ns;
    delta.completed -= earlier.completed;
    delta.failures -= earlier.failures;
    delta.transferred_bytes -= earlier.transferred_bytes;
    delta.direct_file_bytes -= earlier.direct_file_bytes;
    delta.buffered_file_bytes -= earlier.buffered_file_bytes;
    for (size_t i = 0; i < latency.size(); ++i) {
        delta.latency[i].samples -= earlier.latency[i].samples;
        delta.latency[i].total_ns -= earlier.latency[i].total_ns;
    }
    return delta;
}

TransportStats RangeTransport::stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    auto snapshot = stats_;
    snapshot.at = std::chrono::steady_clock::now();
    if (snapshot.inflight)
        snapshot.active_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(snapshot.at - active_since_).count();
    return snapshot;
}

void RangeTransport::set_latency_sample_period(uint32_t period) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    sample_period_ = period;
}

RangeTransport::Clock::time_point RangeTransport::begin_read(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    const auto now = Clock::now();
    if (!stats_.inflight) active_since_ = now;
    ++stats_.inflight;
    stats_.inflight_bytes += bytes;
    const bool sampled = sample_period_ == 1 || (sample_period_ > 1 &&
        std::uniform_int_distribution<uint32_t>(1, sample_period_)(sampler_) == 1);
    return sampled ? now : Clock::time_point{};
}

bool RangeTransport::finish_read(uint64_t bytes, Clock::time_point start, ReadResult result) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    const auto now = Clock::now();
    if (--stats_.inflight == 0)
        stats_.active_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(now - active_since_).count();
    stats_.inflight_bytes -= bytes;
    ++stats_.completed;
    if (!result.ok) ++stats_.failures;
    stats_.transferred_bytes += result.bytes;
    stats_.direct_file_bytes += result.direct_file_bytes;
    stats_.buffered_file_bytes += result.buffered_file_bytes;
    if (start != Clock::time_point{} && result.ok) {
        const size_t bucket = (bytes > (64u << 10)) + (bytes > (1u << 20)) + (bytes > (4u << 20));
        ++stats_.latency[bucket].samples;
        stats_.latency[bucket].total_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count();
    }
    return result.ok;
}

template<class F> bool RangeTransport::measure(uint64_t bytes, F&& read) {
    const auto start = begin_read(bytes);
    ReadResult result{false, 0};
    try {
        result = read();
    } catch (...) {
        finish_read(bytes, start, result);
        throw;
    }
    return finish_read(bytes, start, result);
}

bool RangeTransport::read(uint64_t offset, void* dst, size_t bytes) {
    return measure(bytes, [&] { return do_read(offset, dst, bytes); });
}

bool RangeTransport::read_segments(uint64_t offset, const std::vector<ReadSegment>& segments) {
    uint64_t bytes = 0;
    for (const auto& segment : segments) {
        if (segment.bytes > UINT64_MAX - bytes)
            return measure(0, [] { return ReadResult{false, 0}; });
        bytes += segment.bytes;
    }
    return measure(bytes, [&] { return do_read_segments(offset, segments); });
}

RangeTransport::ReadResult RangeTransport::do_read_segments(
        uint64_t offset, const std::vector<ReadSegment>& segments) {
    ReadResult total{true, 0};
    for (const ReadSegment& segment : segments) {
        auto part = do_read(offset, segment.data, segment.bytes);
        total.bytes += part.bytes;
        total.direct_file_bytes += part.direct_file_bytes;
        total.buffered_file_bytes += part.buffered_file_bytes;
        total.ok = part.ok;
        if (!part.ok) break;
        offset += segment.bytes;
    }
    return total;
}

std::shared_ptr<FileRangeTransport> FileRangeTransport::open(const std::string& path,
                                                             FileReadMode mode) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "range transport: failed to open %s: %s\n",
                     path.c_str(), std::strerror(errno));
        return nullptr;
    }
    struct stat file_stat {};
    if (fstat(fd, &file_stat) != 0 || file_stat.st_size < 0) {
        std::fprintf(stderr, "range transport: failed to stat %s: %s\n",
                     path.c_str(), std::strerror(errno));
        close(fd);
        return nullptr;
    }
#if defined(__APPLE__)
    // Request uncached reads on this dedicated descriptor; a separate mmap of
    // the same file keeps its own policy. F_NOCACHE does not guarantee that
    // every read reaches the device: existing UBC pages and alignment can
    // still affect the path.
    if (fcntl(fd, F_NOCACHE, 1) != 0) {
        std::fprintf(stderr, "range transport: warning: could not disable macOS file cache: %s\n",
                     std::strerror(errno));
    }
#endif
    int direct_fd = -1;
#if defined(O_DIRECT)
    if (mode == FileReadMode::Direct) {
        direct_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (direct_fd < 0) {
            std::fprintf(stderr, "range transport: %s does not support direct reads: %s\n",
                         path.c_str(), std::strerror(errno));
            close(fd);
            return nullptr;
        }
    }
#else
    (void)mode;
#endif
    return std::shared_ptr<FileRangeTransport>(
        new FileRangeTransport(fd, direct_fd, static_cast<uint64_t>(file_stat.st_size)));
}

FileRangeTransport::~FileRangeTransport() {
    if (direct_fd_ >= 0) {
        std::fprintf(stderr, "range transport: direct reads=%llu cached reads=%llu\n",
                     static_cast<unsigned long long>(direct_reads()),
                     static_cast<unsigned long long>(cached_reads()));
        close(direct_fd_);
    }
    if (fd_ >= 0) close(fd_);
}

// The caller aligned everything, so the device writes straight into dst. A
// direct descriptor returns fewer bytes than asked only at the end of the file.
RangeTransport::ReadResult FileRangeTransport::read_direct(uint64_t offset, void* dst, size_t bytes) {
    if (offset > size_) return {false, 0};
    const size_t expected = static_cast<size_t>(std::min<uint64_t>(bytes, size_ - offset));
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < expected) {
        const ssize_t n = pread(direct_fd_, out + done, bytes - done,
                                static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0 || (static_cast<size_t>(n) % kDirectAlignment && done + static_cast<size_t>(n) < expected)) {
            std::fprintf(stderr, "range transport: direct pread failed at offset %llu: %s\n",
                         static_cast<unsigned long long>(offset + done),
                         n < 0 ? std::strerror(errno) : "unexpected EOF");
            if (n > 0) done += static_cast<size_t>(n);
            return {false, done, done};
        }
        done += static_cast<size_t>(n);
    }
    return {true, done, done};
}

RangeTransport::ReadResult FileRangeTransport::do_read(uint64_t offset, void* dst, size_t bytes) {
    if (direct_fd_ >= 0 && bytes && offset % kDirectAlignment == 0 && bytes % kDirectAlignment == 0 &&
        reinterpret_cast<uintptr_t>(dst) % kDirectAlignment == 0) {
        direct_reads_.fetch_add(1, std::memory_order_relaxed);
        return read_direct(offset, dst, bytes);
    }
    cached_reads_.fetch_add(1, std::memory_order_relaxed);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = pread(fd_, out + done, bytes - done,
                                static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            std::fprintf(stderr, "range transport: pread failed at offset %llu: %s\n",
                         static_cast<unsigned long long>(offset + done),
                         n == 0 ? "unexpected EOF" : std::strerror(errno));
            return {false, done, 0, done};
        }
        done += static_cast<size_t>(n);
    }
    return {true, done, 0, done};
}

RangeTransport::ReadResult FileRangeTransport::do_read_segments(uint64_t offset, const std::vector<ReadSegment>& segments) {
    cached_reads_.fetch_add(1, std::memory_order_relaxed);
    std::vector<iovec> vectors;
    vectors.reserve(segments.size());
    for (const ReadSegment& segment : segments)
        if (segment.bytes) vectors.push_back({segment.data, segment.bytes});
    const uint64_t start = offset;
    size_t index = 0;
    while (index < vectors.size()) {
        const ssize_t bytes = preadv(
            fd_, vectors.data() + static_cast<ptrdiff_t>(index),
            static_cast<int>(vectors.size() - index), static_cast<off_t>(offset));
        if (bytes < 0 && errno == EINTR) continue;
        if (bytes <= 0) {
            std::fprintf(stderr, "range transport: preadv failed at offset %llu: %s\n",
                         static_cast<unsigned long long>(offset),
                         bytes == 0 ? "unexpected EOF" : std::strerror(errno));
            return {false, offset - start, 0, offset - start};
        }
        offset += static_cast<uint64_t>(bytes);
        size_t consumed = static_cast<size_t>(bytes);
        while (index < vectors.size() && consumed >= vectors[index].iov_len) {
            consumed -= vectors[index].iov_len;
            ++index;
        }
        if (index < vectors.size() && consumed != 0) {
            vectors[index].iov_base = static_cast<uint8_t*>(vectors[index].iov_base) + consumed;
            vectors[index].iov_len -= consumed;
        }
    }
    return {true, offset - start, 0, offset - start};
}

RangeTransport::ReadResult MemoryRangeTransport::do_read(uint64_t offset, void* dst, size_t bytes) {
    if (offset > size_ || bytes > size_ - offset) {
        std::fprintf(stderr, "range transport: memory read past the end at offset %llu\n",
                     static_cast<unsigned long long>(offset));
        return {false, 0};
    }
    if (bytes) std::memcpy(dst, data_ + offset, bytes);
    return {true, bytes};
}

}  // namespace mollm
