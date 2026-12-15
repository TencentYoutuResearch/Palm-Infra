#include "kernels/cpu/models/deepseek_v41.h"

#include "core/bf16.h"
#include "kernels/cpu/models/deepseek_v4_attention.h"
#include "core/tensor.h"
#include "kernels/cpu/matmul/matmul.h"
#include "runtime/threading.h"
#include "storage/range_transport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <numeric>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mollm {

static bool hash_engram_window(const int32_t* window, const uint64_t* multipliers,
                               const uint32_t* moduli, size_t ngram, size_t heads, uint32_t* rows) {
    uint64_t hash = 0, offset = 0;
    size_t bucket = 0;
    for (size_t shift = 0; shift < ngram; ++shift) {
        const int32_t token = window[ngram - shift - 1];
        if (token < 0 || (token && multipliers[shift] > uint64_t(INT64_MAX) / uint32_t(token)))
            return false;
        hash ^= uint64_t(token) * multipliers[shift];
        if (!shift) continue;
        for (size_t head = 0; head < heads; ++head, ++bucket) {
            const uint32_t modulus = moduli[bucket];
            if (!modulus || offset + modulus > uint64_t(UINT32_MAX) + 1) return false;
            rows[bucket] = static_cast<uint32_t>(offset + hash % modulus);
            offset += modulus;
        }
    }
    return true;
}

bool engram_hash(const EngramHashLayout& layout, const int32_t* history,
                 size_t history_size, uint32_t* rows) {
    const size_t ngram = layout.multipliers.size();
    if (!history || !history_size || !rows || ngram < 2 || !layout.heads ||
        layout.moduli.size() % layout.heads ||
        layout.moduli.size() / layout.heads != ngram - 1 || layout.padding_id < 0) return false;
    std::vector<int32_t> window(ngram, layout.padding_id);
    const size_t used = std::min(history_size, ngram);
    for (size_t i = 0; i < used; ++i) {
        const int32_t token = history[history_size - used + i];
        if (token < 0 || size_t(token) >= layout.token_map.size()) return false;
        window[ngram - used + i] = layout.token_map[token];
    }
    return hash_engram_window(window.data(), layout.multipliers.data(), layout.moduli.data(),
                              ngram, layout.heads, rows);
}

static bool decode_engram_row(const uint8_t* data, const uint8_t* scale,
                              size_t groups, float* output);

// The Engram tables are random-access and far larger than memory, so a
// lookup's scattered rows are page faults, one after another: 24 rows cost 39
// serial faults and 7.7 ms. The same rows as queued 4 KiB reads cost one
// device round trip and 0.5 ms. A row is read as the page it starts in, plus
// the page after it when the row runs past the page boundary: the row widths
// divide the page size, but the tables' base does not, so one row in sixteen
// straddles.
class EngramRowReader {
    // A direct read must be aligned to the page size, so a row is fetched as
    // the page it starts in - and the page after it when the row straddles the
    // boundary. The table's base is not page aligned, so every sixteenth row
    // does straddle.
    static constexpr size_t kWindow = 4096;
    static constexpr size_t kSpan = 2 * kWindow;
    static constexpr size_t kDepth = 64;
    static constexpr size_t kPrefillDepth = 256;
    size_t depth_ = kDepth;

    std::mutex mutex;
    std::shared_ptr<mollm::FileRangeTransport> transport_;
    std::unique_ptr<mollm::RangeReadQueue> queue_;
    // A tensor pointer minus this is its offset in the package file.
    const uint8_t* package_base_ = nullptr;
    uint8_t* buffers_ = nullptr;
    bool verified_ = false;
    std::atomic<bool> failed_{false};

public:
    ~EngramRowReader() { queue_.reset(); std::free(buffers_); }

    void open(const std::string& package_path, const void* package_base, bool batches) {
        std::lock_guard<std::mutex> lock(mutex);
        if (queue_) return;
        package_base_ = static_cast<const uint8_t*>(package_base);
        transport_ = mollm::FileRangeTransport::open(package_path, mollm::FileReadMode::Direct);
        if (!transport_) { package_base_ = nullptr; return; }
        if (batches) queue_ = transport_->open_read_queue(kPrefillDepth);
        if (queue_) depth_ = kPrefillDepth;
        else queue_ = transport_->open_read_queue(kDepth);
        if (!queue_) { transport_.reset(); package_base_ = nullptr; return; }
        void* aligned = nullptr;
        if (posix_memalign(&aligned, kWindow, depth_ * kSpan) != 0) {
            queue_.reset(); transport_.reset(); package_base_ = nullptr;
            return;
        }
        buffers_ = static_cast<uint8_t*>(aligned);
    }

    bool ready() const { return queue_ && buffers_ && !failed_; }

    size_t rows_per_batch() const { return depth_ / 2; }

    // Decode `count` rows of `width` codes, each with its scales, into out.
    bool read(const uint8_t* codes, const uint8_t* scales, size_t width,
              const uint32_t* rows, size_t count, float* out, bool bulk = false) {
        if (!ready() || !codes || !scales || !width || width % 32 || !rows || !out) return false;
        std::lock_guard<std::mutex> lock(mutex);
        if (failed_) return false;
        const size_t scale_width = width / 32;
        if (!verified_) {
            // Check offsets and page crossings once. A first read can cover
            // an entire prompt, so only fault in one queue batch for comparison.
            const size_t check_count = std::min(count, kDepth / 2);
            std::vector<float> via_mapping(check_count * width), via_transport(check_count * width);
            bool mapping_ok = true;
            for (size_t i = 0; i < check_count; ++i)
                mapping_ok = mapping_ok &&
                    decode_engram_row(codes + uint64_t(rows[i]) * width,
                                      scales + uint64_t(rows[i]) * scale_width,
                                      scale_width, via_mapping.data() + i * width);
            const bool transport_ok = read_rows(codes, scales, width, rows, check_count,
                                               via_transport.data());
            if (!transport_ok || !mapping_ok || via_mapping != via_transport) {
                std::fprintf(stderr, "Engram: transport reads disagree with the "
                             "mapping; keeping the mapped path\n");
                failed_ = true;
                return false;
            }
            verified_ = true;
        }
        if (read_rows(codes, scales, width, rows, count, out, bulk ? rows_per_batch() : kDepth / 2)) return true;
        // Do not reuse a partially submitted queue. Its buffers stay alive
        // until the worker has stopped and the queue is closed.
        failed_ = true;
        return false;
    }

private:
    // The bytes one direct read has to cover: the page the row starts in, and
    // the next one when the row runs past that page.
    static size_t span_for(uint64_t offset, size_t bytes) {
        return (offset % kWindow) + bytes > kWindow ? kSpan : kWindow;
    }

    bool read_rows(const uint8_t* codes, const uint8_t* scales, size_t width,
                   const uint32_t* rows, size_t count, float* out, size_t per_batch = kDepth / 2) {
        const size_t scale_width = width / 32;
        const uint64_t codes_base = uint64_t(codes - package_base_);
        const uint64_t scales_base = uint64_t(scales - package_base_);
        // Two windows per row, so a batch keeps each row's pair together.
        for (size_t start = 0; start < count; start += per_batch) {
            const size_t n = std::min(per_batch, count - start);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t row = rows[start + i];
                const uint64_t codes_at = codes_base + row * width;
                const uint64_t scales_at = scales_base + row * scale_width;
                const size_t codes_bytes = span_for(codes_at, width);
                const size_t scales_bytes = span_for(scales_at, scale_width);
                if (!queue_->submit(2 * i, codes_at & ~(kWindow - 1),
                                    buffers_ + (2 * i) * kSpan, codes_bytes) ||
                    !queue_->submit(2 * i + 1, scales_at & ~(kWindow - 1),
                                    buffers_ + (2 * i + 1) * kSpan, scales_bytes))
                    return false;
            }
            for (size_t i = 0; i < 2 * n; ++i) {
                if (!queue_->wait().ok) return false;
            }
            for (size_t i = 0; i < n; ++i) {
                const uint64_t row = rows[start + i];
                const size_t codes_in = size_t((codes_base + row * width) & (kWindow - 1));
                const size_t scales_in = size_t((scales_base + row * scale_width) & (kWindow - 1));
                if (!decode_engram_row(buffers_ + (2 * i) * kSpan + codes_in,
                                       buffers_ + (2 * i + 1) * kSpan + scales_in,
                                       scale_width, out + (start + i) * width))
                    return false;
            }
        }
        return true;
    }
};

// The graph dispatches host lookups on its calling thread, including CUDA
// fallback. Bind the package reader only for that execution.
static thread_local EngramIO* current_engram = nullptr;

struct EngramIO {
    struct Table {
        const uint8_t* codes;
        const uint8_t* scales;
        size_t width, heads, row_count;
        std::vector<int32_t> map, window;
        std::vector<uint64_t> multipliers;
        std::vector<uint32_t> moduli, rows;
        std::vector<float> values;
        int padding_id;
        int64_t next_position = -1;
        int request_start = 0;
        std::vector<int32_t> prefixes;
        // Only the graph mutates history. Speculation hashes a private copy.
        bool prepare(const int32_t* tokens, size_t count, int position) {
            const size_t n = window.size(), buckets = moduli.size();
            std::array<int32_t, 16> context{};
            std::copy(window.begin(), window.end(), context.begin());
            if (!position) {
                std::fill(context.begin(), context.end(), padding_id);
            } else if (position != next_position) {
                // DSpark can restore any accepted prefix of its last batch.
                const int64_t back = next_position - position;
                if (back < 0 || size_t(back) >= prefixes.size() / (n - 1)) return false;
                std::copy_n(prefixes.end() - (size_t(back) + 1) * (n - 1), n - 1, context.begin());
            }
            request_start = position;
            rows.resize(count * buckets);
            for (size_t i = 0; i < count; ++i) {
                const auto id = tokens[i];
                if (id < 0 || size_t(id) >= map.size() || map[id] < 0) return false;
                context[n - 1] = map[id];
                if (!hash_engram_window(context.data(), multipliers.data(), moduli.data(),
                                        n, heads, rows.data() + i * buckets)) return false;
                std::move(context.begin() + 1, context.begin() + n, context.begin());
            }
            if (std::any_of(rows.begin(), rows.end(), [&](uint32_t r) { return r >= row_count; }))
                return false;
            const size_t required = rows.size() * width;
            if (values.size() < required) {
                values.reserve(required);
                values.resize(required);
            }
            return true;
        }
        bool requested = false;
        bool ok = false;
    };

    EngramRowReader reader;
    bool enabled = false;
    bool batches = false;
    std::vector<Table> tables;
    std::mutex mutex;
    std::condition_variable changed;
    std::thread worker;
    bool stop = false;
    bool expert_busy = false;
    // The graph owns the table list and computes the next rows. The worker
    // reads the immutable requests in discovery order and publishes one
    // result at a time under mutex. Drain before growing the list.
    size_t remaining = 0;
    size_t hits = 0;

    ~EngramIO() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        changed.notify_all();
        worker.join();
    }

    bool read_table(Table& t, bool first) {
        // Keep the short decode and verification path free of hashing and
        // scheduling overhead. A long prompt repeats many n-gram rows.
        if (t.rows.size() < 32 * t.moduli.size())
            return reader.read(t.codes, t.scales, t.width, t.rows.data(), t.rows.size(), t.values.data());

        std::vector<uint32_t> unique;
        std::vector<size_t> gather(t.rows.size());
        std::unordered_map<uint32_t, size_t> assigned;
        assigned.reserve(t.rows.size());
        unique.reserve(t.rows.size());
        for (size_t i = 0; i < t.rows.size(); ++i) {
            const auto [it, inserted] = assigned.emplace(t.rows[i], unique.size());
            if (inserted) unique.push_back(t.rows[i]);
            gather[i] = it->second;
        }

        // The first table is due almost immediately. Later tables can yield
        // between complete batches without holding the reader's queue lock.
        const size_t batch = reader.rows_per_batch();
        for (size_t i = 0; i < unique.size(); i += batch) {
            if (!first) {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [&] { return !expert_busy || stop; });
                if (stop) return false;
            }
            if (!reader.read(t.codes, t.scales, t.width, unique.data() + i,
                             std::min(batch, unique.size() - i), t.values.data() + i * t.width, true))
                return false;
        }

        // First-occurrence order guarantees gather[i] <= i. Expand backwards
        // in the result buffer without overwriting any still-needed source.
        for (size_t i = gather.size(); i-- > 0;)
            if (gather[i] != i)
                std::copy_n(t.values.data() + gather[i] * t.width, t.width, t.values.data() + i * t.width);
        return true;
    }

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock, [&] { return stop || remaining; });
            if (stop) return;
            auto& t = tables[tables.size() - remaining];
            lock.unlock();
            const bool ok = t.requested && read_table(t, &t == tables.data());
            lock.lock();
            t.ok = ok;
            --remaining;
            changed.notify_all();
        }
    }

    void start(const int32_t* tokens, size_t count, int position) {
        hits = 0;
        if (!enabled || !reader.ready() || !tokens || !count || position < 0 || (!batches && count > 1)) return;
        bool any = false;
        for (auto& t : tables) {
            // Bound staging to one paired prefill (2 x 1024 rows). Larger
            // graphs can still consume the prefix and read the rest on demand.
            constexpr size_t max_values = (48u << 20) / sizeof(float);
            const size_t limit = std::min<size_t>(2048, max_values / t.width / t.moduli.size());
            t.requested = limit && t.prepare(tokens, std::min(limit, count), position);
            any |= t.requested;
        }
        if (!any) return;
        if (!worker.joinable()) {
            try {
                worker = std::thread(&EngramIO::run, this);
            } catch (const std::system_error&) {
                enabled = false;
                return;
            }
        }
        std::lock_guard<std::mutex> lock(mutex);
        remaining = tables.size();
        changed.notify_one();
    }

    void finish() {
        if (!worker.joinable()) return;
        std::unique_lock<std::mutex> lock(mutex);
        // A failed graph may exit from inside a paired MoE stage.
        expert_busy = false;
        changed.notify_all();
        changed.wait(lock, [&] { return remaining == 0; });
        for (auto& t : tables) t.requested = false;
    }

    Table* find(const uint8_t* codes, const uint8_t* scales) {
        for (auto& t : tables)
            if (t.codes == codes && t.scales == scales) return &t;
        return nullptr;
    }

    bool consume(Table* t, int64_t position, size_t width, const std::vector<uint32_t>& rows, float* out) {
        // A restored prefix may have the same length but different history.
        // The graph's recomputed indices are always authoritative.
        if (!t || !t->requested || t->width != width || rows.size() != t->moduli.size() ||
            position < t->request_start) return false;
        const size_t offset = size_t(position - t->request_start);
        if (offset >= t->rows.size() / rows.size()) return false;
        const size_t first = offset * rows.size();
        if (!std::equal(rows.begin(), rows.end(), t->rows.begin() + first)) return false;
        std::unique_lock<std::mutex> lock(mutex);
        const size_t index = size_t(t - tables.data());
        changed.wait(lock, [&] { return index < tables.size() - remaining; });
        if (!t->ok) return false;
        std::copy_n(t->values.data() + first * width, rows.size() * width, out);
        ++hits;
        return true;
    }
};

std::shared_ptr<EngramIO> open_engram_io(const std::string& path, const void* base, bool early,
                                         bool batches) {
    auto io = std::make_shared<EngramIO>();
    io->reader.open(path, base, early && batches);
    if (!io->reader.ready()) return {};
    io->enabled = early;
    io->batches = early && batches;
    return io;
}

EngramScope::EngramScope(EngramIO* io, int token, int position)
    : EngramScope(io, token < 0 ? nullptr : &token, 1, position) {}

EngramScope::EngramScope(EngramIO* io, const int32_t* tokens, size_t count, int position)
    : io_(io), previous_(current_engram) {
    if (io) io->start(tokens, count, position);
    current_engram = io;
}

void EngramScope::set_expert_busy(bool busy) {
    if (!io_ || !io_->worker.joinable()) return;
    std::lock_guard<std::mutex> lock(io_->mutex);
    io_->expert_busy = busy;
    if (!busy) io_->changed.notify_all();
}

size_t EngramScope::prefetch_hits() const {
    return io_ ? io_->hits : 0;
}

EngramScope::~EngramScope() {
    if (io_) io_->finish();
    current_engram = previous_;
}

static bool decode_engram_row(const uint8_t* data, const uint8_t* scale,
                              size_t groups, float* output) {
    for (size_t group = 0; group < groups; ++group) {
        if (scale[group] == 255) return false;
        const float factor = std::ldexp(1.f, int(scale[group]) - 127);
        for (size_t i = group * 32; i < (group + 1) * 32; ++i)
            output[i] = mollm_round_to_bf16(decode_fp8_e4m3fn(data[i]) * factor);
    }
    return true;
}
bool read_engram_row(RangeTransport& codes, uint64_t codes_offset,
                     RangeTransport& scales, uint64_t scales_offset,
                     size_t rows, size_t width, size_t row, float* output) {
    if (!width || width % 32 || row >= rows || !output) return false;
    const size_t groups = width / 32;
    if (row > (UINT64_MAX - codes_offset) / width ||
        row > (UINT64_MAX - scales_offset) / groups) return false;
    std::vector<uint8_t> data(width), scale(groups);
    if (!codes.read(codes_offset + row * width, data.data(), width) ||
        !scales.read(scales_offset + row * groups, scale.data(), groups)) return false;
    return decode_engram_row(data.data(), scale.data(), groups, output);
}

static bool parse_engram_layout(const Tensor& layout, int ngram, size_t buckets,
                                std::vector<uint64_t>& multipliers, std::vector<uint32_t>& moduli) {
    const auto* meta = layout.ptr<int32_t>();
    multipliers.resize(ngram);
    moduli.resize(buckets);
    for (int i = 0; i < ngram; ++i)
        multipliers[i] = uint32_t(meta[2 * i]) | (uint64_t(uint32_t(meta[2 * i + 1])) << 32);
    for (size_t j = 0; j < buckets; ++j) {
        if (meta[2 * ngram + j] <= 0) return false;
        moduli[j] = uint32_t(meta[2 * ngram + j]);
    }
    return true;
}

void register_engram_table(EngramIO* io, const Tensor& codes, const Tensor& scales,
                           const Tensor& token_map, const Tensor& layout,
                           int width, int heads, int ngram, int padding_id) {
    if (!io || !io->enabled || !io->batches || width <= 0 || width % 32 ||
        heads <= 0 || heads > 64 || ngram < 2 || ngram > 16 || padding_id < 0 ||
        !codes.data || !scales.data || !token_map.data || !layout.data ||
        codes.prec != Precision::RAW_U8 || scales.prec != Precision::RAW_U8 ||
        token_map.prec != Precision::INT32 || layout.prec != Precision::INT32 ||
        !token_map.is_contiguous() || !layout.is_contiguous() ||
        codes.nelements() % width || scales.nelements() != codes.nelements() / 32 ||
        io->find(codes.ptr<uint8_t>(), scales.ptr<uint8_t>())) return;
    const size_t buckets = size_t(heads) * (ngram - 1);
    if (layout.nelements() != int64_t(2 * ngram + buckets)) return;
    std::vector<uint64_t> multipliers;
    std::vector<uint32_t> moduli;
    if (!parse_engram_layout(layout, ngram, buckets, multipliers, moduli)) return;
    const auto* map = token_map.ptr<int32_t>();
    io->tables.push_back({codes.ptr<uint8_t>(), scales.ptr<uint8_t>(), size_t(width),
        size_t(heads), size_t(codes.nelements() / width),
        std::vector<int32_t>(map, map + token_map.nelements()), std::vector<int32_t>(ngram),
        std::move(multipliers), std::move(moduli), {}, {}, padding_id});
}

bool kernel_engram_lookup(const Tensor& tokens, Tensor& history,
                          const Tensor& position, const Tensor& count,
                          const Tensor& codes, const Tensor& scales,
                          const Tensor& token_map, const Tensor& layout,
                          int width, int heads, int ngram, int padding_id, Tensor& output,
                          int32_t* history_prefixes) {
    auto flat = [](const Tensor& t, Precision precision) {
        return t.data && t.prec == precision && t.is_contiguous();
    };
    if (width <= 0 || width % 32 || heads <= 0 || heads > 64 ||
        ngram < 2 || ngram > 16 || padding_id < 0 ||
        !flat(tokens, Precision::INT32) || !flat(history, Precision::INT32) ||
        !flat(position, Precision::INT32) || !flat(count, Precision::INT32) ||
        !flat(token_map, Precision::INT32) || !flat(layout, Precision::INT32) ||
        !flat(codes, Precision::RAW_U8) || !flat(scales, Precision::RAW_U8) ||
        !flat(output, Precision::FP32) || position.nelements() != 1 ||
        count.nelements() != 1 || history.nelements() != ngram - 1)
        return false;
    const size_t buckets = size_t(heads) * (ngram - 1);
    const size_t row_width = buckets * width;
    const int start_pos = position.ptr<int32_t>()[0], length = count.ptr<int32_t>()[0];
    if (start_pos < 0 || length < 0 || length > tokens.nelements() ||
        output.shape[0] != int64_t(row_width) || output.shape[1] < length ||
        layout.nelements() != int64_t(2 * ngram + buckets) ||
        codes.nelements() % width || scales.nelements() != codes.nelements() / 32)
        return false;

    const auto* map = token_map.ptr<int32_t>();
    const auto* input = tokens.ptr<int32_t>();
    auto* saved = history.ptr<int32_t>();
    std::vector<int32_t> window(ngram, padding_id);
    if (start_pos) std::copy_n(saved, ngram - 1, window.data());
    std::vector<uint64_t> multipliers;
    std::vector<uint32_t> moduli, rows(buckets);
    if (!parse_engram_layout(layout, ngram, buckets, multipliers, moduli)) return false;
    const auto table_rows = uint64_t(codes.nelements() / width);
    auto* io = current_engram;
    auto* table = io && io->enabled ? io->find(codes.ptr<uint8_t>(), scales.ptr<uint8_t>()) : nullptr;
    for (int token = 0; token < length; ++token) {
        const int32_t id = input[token];
        if (id < 0 || id >= token_map.nelements() || map[id] < 0) return false;
        window.back() = map[id];
        if (!hash_engram_window(window.data(), multipliers.data(), moduli.data(),
                                ngram, heads, rows.data())) return false;
        auto* out = output.ptr<float>() + size_t(token) * row_width;
        for (size_t j = 0; j < buckets; ++j)
            if (rows[j] >= table_rows) return false;
        const bool hit = io && io->consume(table, int64_t(start_pos) + token, width, rows, out);
        if (!hit && !(io && io->reader.read(codes.ptr<uint8_t>(), scales.ptr<uint8_t>(),
                                            size_t(width), rows.data(), buckets, out))) {
            for (size_t j = 0; j < buckets; ++j) {
                const uint64_t row = rows[j];
                if (!decode_engram_row(codes.ptr<uint8_t>() + row * width,
                                       scales.ptr<uint8_t>() + row * (width / 32),
                                       width / 32, out + j * width))
                    return false;
            }
        }
        std::move(window.begin() + 1, window.end(), window.begin());
        if (history_prefixes)
            std::copy_n(window.data(), ngram - 1, history_prefixes + size_t(token) * (ngram - 1));
    }
    std::copy_n(window.data(), ngram - 1, saved);
    if (io && io->enabled && length > 0) {
        if (!table) {
            // Only package tables have a stable lifetime. Copy staging data
            // (map, hash layout, history) before returning to the backend.
            io->finish();
            io->tables.push_back({codes.ptr<uint8_t>(), scales.ptr<uint8_t>(),
                size_t(width), size_t(heads), table_rows,
                std::vector<int32_t>(map, map + token_map.nelements()), window,
                multipliers, moduli, {}, {}, padding_id});
            table = &io->tables.back();
        }
        if (history_prefixes && io->batches)
            table->prefixes.assign(history_prefixes, history_prefixes + size_t(length) * (ngram - 1));
        else
            table->prefixes.clear();
        table->window = window;
        table->next_position = int64_t(start_pos) + length;
    }
    std::fill(output.ptr<float>() + size_t(length) * row_width,
              output.ptr<float>() + output.nelements(), 0.f);
    return true;
}

void engram_residual(const float* residual, const float* projection,
                     const float* q_weight, const float* k_weight,
                     size_t copies, size_t width, float epsilon, float* output) {
    const float root_width = static_cast<float>(1.0 / std::sqrt(double(width)));
    const auto* value = projection + copies * width;
    for (size_t copy = 0; copy < copies; ++copy) {
        const size_t start = copy * width;
        double dot = 0.0, residual_sq = 0.0, key_sq = 0.0;
        for (size_t j = start; j < start + width; ++j) {
            const float h = residual[j], k = mollm_round_to_bf16(projection[j]);
            dot += (h * (q_weight[j] * k_weight[j])) * k;
            residual_sq += double(h) * h;
            key_sq += double(k) * k;
        }
        // The reference forms a product of inverse RMS values in FP32,
        // before multiplying by the dot product and the width scale.
        const float h_rms = 1.f / std::sqrt(static_cast<float>(residual_sq / width) + epsilon);
        const float k_rms = 1.f / std::sqrt(static_cast<float>(key_sq / width) + epsilon);
        const float score = static_cast<float>(dot) * (h_rms * k_rms) * root_width;
        const float signed_root = std::copysign(std::sqrt(std::max(std::abs(score), 1e-6f)), score);
        const float gate = 1.f / (1.f + std::exp(-signed_root));
        for (size_t j = 0; j < width; ++j) {
            // Keep the FP32 multiply boundary of the reference epilogue.
            const volatile float injection = gate * mollm_round_to_bf16(value[j]);
            output[start + j] = mollm_round_to_bf16(residual[start + j] + injection);
        }
    }
}

bool V41CompressorState::configure(size_t width, size_t ratio) {
    if (!width || (ratio != 1 && ratio != 2) || width > SIZE_MAX / ratio) return false;
    kv_.resize(width * ratio);
    scores_.resize(width * ratio);
    width_ = width;
    ratio_ = ratio;
    next_position_ = 0;
    return true;
}

bool V41CompressorState::append(size_t position, size_t count, const float* kv,
                               const float* scores, const float* norm, float epsilon,
                               std::vector<float>& latent) {
    if (!width_ || !kv || !norm || (ratio_ > 1 && !scores) ||
        !(epsilon > 0) || (position && position != next_position_) ||
        count > SIZE_MAX - position || count > SIZE_MAX / width_) return false;
    latent.clear();
    latent.reserve(((position % ratio_ + count) / ratio_) * width_);
    // Token pairs that complete in this call, in the reference's layout:
    // both members' values, then both members' gate scores.
    std::vector<float> pairs, exponents;
    for (size_t i = 0; i < count; ++i) {
        const size_t slot = (position + i) % ratio_;
        std::copy_n(kv + i * width_, width_, kv_.data() + slot * width_);
        if (ratio_ == 2)
            std::copy_n(scores + i * width_, width_, scores_.data() + slot * width_);
        if (slot + 1 != ratio_) continue;
        if (ratio_ == 1) {
            for (size_t j = 0; j < width_; ++j) latent.push_back(mollm_round_to_bf16(kv_[j]));
            continue;
        }
        pairs.insert(pairs.end(), kv_.begin(), kv_.begin() + 2 * width_);
        for (size_t j = 0; j < width_; ++j) {
            const float maximum = std::max(scores_[j], scores_[width_ + j]);
            exponents.push_back(scores_[j] - maximum);
            exponents.push_back(scores_[width_ + j] - maximum);
        }
    }
    if (ratio_ == 2 && !pairs.empty()) {
        // The reference pools on the GPU: softmax as exp / sum with the
        // device's exponential, then two separately rounded products added.
        dsv4_reference_exp(exponents.data(), exponents.size());
        const size_t rows = pairs.size() / (2 * width_);
        for (size_t row = 0; row < rows; ++row) {
            const float* values = pairs.data() + row * 2 * width_;
            const float* weights = exponents.data() + row * 2 * width_;
            for (size_t j = 0; j < width_; ++j) {
                const float first = weights[2 * j], second = weights[2 * j + 1];
                const float sum = first + second;
                // volatile keeps the compiler from fusing a product into the sum
                volatile float left = values[j] * (first / sum);
                volatile float right = values[width_ + j] * (second / sum);
                latent.push_back(mollm_round_to_bf16(left + right));
            }
        }
    }
    const size_t rows = latent.size() / width_;
    if (rows) {
        // RMSNorm over the latents of this call. With a device, the mean of
        // squares follows PyTorch's reduction order and its rsqrt; a latent
        // one BF16 step away can change the next FP4 group's scale.
        if (rows > size_t(INT_MAX) ||
            !dsv4_reference_rms_norm(latent.data(), norm, int(rows), int(width_), epsilon)) {
            for (size_t row = 0; row < rows; ++row) {
                float* values = latent.data() + row * width_;
                double square_sum = 0;
                for (size_t j = 0; j < width_; ++j) square_sum += double(values[j]) * values[j];
                const float mean_square = static_cast<float>(square_sum / double(width_));
                const float rstd = 1.f / std::sqrt(mean_square + epsilon);
                for (size_t j = 0; j < width_; ++j) values[j] = values[j] * rstd * norm[j];
            }
        }
        mollm_round_to_bf16(latent.data(), latent.size());
    }
    next_position_ = position + count;
    return true;
}

static bool attention_matrix(const Tensor& t, Precision precision, int64_t width, int64_t rows) {
    return t.data && t.prec == precision && t.shape[0] == width && t.shape[1] >= rows &&
           t.shape[2] == 1 && t.shape[3] == 1 && t.is_contiguous();
}

bool v41_compress_kv(const Tensor& projected, const Tensor& gates, const Tensor& norm,
                     Tensor& partial, Tensor& cache, Tensor& latent,
                     int position, int tokens, int ratio, float epsilon,
                     const Dsv4RopeConfig& rope) {
    constexpr Precision fp = Precision::FP32;
    const int width = int(projected.shape[0]);
    if (position < 0 || tokens <= 0 || tokens > INT32_MAX - position || width <= 0 ||
        width % 16 || (ratio != 1 && ratio != 2) || !(epsilon > 0) ||
        !attention_matrix(projected, fp, width, tokens) ||
        !attention_matrix(latent, fp, width, tokens) || !attention_matrix(norm, fp, width, 1) ||
        !attention_matrix(cache, fp, width, (position + tokens) / ratio) ||
        (ratio == 2 && (!attention_matrix(gates, fp, width, tokens) ||
                       !attention_matrix(partial, fp, width, 2)))) return false;
    std::fill_n(latent.ptr<float>(), latent.nelements(), 0.f);
    V41CompressorState comp;
    if (!comp.configure(width, ratio)) return false;
    std::vector<float> pooled;
    if (ratio == 2 && position % 2 &&
        !comp.append(0, 1, partial.ptr<float>(), partial.ptr<float>() + width,
                     norm.ptr<float>(), epsilon, pooled)) return false;
    const int initial = position % ratio;
    if (!comp.append(initial, tokens, projected.ptr<float>(), ratio == 2 ? gates.ptr<float>() : nullptr,
                     norm.ptr<float>(), epsilon, pooled)) return false;
    size_t source = 0;
    for (int t = 0; t < tokens; ++t) {
        const int next = position + t + 1;
        if (next % ratio) continue;
        auto* k = cache.ptr<float>() + size_t(next / ratio - 1) * width;
        std::copy_n(pooled.data() + source, width, latent.ptr<float>() + size_t(t) * width);
        std::copy_n(pooled.data() + source, width, k);
        source += width;
        dsv4_apply_rope(k, width, next - ratio, rope);
        mollm_round_to_bf16(k, width);
        dsv4_fp4_simulate_inplace(k, width, 16, true);
        mollm_round_to_bf16(k, width);
    }
    if (ratio == 2 && (position + tokens) % 2) {
        std::copy_n(projected.ptr<float>() + size_t(tokens - 1) * width, width, partial.ptr<float>());
        std::copy_n(gates.ptr<float>() + size_t(tokens - 1) * width, width, partial.ptr<float>() + width);
    }
    return true;
}

bool v41_index(const Tensor& query, const Tensor& weights, const Tensor* new_keys,
               Tensor& key_cache, Tensor* candidates, Tensor& output,
               int position, int tokens, int ratio, int heads, int width,
               int candidate_mode, int block_size, int keep_blocks, const Dsv4RopeConfig& rope,
               ThreadPool* thread_pool) {
    constexpr Precision fp = Precision::FP32;
    if (position < 0 || tokens <= 0 || tokens > INT32_MAX - position ||
        (ratio != 1 && ratio != 2) || heads <= 0 || width <= 0 || width % 32 ||
        output.shape[0] <= 0 || candidate_mode < -1 || candidate_mode > 1 ||
        (candidate_mode == 1 && (block_size <= 0 || keep_blocks <= 0))) return false;
    const int total = (position + tokens) / ratio;
    if (!attention_matrix(query, fp, int64_t(heads) * width, tokens) ||
        !attention_matrix(weights, fp, heads, tokens) ||
        !attention_matrix(key_cache, fp, width, total) ||
        !attention_matrix(output, Precision::INT32, output.shape[0], tokens) ||
        (new_keys && !attention_matrix(*new_keys, fp, width, tokens)) ||
        (candidate_mode && (!candidates || candidates->shape[0] < total ||
             !attention_matrix(*candidates, Precision::RAW_U8, candidates->shape[0], tokens))))
        return false;
    std::fill_n(output.ptr<int32_t>(), output.nelements(), -1);
    if (new_keys) {
        // Publish all completed keys first. Each query below still scores only
        // the prefix ending at its own position.
        for (int t = ratio - 1 - position % ratio; t < tokens; t += ratio) {
            const int current = position + t;
            auto* dst = key_cache.ptr<float>() + size_t((current + 1) / ratio - 1) * width;
            std::copy_n(new_keys->ptr<float>() + size_t(t) * width, width, dst);
            dsv4_apply_rope(dst, width, current + 1 - ratio, rope);
            mollm_round_to_bf16(dst, width);
            dsv4_fp4_simulate_inplace(dst, width);
            mollm_round_to_bf16(dst, width);
        }
    }
    const auto score_rows = [&](int begin, int end) {
        std::vector<float> rotated(size_t(heads) * width), scores(total);
        for (int t = begin; t < end; ++t) {
            const int current = position + t, available = (current + 1) / ratio;
            uint8_t* mask = candidate_mode ? candidates->ptr<uint8_t>() + size_t(t) * candidates->shape[0] : nullptr;
            if (!available) {
                if (candidate_mode == 1) std::fill_n(mask, candidates->shape[0], 0);
                continue;
            }
            std::copy_n(query.ptr<float>() + size_t(t) * rotated.size(), rotated.size(), rotated.data());
            for (int head = 0; head < heads; ++head) {
                auto* q = rotated.data() + size_t(head) * width;
                mollm_round_to_bf16(q, width);
                dsv4_apply_rope(q, width, current, rope);
                mollm_round_to_bf16(q, width);
                dsv4_fp4_simulate_inplace(q, width);
                mollm_round_to_bf16(q, width);
            }
            v41_index_scores(rotated.data(), key_cache.ptr<float>(), weights.ptr<float>() + size_t(t) * heads,
                             heads, width, available, scores.data());
            if (candidate_mode == 1) {
                auto selected = v41_candidate_mask(scores.data(), total, available, block_size, keep_blocks);
                std::copy(selected.begin(), selected.end(), mask);
                std::fill(mask + total, mask + candidates->shape[0], 0);
            }
            auto indices = v41_select_index_positions(scores.data(), available, output.shape[0],
                                                      candidate_mode == -1 ? mask : nullptr, 0);
            std::copy(indices.begin(), indices.end(), output.ptr<int32_t>() + size_t(t) * output.shape[0]);
        }
    };
    if (thread_pool && thread_pool->num_threads() > 1 && tokens >= 16)
        thread_pool->parallel_for(0, tokens, 4, [&](int, int begin, int end) { score_rows(begin, end); });
    else
        score_rows(0, tokens);
    return true;
}

bool plan_v41_attention(const std::vector<int>& ratios,
                        const std::vector<int>& kv_layers,
                        const std::vector<int>& index_layers,
                        int candidate_layer, std::vector<V41AttentionSources>& sources) {
    std::vector<V41AttentionSources> plan(ratios.size());
    auto valid_layers = [&ratios](const auto& layers) {
        return std::is_sorted(layers.begin(), layers.end()) &&
               std::adjacent_find(layers.begin(), layers.end()) == layers.end() &&
               std::all_of(layers.begin(), layers.end(), [&ratios](int layer) {
                   return layer >= 0 && size_t(layer) < ratios.size() && ratios[layer] > 0;
               });
    };
    if (!valid_layers(kv_layers) || !valid_layers(index_layers) || candidate_layer < -1 ||
        (candidate_layer >= 0 && !std::binary_search(index_layers.begin(), index_layers.end(), candidate_layer)))
        return false;
    int kv = -1, index = -1;
    for (size_t i = 0; i < ratios.size(); ++i) {
        const int layer = static_cast<int>(i);
        if (ratios[i] < 0) return false;
        if (!ratios[i]) continue;
        if (std::binary_search(kv_layers.begin(), kv_layers.end(), layer)) {
            kv = layer;
            if (!std::binary_search(index_layers.begin(), index_layers.end(), layer)) return false;
        }
        if (std::binary_search(index_layers.begin(), index_layers.end(), layer)) index = layer;
        if (kv < 0 || index < kv || ratios[kv] != ratios[i] || ratios[index] != ratios[i]) return false;
        const int candidate = candidate_layer >= 0 && index >= candidate_layer ? candidate_layer : -1;
        if (candidate >= 0 && ratios[candidate] != ratios[i]) return false;
        plan[i] = {kv, index, candidate};
    }
    sources = std::move(plan);
    return true;
}

std::vector<uint8_t> v41_candidate_mask(const float* scores, size_t width,
                                        size_t visible, size_t block_size,
                                        size_t keep_blocks) {
    std::vector<uint8_t> mask(width);
    visible = std::min(visible, width);
    if (!scores || !visible || !block_size || !keep_blocks) return mask;
    const size_t blocks = (visible - 1) / block_size + 1;
    const float infinity = std::numeric_limits<float>::infinity();
    std::vector<float> maxima(blocks, -infinity);
    for (size_t i = 0; i < visible; ++i)
        maxima[i / block_size] = std::max(maxima[i / block_size], scores[i]);
    maxima.back() = infinity;
    std::vector<size_t> order(blocks);
    std::iota(order.begin(), order.end(), 0);
    keep_blocks = std::min(keep_blocks, blocks);
    std::partial_sort(order.begin(), order.begin() + keep_blocks, order.end(),
                      [&maxima](size_t a, size_t b) {
                          return maxima[a] == maxima[b] ? a < b : maxima[a] > maxima[b];
                      });
    for (size_t i = 0; i < keep_blocks; ++i) {
        const auto block = order[i];
        if (maxima[block] == -infinity) break;
        const size_t begin = block * block_size;
        std::fill_n(mask.begin() + begin, std::min(block_size, width - begin), 1);
    }
    return mask;
}
bool v41_index_scores(const float* query, const float* keys, const float* weights,
                      size_t heads, size_t width, size_t visible, float* scores) {
    if (!heads || !width || !query || !keys || !weights || !scores) return false;
    const float scale = (1.f / std::sqrt(float(heads))) * (1.f / std::sqrt(float(width)));
    std::vector<float> head_weights(heads);
    for (size_t h = 0; h < heads; ++h)
        head_weights[h] = mollm_round_to_bf16(mollm_round_to_bf16(weights[h]) * scale);
    for (size_t position = 0; position < visible; ++position) {
        const auto* key = keys + position * width;
        float total = 0;
        for (size_t h = 0; h < heads; ++h) {
            const auto* q = query + h * width;
            float dot = 0;
            for (size_t k = 0; k < width; ++k) dot += q[k] * key[k];
            const float activation = std::max(mollm_round_to_bf16(dot), 0.f);
            total += mollm_round_to_bf16(activation * head_weights[h]);
        }
        scores[position] = mollm_round_to_bf16(total);
    }
    return true;
}

std::vector<int32_t> v41_select_index_positions(const float* scores, size_t visible,
                                               size_t top_k, const uint8_t* candidates,
                                               int32_t kv_offset) {
    std::vector<int32_t> indices;
    if (!scores || kv_offset < 0 || visible > size_t(INT32_MAX - kv_offset)) return indices;
    for (size_t i = 0; i < visible; ++i)
        if ((!candidates || candidates[i]) && std::isfinite(scores[i]))
            indices.push_back(static_cast<int32_t>(i));
    top_k = std::min(top_k, indices.size());
    std::partial_sort(indices.begin(), indices.begin() + top_k, indices.end(),
                      [scores](int32_t a, int32_t b) {
                          return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
                      });
    indices.resize(top_k);
    std::sort(indices.begin(), indices.end());
    for (auto& i : indices) i += kv_offset;
    return indices;
}

}  // namespace mollm
