#pragma once

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// mollm — MappedFile
//
// Memory-mapped read-only file for zero-copy weight loading.
//
// File format (little-endian):
//
//   Offset  Size   Field
//   ------  ----   -----
//   0       4      magic   — 0x50414D58 ("XMAP")
//   4       4      flags
//                      bit 0: reserved legacy Q4DOT package layout
//                      bit 1: INT4 data is BG128 layout [N/8,K/128] blocks:
//                             float scales[8] + q4dot q[4][8][16B]
//                      bit 2: INT4 data is BG32 layout [N/8,K/32] blocks:
//                             float scales[8] + q4dot q[8][16B]
//                      bit 3: FP8 E4M3 scales are E8M0 over 128x128 blocks
//                      bit 4: storage-only expert-interleaved native payload
//                      bit 5: NVFP4 values use four-row, block-16 pair layout
//   8       4      ndim    — number of dimensions (1-4)
//   12      4      precision — Precision enum value
//   16      8      shape[0]
//   24      8      shape[1]
//   32      8      shape[2]
//   40      8      shape[3]
//   48      8      data_offset
//   56      8      data_size
//   64      8      scales_offset  (0 if no scales)
//   72      8      scales_size    (0 if no scales)
//   80      4      group_size
//   84      4      num_groups
//   88      -      [padding to alignment]
//   data_offset  [weight data]
//   scales_offset [quantization scales, if present]
//
// All integers are stored in native (little-endian) byte order.
// ---------------------------------------------------------------------------

class MappedFile {
public:
    static constexpr uint32_t MAGIC = 0x50414D58; // "XMAP"
    static constexpr uint32_t FLAG_INT4_Q4DOT_LEGACY = 1u << 0;
    static constexpr uint32_t FLAG_INT4_BG128 = 1u << 1;
    static constexpr uint32_t FLAG_INT4_BG32 = 1u << 2;
    static constexpr uint32_t FLAG_FP8_BLOCK128 = 1u << 3;
    // Storage-only native expert layout: each expert stores its data followed
    // by its scales. The numerical representation is unchanged, but ordinary
    // resident tensor loading must deinterleave it first. SSD MoE reads the
    // per-expert slices directly from package metadata.
    static constexpr uint32_t FLAG_EXPERT_INTERLEAVED = 1u << 4;
    // NVFP4 values are grouped as [N/4, K/16, 4, 8 bytes]. This preserves
    // the native E2M1 representation while making adjacent output rows
    // contiguous for the CPU Q8-dot GEMV kernel.
    static constexpr uint32_t FLAG_NVFP4_Q8_PAIR = 1u << 5;

    static constexpr uint32_t FLAG_FP8_BLOCK32 = 1u << 6;
    // An FP16-precision tensor whose two-byte elements are raw bfloat16 bits.
    // FP16 cannot hold BF16 values below 2^-14 exactly, and DeepSeek V4.1 is
    // compared with its reference element for element.
    static constexpr uint32_t FLAG_FP16_BF16_BITS = 1u << 7;

    static constexpr uint32_t FLAG_MXFP4_COMPACT_SCALES = 1u << 8;

    struct Header {
        uint32_t magic;
        uint32_t flags;
        uint32_t ndim;
        uint32_t precision;      // Precision enum value
        uint64_t shape[4];
        uint64_t data_offset;
        uint64_t data_size;
        uint64_t scales_offset;
        uint64_t scales_size;
        uint32_t group_size;
        uint32_t num_groups;
    };

    static_assert(sizeof(Header) == 88, "Header size must be 88 bytes");

    /// Parse and validate a weight blob already resident in memory. This is
    /// shared by standalone mapped files and weights embedded in a package.
    static bool parse_header(const void* bytes, size_t size, Header& header);

    MappedFile() = default;

    ~MappedFile() { close(); }

    // not copyable
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    // movable
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    /// Open and memory-map the file at `path`.  Returns true on success.
    bool open(const char* path);

    /// Unmap and close the file.
    void close();

    /// True if the file is currently mapped.
    bool is_open() const { return mapped_ != nullptr; }

    // --- accessors ---

    const Header& header() const { return header_; }

    /// Pointer to the weight data (mmap'd).
    const void* data() const {
        if (!mapped_) return nullptr;
        return static_cast<const char*>(mapped_) + header_.data_offset;
    }

    /// Pointer to quantization scales (may be nullptr).
    const void* scales() const {
        if (!mapped_ || header_.scales_size == 0) return nullptr;
        return static_cast<const char*>(mapped_) + header_.scales_offset;
    }

    size_t data_size()   const { return header_.data_size; }
    size_t scales_size() const { return header_.scales_size; }
    uint32_t group_size() const { return header_.group_size; }
    uint32_t num_groups() const { return header_.num_groups; }

    // --- madvise hints ---

    /// Prefetch pages into RAM (MADV_WILLNEED).
    void prefetch();

    /// Release pages back to OS (MADV_DONTNEED).
    void release_pages();

private:
    void*  mapped_  = nullptr;
    size_t file_size_ = 0;
    Header header_  = {};
};
