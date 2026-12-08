#include "engine/engine.h"
#include "runtime/accelerator_backend.h"
#include "kernels/cpu/matmul/gguf_k.h"
#include "storage/mapped_file.h"
#include "engine/tokenizer.h"
#include "storage/moe_expert_cache/cache.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <json.hpp>
#include <limits>
#include <new>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using json = nlohmann::json;

static constexpr uint32_t PACKAGE_MAGIC = 0x4D4C4F4D; // "MOLM"
static constexpr uint32_t PACKAGE_VERSION = 1;
static constexpr uint64_t PACKAGE_HEADER_SIZE = 128;
static constexpr uint64_t MAX_METADATA_SIZE = 256ull * 1024 * 1024;
static constexpr uint64_t MAX_TOKENIZER_SIZE = 2ull * 1024 * 1024 * 1024;
static constexpr uint64_t MAX_TEMPLATE_SIZE = 64ull * 1024 * 1024;
static constexpr uint64_t MAX_GRAPH_SIZE = 1ull * 1024 * 1024 * 1024;

namespace {

class ScopedFd {
public:
    explicit ScopedFd(int fd = -1) : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0)
            close(fd_);
    }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    int get() const { return fd_; }

    bool close_now() {
        if (fd_ < 0)
            return true;
        const int fd = fd_;
        fd_ = -1;
        return close(fd) == 0;
    }

private:
    int fd_;
};

class ScopedMapping {
public:
    ScopedMapping(void* address, size_t size)
        : address_(address), size_(size) {}
    ~ScopedMapping() {
        if (address_)
            munmap(address_, size_);
    }

    ScopedMapping(const ScopedMapping&) = delete;
    ScopedMapping& operator=(const ScopedMapping&) = delete;

    const uint8_t* bytes() const {
        return static_cast<const uint8_t*>(address_);
    }

    void* release() {
        void* address = address_;
        address_ = nullptr;
        size_ = 0;
        return address;
    }

private:
    void* address_ = nullptr;
    size_t size_ = 0;
};

struct PackageHeaderInfo {
    uint64_t meta_off = 0, meta_len = 0;
    uint64_t tok_off = 0, tok_len = 0;
    uint64_t jin_off = 0, jin_len = 0;
    uint64_t pf_off = 0, pf_len = 0;
    uint64_t dc_off = 0, dc_len = 0;
    uint64_t vi_off = 0, vi_len = 0;
    uint64_t mtp_off = 0, mtp_len = 0;
    uint64_t w_off = 0, w_len = 0;
};

bool read_exact_at(int fd, uint64_t offset, void* dst, size_t len,
                   const char* label) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 64 * 1024 * 1024);
        ssize_t n =
            pread(fd, out + done, chunk, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR)
                continue;
            fprintf(stderr, "Engine: failed to read %s: %s\n", label,
                    strerror(errno));
            return false;
        }
        if (n == 0) {
            fprintf(stderr, "Engine: short read while reading %s\n", label);
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool write_exact(int fd, const void* src, size_t len, const char* label) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        ssize_t written = write(fd, data + done, len - done);
        if (written < 0) {
            if (errno == EINTR)
                continue;
            fprintf(stderr, "Engine: failed to write %s: %s\n", label,
                    strerror(errno));
            return false;
        }
        if (written == 0) {
            fprintf(stderr, "Engine: short write while writing %s\n", label);
            return false;
        }
        done += static_cast<size_t>(written);
    }
    return true;
}

bool extract_temp_section(int source_fd, const uint8_t* mapped,
                          uint64_t offset, uint64_t length, const char* label,
                          std::string& out_path,
                          std::vector<std::string>& temp_files) {
    if (length == 0)
        return true;

    char path[] = "/tmp/mollm_pkg_XXXXXX";
    ScopedFd output(mkstemp(path));
    if (output.get() < 0) {
        fprintf(stderr, "Engine: failed to create temporary %s: %s\n", label,
                strerror(errno));
        return false;
    }

    std::vector<uint8_t> buffer(1024 * 1024);
    uint64_t done = 0;
    bool ok = true;
    while (ok && done < length) {
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(buffer.size(), length - done));
        const void* source = nullptr;
        if (mapped) {
            source = mapped + offset + done;
        } else {
            ok = read_exact_at(source_fd, offset + done, buffer.data(), chunk,
                               label);
            source = buffer.data();
        }
        if (ok)
            ok = write_exact(output.get(), source, chunk, label);
        done += chunk;
    }
    if (!output.close_now())
        ok = false;
    if (!ok) {
        std::remove(path);
        return false;
    }

    out_path = path;
    temp_files.push_back(out_path);
    return true;
}

bool section_in_file(uint64_t off, uint64_t len, size_t file_size,
                     const char* label) {
    uint64_t size = static_cast<uint64_t>(file_size);
    if (off > size || len > size - off) {
        fprintf(stderr, "Engine: package %s section extends beyond file\n",
                label);
        return false;
    }
    if (len > static_cast<uint64_t>(SIZE_MAX)) {
        fprintf(stderr,
                "Engine: package %s section is too large for this platform\n",
                label);
        return false;
    }
    return true;
}

bool checked_multiply(uint64_t a, uint64_t b, uint64_t& result) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        return false;
    result = a * b;
    return true;
}

bool checked_add(uint64_t a, uint64_t b, uint64_t& result) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        return false;
    result = a + b;
    return true;
}

bool derive_native_gguf_expert_storage(int fd, const PackageHeaderInfo& package,
                                       json& metadata) {
    // Older Hy4 packages predate moe_expert_storage. Their native GGUF expert
    // tensors are contiguous expert-major rows, so their XMAP headers are
    // enough to reconstruct the same byte ranges without repacking the model.
    if (!metadata.contains("weights") || !metadata["weights"].is_object())
        return false;
    const int num_experts = metadata.value("num_experts", 0);
    const int num_layers = metadata.value("num_layers", 0);
    const int first_moe_layer = metadata.value("first_k_dense_replace", 1);
    if (num_experts <= 0 || num_layers <= first_moe_layer ||
        first_moe_layer < 0)
        return false;

    json layers = json::array();
    const auto& weights = metadata["weights"];
    for (int layer = first_moe_layer; layer < num_layers; ++layer) {
        json layer_storage = {
            {"layer", layer}, {"num_experts", num_experts},
        };
        for (const char* part : {"gate_up", "down"}) {
            const std::string reference = "layer_" + std::to_string(layer) +
                                          "_ffn_experts_" + part;
            const auto weight = weights.find(reference);
            if (weight == weights.end() || !weight->is_array() ||
                weight->size() < 2)
                return false;
            const uint64_t weight_offset = (*weight)[0].get<uint64_t>();
            const uint64_t weight_size = (*weight)[1].get<uint64_t>();
            if (weight_offset > package.w_len ||
                weight_size > package.w_len - weight_offset)
                return false;
            uint8_t raw_header[sizeof(MappedFile::Header)];
            if (!read_exact_at(fd, package.w_off + weight_offset,
                               raw_header, sizeof(raw_header), reference.c_str()))
                return false;
            MappedFile::Header header;
            if (!MappedFile::parse_header(raw_header,
                                          static_cast<size_t>(weight_size), header))
                return false;
            const Precision precision = static_cast<Precision>(header.precision);
            const size_t values_per_block = gguf_k_block_values(precision);
            const size_t bytes_per_block = gguf_k_block_bytes(precision);
            if (!values_per_block || !bytes_per_block || header.flags != 0 ||
                header.scales_size != 0 || header.ndim < 2 ||
                header.ndim > 4 ||
                header.shape[0] % static_cast<uint64_t>(num_experts) != 0 ||
                header.shape[0] > static_cast<uint64_t>(INT_MAX) * num_experts ||
                header.shape[1] > INT_MAX ||
                header.shape[1] % values_per_block != 0 ||
                header.shape[2] != 1 || header.shape[3] != 1)
                return false;
            const uint64_t rows = header.shape[0] / num_experts;
            const uint64_t cols = header.shape[1];
            uint64_t expected_bytes = 0;
            if (!checked_multiply(header.shape[0],
                                  cols / values_per_block, expected_bytes) ||
                !checked_multiply(expected_bytes, bytes_per_block,
                                  expected_bytes) ||
                expected_bytes != header.data_size)
                return false;
            layer_storage[part] = {
                {"weight", reference},
                {"weight_offset", weight_offset},
                {"precision", header.precision},
                {"flags", header.flags},
                {"rows_per_expert", rows},
                {"cols", cols},
                {"data_offset", header.data_offset},
                {"expert_data_bytes", header.data_size / num_experts},
                {"expert_scales_bytes", 0},
            };
        }
        layers.push_back(std::move(layer_storage));
    }
    metadata["moe_expert_storage"] = {
        {"num_experts", num_experts}, {"layers", std::move(layers)},
    };
    return true;
}

bool parse_package_header(const uint8_t* header, size_t file_size,
                          PackageHeaderInfo& out) {
    if (file_size < PACKAGE_HEADER_SIZE) {
        fprintf(stderr, "Engine: package too small\n");
        return false;
    }

    uint32_t magic = 0, version = 0;
    std::memcpy(&magic, header + 0, 4);
    std::memcpy(&version, header + 4, 4);
    if (magic != PACKAGE_MAGIC) {
        fprintf(stderr, "Engine: bad package magic 0x%08x\n", magic);
        return false;
    }
    if (version != PACKAGE_VERSION) {
        fprintf(stderr,
                "Engine: unsupported package version %u (expected %u)\n",
                version, PACKAGE_VERSION);
        return false;
    }

    std::memcpy(&out.meta_off, header + 8, 8);
    std::memcpy(&out.meta_len, header + 16, 8);
    std::memcpy(&out.tok_off, header + 24, 8);
    std::memcpy(&out.tok_len, header + 32, 8);
    std::memcpy(&out.jin_off, header + 40, 8);
    std::memcpy(&out.jin_len, header + 48, 8);
    std::memcpy(&out.pf_off, header + 56, 8);
    std::memcpy(&out.pf_len, header + 64, 8);
    std::memcpy(&out.dc_off, header + 72, 8);
    std::memcpy(&out.dc_len, header + 80, 8);
    std::memcpy(&out.w_off, header + 88, 8);
    std::memcpy(&out.w_len, header + 96, 8);
    std::memcpy(&out.vi_off, header + 104, 8);
    std::memcpy(&out.vi_len, header + 112, 8);
    std::memcpy(&out.mtp_len, header + 120, 8);
    if (out.mtp_len > out.w_off) {
        fprintf(stderr, "Engine: package MTP graph has invalid length\n");
        return false;
    }
    out.mtp_off = out.w_off - out.mtp_len;

    if (!section_in_file(out.meta_off, out.meta_len, file_size, "metadata") ||
        !section_in_file(out.tok_off, out.tok_len, file_size, "tokenizer") ||
        !section_in_file(out.jin_off, out.jin_len, file_size,
                         "chat template") ||
        !section_in_file(out.pf_off, out.pf_len, file_size,
                         "prefill graph") ||
        !section_in_file(out.dc_off, out.dc_len, file_size, "decode graph") ||
        !section_in_file(out.vi_off, out.vi_len, file_size, "vision graph") ||
        !section_in_file(out.mtp_off, out.mtp_len, file_size, "MTP graph") ||
        !section_in_file(out.w_off, out.w_len, file_size, "weights")) {
        return false;
    }

    if (out.meta_len == 0 || out.meta_len > MAX_METADATA_SIZE ||
        out.tok_len > MAX_TOKENIZER_SIZE ||
        out.jin_len > MAX_TEMPLATE_SIZE ||
        out.pf_len == 0 || out.pf_len > MAX_GRAPH_SIZE ||
        out.dc_len == 0 || out.dc_len > MAX_GRAPH_SIZE ||
        out.vi_len > MAX_GRAPH_SIZE || out.mtp_len > MAX_GRAPH_SIZE) {
        fprintf(stderr, "Engine: package contains an empty or oversized section\n");
        return false;
    }

    struct Section {
        uint64_t offset;
        uint64_t length;
        const char* label;
    };
    std::vector<Section> sections = {
        {out.meta_off, out.meta_len, "metadata"},
        {out.tok_off, out.tok_len, "tokenizer"},
        {out.jin_off, out.jin_len, "chat template"},
        {out.pf_off, out.pf_len, "prefill graph"},
        {out.dc_off, out.dc_len, "decode graph"},
        {out.vi_off, out.vi_len, "vision graph"},
        {out.mtp_off, out.mtp_len, "MTP graph"},
        {out.w_off, out.w_len, "weights"},
    };
    sections.erase(
        std::remove_if(sections.begin(), sections.end(),
                       [](const Section& section) {
                           return section.length == 0;
                       }),
        sections.end());
    std::sort(sections.begin(), sections.end(),
              [](const Section& a, const Section& b) {
                  return a.offset < b.offset;
              });
    uint64_t previous_end = PACKAGE_HEADER_SIZE;
    for (const Section& section : sections) {
        if (section.offset < previous_end) {
            fprintf(stderr, "Engine: package %s section overlaps header or "
                            "another section\n",
                    section.label);
            return false;
        }
        previous_end = section.offset + section.length;
    }
    return true;
}

} // namespace

bool Tokenizer::load_package(const std::string& path) {
    ScopedFd source(open(path.c_str(), O_RDONLY));
    struct stat st{};
    if(source.get()<0||fstat(source.get(),&st)!=0||st.st_size<128||
       static_cast<uint64_t>(st.st_size)>SIZE_MAX)return false;
    uint8_t header[128];PackageHeaderInfo ph;
    if(!read_exact_at(source.get(),0,header,sizeof(header),"package header")||
       !parse_package_header(header,size_t(st.st_size),ph)||!ph.tok_len)return false;
    struct TemporarySections {
        std::vector<std::string> paths;
        ~TemporarySections(){for(const auto& p:paths)std::remove(p.c_str());}
    } temporary;
    try {
        std::string metadata(ph.meta_len,'\0');
        if(!read_exact_at(source.get(),ph.meta_off,metadata.data(),metadata.size(),"package metadata"))return false;
        const auto meta=json::parse(metadata);
        if(!meta.is_object())return false;
        // Match the engine's scalar metadata conversion, including old
        // packages that omitted or used non-string architecture metadata.
        const auto scalar=[&](const char* name)->std::string {
            const auto it=meta.find(name);
            if(it==meta.end())return {};
            if(it->is_string())return it->get<std::string>();
            if(it->is_number_unsigned())return std::to_string(it->get<uint64_t>());
            if(it->is_number_integer())return std::to_string(it->get<int64_t>());
            if(it->is_boolean())return it->get<bool>()?"true":"false";
            return {};
        };
        std::string tok_path,template_path;
        if(!extract_temp_section(source.get(),nullptr,ph.tok_off,ph.tok_len,"tokenizer",tok_path,temporary.paths)||
           !extract_temp_section(source.get(),nullptr,ph.jin_off,ph.jin_len,"chat template",template_path,temporary.paths))return false;
        Tokenizer candidate;
        if(!candidate.load(tok_path,template_path,scalar("architecture")))return false;
        if(scalar("rwkv_chat_template")=="rwkv_legacy")
            candidate.set_rwkv_legacy_chat_template(true);
        *this=std::move(candidate);
        return true;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"Tokenizer: failed to load package sections: %s\n",e.what());
        return false;
    }
}

bool LLMEngine::load_package(const std::string& path, std::string& pf_path,
                             std::string& dc_path, std::string& vi_path,
                             std::string& mtp_path,
                             std::string& tok_path,
                             std::string& jinja_path) {
    ScopedFd package_file(open(path.c_str(), O_RDONLY));
    if (package_file.get() < 0) {
        fprintf(stderr, "Engine: failed to open package %s\n", path.c_str());
        return false;
    }
    struct stat st;
    if (fstat(package_file.get(), &st) != 0) {
        return false;
    }
    if (st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) >
            static_cast<uint64_t>(SIZE_MAX)) {
        fprintf(stderr, "Engine: package size is unsupported\n");
        return false;
    }
    size_t file_size = st.st_size;

    uint8_t header[128];
    if (!read_exact_at(package_file.get(), 0, header, sizeof(header),
                       "package header")) {
        return false;
    }

    PackageHeaderInfo ph;
    if (!parse_package_header(header, file_size, ph)) {
        return false;
    }

    int prefill_seq_len = 256;
    auto parse_metadata = [&](const std::string& meta_str) -> bool {
        try {
            auto meta = json::parse(meta_str);
            if (meta.contains("prefill_seq_len")) {
                prefill_seq_len = meta["prefill_seq_len"].get<int>();
                if (prefill_seq_len <= 0) {
                    fprintf(stderr,
                            "Engine: package prefill_seq_len must be positive\n");
                    return false;
                }
            }
            if (meta.contains("weights")) {
                for (auto& [name, info] : meta["weights"].items()) {
                    if (!info.is_array() || info.size() < 2) {
                        fprintf(stderr,
                                "Engine: bad package metadata for weight %s\n",
                                name.c_str());
                        return false;
                    }
                    uint64_t off = info[0].get<uint64_t>();
                    uint64_t sz = info[1].get<uint64_t>();
                    if (off > ph.w_len || sz > ph.w_len - off) {
                        fprintf(stderr,
                                "Engine: package weight %s extends beyond "
                                "weights section\n",
                                name.c_str());
                        return false;
                    }
                    package_weight_map_[name] = {off, sz};
                }
            }
            if (cfg_.expert_cache_bytes != 0 && !meta.contains("moe_expert_storage") &&
                meta.value("architecture", std::string()) == "hy-v4" &&
                meta.value("quantization", std::string()) == "gguf-native-blocks" &&
                !derive_native_gguf_expert_storage(package_file.get(), ph, meta)) {
                fprintf(stderr, "Engine: failed to derive native GGUF expert storage\n");
                return false;
            }
            const bool has_ple_weights=std::any_of(
                    package_weight_map_.begin(), package_weight_map_.end(),
                    [](const auto& weight) {
                        return weight.first.find("ple_embedding_ngram_embedding_weight") != std::string::npos;
                    });
            if (cfg_.offload_ple && !has_ple_weights) {
                std::fprintf(stderr, "Engine: --offload-ple requires a package with PLE weights\n");
                return false;
            }
            const auto expert_storage = meta.find("moe_expert_storage");
            const bool native_provider_capable=accelerator_backend_ && expert_storage!=meta.end() &&
                expert_storage->is_object() && expert_storage->contains("layers") && (*expert_storage)["layers"].is_array() &&
                std::all_of((*expert_storage)["layers"].begin(),(*expert_storage)["layers"].end(),[&](const json& layer) {
                    return layer.contains("gate_up") && layer.contains("down") &&
                        accelerator_backend_->supports_provider_moe(static_cast<Precision>(layer["gate_up"].value("precision",99u))) &&
                        accelerator_backend_->supports_provider_moe(static_cast<Precision>(layer["down"].value("precision",99u)));
                });
            // Native resident experts do not require a PLE table. Keep the
            // explicit PLE offload choice for packages that actually have one.
            const bool resident_experts=cfg_.offload_ple || (cfg_.device==Device::METAL &&
                cfg_.weight_loading==WeightLoadingMode::RESIDENT && !cfg_.expert_cache_bytes &&
                !has_ple_weights && native_provider_capable);
            const bool paired_experts = expert_storage != meta.end() && expert_storage->is_object() &&
                expert_storage->value("layout", std::string()) == "expert_pair_v2";
            if (paired_experts && !cfg_.expert_cache_bytes && !resident_experts) {
                std::fprintf(stderr, "Engine: packed NVFP4 experts require --expert-cache-mb or --offload-ple\n");
                return false;
            }
            if (cfg_.expert_cache_bytes != 0 ||
                (resident_experts && meta.contains("moe_expert_storage"))) {
                auto storage_it = meta.find("moe_expert_storage");
                if (storage_it == meta.end() || !storage_it->is_object() ||
                    !storage_it->contains("layers") ||
                    !(*storage_it)["layers"].is_array()) {
                    fprintf(stderr, "Engine: --expert-cache-mb requires package "
                                    "MoE expert storage metadata\n");
                    return false;
                }
                native_expert_provider_ = native_provider_capable;
                if(cfg_.device==Device::METAL && cfg_.offload_ple && !native_expert_provider_) {
                    std::fprintf(stderr,"Engine: Metal PLE offload requires native provider support for expert precision\n");
                    return false;
                }
                auto cache = std::make_unique<MoeExpertCache>(cfg_.device == Device::CUDA &&
                    cfg_.moe_expert_decode_poll && cfg_.ssd_io_decode_poll);
                // Full-Metal decode uses this host cache only for short CPU
                // prefill and for carrying expert-source metadata. Giving it
                // the full Metal arena budget temporarily doubles residency:
                // a 16 GiB CPU prefill cache is filled, cleared, then followed
                // by a separate 16 GiB Metal cache. Keep the staging cache
                // bounded while preserving the user budget for Metal.
                constexpr size_t kMetalCpuPrefillCacheBytes =
                    size_t{1024} * 1024 * 1024;
                // Resident loading computes its exact capacity after source
                // registration, before admitting any I/O into this empty pool.
                size_t host_cache_bytes = cfg_.expert_cache_bytes;
                if (resident_experts)
                    host_cache_bytes = 1;
                else if (cfg_.metal_ssd_full && !native_expert_provider_)
                    host_cache_bytes = std::min(host_cache_bytes,
                                                kMetalCpuPrefillCacheBytes);
                const bool prefetch = !resident_experts && cfg_.expert_cache_global_pool &&
                                      cfg_.expert_cache_cross_layer_prefetch;
                if (cfg_.moe_expert_transport && cfg_.moe_expert_transport->size() < ph.w_off + ph.w_len) {
                    std::fprintf(stderr, "Engine: expert transport does not cover the package weights\n");
                    return false;
                }
                const bool paired_demand = paired_experts && !resident_experts;
                const auto mxfp4 = static_cast<uint32_t>(Precision::MXFP4);
                const bool mapped_mxfp4_aio = cfg_.ssd_mxfp4_aio && !resident_experts &&
                    cfg_.device == Device::CUDA && accelerator_backend_ &&
                    accelerator_backend_->expert_cache_memory(Precision::MXFP4) == ExpertCacheMemory::CudaMappedHost &&
                    std::all_of((*storage_it)["layers"].begin(), (*storage_it)["layers"].end(),
                                [mxfp4](const json& layer) {
                                    return layer.contains("gate_up") && layer.contains("down") &&
                                           layer["gate_up"].value("precision", 99u) == mxfp4 &&
                                           layer["down"].value("precision", 99u) == mxfp4;
                                });
                auto transport = cfg_.moe_expert_transport;
                if (mapped_mxfp4_aio && !transport)
                    transport = mollm::FileRangeTransport::open(path, mollm::FileReadMode::Direct);
                const bool queued_demand = paired_demand ||
                    (mapped_mxfp4_aio && std::dynamic_pointer_cast<mollm::FileRangeTransport>(transport) &&
                     transport->direct_alignment());
                const bool opened = transport
                    ? cache->open(transport, host_cache_bytes, cfg_.expert_cache_io_workers,
                                  prefetch, cfg_.lock_expert_cache, queued_demand)
                    : cache->open(path, host_cache_bytes, cfg_.expert_cache_io_workers,
                                  prefetch, cfg_.lock_expert_cache, queued_demand);
                if (!opened) return false;
                if(native_expert_provider_) {
                    auto allocate=accelerator_backend_->weight_storage_allocator(resident_experts?
                        WeightStorageLifetime::MODEL:WeightStorageLifetime::INDEPENDENT);
                    if(allocate && !cache->set_weight_storage_allocator(std::move(allocate)))return false;
                }
                if (cfg_.metal_ssd_full &&
                    host_cache_bytes < cfg_.expert_cache_bytes) {
                    std::fprintf(
                        stderr,
                        "Engine: CPU prefill expert staging cache capped at "
                        "%.1f MB; full budget reserved for Metal\n",
                        host_cache_bytes / 1e6);
                }
                if (cfg_.lock_expert_cache) {
                    std::fprintf(stderr,
                                 "Engine: expert RAM cache pages will be locked on demand\n");
                }
                size_t source_count = 0;
                for (const auto& layer : (*storage_it)["layers"]) {
                    if (!layer.is_object()) {
                        fprintf(stderr,
                                "Engine: bad MoE expert layer metadata\n");
                        return false;
                    }
                    int layer_index = layer.value("layer", -1);
                    int num_experts = layer.value(
                        "num_experts", storage_it->value("num_experts", 0));
                    uint64_t pair_offset = 0, pair_size = 0, pair_stride = 0;
                    uint64_t next_component = sizeof(MappedFile::Header);
                    if (paired_experts) {
                        auto it = package_weight_map_.find(layer.value("storage_weight", std::string()));
                        if (it == package_weight_map_.end() || num_experts <= 0 ||
                            it->second.second <= sizeof(MappedFile::Header)) return false;
                        pair_offset = it->second.first;
                        pair_size = it->second.second;
                        MappedFile::Header h{};
                        if (!read_exact_at(package_file.get(), ph.w_off + pair_offset, &h, sizeof(h),
                                           "expert pair header") || h.magic != MappedFile::MAGIC ||
                            h.precision != static_cast<uint32_t>(Precision::RAW_U8) || h.flags != 0 ||
                            h.ndim != 1 || h.shape[0] != h.data_size || h.scales_size != 0 ||
                            h.data_offset != sizeof(h) || h.data_size != pair_size - sizeof(h) ||
                            h.data_size % num_experts != 0) return false;
                        pair_stride = h.data_size / num_experts;
                    }
                    for (const char* name : {"gate_up", "down"}) {
                        if (!layer.contains(name) || !layer[name].is_object()) {
                            fprintf(stderr,
                                    "Engine: missing MoE %s storage metadata\n",
                                    name);
                            return false;
                        }
                        const auto& item = layer[name];
                        MoeExpertTensorSpec spec;
                        spec.weight_ref = item.value("weight", std::string());
                        spec.layer = layer_index;
                        spec.num_experts = num_experts;
                        spec.rows = item.value("rows_per_expert", 0);
                        spec.cols = item.value("cols", 0);
                        spec.precision = static_cast<Precision>(
                            item.value("precision", 99u));
                        spec.flags = item.value("flags", 0u);
                        spec.group_size = item.value("group_size", 0u);
                        spec.groups_per_row = item.value("groups_per_row", 0u);
                        uint64_t weight_offset =
                            item.value("weight_offset", uint64_t{0});
                        uint64_t data_offset =
                            item.value("data_offset", uint64_t{0});
                        uint64_t data_bytes =
                            item.value("expert_data_bytes", uint64_t{0});
                        uint64_t scales_offset =
                            item.value("scales_offset", uint64_t{0});
                        uint64_t scales_bytes =
                            item.value("expert_scales_bytes", uint64_t{0});
                        uint64_t expert_stride =
                            item.value("expert_stride", uint64_t{0});
                        if (paired_experts &&
                            (spec.precision != Precision::NVFP4 || weight_offset != pair_offset ||
                             item.value("weight_size", uint64_t{0}) != pair_size ||
                             expert_stride != pair_stride || data_offset != next_component ||
                             !checked_add(data_offset, data_bytes, next_component) ||
                             scales_offset != next_component ||
                             !checked_add(scales_offset, scales_bytes, next_component)))
                            return false;
                        uint64_t all_data = 0;
                        uint64_t all_scales = 0;
                        uint64_t data_span = 0;
                        uint64_t scales_span = 0;
                        const uint64_t expert_tail =
                            static_cast<uint64_t>(std::max(0, num_experts - 1));
                        bool valid_spans = true;
                        if (expert_stride != 0) {
                            uint64_t stride_prefix = 0;
                            valid_spans =
                                checked_multiply(expert_stride, expert_tail,
                                                 stride_prefix) &&
                                checked_add(stride_prefix, data_bytes,
                                            data_span);
                            if (valid_spans && scales_bytes != 0) {
                                valid_spans = checked_add(
                                    stride_prefix, scales_bytes, scales_span);
                            }
                        } else {
                            valid_spans =
                                checked_multiply(
                                    data_bytes,
                                    static_cast<uint64_t>(num_experts),
                                    all_data) &&
                                checked_multiply(
                                    scales_bytes,
                                    static_cast<uint64_t>(num_experts),
                                    all_scales);
                            data_span = all_data;
                            scales_span = all_scales;
                        }
                        if (layer_index < 0 || num_experts <= 0 ||
                            spec.rows <= 0 || spec.cols <= 0 ||
                            static_cast<uint32_t>(spec.precision) >
                                static_cast<uint32_t>(Precision::GGUF_IQ4_XS) ||
                            !valid_spans ||
                            weight_offset > ph.w_len ||
                            data_offset > ph.w_len - weight_offset ||
                            data_span > ph.w_len - weight_offset - data_offset ||
                            (scales_bytes &&
                             (scales_offset > ph.w_len - weight_offset ||
                              scales_span >
                                  ph.w_len - weight_offset - scales_offset))) {
                            fprintf(stderr,
                                    "Engine: MoE expert range out of package "
                                    "bounds for %s\n",
                                    spec.weight_ref.c_str());
                            return false;
                        }
                        if (expert_stride != 0) {
                            const uint64_t begin = scales_bytes != 0
                                ? std::min(data_offset, scales_offset)
                                : data_offset;
                            const uint64_t end = scales_bytes != 0
                                ? std::max(data_offset + data_span,
                                           scales_offset + scales_span)
                                : data_offset + data_span;
                            mmap_weight_exclusion_ranges_.push_back(
                                {weight_offset + begin, end - begin});
                        } else {
                            mmap_weight_exclusion_ranges_.push_back(
                                {weight_offset + data_offset, all_data});
                            if (all_scales != 0) {
                                mmap_weight_exclusion_ranges_.push_back(
                                    {weight_offset + scales_offset,
                                     all_scales});
                            }
                        }
                        spec.data_offset =
                            ph.w_off + weight_offset + data_offset;
                        spec.data_bytes = data_bytes;
                        spec.scales_offset =
                            scales_bytes
                                ? ph.w_off + weight_offset + scales_offset
                                : 0;
                        spec.scales_bytes = scales_bytes;
                        spec.expert_stride = expert_stride;
                        if (item.contains("input_scales")) {
                            const auto& calibration = item["input_scales"];
                            if (!calibration.is_object() || spec.precision != Precision::NVFP4 || num_experts <= 0)
                                return false;
                            const std::string ref = calibration.value("weight", std::string());
                            const auto entry = package_weight_map_.find(ref);
                            const uint32_t per_expert = std::strcmp(name, "gate_up") == 0 ? 2 : 1;
                            const uint64_t expected_bytes = static_cast<uint64_t>(num_experts) * per_expert * sizeof(float);
                            if (entry == package_weight_map_.end() ||
                                calibration.value("scales_per_expert", 0u) != per_expert ||
                                calibration.value("weight_offset", uint64_t{0}) != entry->second.first ||
                                calibration.value("data_bytes", uint64_t{0}) != expected_bytes ||
                                entry->second.first > ph.w_len || entry->second.second > ph.w_len - entry->second.first ||
                                entry->second.second < sizeof(MappedFile::Header)) return false;
                            MappedFile::Header input_header{};
                            const uint64_t offset = ph.w_off + entry->second.first;
                            if (!read_exact_at(package_file.get(), offset, &input_header,
                                    sizeof(input_header), "NVFP4 activation header") ||
                                input_header.magic != MappedFile::MAGIC || input_header.flags != 0 ||
                                input_header.ndim != 2 || input_header.precision != static_cast<uint32_t>(Precision::FP32) ||
                                input_header.shape[0] != static_cast<uint64_t>(num_experts) || input_header.shape[1] != per_expert ||
                                input_header.data_size != expected_bytes || input_header.scales_size != 0 ||
                                input_header.data_offset < sizeof(input_header) ||
                                input_header.data_offset > entry->second.second ||
                                expected_bytes > entry->second.second - input_header.data_offset ||
                                calibration.value("data_offset", uint64_t{0}) != input_header.data_offset)
                                return false;
                            spec.input_scales_per_expert = per_expert;
                            spec.input_scales.resize(static_cast<size_t>(num_experts) * per_expert);
                            if (!read_exact_at(package_file.get(), offset + input_header.data_offset,
                                    spec.input_scales.data(), static_cast<size_t>(expected_bytes),
                                    "NVFP4 activation calibration")) return false;
                        }
                        if (!cache->add_source(spec))
                            return false;
                        ++source_count;
                    }
                    if (paired_experts && next_component - sizeof(MappedFile::Header) != pair_stride)
                        return false;
                }
                if (source_count == 0) {
                    fprintf(
                        stderr,
                        "Engine: package has no MoE expert storage entries\n");
                    return false;
                }
                std::vector<std::pair<const MoeExpertTensorSource*,
                                      const MoeExpertTensorSource*>> pairs;
                for (const auto& layer : (*storage_it)["layers"]) {
                    pairs.emplace_back(
                        cache->find_source(layer["gate_up"]["weight"].get<std::string>()),
                        cache->find_source(layer["down"]["weight"].get<std::string>()));
                }
                ExpertCacheMemory cache_memory = ExpertCacheMemory::Host;
                if (accelerator_backend_ && !pairs.empty() && pairs.front().first) {
                    cache_memory = accelerator_backend_->expert_cache_memory(pairs.front().first->spec.precision);
                    for (const auto& [gate, down] : pairs) {
                        if (!gate || !down ||
                            accelerator_backend_->expert_cache_memory(gate->spec.precision) != cache_memory ||
                            accelerator_backend_->expert_cache_memory(down->spec.precision) != cache_memory) {
                            cache_memory = ExpertCacheMemory::Host;
                            break;
                        }
                    }
                }
                if (resident_experts) {
                    if (!cache->load_resident(pairs, cache_memory != ExpertCacheMemory::Host))
                        return false;
                } else {
                    if (!cache->set_global_capacity_pool(cfg_.expert_cache_global_pool))
                        return false;
#if defined(__APPLE__)
                    // Validated for the native Hy4 CPU offload path at 4 and 8 GiB.
                    // Keep the fixed reuse reservation away from small caches;
                    // unsupported component alignment retains the existing policy.
                    if (cfg_.device == Device::CPU && cfg_.expert_cache_global_pool &&
                        host_cache_bytes >= size_t{4} * 1024 * 1024 * 1024 &&
                        meta.value("architecture", std::string()) == "hy-v4" &&
                        meta.value("quantization", std::string()) == "gguf-native-blocks" &&
                        cache->set_read_alignment(4096) &&
                        cache->set_buffer_reuse_capacity(size_t{64} * 1024 * 1024)) {
                        // Keep spare CPU time for the predictor and SSD workers
                        // at high compute concurrency; lower thread counts retain
                        // the existing spin policy. load() resets this on reuse.
                        if (cfg_.num_threads >= 16)
                            thread_pool_.resize(cfg_.num_threads, 1024);
                        std::fprintf(stderr,
                                     "Engine: aligned expert reads; buffer reuse reserves %.1f MB "
                                     "within the cache budget\n",
                                     cache->stats().buffer_reserve_bytes / 1e6);
                    }
#endif
                    if (!cache->configure_shallow_favoring(
                            cfg_.expert_cache_shallow_cache_layers)) {
                        return false;
                    }
                    if (!cache->prepare_demand_slots(pairs, cache_memory)) return false;
                    if (cfg_.expert_cache_global_pool) {
                        std::fprintf(stderr, "Engine: Expert cache uses a shared "
                                             "global capacity pool\n");
                    }
                    if (cfg_.expert_cache_shallow_cache_layers > 0) {
                        std::fprintf(
                            stderr,
                            "Engine: Expert cache favors the first %d MoE layers\n",
                            cfg_.expert_cache_shallow_cache_layers);
                    }
                }
                expert_cache_ = std::move(cache);
            }
            // Retain all top-level scalar fields for CLI banner / display.
            // Skip "weights" (object) and any non-scalar. ints/bools are
            // stringified.
            for (auto it = meta.begin(); it != meta.end(); ++it) {
                const std::string& key = it.key();
                if (key == "weights")
                    continue;
                if (it->is_string()) {
                    package_metadata_[key] = it->get<std::string>();
                } else if (it->is_number_integer()) {
                    package_metadata_[key] = std::to_string(it->get<int64_t>());
                } else if (it->is_number_unsigned()) {
                    package_metadata_[key] =
                        std::to_string(it->get<uint64_t>());
                } else if (it->is_number_float()) {
                    package_metadata_[key] = it->dump();
                } else if (it->is_boolean()) {
                    package_metadata_[key] = it->get<bool>() ? "true" : "false";
                }
                // arrays / objects / layer_types list are skipped (not needed
                // for banner)
            }
        } catch (std::exception& e) {
            fprintf(stderr, "Engine: failed to parse package metadata: %s\n",
                    e.what());
            return false;
        }
        return true;
    };

    // Parse metadata before choosing mmap versus resident storage. Backend
    // support is architecture-specific: Metal packages require resident
    // weights today, while DeepSeek-V4 must fall back to its CPU mmap path.
    std::string meta_str(static_cast<size_t>(ph.meta_len), '\0');
    if (!read_exact_at(package_file.get(), ph.meta_off, meta_str.data(),
                       meta_str.size(), "package metadata") ||
        !parse_metadata(meta_str)) {
        return false;
    }
    const auto architecture = package_metadata_.find("architecture");
    const bool deepseek_v4 =
        architecture != package_metadata_.end() &&
        architecture->second == "deepseek-v4";
    // A successfully selected CUDA backend uploads prepared weights into
    // device-owned storage. Keep its host package file-backed so CPU reference
    // fallback can still use the serialized layouts without retaining a
    // second model-sized anonymous copy. Device selection has already run, so
    // an unavailable permissive CUDA request has cfg_.device == CPU here and
    // preserves the caller's CPU storage policy.
    if (cfg_.device == Device::CUDA &&
        cfg_.weight_loading == WeightLoadingMode::RESIDENT) {
        std::fprintf(
            stderr, "Engine: CUDA uses mmap-backed host package weights\n");
        cfg_.weight_loading = WeightLoadingMode::MMAP;
    }
    if (cfg_.device == Device::METAL && cfg_.expert_cache_bytes == 0) {
        if (deepseek_v4) {
            cfg_.weight_loading = WeightLoadingMode::MMAP;
        } else if (cfg_.weight_loading == WeightLoadingMode::MMAP) {
            fprintf(stderr,
                    "Engine: Metal backend requires resident weights; "
                    "ignoring --mmap\n");
            cfg_.weight_loading = WeightLoadingMode::RESIDENT;
        }
    }

    if (cfg_.weight_loading == WeightLoadingMode::RESIDENT && !cfg_.offload_ple && !native_expert_provider_) {

        try {
            package_weights_storage_.resize(static_cast<size_t>(ph.w_len));
        } catch (const std::bad_alloc&) {
            fprintf(stderr,
                    "Engine: failed to allocate %.1f MB for resident package "
                    "weights; try --mmap\n",
                    ph.w_len / 1e6);
            return false;
        }
        if (ph.w_len > 0 &&
            !read_exact_at(package_file.get(), ph.w_off,
                           package_weights_storage_.data(),
                           package_weights_storage_.size(), "package weights")) {
            return false;
        }
        package_weights_base_ = package_weights_storage_.empty()
                                    ? nullptr
                                    : package_weights_storage_.data();
        package_weights_size_ = package_weights_storage_.size();
        package_weights_resident_ = true;

        bool ok =
            extract_temp_section(package_file.get(), nullptr, ph.pf_off,
                                 ph.pf_len, "prefill graph", pf_path,
                                 temp_files_) &&
            extract_temp_section(package_file.get(), nullptr, ph.dc_off,
                                 ph.dc_len, "decode graph", dc_path,
                                 temp_files_) &&
            extract_temp_section(package_file.get(), nullptr, ph.vi_off,
                                 ph.vi_len, "vision graph", vi_path,
                                 temp_files_) &&
            extract_temp_section(package_file.get(), nullptr, ph.mtp_off,
                                 ph.mtp_len, "MTP graph", mtp_path,
                                 temp_files_) &&
            extract_temp_section(package_file.get(), nullptr, ph.tok_off,
                                 ph.tok_len, "tokenizer", tok_path,
                                 temp_files_) &&
            extract_temp_section(package_file.get(), nullptr, ph.jin_off,
                                 ph.jin_len, "chat template", jinja_path,
                                 temp_files_);
        if (!ok)
            return false;

        fprintf(stderr,
                "Engine: loaded package %s (%.1f MB, %zu weights, "
                "prefill_seq=%d, weights=resident)\n",
                path.c_str(), file_size / 1e6, package_weight_map_.size(),
                prefill_seq_len);
        return true;
    }

    void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE,
                        package_file.get(), 0);
    package_file.close_now();
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "Engine: mmap failed for %s\n", path.c_str());
        return false;
    }
    ScopedMapping mapping(mapped, file_size);
    const uint8_t* base = mapping.bytes();

    if (!extract_temp_section(-1, base, ph.pf_off, ph.pf_len,
                              "prefill graph", pf_path, temp_files_) ||
        !extract_temp_section(-1, base, ph.dc_off, ph.dc_len, "decode graph",
                              dc_path, temp_files_) ||
        !extract_temp_section(-1, base, ph.vi_off, ph.vi_len, "vision graph",
                              vi_path, temp_files_) ||
        !extract_temp_section(-1, base, ph.mtp_off, ph.mtp_len, "MTP graph",
                              mtp_path, temp_files_) ||
        !extract_temp_section(-1, base, ph.tok_off, ph.tok_len, "tokenizer",
                              tok_path, temp_files_) ||
        !extract_temp_section(-1, base, ph.jin_off, ph.jin_len,
                              "chat template", jinja_path, temp_files_)) {
        return false;
    }

    package_mmap_ = mapping.release();
    package_mmap_size_ = file_size;
    package_weights_base_ = base + ph.w_off;
    package_weights_size_ = static_cast<size_t>(ph.w_len);
    package_weights_resident_ = false;

    fprintf(stderr,
            "Engine: loaded package %s (%.1f MB, %zu weights, prefill_seq=%d, "
            "weights=%s)\n",
            path.c_str(), file_size / 1e6, package_weight_map_.size(),
            prefill_seq_len, cfg_.offload_ple ? "resident+PLE-offload" :
                native_expert_provider_ && !cfg_.expert_cache_bytes?"native-experts+mmap":"mmap");
    return true;
}
