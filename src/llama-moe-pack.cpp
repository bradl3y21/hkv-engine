#include "llama-moe-pack.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#pragma pack(push, 1)
struct pack_header {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_classes;
    uint32_t n_entries;
    uint64_t source_size;
    uint64_t class_off;
    uint64_t layer_off;
    uint64_t entry_off;
    uint64_t data_off;
    uint8_t sha256[32];
    uint8_t reserved[32];
};

struct pack_class {
    uint8_t role;
    uint16_t type;
    uint32_t ne0;
    uint32_t ne1;
    uint64_t blob_bytes;
    uint64_t mat_off;
    uint32_t layers;
    uint32_t pad;
};

struct pack_layer {
    uint32_t layer;
    int32_t gate;
    int32_t up;
    int32_t down;
    uint32_t n_expert;
};

struct pack_entry {
    uint16_t layer;
    uint16_t expert;
    uint16_t cls;
    uint16_t pad;
    uint64_t file_off;
    uint32_t bytes;
    uint32_t crc32;
};
#pragma pack(pop)

static_assert(sizeof(pack_header) == 140, "pack header");
static_assert(sizeof(pack_class) == 35, "pack class");
static_assert(sizeof(pack_layer) == 20, "pack layer");
static_assert(sizeof(pack_entry) == 24, "pack entry");

struct llama_moe_pack::impl {
    std::string pack_path;
    std::string source_path;
    std::ifstream pack;
    uint64_t source_size = 0;
#ifdef _WIN32
    static constexpr int kBatch = 64;
    struct Slot {
        void * buf = nullptr;
        size_t cap = 0;
        OVERLAPPED ov{};
        HANDLE ev = nullptr;
    };
    HANDLE source_handle = INVALID_HANDLE_VALUE;
    HANDLE batch_handle = INVALID_HANDLE_VALUE;
    bool buffered = true; // let the OS page cache act as a host RAM tier
    void * bounce = nullptr;
    size_t bounce_cap = 0;
    std::vector<Slot> slots;
    std::ifstream source;
#else
    std::ifstream source;
    int source_fd = -1;
#endif
    pack_header header{};
    std::vector<pack_class> classes;
    std::vector<pack_layer> layers;
    std::vector<pack_entry> entries;
    std::unordered_map<uint64_t, size_t> index;
    bool valid = false;

    // Optional host RAM tier. This is an LRU of full expert blobs in one
    // locked pool, checked before the pack file and before the OS page cache.
    struct host_entry {
        uint8_t * data = nullptr;
        size_t bytes = 0;
        std::list<uint64_t>::iterator lru_it;
    };
    struct host_block {
        size_t off = 0;
        size_t bytes = 0;
        bool free = true;
    };
    std::list<uint64_t> host_lru;
    std::unordered_map<uint64_t, host_entry> host_cache;
    std::unordered_set<uint64_t> hot_keys;
    std::vector<host_block> host_blocks;
    void * host_pool = nullptr;
    bool host_pool_cuda = false;
    bool host_pool_registered = false;
    void * cudart = nullptr;
    int (*cuda_unregister)(void *) = nullptr;
    size_t host_cache_cap = 0;
    size_t host_cache_used = 0;
    bool preloading = false;
    bool host_hot_only = false;

    // Pageable host tier: full expert blobs in RAM, checked after the pinned
    // tier and before the pack file. It is loaded at startup from the tier
    // plan so cold streaming cannot evict it through the OS page cache.
    void * page_pool = nullptr;
    size_t page_cap = 0;
    size_t page_used = 0;
    bool preloading_page = false;
    std::unordered_map<uint64_t, void *> page_cache;
    std::unordered_set<uint64_t> page_keys;
#ifdef _WIN32
    HMODULE cuda_driver = nullptr;
    int (*cuda_alloc)(void **, size_t, unsigned int) = nullptr;
    int (*cuda_free_host)(void *) = nullptr;
    HMODULE cudart_dll = nullptr;
    int (*cuda_host_unregister)(void *) = nullptr;
#endif

    void host_pool_init() {
        if (host_cache_cap == 0 || host_pool != nullptr) {
            return;
        }
#ifdef _WIN32
        // cuMemHostAlloc before the CUDA runtime is initialized breaks the
        // runtime in this process, so the driver pin is opt-in. The default
        // pool is pageable VirtualAlloc memory.
        const char * cuda_pin = std::getenv("LLAMA_MOE_PACK_CUDA_HOST_PIN");
        int cuda_err = -1;
        if (cuda_pin != nullptr && *cuda_pin != '\0' && *cuda_pin != '0') {
            if (cuda_driver == nullptr) {
                cuda_driver = LoadLibraryW(L"nvcuda.dll");
                if (cuda_driver != nullptr) {
                    cuda_alloc = reinterpret_cast<int (*)(void **, size_t, unsigned int)>(
                        GetProcAddress(cuda_driver, "cuMemHostAlloc"));
                    cuda_free_host = reinterpret_cast<int (*)(void *)>(
                        GetProcAddress(cuda_driver, "cuMemFreeHost"));
                }
            }
            if (cuda_alloc != nullptr) {
                cuda_err = cuda_alloc(&host_pool, host_cache_cap, 0);
            }
            if (cuda_err == 0 && host_pool != nullptr) {
                host_pool_cuda = true;
                fprintf(stderr, "%s: CUDA-pinned %.2f MiB host tier\n", __func__,
                        host_cache_cap/1024.0/1024.0);
                return;
            }
        }
        host_pool = VirtualAlloc(nullptr, host_cache_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (host_pool == nullptr) {
            fprintf(stderr, "%s: failed to reserve %.2f MiB host tier (CUDA err %d)\n", __func__,
                    host_cache_cap/1024.0/1024.0, cuda_err);
            host_cache_cap = 0;
            return;
        }
        // the CUDA driver's pinned limit is below 16 GiB; a failed register
        // poisons the context and the next model load OOMs, so only try it for
        // the smaller pools
        const bool skip_pin = host_cache_cap > (size_t) 16*1024*1024*1024;
        if (!skip_pin) {
            cudart_dll = GetModuleHandleW(L"cudart64_13.dll");
            if (cudart_dll == nullptr) {
                cudart_dll = LoadLibraryW(L"cudart64_13.dll");
            }
            if (cudart_dll != nullptr) {
                auto reg = reinterpret_cast<int (*)(void *, size_t, unsigned int)>(
                    GetProcAddress(cudart_dll, "cudaHostRegister"));
                cuda_host_unregister = reinterpret_cast<int (*)(void *)>(
                    GetProcAddress(cudart_dll, "cudaHostUnregister"));
                if (reg != nullptr && cuda_host_unregister != nullptr &&
                    reg(host_pool, host_cache_cap, 1 /* cudaHostRegisterPortable */) == 0) {
                    host_pool_registered = true;
                    fprintf(stderr, "%s: registered %.2f MiB host tier\n", __func__,
                            host_cache_cap/1024.0/1024.0);
                    return;
                }
            }
        }
        if (!VirtualLock(host_pool, host_cache_cap)) {
            fprintf(stderr, "%s: VirtualLock failed for %.2f MiB host tier, using pageable memory\n", __func__,
                    host_cache_cap/1024.0/1024.0);
            return;
        }
        fprintf(stderr, "%s: locked %.2f MiB host tier\n", __func__,
                host_cache_cap/1024.0/1024.0);
#else
        host_pool = mmap(nullptr, host_cache_cap, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (host_pool == MAP_FAILED) {
            host_pool = nullptr;
            fprintf(stderr, "%s: failed to reserve %.2f MiB host tier\n", __func__,
                    host_cache_cap/1024.0/1024.0);
            host_cache_cap = 0;
            return;
        }
        fprintf(stderr, "%s: %.2f MiB host tier\n", __func__,
                host_cache_cap/1024.0/1024.0);
        // pageable memory makes the driver stage every upload. Registering the
        // pool was slower under WSL, so pinning is opt-in.
        const char * pin_env = std::getenv("LLAMA_MOE_PACK_PIN");
        if (pin_env != nullptr && *pin_env != '\0' && *pin_env != '0') {
            cudart = dlopen("libcudart.so.12", RTLD_NOW | RTLD_GLOBAL);
            if (cudart == nullptr) {
                cudart = dlopen("libcudart.so", RTLD_NOW | RTLD_GLOBAL);
            }
            if (cudart != nullptr) {
                auto reg = reinterpret_cast<int (*)(void *, size_t, unsigned int)>(
                    dlsym(cudart, "cudaHostRegister"));
                cuda_unregister = reinterpret_cast<int (*)(void *)>(
                    dlsym(cudart, "cudaHostUnregister"));
                if (reg != nullptr && cuda_unregister != nullptr &&
                    reg(host_pool, host_cache_cap, 1 /* cudaHostRegisterPortable */) == 0) {
                    host_pool_cuda = true;
                    fprintf(stderr, "%s: pinned %.2f MiB host tier\n", __func__,
                            host_cache_cap/1024.0/1024.0);
                } else {
                    fprintf(stderr, "%s: host tier pin failed, using pageable memory\n", __func__);
                }
            }
        }
#endif
    }

    uint8_t * host_pool_alloc(size_t bytes) {
        if (host_pool == nullptr || bytes == 0) {
            return nullptr;
        }
        for (size_t i = 0; i < host_blocks.size(); ++i) {
            auto & b = host_blocks[i];
            if (b.free && b.bytes >= bytes) {
                if (b.bytes > bytes) {
                    host_block tail{ b.off + bytes, b.bytes - bytes, true };
                    b.bytes = bytes;
                    host_blocks.insert(host_blocks.begin() + i + 1, tail);
                }
                b.free = false;
                return static_cast<uint8_t *>(host_pool) + b.off;
            }
        }
        size_t off = 0;
        for (const auto & b : host_blocks) {
            off = std::max(off, b.off + b.bytes);
        }
        if (off + bytes > host_cache_cap) {
            return nullptr;
        }
        host_blocks.push_back({ off, bytes, false });
        return static_cast<uint8_t *>(host_pool) + off;
    }

    void host_pool_free(uint8_t * data, size_t bytes) {
        if (data == nullptr) {
            return;
        }
        const size_t off = size_t(data - static_cast<uint8_t *>(host_pool));
        for (size_t i = 0; i < host_blocks.size(); ++i) {
            auto & b = host_blocks[i];
            if (b.off == off && b.bytes == bytes && !b.free) {
                b.free = true;
                // Coalesce with the following block and the previous block.
                while (i + 1 < host_blocks.size() && host_blocks[i + 1].free) {
                    b.bytes += host_blocks[i + 1].bytes;
                    host_blocks.erase(host_blocks.begin() + i + 1);
                }
                if (i > 0 && host_blocks[i - 1].free) {
                    host_blocks[i - 1].bytes += b.bytes;
                    host_blocks.erase(host_blocks.begin() + i);
                }
                return;
            }
        }
    }

#ifdef _WIN32
    ~impl() {
        if (source_handle != INVALID_HANDLE_VALUE) CloseHandle(source_handle);
        if (batch_handle != INVALID_HANDLE_VALUE) CloseHandle(batch_handle);
        if (bounce) VirtualFree(bounce, 0, MEM_RELEASE);
        if (page_pool) VirtualFree(page_pool, 0, MEM_RELEASE);
        if (host_pool) {
            if (host_pool_cuda && cuda_free_host != nullptr) {
                cuda_free_host(host_pool);
            } else if (host_pool_registered && cuda_host_unregister != nullptr) {
                cuda_host_unregister(host_pool);
                VirtualFree(host_pool, 0, MEM_RELEASE);
            } else {
                VirtualUnlock(host_pool, host_cache_cap);
                VirtualFree(host_pool, 0, MEM_RELEASE);
            }
        }
        for (auto & s : slots) {
            if (s.buf) VirtualFree(s.buf, 0, MEM_RELEASE);
            if (s.ev) CloseHandle(s.ev);
        }
    }
#else
    ~impl() {
        if (source_fd >= 0) close(source_fd);
        if (page_pool) munmap(page_pool, page_cap);
        if (host_pool) {
            if (host_pool_cuda && cuda_unregister != nullptr) {
                cuda_unregister(host_pool);
            }
            munmap(host_pool, host_cache_cap);
        }
        if (cudart != nullptr) {
            dlclose(cudart);
        }
    }
#endif

    static uint64_t key(int layer, int role, int expert) {
        return (uint64_t(uint32_t(layer)) << 32) |
               (uint64_t(uint16_t(role)) << 16) |
               uint64_t(uint16_t(expert));
    }

    bool preload_hot() {
        const char * path = std::getenv("LLAMA_MOE_PACK_HOT_FILE");
        if (path == nullptr || *path == '\0') {
            return true;
        }
        host_hot_only = true;
        std::ifstream hot(path);
        if (!hot) {
            fprintf(stderr, "%s: could not open hot expert list %s\n", __func__, path);
            return true;
        }
        size_t n = 0;
        int layer = -1;
        int expert = -1;
        preloading = true;
        while (hot >> layer >> expert) {
            for (int role = 0; role < 3; ++role) {
                const auto it = index.find(key(layer, role, expert));
                if (it == index.end()) {
                    continue;
                }
                hot_keys.insert(key(layer, role, expert));
                const auto & e = entries[it->second];
                std::vector<uint8_t> buf(e.bytes);
                if (!read(layer, role, expert, buf.data(), buf.size())) {
                    preloading = false;
                    return false;
                }
                n++;
            }
        }
        preloading = false;
        fprintf(stderr, "%s: preloaded %zu hot expert tensors, %.2f MiB host tier\n", __func__,
                n, host_cache_used/1024.0/1024.0);
        return true;
    }

    void page_pool_init() {
        const char * v = std::getenv("LLAMA_MOE_PACK_PAGE_MIB");
        if (v == nullptr || *v == '\0') {
            return;
        }
        const long mib = std::atol(v);
        if (mib <= 0) {
            return;
        }
        page_cap = size_t(mib) * 1024 * 1024;
#ifdef _WIN32
        page_pool = VirtualAlloc(nullptr, page_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        page_pool = mmap(nullptr, page_cap, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (page_pool == MAP_FAILED) {
            page_pool = nullptr;
        }
#endif
        if (page_pool == nullptr) {
            fprintf(stderr, "%s: failed to reserve %.2f MiB pageable host tier\n", __func__,
                    page_cap/1024.0/1024.0);
            page_cap = 0;
            return;
        }
        fprintf(stderr, "%s: pageable host tier %.2f MiB\n", __func__, page_cap/1024.0/1024.0);
    }

    bool preload_page() {
        const char * path = std::getenv("LLAMA_MOE_PACK_PAGE_FILE");
        if (path == nullptr || *path == '\0') {
            return true;
        }
        if (page_pool == nullptr) {
            fprintf(stderr, "%s: page expert list supplied without a pageable host tier\n", __func__);
            return true;
        }
        std::ifstream page(path);
        if (!page) {
            fprintf(stderr, "%s: could not open page expert list %s\n", __func__, path);
            return true;
        }
        const char * lazy_env = std::getenv("LLAMA_MOE_PACK_PAGE_LAZY");
        const bool lazy = lazy_env != nullptr && *lazy_env != '\0' && *lazy_env != '0';
        size_t n = 0;
        size_t skipped = 0;
        int layer = -1;
        int expert = -1;
        preloading_page = !lazy;
        while (page >> layer >> expert) {
            for (int role = 0; role < 3; ++role) {
                const uint64_t k = key(layer, role, expert);
                const auto it = index.find(k);
                if (it == index.end()) {
                    continue;
                }
                if (lazy) {
                    page_keys.insert(k);
                    n++;
                    continue;
                }
                const auto & e = entries[it->second];
                const size_t bytes = (size_t(e.bytes) + 63) & ~size_t(63);
                if (page_used + bytes > page_cap) {
                    skipped++;
                    continue;
                }
                uint8_t * dst = static_cast<uint8_t *>(page_pool) + page_used;
                if (!read(layer, role, expert, dst, e.bytes)) {
                    preloading_page = false;
                    fprintf(stderr, "%s: failed to read page expert %d/%d\n", __func__, layer, expert);
                    return false;
                }
                page_cache[k] = dst;
                page_used += bytes;
                n++;
            }
        }
        preloading_page = false;
        if (lazy) {
            fprintf(stderr, "%s: registered %zu pageable expert tensors, lazy\n", __func__, n);
            return true;
        }
        fprintf(stderr, "%s: preloaded %zu pageable expert tensors, %.2f MiB, skipped %zu\n", __func__,
                n, page_used/1024.0/1024.0, skipped);
        return true;
    }

    void host_cache_store(uint64_t k, const void * src, size_t bytes) {
        if (host_cache_cap == 0 || bytes > host_cache_cap) {
            return;
        }
        // the hot tier is pinned: a cold miss must not evict a hot expert
        if (host_hot_only && !preloading && hot_keys.find(k) == hot_keys.end()) {
            return;
        }
        if (host_cache.find(k) != host_cache.end()) {
            return;
        }
        uint8_t * data = host_pool_alloc(bytes);
        while (data == nullptr && !preloading && !host_hot_only && !host_lru.empty()) {
            const uint64_t victim = host_lru.back();
            host_lru.pop_back();
            auto it = host_cache.find(victim);
            if (it != host_cache.end()) {
                host_cache_used -= it->second.bytes;
                host_pool_free(it->second.data, it->second.bytes);
                host_cache.erase(it);
            }
            data = host_pool_alloc(bytes);
        }
        if (data == nullptr) {
            return;
        }
        std::memcpy(data, src, bytes);
        host_lru.push_front(k);
        host_cache.emplace(k, host_entry{ data, bytes, host_lru.begin() });
        host_cache_used += bytes;
    }

    bool load() {
        pack.open(pack_path, std::ios::binary);
        if (!pack) {
            return false;
        }
        pack.read(reinterpret_cast<char *>(&header), sizeof(header));
        if (!pack || std::memcmp(header.magic, "MOEPACK1", 8) != 0) {
            return false;
        }
        if (header.version != 1 || header.header_bytes < sizeof(header)) {
            return false;
        }
        if (header.n_classes > 4096 || header.n_entries > 100000000) {
            return false;
        }
        // a self-contained pack holds the expert bytes, an index pack points into the source GGUF
        if ((header.flags & 1) == 0) {
            source_path = pack_path;
        }
        classes.resize(header.n_classes);
        pack.seekg(std::streamoff(header.class_off));
        pack.read(reinterpret_cast<char *>(classes.data()), std::streamsize(classes.size() * sizeof(pack_class)));
        if (!pack) {
            return false;
        }
        layers.resize(header.n_layers);
        pack.seekg(std::streamoff(header.layer_off));
        pack.read(reinterpret_cast<char *>(layers.data()), std::streamsize(layers.size() * sizeof(pack_layer)));
        if (!pack) {
            return false;
        }
        entries.resize(header.n_entries);
        pack.seekg(std::streamoff(header.entry_off));
        pack.read(reinterpret_cast<char *>(entries.data()), std::streamsize(entries.size() * sizeof(pack_entry)));
        if (!pack) {
            return false;
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto & e = entries[i];
            if (e.cls >= classes.size()) {
                return false;
            }
            const auto & c = classes[e.cls];
            index[key(e.layer, c.role, e.expert)] = i;
        }
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, source_path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            return false;
        }
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, source_path.c_str(), -1, &wpath[0], wlen);
        if (const char * v = getenv("LLAMA_MOE_PACK_UNBUFFERED"); v && *v && *v != '0') {
            buffered = false;
        }
        const DWORD source_flags = buffered ? 0 : FILE_FLAG_NO_BUFFERING;
        source_handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, source_flags, nullptr);
        if (source_handle == INVALID_HANDLE_VALUE) {
            return false;
        }
        bool batch_buffered = false;
        if (const char * v = getenv("LLAMA_MOE_PACK_QD8_BUFFERED"); v && *v && *v != '0') {
            batch_buffered = true;
        }
        const DWORD batch_flags = FILE_FLAG_OVERLAPPED |
            (batch_buffered ? 0 : FILE_FLAG_NO_BUFFERING);
        batch_handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                   OPEN_EXISTING, batch_flags,
                                   nullptr);
        if (batch_handle == INVALID_HANDLE_VALUE) {
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(source_handle, &sz)) {
            return false;
        }
        source_size = uint64_t(sz.QuadPart);
        source.open(source_path, std::ios::binary);
#else
        source_fd = open(source_path.c_str(), O_RDONLY);
        if (source_fd < 0) {
            return false;
        }
        struct stat st {};
        if (fstat(source_fd, &st) != 0) {
            return false;
        }
        source_size = uint64_t(st.st_size);
#endif
        if (source_size < header.source_size) {
            return false;
        }
        if (const char * v = std::getenv("LLAMA_MOE_PACK_HOST_MIB"); v && *v) {
            const long mib = std::atol(v);
            if (mib > 0) {
                host_cache_cap = size_t(mib) * 1024 * 1024;
                host_pool_init();
            }
        }
        valid = true;
        if (!preload_hot()) {
            valid = false;
            return false;
        }
        page_pool_init();
        if (!preload_page()) {
            valid = false;
            return false;
        }
        return true;
    }

    const void * get(int layer, int role, int expert) {
        if (!valid) {
            return nullptr;
        }
        const uint64_t k = key(layer, role, expert);
        if (host_hot_only && host_cache_cap != 0) {
            const auto it = host_cache.find(k);
            if (it != host_cache.end()) {
                host_lru.splice(host_lru.begin(), host_lru, it->second.lru_it);
                return it->second.data;
            }
        }
        const auto p = page_cache.find(k);
        if (p != page_cache.end()) {
            return p->second;
        }
        if (page_pool != nullptr && page_keys.find(k) != page_keys.end()) {
            const auto it = index.find(k);
            if (it != index.end()) {
                const auto & e = entries[it->second];
                const size_t bytes = (size_t(e.bytes) + 63) & ~size_t(63);
                if (page_used + bytes <= page_cap) {
                    uint8_t * dst = static_cast<uint8_t *>(page_pool) + page_used;
                    preloading_page = true;
                    const bool ok = read(layer, role, expert, dst, e.bytes);
                    preloading_page = false;
                    if (ok) {
                        page_cache[k] = dst;
                        page_used += bytes;
                        return dst;
                    }
                }
            }
        }
        return nullptr;
    }

    const void * get_pinned(int layer, int role, int expert) {
        if (!valid || !host_hot_only || host_cache_cap == 0) {
            return nullptr;
        }
        const uint64_t k = key(layer, role, expert);
        const auto it = host_cache.find(k);
        if (it == host_cache.end()) {
            return nullptr;
        }
        host_lru.splice(host_lru.begin(), host_lru, it->second.lru_it);
        return it->second.data;
    }

    bool read(int layer, int role, int expert, void * dst, size_t len) {
        if (!valid || !dst) {
            return false;
        }
        const uint64_t k = key(layer, role, expert);
        const auto it = index.find(k);
        if (it == index.end()) {
            return false;
        }
        const auto & e = entries[it->second];
        if (len < e.bytes) {
            return false;
        }
        if (host_cache_cap != 0) {
            const auto hit = host_cache.find(k);
            if (hit != host_cache.end()) {
                host_lru.splice(host_lru.begin(), host_lru, hit->second.lru_it);
                std::memcpy(dst, hit->second.data, e.bytes);
                return true;
            }
        }
#ifdef _WIN32
        if (buffered && e.file_off + e.bytes <= source_size) {
            LARGE_INTEGER pos{};
            pos.QuadPart = LONGLONG(e.file_off);
            if (!SetFilePointerEx(source_handle, pos, nullptr, FILE_BEGIN)) {
                return false;
            }
            DWORD got = 0;
            if (!ReadFile(source_handle, dst, DWORD(e.bytes), &got, nullptr)) {
                return false;
            }
            if (got != e.bytes) {
                return false;
            }
            if (!preloading_page) {
                host_cache_store(k, dst, e.bytes);
            }
            return true;
        }
        const uint64_t aligned_off = e.file_off & ~uint64_t(4095);
        const size_t delta = size_t(e.file_off - aligned_off);
        size_t read_len = (delta + e.bytes + 4095) & ~size_t(4095);
        if (aligned_off + read_len > source_size) {
            source.clear();
            source.seekg(std::streamoff(e.file_off));
            source.read(static_cast<char *>(dst), std::streamsize(e.bytes));
            if (source.gcount() != std::streamsize(e.bytes)) {
                return false;
            }
            if (!preloading_page) {
                host_cache_store(k, dst, e.bytes);
            }
            return true;
        }
        if (read_len > bounce_cap) {
            if (bounce) VirtualFree(bounce, 0, MEM_RELEASE);
            bounce = VirtualAlloc(nullptr, read_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            bounce_cap = bounce ? read_len : 0;
            if (!bounce) {
                return false;
            }
        }
        LARGE_INTEGER pos{};
        pos.QuadPart = LONGLONG(aligned_off);
        if (!SetFilePointerEx(source_handle, pos, nullptr, FILE_BEGIN)) {
            return false;
        }
        DWORD got = 0;
        if (!ReadFile(source_handle, bounce, DWORD(read_len), &got, nullptr)) {
            return false;
        }
        if (got < delta + e.bytes) {
            return false;
        }
        std::memcpy(dst, static_cast<uint8_t *>(bounce) + delta, e.bytes);
        if (!preloading_page) {
            host_cache_store(k, dst, e.bytes);
        }
        return true;
#else
        size_t done = 0;
        while (done < e.bytes) {
            const ssize_t got = pread(source_fd, static_cast<uint8_t *>(dst) + done,
                                      e.bytes - done, off_t(e.file_off + done));
            if (got <= 0) {
                return false;
            }
            done += size_t(got);
        }
        if (!preloading_page) {
            host_cache_store(k, dst, e.bytes);
        }
        return true;
#endif
    }

    bool read_range(int layer, int role, int first_expert, int count, void * dst, size_t stride) {
        std::vector<int> experts(count);
        for (int i = 0; i < count; i++) {
            experts[i] = first_expert + i;
        }
        return read_many(layer, role, experts.data(), count, dst, stride);
    }

    // Read adjacent items with one overlapped request each. A contiguous pack
    // stores an expert's gate/up/down blobs back to back, so three 0.35 MB reads
    // become one ~1 MB read; the drive delivers noticeably more per request at
    // that size. Returns false whenever anything is unusual, leaving the caller
    // to use the plain per-item path.
    bool read_batch_merged(int layer, const llama_moe_pack::read_item * items, int count) {
#ifdef _WIN32
        static const bool merged_on = [] {
            const char * v = std::getenv("LLAMA_MOE_PACK_MERGED");
            return v == nullptr || *v == '\0' || *v != '0';
        }();
        if (!merged_on || !valid || items == nullptr || count < 2 || slots.empty()) {
            return false;
        }
        struct item_ref {
            int      idx;
            uint64_t off;
            size_t   bytes;
        };
        std::vector<item_ref> refs;
        refs.reserve(count);
        for (int i = 0; i < count; i++) {
            const auto ent = index.find(key(layer, items[i].role, items[i].expert));
            if (ent == index.end()) {
                return false;
            }
            const auto & e = entries[ent->second];
            if (items[i].len < e.bytes) {
                return false;
            }
            refs.push_back({ i, e.file_off, e.bytes });
        }
        std::sort(refs.begin(), refs.end(), [](const item_ref & a, const item_ref & b) {
            return a.off < b.off;
        });

        struct run {
            uint64_t start;
            size_t   len;
            std::vector<size_t> members;
        };
        std::vector<run> runs;
        for (size_t i = 0; i < refs.size(); i++) {
            const uint64_t s = refs[i].off;
            const uint64_t e = refs[i].off + refs[i].bytes;
            if (!runs.empty() && s <= runs.back().start + runs.back().len + 4096) {
                runs.back().len = (size_t) std::max<uint64_t>(runs.back().len, e - runs.back().start);
                runs.back().members.push_back(i);
            } else {
                runs.push_back({ s, (size_t) (e - s), { i } });
            }
        }
        if (runs.size() == refs.size() || runs.size() > slots.size()) {
            return false;   // nothing merged, or too many requests: use the plain path
        }

        struct pend {
            size_t   slot;
            uint64_t aligned;
            size_t   delta;
            size_t   read_len;
        };
        std::vector<pend> pends;
        pends.reserve(runs.size());
        for (size_t r = 0; r < runs.size(); r++) {
            const uint64_t aligned = runs[r].start & ~uint64_t(4095);
            const size_t   delta   = (size_t) (runs[r].start - aligned);
            const size_t   read_len = (delta + runs[r].len + 4095) & ~size_t(4095);
            if (aligned + read_len > source_size) {
                return false;
            }
            auto & s = slots[r];
            if (s.cap < read_len) {
                if (s.buf) VirtualFree(s.buf, 0, MEM_RELEASE);
                s.buf = VirtualAlloc(nullptr, read_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                s.cap = s.buf ? read_len : 0;
                if (!s.buf) {
                    return false;
                }
            }
            if (!s.ev) {
                s.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!s.ev) {
                    return false;
                }
            }
            ResetEvent(s.ev);
            std::memset(&s.ov, 0, sizeof(OVERLAPPED));
            s.ov.hEvent = s.ev;
            s.ov.Offset = DWORD(aligned & 0xFFFFFFFF);
            s.ov.OffsetHigh = DWORD(aligned >> 32);
            DWORD direct = 0;
            if (ReadFile(batch_handle, s.buf, DWORD(read_len), &direct, &s.ov)) {
                // completed inline
            } else if (GetLastError() != ERROR_IO_PENDING) {
                return false;
            }
            pends.push_back({ r, aligned, delta, read_len });
        }

        for (size_t k = 0; k < pends.size(); k++) {
            auto & s = slots[pends[k].slot];
            DWORD got = 0;
            if (!GetOverlappedResult(batch_handle, &s.ov, &got, TRUE)) {
                return false;
            }
            ResetEvent(s.ev);
            if (got < pends[k].delta + runs[pends[k].slot].len) {
                return false;
            }
            for (size_t m : runs[pends[k].slot].members) {
                const item_ref & it = refs[m];
                const size_t off_in_run = (size_t) (it.off - runs[pends[k].slot].start);
                std::memcpy(items[it.idx].dst,
                            static_cast<uint8_t *>(s.buf) + pends[k].delta + off_in_run,
                            it.bytes);
            }
        }
        return true;
#else
        (void) layer; (void) items; (void) count;
        return false;
#endif
    }

    bool read_batch(int layer, const llama_moe_pack::read_item * items, int count) {
#ifdef _WIN32
        if (!valid || items == nullptr || count <= 0) {
            return false;
        }
        if (read_batch_merged(layer, items, count)) {
            return true;
        }
        if (slots.empty()) {
            slots.resize(kBatch);
        }
        for (int base = 0; base < count; base += kBatch) {
            const int n = std::min(kBatch, count - base);
            struct Pending {
                int index;
                int slot;
                size_t delta;
                size_t bytes;
                bool immediate;
                DWORD got;
            };
            std::vector<Pending> pending;
            pending.reserve(n);
            for (int i = 0; i < n; i++) {
                const auto & it = items[base + i];
                const auto ent = index.find(key(layer, it.role, it.expert));
                if (ent == index.end()) {
                    return false;
                }
                const auto & e = entries[ent->second];
                if (it.len < e.bytes) {
                    return false;
                }
                const uint64_t aligned_off = e.file_off & ~uint64_t(4095);
                const size_t delta = size_t(e.file_off - aligned_off);
                const size_t read_len = (delta + e.bytes + 4095) & ~size_t(4095);
                if (aligned_off + read_len > source_size) {
                    if (!read(layer, it.role, it.expert, it.dst, it.len)) {
                        return false;
                    }
                    continue;
                }
                auto & s = slots[i];
                if (s.cap < read_len) {
                    if (s.buf) VirtualFree(s.buf, 0, MEM_RELEASE);
                    s.buf = VirtualAlloc(nullptr, read_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                    s.cap = s.buf ? read_len : 0;
                    if (!s.buf) {
                        return false;
                    }
                }
                if (!s.ev) {
                    s.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                    if (!s.ev) {
                        return false;
                    }
                }
                ResetEvent(s.ev);
                std::memset(&s.ov, 0, sizeof(OVERLAPPED));
                s.ov.hEvent = s.ev;
                s.ov.Offset = DWORD(aligned_off & 0xFFFFFFFF);
                s.ov.OffsetHigh = DWORD(aligned_off >> 32);
                DWORD direct = 0;
                if (ReadFile(batch_handle, s.buf, DWORD(read_len), &direct, &s.ov)) {
                    pending.push_back({base + i, i, delta, e.bytes, true, direct});
                } else if (GetLastError() == ERROR_IO_PENDING) {
                    pending.push_back({base + i, i, delta, e.bytes, false, 0});
                } else {
                    return false;
                }
            }
            for (const auto & p : pending) {
                auto & s = slots[p.slot];
                DWORD got = p.immediate ? p.got : 0;
                if (!p.immediate &&
                    !GetOverlappedResult(batch_handle, &s.ov, &got, TRUE)) {
                    return false;
                }
                if (s.ev) ResetEvent(s.ev);
                if (got < p.delta + p.bytes) {
                    return false;
                }
                std::memcpy(items[p.index].dst, static_cast<uint8_t *>(s.buf) + p.delta, p.bytes);
            }
        }
        return true;
#else
        for (int i = 0; i < count; i++) {
            if (!read(layer, items[i].role, items[i].expert, items[i].dst, items[i].len)) {
                return false;
            }
        }
        return true;
#endif
    }

    bool read_many(int layer, int role, const int * experts, int count, void * dst, size_t stride) {
#ifdef _WIN32
        if (!valid || !dst || !experts || count <= 0) {
            return false;
        }
        if (slots.empty()) {
            slots.resize(kBatch);
        }
        for (int base = 0; base < count; base += kBatch) {
            const int n = std::min(kBatch, count - base);
            struct Pending {
                int index;
                int slot;
                size_t delta;
                size_t bytes;
                bool immediate;
                DWORD got;
            };
            std::vector<Pending> pending;
            pending.reserve(n);
            for (int i = 0; i < n; i++) {
                const int expert = experts[base + i];
                const auto it = index.find(key(layer, role, expert));
                if (it == index.end()) {
                    return false;
                }
                const auto & e = entries[it->second];
                if (stride < e.bytes) {
                    return false;
                }
                const uint64_t aligned_off = e.file_off & ~uint64_t(4095);
                const size_t delta = size_t(e.file_off - aligned_off);
                const size_t read_len = (delta + e.bytes + 4095) & ~size_t(4095);
                if (aligned_off + read_len > source_size) {
                    if (!read(layer, role, expert, static_cast<uint8_t *>(dst) + (base + i)*stride, stride)) {
                        return false;
                    }
                    continue;
                }
                auto & s = slots[i];
                if (s.cap < read_len) {
                    if (s.buf) VirtualFree(s.buf, 0, MEM_RELEASE);
                    s.buf = VirtualAlloc(nullptr, read_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                    s.cap = s.buf ? read_len : 0;
                    if (!s.buf) {
                        return false;
                    }
                }
                if (!s.ev) {
                    s.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                    if (!s.ev) {
                        return false;
                    }
                }
                ResetEvent(s.ev);
                std::memset(&s.ov, 0, sizeof(OVERLAPPED));
                s.ov.hEvent = s.ev;
                s.ov.Offset = DWORD(aligned_off & 0xFFFFFFFF);
                s.ov.OffsetHigh = DWORD(aligned_off >> 32);
                DWORD direct = 0;
                if (ReadFile(batch_handle, s.buf, DWORD(read_len), &direct, &s.ov)) {
                    pending.push_back({base + i, i, delta, e.bytes, true, direct});
                } else if (GetLastError() == ERROR_IO_PENDING) {
                    pending.push_back({base + i, i, delta, e.bytes, false, 0});
                } else {
                    return false;
                }
            }
            for (const auto & p : pending) {
                auto & s = slots[p.slot];
                DWORD got = p.immediate ? p.got : 0;
                if (!p.immediate &&
                    !GetOverlappedResult(batch_handle, &s.ov, &got, TRUE)) {
                    return false;
                }
                if (s.ev) ResetEvent(s.ev);
                if (got < p.delta + p.bytes) {
                    return false;
                }
                std::memcpy(static_cast<uint8_t *>(dst) + p.index*stride,
                            static_cast<uint8_t *>(s.buf) + p.delta, p.bytes);
            }
        }
        return true;
#else
        for (int i = 0; i < count; i++) {
            if (!read(layer, role, experts[i], static_cast<uint8_t *>(dst) + i*stride, stride)) {
                return false;
            }
        }
        return true;
#endif
    }
};

llama_moe_pack::llama_moe_pack(const std::string & pack_path, const std::string & source_path)
    : pimpl(new impl()) {
    pimpl->pack_path = pack_path;
    pimpl->source_path = source_path;
    pimpl->load();
}

llama_moe_pack::~llama_moe_pack() = default;

bool llama_moe_pack::ok() const {
    return pimpl->valid;
}

int llama_moe_pack::n_layer() const {
    return int(pimpl->header.n_layers);
}

int llama_moe_pack::n_expert() const {
    return int(pimpl->header.n_experts);
}

bool llama_moe_pack::has(int layer, int role) const {
    if (!pimpl->valid || layer < 0 || layer >= int(pimpl->layers.size())) {
        return false;
    }
    const auto & l = pimpl->layers[layer];
    const int cls = role == 0 ? l.gate : role == 1 ? l.up : role == 2 ? l.down : -1;
    return cls >= 0;
}

size_t llama_moe_pack::expert_bytes(int layer, int role) const {
    if (!pimpl->valid || layer < 0 || layer >= int(pimpl->layers.size())) {
        return 0;
    }
    const auto & l = pimpl->layers[layer];
    const int cls = role == 0 ? l.gate : role == 1 ? l.up : role == 2 ? l.down : -1;
    return cls >= 0 ? size_t(pimpl->classes[cls].blob_bytes) : 0;
}

int llama_moe_pack::type(int layer, int role, int expert) const {
    if (!pimpl->valid || layer < 0 || layer >= int(pimpl->layers.size())) {
        return -1;
    }
    const auto it = pimpl->index.find(pimpl->key(layer, role, expert));
    if (it == pimpl->index.end()) {
        return -1;
    }
    return pimpl->classes[pimpl->entries[it->second].cls].type;
}

bool llama_moe_pack::read(int layer, int role, int expert, void * dst, size_t len) const {
    return pimpl->read(layer, role, expert, dst, len);
}

const void * llama_moe_pack::get(int layer, int role, int expert) const {
    return pimpl->get(layer, role, expert);
}

const void * llama_moe_pack::get_pinned(int layer, int role, int expert) const {
    return pimpl->get_pinned(layer, role, expert);
}

bool llama_moe_pack::read_range(int layer, int role, int first_expert, int count, void * dst, size_t stride) const {
    return pimpl->read_range(layer, role, first_expert, count, dst, stride);
}

bool llama_moe_pack::read_many(int layer, int role, const int * experts, int count, void * dst, size_t stride) const {
    return pimpl->read_many(layer, role, experts, count, dst, stride);
}

bool llama_moe_pack::read_batch(int layer, const read_item * items, int count) const {
    return pimpl->read_batch(layer, items, count);
}

