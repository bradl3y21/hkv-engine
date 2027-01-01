// HorizonKV tiered KV cache core - C++ port of horizonkv/torch_gqa.py.
// Sinks + hot ring + int8 (or fp16) disk cold archive. Pure cache primitive driven
// with precomputed float K/V rows; no projections, RoPE, or attention.

#include "llama-tiered-cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace {

// fp16 <-> float conversions (IEEE 754 binary16)
uint16_t float_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xff) - 112; // bias 127 -> 15
    uint32_t mant = x & 0x7fffff;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00); // inf/nan
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign); // underflow to zero
        mant |= 0x800000;
        int shift = 14 - exp;
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1) m += 1;
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t m = mant >> 13;
    if ((mant >> 12) & 1) m += 1;
    if (m == 0x10000) {
        exp += 1;
        m = 0x8000;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (m & 0x3ff));
}

float fp16_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp -= 1; }
            x = sign | ((static_cast<uint32_t>(exp) + 112) << 23) | ((mant & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        x = sign | (0xff << 23) | (mant << 13);
    } else {
        x = sign | ((static_cast<uint32_t>(exp) + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

void append_u32(std::vector<uint8_t> & out, uint32_t v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    out.insert(out.end(), p, p + sizeof(v));
}

void append_u64(std::vector<uint8_t> & out, uint64_t v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    out.insert(out.end(), p, p + sizeof(v));
}

template <typename T>
void append_pod_vec(std::vector<uint8_t> & out, const std::vector<T> & v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(v.data());
    out.insert(out.end(), p, p + v.size() * sizeof(T));
}

struct byte_reader {
    const uint8_t * data;
    size_t size;
    size_t pos = 0;

    bool read_raw(void * dst, size_t n) {
        if (n > size - pos) return false;
        if (n > 0) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }

    bool read_u32(uint32_t & v) { return read_raw(&v, sizeof(v)); }
    bool read_u64(uint64_t & v) { return read_raw(&v, sizeof(v)); }

    template <typename T>
    bool read_vec(std::vector<T> & v) {
        const size_t bytes = v.size() * sizeof(T);
        if (bytes > size - pos) return false;
        if (bytes > 0) std::memcpy(v.data(), data + pos, bytes);
        pos += bytes;
        return true;
    }
};

} // namespace

void llama_tiered_quantize(const float * x, uint32_t n_kv, uint32_t head_dim,
                           std::vector<int8_t> & q,
                           std::vector<uint16_t> & mins, std::vector<uint16_t> & scales) {
    const uint32_t per_head = head_dim;
    q.resize(static_cast<size_t>(n_kv) * per_head);
    mins.resize(n_kv);
    scales.resize(n_kv);
    for (uint32_t h = 0; h < n_kv; ++h) {
        const float * row = x + static_cast<size_t>(h) * per_head;
        float lo = row[0], hi = row[0];
        for (uint32_t d = 1; d < per_head; ++d) {
            lo = std::min(lo, row[d]);
            hi = std::max(hi, row[d]);
        }
        float scale = std::max(hi - lo, 1e-6f) / 255.0f;
        mins[h] = float_to_fp16(lo);
        scales[h] = float_to_fp16(scale);
        for (uint32_t d = 0; d < per_head; ++d) {
            int v = static_cast<int>(std::lround((row[d] - lo) / scale - 128.0f));
            v = std::clamp(v, -128, 127);
            q[static_cast<size_t>(h) * per_head + d] = static_cast<int8_t>(v);
        }
    }
}

void llama_tiered_dequantize(const int8_t * q, const uint16_t * mins, const uint16_t * scales,
                             uint32_t n_kv, uint32_t head_dim, float * out) {
    for (uint32_t h = 0; h < n_kv; ++h) {
        float lo = fp16_to_float(mins[h]);
        float scale = fp16_to_float(scales[h]);
        float * row = out + static_cast<size_t>(h) * head_dim;
        const int8_t * qrow = q + static_cast<size_t>(h) * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
            row[d] = (static_cast<float>(qrow[d]) + 128.0f) * scale + lo;
        }
    }
}

llama_tiered_cache::llama_tiered_cache(const llama_tiered_cache_params & params)
    : params_(params) {
    if (params_.n_kv == 0 || params_.head_dim == 0) {
        throw std::invalid_argument("llama_tiered_cache: n_kv and head_dim must be > 0");
    }
    const uint32_t row = params_.n_kv * params_.head_dim;
    sink_k_.assign(static_cast<size_t>(params_.sink) * row, 0.0f);
    sink_v_.assign(static_cast<size_t>(params_.sink) * row, 0.0f);
    hot_k_.assign(static_cast<size_t>(params_.hot_window) * row, 0.0f);
    hot_v_.assign(static_cast<size_t>(params_.hot_window) * row, 0.0f);
    if (params_.use_l4 && !params_.disk_dir.empty()) {
        std::filesystem::create_directories(params_.disk_dir);
        cold_path_ = params_.disk_dir + "/layer_" +
                     std::string(params_.layer_idx < 10 ? "0" : "") +
                     std::to_string(params_.layer_idx) + ".kv";
    }
}

llama_tiered_cache::~llama_tiered_cache() {
    close_cold_file();
}

void llama_tiered_cache::close_cold_file() {
    if (cold_file_) {
        std::fclose(cold_file_);
        cold_file_ = nullptr;
    }
}

void llama_tiered_cache::get_sink_rows(std::vector<float> & k_out, std::vector<float> & v_out) const {
    const size_t n = static_cast<size_t>(sink_n_) * params_.n_kv * params_.head_dim;
    k_out.assign(sink_k_.begin(), sink_k_.begin() + n);
    v_out.assign(sink_v_.begin(), sink_v_.begin() + n);
}

void llama_tiered_cache::get_hot_rows(std::vector<float> & k_out, std::vector<float> & v_out) const {
    const size_t row = static_cast<size_t>(params_.n_kv) * params_.head_dim;
    k_out.resize(static_cast<size_t>(hot_n_) * row);
    v_out.resize(static_cast<size_t>(hot_n_) * row);
    for (uint32_t i = 0; i < hot_n_; ++i) {
        const uint32_t idx = (hot_start_ + i) % params_.hot_window;
        std::memcpy(k_out.data() + (size_t) i * row, hot_k_.data() + (size_t) idx * row, row * sizeof(float));
        std::memcpy(v_out.data() + (size_t) i * row, hot_v_.data() + (size_t) idx * row, row * sizeof(float));
    }
}

bool llama_tiered_cache::decode_cold_records(uint32_t r0, uint32_t r1, std::vector<float> & k_out, std::vector<float> & v_out) const {
    if (r1 > cold_n_ || r0 > r1) return false;
    const size_t n = r1 - r0;
    if (n == 0) {
        k_out.clear();
        v_out.clear();
        return true;
    }
    const uint32_t row = params_.n_kv * params_.head_dim;
    const size_t rsize = record_size();
    k_out.resize(n * row);
    v_out.resize(n * row);
    std::vector<uint16_t> scratch(4 * params_.n_kv);

    if (!cold_ram_.empty()) {
        const uint8_t * base = cold_ram_.data() + static_cast<size_t>(r0) * rsize;
        for (size_t i = 0; i < n; ++i) {
            decode_cold_record_scratch(base + i * rsize, k_out.data() + i * row, v_out.data() + i * row, &scratch);
        }
        return true;
    }

    if (cold_path_.empty()) return false;
    std::FILE * f = std::fopen(cold_path_.c_str(), "rb");
    if (f == nullptr) return false;
    bool ok = std::fseek(f, static_cast<long>(static_cast<size_t>(r0) * rsize), SEEK_SET) == 0;
    std::vector<uint8_t> rec(rsize);
    for (size_t i = 0; ok && i < n; ++i) {
        if (std::fread(rec.data(), 1, rsize, f) != rsize) {
            ok = false;
            break;
        }
        decode_cold_record_scratch(rec.data(), k_out.data() + i * row, v_out.data() + i * row, &scratch);
    }
    std::fclose(f);
    return ok;
}

uint32_t llama_tiered_cache::cold_half_bytes() const {
    if (params_.cold_fp16) {
        return params_.n_kv * params_.head_dim * sizeof(uint16_t);
    }
    return params_.n_kv * params_.head_dim + 4 * params_.n_kv;
}

uint32_t llama_tiered_cache::record_size() const {
    return 2 * cold_half_bytes();
}

size_t llama_tiered_cache::resident_bytes() const {
    const size_t row = static_cast<size_t>(params_.n_kv) * params_.head_dim * sizeof(float);
    return (static_cast<size_t>(params_.sink) + params_.hot_window) * 2 * row;
}

void llama_tiered_cache::append(const float * k, const float * v) {
    const size_t row = static_cast<size_t>(params_.n_kv) * params_.head_dim;
    const uint32_t pos = next_pos_;
    if (pos < params_.sink) {
        std::memcpy(&sink_k_[static_cast<size_t>(pos) * row], k, row * sizeof(float));
        std::memcpy(&sink_v_[static_cast<size_t>(pos) * row], v, row * sizeof(float));
        ++sink_n_;
    } else if (hot_n_ < params_.hot_window) {
        std::memcpy(&hot_k_[static_cast<size_t>(hot_n_) * row], k, row * sizeof(float));
        std::memcpy(&hot_v_[static_cast<size_t>(hot_n_) * row], v, row * sizeof(float));
        ++hot_n_;
    } else {
        spill_cold(&hot_k_[static_cast<size_t>(hot_start_) * row],
                   &hot_v_[static_cast<size_t>(hot_start_) * row]);
        std::memcpy(&hot_k_[static_cast<size_t>(hot_start_) * row], k, row * sizeof(float));
        std::memcpy(&hot_v_[static_cast<size_t>(hot_start_) * row], v, row * sizeof(float));
        hot_start_ = (hot_start_ + 1) % params_.hot_window;
    }
    ++next_pos_;
}

namespace {

// Raw-pointer variant of llama_tiered_quantize writing into caller-provided stack buffers.
void quantize_raw_into(const float * x, uint32_t n_kv, uint32_t head_dim,
                       int8_t * q, uint16_t * mins, uint16_t * scales) {
    const uint32_t per_head = head_dim;
    for (uint32_t h = 0; h < n_kv; ++h) {
        const float * row = x + static_cast<size_t>(h) * per_head;
        float lo = row[0], hi = row[0];
        for (uint32_t d = 1; d < per_head; ++d) {
            lo = std::min(lo, row[d]);
            hi = std::max(hi, row[d]);
        }
        float scale = std::max(hi - lo, 1e-6f) / 255.0f;
        mins[h] = float_to_fp16(lo);
        scales[h] = float_to_fp16(scale);
        for (uint32_t d = 0; d < per_head; ++d) {
            int v = static_cast<int>(std::lround((row[d] - lo) / scale - 128.0f));
            v = std::clamp(v, -128, 127);
            q[static_cast<size_t>(h) * per_head + d] = static_cast<int8_t>(v);
        }
    }
}

} // namespace

void llama_tiered_cache::spill_cold(const float * k_tok, const float * v_tok) {
    if (cold_path_.empty()) return;

    const uint32_t rsize = record_size();
    // Fixed stack scratch (up to 2 rows of 8192 f32 elements each for int8/fp16 metadata+data)
    uint8_t rec[65536];
    if (rsize > sizeof(rec)) {
        throw std::runtime_error("llama_tiered_cache: record_size exceeds stack scratch buffer");
    }

    if (params_.cold_fp16) {
        const size_t half = static_cast<size_t>(params_.n_kv) * params_.head_dim;
        uint16_t * dst = reinterpret_cast<uint16_t *>(rec);
        for (size_t i = 0; i < half; ++i) dst[i] = float_to_fp16(k_tok[i]);
        dst += half;
        for (size_t i = 0; i < half; ++i) dst[i] = float_to_fp16(v_tok[i]);
    } else {
        const size_t half = static_cast<size_t>(params_.n_kv) * params_.head_dim;
        uint8_t * p = rec;
        auto * kq = reinterpret_cast<int8_t *>(p); p += half;
        auto * km = reinterpret_cast<uint16_t *>(p); p += sizeof(uint16_t) * params_.n_kv;
        auto * ks = reinterpret_cast<uint16_t *>(p); p += sizeof(uint16_t) * params_.n_kv;
        auto * vq = reinterpret_cast<int8_t *>(p); p += half;
        auto * vm = reinterpret_cast<uint16_t *>(p); p += sizeof(uint16_t) * params_.n_kv;
        auto * vs = reinterpret_cast<uint16_t *>(p); p += sizeof(uint16_t) * params_.n_kv;
        quantize_raw_into(k_tok, params_.n_kv, params_.head_dim, kq, km, ks);
        quantize_raw_into(v_tok, params_.n_kv, params_.head_dim, vq, vm, vs);
    }

    if (cold_file_ == nullptr) {
        cold_file_ = std::fopen(cold_path_.c_str(), "ab");
    }
    if (cold_file_ == nullptr) return;
    const size_t written = std::fwrite(rec, 1, rsize, cold_file_);
    if (written != rsize) {
        close_cold_file();
        return;
    }
    if ((cold_n_ & 1023u) == 1023u) {
        std::fflush(cold_file_);
    }

    if (cold_ram_.capacity() - cold_ram_.size() < rsize) {
        const size_t cur_cap = cold_ram_.capacity();
        const size_t new_cap = (cur_cap < cold_reserve_step) ? cold_reserve_step : (cur_cap + cold_reserve_step);
        cold_ram_.reserve(new_cap);
    }
    const size_t old_sz = cold_ram_.size();
    cold_ram_.resize(old_sz + rsize);
    std::memcpy(cold_ram_.data() + old_sz, rec, rsize);
    ++cold_n_;
}

void llama_tiered_cache::decode_cold_record_scratch(const uint8_t * rec, float * k_dst, float * v_dst, std::vector<uint16_t> * scratch4) const {
    const uint32_t n_kv = params_.n_kv;
    const uint32_t head_dim = params_.head_dim;
    const uint32_t row = n_kv * head_dim;
    const uint32_t half = cold_half_bytes();

    if (params_.cold_fp16) {
        for (uint32_t i = 0; i < row; ++i) {
            uint16_t h;
            std::memcpy(&h, rec + i * sizeof(uint16_t), sizeof(h));
            k_dst[i] = fp16_to_float(h);
            std::memcpy(&h, rec + half + i * sizeof(uint16_t), sizeof(h));
            v_dst[i] = fp16_to_float(h);
        }
        return;
    }

    const uint8_t * kp = rec;
    const uint8_t * kmin_p = rec + row;
    const uint8_t * kscale_p = kmin_p + n_kv * sizeof(uint16_t);
    const uint8_t * vp = rec + half;
    const uint8_t * vmin_p = vp + row;
    const uint8_t * vscale_p = vmin_p + n_kv * sizeof(uint16_t);

    std::vector<uint16_t> local_buf;
    uint16_t * base = nullptr;
    if (scratch4) {
        scratch4->resize(4 * n_kv);
        base = scratch4->data();
    } else {
        local_buf.resize(4 * n_kv);
        base = local_buf.data();
    }
    uint16_t * km = base, * ks = base + n_kv, * vm = base + 2*n_kv, * vs = base + 3*n_kv;
    std::memcpy(km, kmin_p, n_kv * sizeof(uint16_t));
    std::memcpy(ks, kscale_p, n_kv * sizeof(uint16_t));
    std::memcpy(vm, vmin_p, n_kv * sizeof(uint16_t));
    std::memcpy(vs, vscale_p, n_kv * sizeof(uint16_t));
    llama_tiered_dequantize(reinterpret_cast<const int8_t *>(kp), km, ks, n_kv, head_dim, k_dst);
    llama_tiered_dequantize(reinterpret_cast<const int8_t *>(vp), vm, vs, n_kv, head_dim, v_dst);
}

void llama_tiered_cache::decode_one_cold_record(const uint8_t * rec, float * k_dst, float * v_dst) const {
    decode_cold_record_scratch(rec, k_dst, v_dst, nullptr);
}

bool llama_tiered_cache::decode_cold_bytes(const uint8_t * data, size_t size, std::vector<float> & k_out, std::vector<float> & v_out) const {
    const size_t rsize = record_size();
    if (rsize == 0 || size % rsize != 0) return false;
    const size_t n_rec = size / rsize;
    const size_t row = static_cast<size_t>(params_.n_kv) * params_.head_dim;
    k_out.resize(n_rec * row);
    v_out.resize(n_rec * row);
    std::vector<uint16_t> scratch(4 * params_.n_kv);
    for (size_t r = 0; r < n_rec; ++r) {
        decode_cold_record_scratch(data + r * rsize, k_out.data() + r * row, v_out.data() + r * row, &scratch);
    }
    return true;
}

bool llama_tiered_cache::load_cold(std::vector<float> & k_out, std::vector<float> & v_out) const {
    if (cold_path_.empty() || cold_n_ == 0) return true;
    // Flush any pending buffered writes before opening a separate reader.
    if (cold_file_) std::fflush(cold_file_);
    std::FILE * f = std::fopen(cold_path_.c_str(), "rb");
    if (f == nullptr) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0 || static_cast<uint32_t>(sz) % record_size() != 0) {
        std::fclose(f);
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!buf.empty() && std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    return decode_cold_bytes(buf.data(), buf.size(), k_out, v_out);
}

bool llama_tiered_cache::gather(std::vector<float> & k_out, std::vector<float> & v_out,
                                std::vector<uint32_t> & positions_out) const {
    const size_t row = static_cast<size_t>(params_.n_kv) * params_.head_dim;
    k_out.clear();
    v_out.clear();
    positions_out.clear();
    if (sink_n_ > 0) {
        k_out.insert(k_out.end(), sink_k_.begin(),
                     sink_k_.begin() + static_cast<ptrdiff_t>(sink_n_) * static_cast<ptrdiff_t>(row));
        v_out.insert(v_out.end(), sink_v_.begin(),
                     sink_v_.begin() + static_cast<ptrdiff_t>(sink_n_) * static_cast<ptrdiff_t>(row));
        for (uint32_t p = 0; p < sink_n_; ++p) positions_out.push_back(p);
    }
    if (cold_n_ > 0) {
        std::vector<float> ck, cv;
        bool ok;
        if (!cold_ram_.empty()) {
            ok = decode_cold_bytes(cold_ram_.data(), cold_ram_.size(), ck, cv);
        } else {
            ok = load_cold(ck, cv);
        }
        if (!ok) return false;
        k_out.insert(k_out.end(), ck.begin(), ck.end());
        v_out.insert(v_out.end(), cv.begin(), cv.end());
        for (uint32_t i = 0; i < ck.size() / row; ++i) {
            positions_out.push_back(params_.sink + i);
        }
    }
    if (hot_n_ > 0) {
        for (uint32_t i = 0; i < hot_n_; ++i) {
            const uint32_t idx = (hot_start_ + i) % params_.hot_window;
            k_out.insert(k_out.end(),
                         hot_k_.begin() + static_cast<ptrdiff_t>(idx) * static_cast<ptrdiff_t>(row),
                         hot_k_.begin() + static_cast<ptrdiff_t>(idx + 1) * static_cast<ptrdiff_t>(row));
            v_out.insert(v_out.end(),
                         hot_v_.begin() + static_cast<ptrdiff_t>(idx) * static_cast<ptrdiff_t>(row),
                         hot_v_.begin() + static_cast<ptrdiff_t>(idx + 1) * static_cast<ptrdiff_t>(row));
        }
        for (uint32_t p = next_pos_ - hot_n_; p < next_pos_; ++p) positions_out.push_back(p);
    }
    return true;
}

bool llama_tiered_cache::truncate(uint32_t n_keep) {
    if (n_keep >= next_pos_) return true;

    const size_t row = static_cast<size_t>(params_.n_kv) * params_.head_dim;
    const uint32_t old_hot_start = hot_start_;
    const uint32_t old_hot_n = hot_n_;
    const uint32_t old_next_pos = next_pos_;
    const uint32_t old_sink_n = sink_n_;
    const uint32_t old_cold_n = cold_n_;

    std::vector<uint8_t> old_cold_ram;
    old_cold_ram.swap(cold_ram_);

    const uint32_t sink_new = std::min(sink_n_, n_keep);
    const uint32_t non_sink_keep = n_keep > params_.sink ? n_keep - params_.sink : 0;
    const uint32_t hot_n_new = std::min(params_.hot_window, non_sink_keep);
    const uint32_t cold_n_new = std::min(old_cold_n, non_sink_keep - hot_n_new);
    const uint32_t hot_pos_begin = n_keep - hot_n_new;

    std::vector<float> new_hot_k(hot_k_.size(), 0.0f);
    std::vector<float> new_hot_v(hot_v_.size(), 0.0f);
    const uint32_t old_cold_pos_end = params_.sink + old_cold_n;
    const size_t rsize = record_size();

    std::vector<uint16_t> trunc_scratch;
    for (uint32_t i = 0; i < hot_n_new; ++i) {
        const uint32_t pos = hot_pos_begin + i;
        float * kd = new_hot_k.data() + static_cast<size_t>(i) * row;
        float * vd = new_hot_v.data() + static_cast<size_t>(i) * row;
        if (pos >= params_.sink && pos < old_cold_pos_end) {
            const size_t rec_idx = pos - params_.sink;
            decode_cold_record_scratch(old_cold_ram.data() + rec_idx * rsize, kd, vd, &trunc_scratch);
        } else if (pos >= old_next_pos - old_hot_n && pos < old_next_pos) {
            const uint32_t off = pos - (old_next_pos - old_hot_n);
            const uint32_t idx = (old_hot_start + off) % params_.hot_window;
            std::memcpy(kd, hot_k_.data() + static_cast<size_t>(idx) * row, row * sizeof(float));
            std::memcpy(vd, hot_v_.data() + static_cast<size_t>(idx) * row, row * sizeof(float));
        } else if (pos < old_sink_n) {
            std::memcpy(kd, sink_k_.data() + static_cast<size_t>(pos) * row, row * sizeof(float));
            std::memcpy(vd, sink_v_.data() + static_cast<size_t>(pos) * row, row * sizeof(float));
        }
    }

    old_cold_ram.resize(static_cast<size_t>(cold_n_new) * rsize);
    cold_ram_ = std::move(old_cold_ram);
    hot_k_ = std::move(new_hot_k);
    hot_v_ = std::move(new_hot_v);
    hot_start_ = 0;
    hot_n_ = hot_n_new;
    sink_n_ = sink_new;
    cold_n_ = cold_n_new;
    next_pos_ = n_keep;

    // Only touch disk if cold record count changed; surviving cold records are already on disk.
    const bool cold_count_changed = (cold_n_new != old_cold_n);
    if (cold_count_changed) {
        close_cold_file();
    }
    if (!cold_path_.empty() && cold_count_changed) {
        if (cold_ram_.empty()) {
            std::error_code ec;
            std::filesystem::remove(cold_path_, ec);
        } else {
            std::FILE * f = std::fopen(cold_path_.c_str(), "wb");
            if (f == nullptr) return false;
            const size_t w = std::fwrite(cold_ram_.data(), 1, cold_ram_.size(), f);
            std::fclose(f);
            if (w != cold_ram_.size()) return false;
        }
    }
    return true;
}

bool llama_tiered_cache::save_state(std::vector<uint8_t> & out) const {
    if (cold_file_) std::fflush(cold_file_);
    out.clear();
    append_u32(out, 0x484b5631u); // "HKV1"
    append_u32(out, params_.n_kv);
    append_u32(out, params_.head_dim);
    append_u32(out, params_.hot_window);
    append_u32(out, params_.sink);
    append_u32(out, params_.cold_fp16 ? 1u : 0u);

    append_u32(out, sink_n_);
    append_u32(out, hot_n_);
    append_u32(out, hot_start_);
    append_u32(out, next_pos_);
    append_u32(out, cold_n_);

    append_u64(out, static_cast<uint64_t>(cold_ram_.size()));
    out.insert(out.end(), cold_ram_.begin(), cold_ram_.end());

    append_pod_vec(out, sink_k_);
    append_pod_vec(out, sink_v_);
    append_pod_vec(out, hot_k_);
    append_pod_vec(out, hot_v_);
    return true;
}

bool llama_tiered_cache::load_state(const std::vector<uint8_t> & data) {
    byte_reader r{ data.data(), data.size(), 0 };
    uint32_t magic, n_kv, head_dim, hot_window, sink, cold_fp16;
    if (!r.read_u32(magic) || magic != 0x484b5631u) return false;
    if (!r.read_u32(n_kv) || n_kv != params_.n_kv) return false;
    if (!r.read_u32(head_dim) || head_dim != params_.head_dim) return false;
    if (!r.read_u32(hot_window) || hot_window != params_.hot_window) return false;
    if (!r.read_u32(sink) || sink != params_.sink) return false;
    if (!r.read_u32(cold_fp16) || (cold_fp16 != 0) != params_.cold_fp16) return false;

    uint32_t sink_n = 0, hot_n = 0, hot_start = 0, next_pos = 0, cold_n = 0;
    if (!r.read_u32(sink_n) || !r.read_u32(hot_n) || !r.read_u32(hot_start) || !r.read_u32(next_pos) || !r.read_u32(cold_n)) return false;
    if (sink_n > params_.sink || hot_n > params_.hot_window || cold_n * record_size() > SIZE_MAX) return false;

    uint64_t cold_bytes = 0;
    if (!r.read_u64(cold_bytes) || cold_bytes != static_cast<uint64_t>(cold_n) * record_size()) return false;
    if (cold_bytes > data.size() - r.pos) return false;

    std::vector<uint8_t> cold_ram;
    if (cold_bytes > 0) {
        cold_ram.assign(data.data() + r.pos, data.data() + r.pos + static_cast<size_t>(cold_bytes));
    }
    r.pos += static_cast<size_t>(cold_bytes);

    std::vector<float> sk(params_.sink * params_.n_kv * params_.head_dim);
    std::vector<float> sv(sk.size());
    std::vector<float> hk(params_.hot_window * params_.n_kv * params_.head_dim);
    std::vector<float> hv(hk.size());
    if (!r.read_vec(sk) || !r.read_vec(sv) || !r.read_vec(hk) || !r.read_vec(hv)) return false;

    sink_k_ = std::move(sk);
    sink_v_ = std::move(sv);
    hot_k_ = std::move(hk);
    hot_v_ = std::move(hv);
    close_cold_file();
    cold_ram_ = std::move(cold_ram);
    sink_n_ = sink_n;
    hot_n_ = hot_n;
    hot_start_ = hot_n > 0 ? hot_start % params_.hot_window : 0;
    next_pos_ = next_pos;
    cold_n_ = cold_n;

    if (!cold_path_.empty()) {
        if (cold_ram_.empty()) {
            std::error_code ec;
            std::filesystem::remove(cold_path_, ec);
        } else {
            std::FILE * f = std::fopen(cold_path_.c_str(), "wb");
            if (f == nullptr) return false;
            const size_t w = std::fwrite(cold_ram_.data(), 1, cold_ram_.size(), f);
            std::fclose(f);
            if (w != cold_ram_.size()) return false;
        }
    }
    return true;
}

void llama_tiered_cache::clear() {
    close_cold_file();
    std::fill(sink_k_.begin(), sink_k_.end(), 0.0f);
    std::fill(sink_v_.begin(), sink_v_.end(), 0.0f);
    std::fill(hot_k_.begin(), hot_k_.end(), 0.0f);
    std::fill(hot_v_.begin(), hot_v_.end(), 0.0f);
    hot_start_ = hot_n_ = sink_n_ = next_pos_ = cold_n_ = 0;
    cold_ram_.clear();
    if (!cold_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(cold_path_, ec);
    }
}
