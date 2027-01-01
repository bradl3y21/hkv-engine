#pragma once

// HorizonKV tiered KV cache core (C++ port of horizonkv/torch_gqa.py).
//
// Three tiers, mirroring the Python design:
//   - attention sinks: the first `sink` positions, pinned in RAM, never evicted
//   - hot ring: a fixed-size ring buffer resident in RAM (O(1) VRAM/RAM)
//   - cold archive: evicted tokens stored on disk as per-head int8 records
//     with per-head fp16 (min, scale) pairs, or raw fp16 when cold_fp16 is set.
//     Positions are implicit: cold tokens occupy [sink, next_pos - hot_n).
//
// This is a pure cache primitive: the caller drives it with precomputed
// float K/V rows. It does not do projections, RoPE, or attention.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct llama_tiered_cache_params {
    uint32_t n_kv = 2;        // KV heads
    uint32_t head_dim = 128;  // per-head dimension
    uint32_t hot_window = 512; // ring buffer capacity (tokens)
    uint32_t sink = 4;         // pinned attention-sink tokens
    std::string disk_dir;      // empty -> cold archive disabled (RAM only)
    bool use_l4 = true;        // enable the disk cold archive
    int layer_idx = 0;
    bool cold_fp16 = false;    // store cold records as raw fp16 instead of int8
};

class llama_tiered_cache {
public:
    explicit llama_tiered_cache(const llama_tiered_cache_params & params);
    ~llama_tiered_cache();

    // Append one token's K and V rows, each of size n_kv * head_dim floats.
    void append(const float * k, const float * v);

    // All resident K/V in position order: sinks, cold (dequantized), hot.
    // Returns false if the cold archive could not be read.
    bool gather(std::vector<float> & k_out, std::vector<float> & v_out,
                std::vector<uint32_t> & positions_out) const;

    uint32_t size() const { return next_pos_; }
    uint32_t offset() const { return next_pos_; }
    bool empty() const { return next_pos_ == 0; }
    uint32_t sink_n() const { return sink_n_; }
    uint32_t hot_n() const { return hot_n_; }
    uint32_t cold_n() const { return cold_n_; }
    uint32_t next_pos() const { return next_pos_; }

    // Resident RAM footprint of sinks + hot ring, in bytes (float32).
    size_t resident_bytes() const;

    // Drop all state; also removes the cold archive file if present.
    void clear();

    // Keep only positions [0, n_keep). Surviving cold records stay bit-identical.
    bool truncate(uint32_t n_keep);

    // Serialize full cache state (params check, sinks, ring, cold records) to bytes.
    bool save_state(std::vector<uint8_t> & out) const;
    bool load_state(const std::vector<uint8_t> & data);

    const llama_tiered_cache_params & params() const { return params_; }

    // Record size in bytes for one token (K half + V half).
    uint32_t record_size() const;

    // Size of one half (K or V) in a record, in bytes.
    uint32_t half_size() const { return cold_half_bytes(); }

    // Direct row accessors for incremental GPU sync.
    void get_sink_rows(std::vector<float> & k_out, std::vector<float> & v_out) const;
    void get_hot_rows(std::vector<float> & k_out, std::vector<float> & v_out) const;
    bool decode_cold_records(uint32_t r0, uint32_t r1, std::vector<float> & k_out, std::vector<float> & v_out) const;
    uint32_t cold_pos_begin() const { return params_.sink; }

private:
    void close_cold_file();
    void spill_cold(const float * k_tok, const float * v_tok);
    bool load_cold(std::vector<float> & k_out, std::vector<float> & v_out) const;
    bool decode_cold_bytes(const uint8_t * data, size_t size, std::vector<float> & k_out, std::vector<float> & v_out) const;
    void decode_one_cold_record(const uint8_t * rec, float * k_dst, float * v_dst) const;
    void decode_cold_record_scratch(const uint8_t * rec, float * k_dst, float * v_dst, std::vector<uint16_t> * scratch4) const;
    uint32_t cold_half_bytes() const;

    llama_tiered_cache_params params_;
    std::string cold_path_;

    // sinks: [sink, n_kv*head_dim]
    std::vector<float> sink_k_, sink_v_;
    // hot ring: [hot_window, n_kv*head_dim]
    std::vector<float> hot_k_, hot_v_;

    // RAM mirror of cold records in exact on-disk record format (keeps cold_n_ records)
    std::vector<uint8_t> cold_ram_;

    // Reserved cold RAM mirror growth step (bytes) to amortize large-vector reallocations
    static constexpr size_t cold_reserve_step = 16u * 1024u * 1024u;

    uint32_t hot_start_ = 0;
    uint32_t hot_n_ = 0;
    uint32_t sink_n_ = 0;
    uint32_t next_pos_ = 0;
    uint32_t cold_n_ = 0;
    std::FILE * cold_file_ = nullptr;
};

// Per-head int8 quantization helpers (shared with the Python backend).
void llama_tiered_quantize(const float * x, uint32_t n_kv, uint32_t head_dim,
                           std::vector<int8_t> & q,
                           std::vector<uint16_t> & mins, std::vector<uint16_t> & scales);
void llama_tiered_dequantize(const int8_t * q, const uint16_t * mins, const uint16_t * scales,
                             uint32_t n_kv, uint32_t head_dim, float * out);
