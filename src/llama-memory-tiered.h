#pragma once

#include "llama-kv-cache.h"
#include "llama-tiered-cache.h"

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class llama_memory_tiered;

// Tiered KV memory for non-SWA (full-attention) layers, paired with a stock
// llama_kv_cache for SWA layers. Attention over non-SWA layers reads from a
// contiguous staging tensor rebuilt from sinks + cold + hot each ubatch.
class llama_memory_tiered : public llama_memory_i {
public:
    llama_memory_tiered(
            const llama_model & model,
        const llama_memory_params & params,
          const llama_cparams & cparams,
        const layer_filter_cb & filter);

    ~llama_memory_tiered() override;

    llama_memory_context_ptr init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override;
    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override { return false; }

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t get_n_stage() const { return n_stage; }
    uint32_t get_n_ctx_limit() const { return n_ctx_limit; }
    bool is_l2_mode() const { return hkv_l2_tokens > 0; }
    uint32_t get_n_cached() const;
    uint32_t l2_sink_cap_safe() const { return hkv_sink; }

    const llama_kv_cache * get_swa_cache() const { return kv_swa.get(); }

    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv) const;
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    void prepare_tiered_inputs(
            ggml_tensor * self_k_idxs,
            ggml_tensor * self_v_idxs,
            const llm_attn_mask & attn_mask,
            const llama_ubatch * ubatch,
            uint32_t n_prev,
            uint32_t n_kv) const;

    void post_ubatch_append(llama_context * lctx, const llama_ubatch & ubatch, uint32_t n_prev) const;
    void warm_l2_for_turn_now() const;
    void set_l2_turn_q_now(const std::map<uint32_t, std::vector<float>> & q_by_il);
    void slow_refresh_l2_bounded_now() const;

private:
    struct tier_layer {
        uint32_t il;
        ggml_tensor * k_stage;
        ggml_tensor * v_stage;
        std::unique_ptr<llama_tiered_cache> cache;

        // Incremental position-indexed staging sync bookkeeping
        mutable uint32_t synced_sinks_n = 0;
        mutable uint32_t synced_cold_n = 0;
        mutable std::vector<uint8_t> row_hot_valid;

        // L2 bounded working set per-layer upload state and cold block mean cache
        mutable std::vector<int32_t> l2_gpu_slot_block;
        mutable std::vector<int32_t> res_gpu_block;
        mutable std::vector<float> block_mean_k;
        mutable std::vector<float> block_mean_v;
        mutable uint32_t cached_mean_blocks = 0;
    };

    const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_ctx_limit;
    const uint32_t n_ubatch;
    const uint32_t hkv_sink;
    const uint32_t hkv_hot_window;
    const uint32_t hkv_l2_tokens;
    const bool hkv_layer_max_agg;
    const bool hkv_l2_slow_loop;
    const int32_t hkv_l2_slow_loop_interval;
    const uint32_t hkv_residual_tokens;
    const uint32_t l2_hot_base;
    const uint32_t l2_hot_slots;
    const uint32_t l2_base;
    const uint32_t n_l2_blocks;
    const uint32_t res_base;
    const uint32_t n_stage;
    const bool hkv_cold_fp16;
    const bool causal_attn;
    const std::string hkv_dir;

    const ggml_type type_k_stage;
    const ggml_type type_v_stage;

    std::unique_ptr<llama_kv_cache> kv_swa;
    llama_memory_bufs ctxs_bufs;

    std::vector<tier_layer> layers;
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    std::vector<uint8_t> pack_rows(ggml_type type, const std::vector<float> & src, uint32_t n_rows, uint32_t n_embd_gqa) const;
    void unpack_rows(ggml_type type, const std::vector<uint8_t> & src, uint32_t n_rows, uint32_t n_embd_gqa, std::vector<float> & out) const;
    void invalidate_staging_tracking();
    void rewind_staging_tracking(uint32_t keep_pos);
    void reset_l2_tracking();

    // L2 bounded working-set staging path (only used when hkv_l2_tokens > 0)
    static constexpr uint32_t L2_BLOCK = 16;
    mutable std::vector<int32_t> l2_slot_block;
    mutable std::vector<int32_t> res_slot_block;
    mutable std::vector<llama_pos> hot_slot_pos;
    mutable std::vector<uint32_t> last_l2_ub_rows_sorted;
    mutable uint64_t l2_step_counter = 0;
    mutable bool l2_initialized = false;
    mutable bool l2_force_warm_once = false;
    mutable bool l2_turn_frozen = false;
    mutable std::vector<std::vector<float>> l2_real_q;
    mutable bool l2_real_q_valid = false;
    mutable bool l2_bounded_swaps_active = false;
    mutable size_t l2_slow_explore_cursor = 0;
    void prepare_l2_inputs(ggml_tensor * self_k_idxs, ggml_tensor * self_v_idxs, const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, uint32_t n_prev) const;

    // Pipelined async D2H readback ring so post_ubatch never blocks on the GPU
    struct ReadSlot {
        bool in_use = false;
        std::vector<llama_pos> positions;
        std::vector<uint32_t> rows;
        std::vector<std::vector<uint8_t>> kbuf;
        std::vector<std::vector<uint8_t>> vbuf;
        std::map<ggml_backend_t, ggml_backend_event_t> events;
        std::vector<float> kf;
        std::vector<float> vf;
    };

    mutable std::vector<std::unique_ptr<ReadSlot>> read_slots_;
    mutable std::deque<ReadSlot *> inflight_;
    mutable uint32_t highest_row_seen_ = 0;

    void drain_front_slot() const;
    void drain_pending_to_cache(size_t leave_inflight) const;
    void filter_drain_before_rm(uint32_t keep_pos) const;
};

class llama_memory_tiered_context : public llama_memory_context_i {
public:
    // status-only context (error or NO_UPDATE)
    explicit llama_memory_tiered_context(llama_memory_status status);

    llama_memory_tiered_context(
            llama_memory_tiered * kv,
            std::unique_ptr<llama_memory_context_i> ctx_swa,
            bool full);

    bool next() override;
    bool apply() override;
    void refresh() override;
    void post_ubatch(llama_context * lctx) override;
    void warm_l2_for_turn(llama_context * lctx) override;
    void set_l2_turn_q(const std::map<uint32_t, std::vector<float>> & q_by_il) override;
    void slow_refresh_l2_bounded(llama_context * lctx) override;

    llama_memory_status get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override;

    uint32_t get_n_kv() const { return n_kv; }
    const llama_kv_cache_context * get_swa_ctx() const;

    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv) const;
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;
    const llama_memory_tiered * get_tiered() const { return kv; }

    void set_inputs_tiered(ggml_tensor * self_k_idxs, ggml_tensor * self_v_idxs, const llm_attn_mask & attn_mask, const llama_ubatch * ubatch) const;

private:
    void update_n_kv();

    llama_memory_status status;
    llama_memory_tiered * kv = nullptr;
    std::unique_ptr<llama_memory_context_i> ctx_swa_owned;
    llama_kv_cache_context * ctx_swa = nullptr;
    const bool full = false;

    uint32_t n_kv = 256;
    uint32_t n_prev_cur = 0;
};
