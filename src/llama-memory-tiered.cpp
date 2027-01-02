#include "llama-memory-tiered.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

llama_memory_tiered::llama_memory_tiered(
        const llama_model & model,
    const llama_memory_params & params,
      const llama_cparams & cparams,
    const layer_filter_cb & filter) :
    model(model),
    hparams(model.hparams),
    n_ctx_limit(cparams.n_ctx_seq),
    n_ubatch(cparams.n_ubatch),
    hkv_sink(cparams.hkv_sink),
    hkv_hot_window(std::max<uint32_t>(1, cparams.hkv_hot_window)),
    hkv_l2_tokens(cparams.hkv_l2_tokens),
    hkv_layer_max_agg(cparams.hkv_layer_max_agg),
    hkv_l2_slow_loop(cparams.hkv_l2_slow_loop),
    hkv_l2_slow_loop_interval(cparams.hkv_l2_slow_loop_interval),
    hkv_residual_tokens(cparams.hkv_residual_tokens),
    l2_hot_base(cparams.hkv_sink),
    l2_hot_slots(std::max<uint32_t>(cparams.hkv_hot_window, cparams.n_ubatch)),
    l2_base(l2_hot_base + l2_hot_slots),
    n_l2_blocks(cparams.hkv_l2_tokens / L2_BLOCK),
    res_base(l2_base + n_l2_blocks * L2_BLOCK),
    n_stage(cparams.hkv_l2_tokens > 0 ? GGML_PAD(res_base + cparams.hkv_residual_tokens, 64) : GGML_PAD(cparams.n_ctx_seq, 256)),
    hkv_cold_fp16(cparams.hkv_cold_dtype == "fp16"),
    causal_attn(cparams.causal_attn),
    hkv_dir(cparams.hkv_dir.empty() ? "hkv-tiered-cache" : cparams.hkv_dir),
    type_k_stage(cparams.hkv_stage_dtype == "cache" && !ggml_needs_scale(params.type_k) ? params.type_k : GGML_TYPE_F16),
    type_v_stage(cparams.hkv_stage_dtype == "cache" && !ggml_needs_scale(params.type_v) ? params.type_v : GGML_TYPE_F16),
    ctxs_bufs(params.no_alloc) {

    if (hparams.swa_type == LLAMA_SWA_TYPE_NONE) {
        LLAMA_LOG_WARN("%s: hkv_tiered requested on a model without SWA; tiered memory needs SWA layers\n", __func__);
        throw std::runtime_error("llama_memory_tiered requires a model with SWA layers (such as muse-glimmer)");
    }

    if (params.mem_other != nullptr) {
        LLAMA_LOG_WARN("%s: hkv_tiered does not support a shared memory context (mem_other)\n", __func__);
        throw std::runtime_error("llama_memory_tiered does not support mem_other");
    }

    const uint32_t kv_size = cparams.n_ctx_seq;
    const uint32_t n_seq_max = cparams.n_seq_max;

    const layer_filter_cb filter_swa = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }
        return hparams.is_swa(il);
    };

    const uint32_t size_swa = params.swa_full ? kv_size :
        GGML_PAD(std::min(kv_size, hparams.n_swa*(cparams.kv_unified ? n_seq_max : 1) + n_ubatch), 256);

    LLAMA_LOG_INFO("%s: creating SWA KV cache, size = %u cells (type_k = %s, type_v = %s)\n",
            __func__, size_swa, ggml_type_name(params.type_k_swa), ggml_type_name(params.type_v_swa));

    kv_swa = std::make_unique<llama_kv_cache>(
            model, params.no_alloc, hparams, params.type_k_swa, params.type_v_swa,
            !cparams.flash_attn, cparams.offload_kqv, cparams.kv_unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, nullptr, filter_swa, nullptr, nullptr);

    struct buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & a, const ggml_backend_buffer_type_t & b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, buft_comparator> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second.get();
        }
        ggml_init_params gp = {
            /*.mem_size   =*/ size_t(8*hparams.n_layer_all*ggml_tensor_overhead()),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(gp);
        if (!ctx) throw std::runtime_error("failed to create ggml context for tiered staging");
        ctx_map.emplace(buft, ctx);
        return ctx;
    };

    int n_tiered_layers = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (!hparams.has_kv(il)) continue;
        if (filter && !filter(il)) continue;
        if (hparams.is_swa(il)) continue;

        GGML_ASSERT(hparams.n_embd_head_k(il) == hparams.n_embd_head_v(il));

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        if (cparams.offload_kqv) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);
        }

        ggml_context * ctx = ctx_for_buft(buft);

        tier_layer tl;
        tl.il = il;
        tl.k_stage = ggml_new_tensor_3d(ctx, type_k_stage, n_embd_k_gqa, n_stage, 1);
        tl.v_stage = ggml_new_tensor_3d(ctx, type_v_stage, n_embd_v_gqa, n_stage, 1);
        ggml_format_name(tl.k_stage, "cache_hkv_k_l%d", il);
        ggml_format_name(tl.v_stage, "cache_hkv_v_l%d", il);

        llama_tiered_cache_params tp;
        tp.n_kv = hparams.n_head_kv(il);
        tp.head_dim = hparams.n_embd_head_k(il);
        tp.hot_window = hkv_hot_window;
        tp.sink = hkv_sink;
        tp.disk_dir = hkv_dir;
        tp.use_l4 = true;
        tp.layer_idx = il;
        tp.cold_fp16 = hkv_cold_fp16;

        tl.cache = std::make_unique<llama_tiered_cache>(tp);
        tl.cache->clear();
        tl.row_hot_valid.assign(n_stage, 0);

        map_layer_ids[il] = layers.size();
        layers.push_back(std::move(tl));
        n_tiered_layers++;
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "hkv staging");
        LLAMA_LOG_INFO("%s: %10s tiered staging buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    for (const auto & tl : layers) {
        ggml_backend_tensor_memset(tl.k_stage, 0, 0, ggml_nbytes(tl.k_stage));
        ggml_backend_tensor_memset(tl.v_stage, 0, 0, ggml_nbytes(tl.v_stage));
    }

    read_slots_.reserve(4);
    for (int i = 0; i < 4; ++i) {
        read_slots_.emplace_back(new ReadSlot());
        read_slots_.back()->kbuf.resize(layers.size());
        read_slots_.back()->vbuf.resize(layers.size());
    }

    if (is_l2_mode()) {
        l2_slot_block.assign(n_l2_blocks, -1);
        res_slot_block.assign(hkv_residual_tokens, -1);
        hot_slot_pos.assign(l2_hot_slots, -1);
        for (auto & tl : layers) {
            tl.l2_gpu_slot_block.assign(n_l2_blocks, -1);
            tl.res_gpu_block.assign(hkv_residual_tokens, -1);
        }
        const size_t stage_kib = (size_t) layers.size() * (size_t) n_stage * (ggml_row_size(type_k_stage, hparams.n_embd_k_gqa(0)) + ggml_row_size(type_v_stage, hparams.n_embd_v_gqa(0))) / 1024;
        LLAMA_LOG_INFO("%s: hkv L2 bounded working set: n_stage = %u rows (sink=%u, fixed hot=%u, L2 blocks=%u x %u, residual rows=%u), staging ~%zu KiB across %zu layers\n",
                __func__, n_stage, hkv_sink, l2_hot_slots, n_l2_blocks, L2_BLOCK, hkv_residual_tokens, stage_kib, layers.size());
    }

    LLAMA_LOG_INFO("%s: hkv_tiered enabled: %d non-SWA layers, %d SWA layers, n_stage = %u (%s), sink = %u, hot_window = %u, cold = %s, dir = %s\n",
            __func__, n_tiered_layers, (int) hparams.n_layer() - n_tiered_layers, n_stage, ggml_type_name(type_k_stage), hkv_sink, hkv_hot_window,
            hkv_cold_fp16 ? "fp16" : "int8", hkv_dir.c_str());
}

llama_memory_tiered::~llama_memory_tiered() {
    // Synchronize any pending async readbacks before freeing their host buffers.
    for (auto & sp : read_slots_) {
        for (auto & kv : sp->events) {
            if (kv.second) ggml_backend_event_synchronize(kv.second);
        }
    }
    for (auto & sp : read_slots_) {
        for (auto & kv : sp->events) {
            if (kv.second) ggml_backend_event_free(kv.second);
            kv.second = nullptr;
        }
    }
}

uint32_t llama_memory_tiered::get_n_cached() const {
    return layers.empty() ? 0 : layers[0].cache->size();
}

llama_memory_context_ptr llama_memory_tiered::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    uint32_t max_end = get_n_cached() + balloc.get_n_tokens();
    const llama_pos pmax = balloc.seq_pos_max(0);
    if (pmax >= 0) max_end = std::max(max_end, (uint32_t) (pmax + 1));
    if (max_end > n_ctx_limit) {
        LLAMA_LOG_WARN("%s: tiered context capacity exceeded (needed = %u, n_ctx_limit = %u)\n",
                __func__, max_end, n_ctx_limit);
        return std::make_unique<llama_memory_tiered_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    auto ctx_swa = kv_swa->init_batch(balloc, n_ubatch, embd_all);
    if (ctx_swa->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return std::make_unique<llama_memory_tiered_context>(ctx_swa->get_status());
    }
    return std::make_unique<llama_memory_tiered_context>(this, std::move(ctx_swa), false);
}

llama_memory_context_ptr llama_memory_tiered::init_full() {
    return std::make_unique<llama_memory_tiered_context>(this, kv_swa->init_full(), true);
}

llama_memory_context_ptr llama_memory_tiered::init_update(llama_context * /*lctx*/, bool /*optimize*/) {
    return std::make_unique<llama_memory_tiered_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

void llama_memory_tiered::reset_l2_tracking() {
    l2_initialized = false;
    l2_force_warm_once = false;
    l2_turn_frozen = false;
    std::fill(l2_slot_block.begin(), l2_slot_block.end(), -1);
    std::fill(res_slot_block.begin(), res_slot_block.end(), -1);
    std::fill(hot_slot_pos.begin(), hot_slot_pos.end(), -1);
    for (auto & l : layers) {
        l.l2_gpu_slot_block.assign(n_l2_blocks, -1);
        l.res_gpu_block.assign(hkv_residual_tokens, -1);
        l.block_mean_k.clear();
        l.block_mean_v.clear();
        l.cached_mean_blocks = 0;
    }
}

void llama_memory_tiered::invalidate_staging_tracking() {
    reset_l2_tracking();
    highest_row_seen_ = 0;
    for (auto & l : layers) {
        l.synced_sinks_n = 0;
        l.synced_cold_n = 0;
        std::fill(l.row_hot_valid.begin(), l.row_hot_valid.end(), 0);
    }
}

void llama_memory_tiered::rewind_staging_tracking(uint32_t keep_pos) {
    if (is_l2_mode()) {
        // Preserve L2 caches on tail rollback: surviving cold records and cached block means are immutable.
        const uint32_t new_cold_n = layers.empty() ? 0 : layers[0].cache->cold_n();
        l2_initialized = true;
        l2_step_counter = 0; // trigger a lightweight refresh next step using preserved caches/slots
        for (uint32_t s = 0; s < l2_slot_block.size(); ++s) {
            const int32_t b = l2_slot_block[s];
            if (b < 0 || (uint32_t) b * L2_BLOCK >= new_cold_n) {
                l2_slot_block[s] = -1;
                for (auto & l : layers) l.l2_gpu_slot_block[s] = -1;
            }
        }
        for (uint32_t r = 0; r < res_slot_block.size(); ++r) {
            const int32_t b = res_slot_block[r];
            if (b < 0 || (uint32_t) b * L2_BLOCK >= new_cold_n) {
                res_slot_block[r] = -1;
                for (auto & l : layers) l.res_gpu_block[r] = -1;
            }
        }
        for (size_t j = 0; j < hot_slot_pos.size(); ++j) {
            if (hot_slot_pos[j] < 0 || (uint32_t) hot_slot_pos[j] >= keep_pos) {
                hot_slot_pos[j] = -1;
                for (auto & l : layers) l.row_hot_valid[l2_hot_base + j] = 0;
            }
        }
        for (auto & l : layers) {
            l.synced_sinks_n = std::min(l.synced_sinks_n, l.cache->sink_n());
            l.synced_cold_n = std::min(l.synced_cold_n, l.cache->cold_n());
        }
        return;
    }

    const uint32_t end = layers.empty() ? 0u : std::min<uint32_t>(highest_row_seen_, (uint32_t) layers[0].row_hot_valid.size());
    for (auto & l : layers) {
        l.synced_sinks_n = std::min(l.synced_sinks_n, l.cache->sink_n());
        l.synced_cold_n = std::min(l.synced_cold_n, l.cache->cold_n());
        for (uint32_t p = keep_pos; p < end && p < l.row_hot_valid.size(); ++p) {
            l.row_hot_valid[p] = 0;
        }
    }
}

void llama_memory_tiered::clear(bool data) {
    drain_pending_to_cache(0);
    kv_swa->clear(data);
    for (auto & l : layers) {
        l.cache->clear();
    }
    invalidate_staging_tracking();
}

void llama_memory_tiered::filter_drain_before_rm(uint32_t keep_pos) const {
    // Synchronize pending readback events and append only surviving positions (< keep_pos).
    // Rejected draft tokens are discarded before entering host cache, and slots free immediately.
    for (ReadSlot * slot : inflight_) {
        for (auto & kv : slot->events) {
            if (kv.second) ggml_backend_event_synchronize(kv.second);
        }
        std::vector<uint32_t> keep_idx;
        for (uint32_t i = 0; i < (uint32_t) slot->positions.size(); ++i) {
            if (slot->positions[i] >= 0 && (uint32_t) slot->positions[i] < keep_pos) keep_idx.push_back(i);
        }
        if (!keep_idx.empty()) {
            for (size_t li = 0; li < layers.size(); ++li) {
                auto & tl = layers[li];
                const uint32_t nk = hparams.n_embd_k_gqa(tl.il);
                const uint32_t nv = hparams.n_embd_v_gqa(tl.il);
                const size_t kr = ggml_row_size(tl.k_stage->type, nk);
                const size_t vr = ggml_row_size(tl.v_stage->type, nv);
                auto to_float_k = ggml_get_type_traits(tl.k_stage->type)->to_float;
                auto to_float_v = ggml_get_type_traits(tl.v_stage->type)->to_float;
                std::vector<uint8_t> kr_row(kr), vr_row(vr);
                std::vector<float> kf(nk), vf(nv);
                for (uint32_t idx : keep_idx) {
                    std::memcpy(kr_row.data(), slot->kbuf[li].data() + (size_t) idx * kr, kr);
                    std::memcpy(vr_row.data(), slot->vbuf[li].data() + (size_t) idx * vr, vr);
                    to_float_k(kr_row.data(), kf.data(), nk);
                    to_float_v(vr_row.data(), vf.data(), nv);
                    tl.cache->append(kf.data(), vf.data());
                }
            }
        }
        slot->in_use = false;
    }
    inflight_.clear();
}

bool llama_memory_tiered::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (p1 < 0 && p0 >= 0) {
        filter_drain_before_rm((uint32_t) p0);
    } else {
        drain_pending_to_cache(0);
    }
    bool res = kv_swa->seq_rm(seq_id, p0, p1);

    if (seq_id != 0 && seq_id != -1) {
        return false;
    }

    if (p0 <= 0 && p1 < 0) {
        for (auto & l : layers) l.cache->clear();
        invalidate_staging_tracking();
        return res;
    }

    if (p1 < 0) {
        const uint32_t keep = p0 > 0 ? (uint32_t) p0 : 0;
        for (auto & l : layers) {
            if (!l.cache->truncate(keep)) res = false;
        }
        rewind_staging_tracking(keep);
        return res;
    }

    LLAMA_LOG_WARN("%s: partial range removal [%d, %d) not supported by tiered cache; clearing tiered state\n", __func__, p0, p1);
    for (auto & l : layers) l.cache->clear();
    invalidate_staging_tracking();
    return false;
}

void llama_memory_tiered::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    LLAMA_LOG_WARN("%s: seq_cp is not supported with hkv_tiered\n", __func__);
    kv_swa->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_tiered::seq_keep(llama_seq_id seq_id) {
    kv_swa->seq_keep(seq_id);
    if (seq_id != 0) {
        for (auto & l : layers) l.cache->clear();
        invalidate_staging_tracking();
    }
}

void llama_memory_tiered::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_swa->seq_add(seq_id, p0, p1, shift);
    if (shift != 0) {
        LLAMA_LOG_WARN("%s: seq position shift not supported with hkv_tiered; clearing tiered state\n", __func__);
        for (auto & l : layers) l.cache->clear();
        invalidate_staging_tracking();
    }
}

void llama_memory_tiered::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_swa->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_tiered::seq_pos_min(llama_seq_id seq_id) const {
    return kv_swa->seq_pos_min(seq_id);
}

llama_pos llama_memory_tiered::seq_pos_max(llama_seq_id seq_id) const {
    return kv_swa->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_tiered::memory_breakdown() const {
    auto mb = kv_swa->memory_breakdown();
    for (const auto & kv : ctxs_bufs.memory_breakdown()) {
        mb[kv.first] += kv.second;
    }
    return mb;
}

void llama_memory_tiered::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    drain_pending_to_cache(0);
    kv_swa->state_write(io, seq_id, flags);

    // Match stock non-SWA KV convention: partial-only checkpoints only serialize SWA/recurrent state;
    // non-SWA KV is trimmed to checkpoint position via seq_rm right after restore. Serializing all cold
    // records per checkpoint would retain 32 full-cold snapshots in host RAM on llama-server.
    if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        return;
    }

    const uint32_t magic = 0x48564b31u; // "HVKS"
    const uint64_t n_layers = layers.size();
    io.write(&magic, sizeof(magic));
    io.write(&n_layers, sizeof(n_layers));

    for (const auto & l : layers) {
        std::vector<uint8_t> buf;
        l.cache->save_state(buf);
        const uint64_t size = buf.size();
        io.write(&size, sizeof(size));
        if (size > 0) {
            io.write(buf.data(), buf.size());
        }
    }
}

void llama_memory_tiered::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    drain_pending_to_cache(0);
    kv_swa->state_read(io, seq_id, flags);

    if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        invalidate_staging_tracking();
        return;
    }

    uint32_t magic = 0;
    uint64_t n_layers = 0;
    io.read(&magic, sizeof(magic));
    io.read(&n_layers, sizeof(n_layers));
    if (magic != 0x48564b31u || n_layers != layers.size()) {
        throw std::runtime_error("invalid tiered KV state header");
    }

    for (auto & l : layers) {
        uint64_t size = 0;
        io.read(&size, sizeof(size));
        if (size == 0) {
            l.cache->clear();
            continue;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(size));
        io.read(buf.data(), buf.size());
        if (!l.cache->load_state(buf)) {
            throw std::runtime_error("failed to load tiered layer state");
        }
    }
    invalidate_staging_tracking();
}

std::vector<uint8_t> llama_memory_tiered::pack_rows(ggml_type type, const std::vector<float> & src, uint32_t n_rows, uint32_t n_embd_gqa) const {
    const size_t row_bytes = ggml_row_size(type, n_embd_gqa);
    std::vector<uint8_t> out(static_cast<size_t>(n_rows) * row_bytes);
    if (n_rows == 0) return out;

    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t *>(out.data()), static_cast<int64_t>(n_rows) * n_embd_gqa);
    } else {
        ggml_quantize_chunk(type, src.data(), out.data(), 0, n_rows, n_embd_gqa, nullptr);
    }
    return out;
}

void llama_memory_tiered::unpack_rows(ggml_type type, const std::vector<uint8_t> & src, uint32_t n_rows, uint32_t n_embd_gqa, std::vector<float> & out) const {
    const size_t row_bytes = ggml_row_size(type, n_embd_gqa);
    out.resize(static_cast<size_t>(n_rows) * n_embd_gqa);
    auto to_float = ggml_get_type_traits(type)->to_float;
    for (uint32_t r = 0; r < n_rows; ++r) {
        to_float(src.data() + r * row_bytes, out.data() + r * n_embd_gqa, n_embd_gqa);
    }
}

ggml_tensor * llama_memory_tiered::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    const auto & tl = layers[map_layer_ids.at(il)];
    auto * k = tl.k_stage;
    const uint64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, 1,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*n_stage),
            0);
}

ggml_tensor * llama_memory_tiered::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    const auto & tl = layers[map_layer_ids.at(il)];
    auto * v = tl.v_stage;
    const uint64_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

    return ggml_view_4d(ctx, v,
            hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, 1,
            ggml_row_size(v->type, hparams.n_embd_head_v(il)),
            ggml_row_size(v->type, n_embd_v_gqa),
            ggml_row_size(v->type, n_embd_v_gqa*n_stage),
            0);
}

ggml_tensor * llama_memory_tiered::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    auto * k = layers[map_layer_ids.at(il)].k_stage;

    const int64_t n_embd_gqa = k_cur->ne[0] * k_cur->ne[1];
    const int64_t n_tokens = k_cur->ne[2];

    GGML_ASSERT(ggml_row_size(k_cur->type, k_cur->ne[0]) == k_cur->nb[1]);
    GGML_ASSERT(k->ne[0] == n_embd_gqa && k->ne[2] == 1);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_memory_tiered::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    auto * v = layers[map_layer_ids.at(il)].v_stage;

    const int64_t n_embd_gqa = v_cur->ne[0] * v_cur->ne[1];
    const int64_t n_tokens = v_cur->ne[2];

    GGML_ASSERT(ggml_row_size(v_cur->type, v_cur->ne[0]) == v_cur->nb[1]);
    GGML_ASSERT(v->ne[0] == n_embd_gqa && v->ne[2] == 1);

    v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);
    return ggml_set_rows(ctx, v, v_cur, v_idxs);
}

void llama_memory_tiered::prepare_tiered_inputs(
        ggml_tensor * self_k_idxs,
        ggml_tensor * self_v_idxs,
        const llm_attn_mask & attn_mask,
        const llama_ubatch * ubatch,
        uint32_t n_prev,
        uint32_t n_kv) const {
    if (is_l2_mode()) {
        prepare_l2_inputs(self_k_idxs, self_v_idxs, attn_mask, ubatch, n_prev);
        return;
    }

    drain_pending_to_cache(1);

    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(self_k_idxs && self_k_idxs->buffer && ggml_backend_buffer_is_host(self_k_idxs->buffer));
    GGML_ASSERT(self_v_idxs && self_v_idxs->buffer && ggml_backend_buffer_is_host(self_v_idxs->buffer));

    // Position-indexed layout: logical position p maps to staging row p.
    std::vector<int64_t> tok_row(n_tokens);
    int64_t * k_idxs_data = reinterpret_cast<int64_t *>(self_k_idxs->data);
    int64_t * v_idxs_data = reinterpret_cast<int64_t *>(self_v_idxs->data);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const int64_t r = (int64_t) ubatch->pos[i];
        GGML_ASSERT(r >= 0 && r < (int64_t) n_kv);
        tok_row[i] = r;
        k_idxs_data[i] = r;
        v_idxs_data[i] = r;
    }

    for (auto & tl : layers) {
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(tl.il);
        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(tl.il);
        const size_t k_row_bytes = ggml_row_size(type_k_stage, n_embd_k_gqa);
        const size_t v_row_bytes = ggml_row_size(type_v_stage, n_embd_v_gqa);

        // 1. Sink rows [0, sink_n): sync only rows not yet uploaded.
        const uint32_t sink_n = tl.cache->sink_n();
        if (sink_n > tl.synced_sinks_n) {
            std::vector<float> sk, sv;
            tl.cache->get_sink_rows(sk, sv);
            const uint32_t s0 = tl.synced_sinks_n;
            std::vector<float> kslice(sk.begin() + (size_t) s0 * n_embd_k_gqa, sk.begin() + (size_t) sink_n * n_embd_k_gqa);
            std::vector<float> vslice(sv.begin() + (size_t) s0 * n_embd_v_gqa, sv.begin() + (size_t) sink_n * n_embd_v_gqa);
            std::vector<uint8_t> kb = pack_rows(type_k_stage, kslice, sink_n - s0, n_embd_k_gqa);
            std::vector<uint8_t> vb = pack_rows(type_v_stage, vslice, sink_n - s0, n_embd_v_gqa);
            ggml_backend_tensor_set(tl.k_stage, kb.data(), (size_t) s0 * k_row_bytes, kb.size());
            ggml_backend_tensor_set(tl.v_stage, vb.data(), (size_t) s0 * v_row_bytes, vb.size());
            tl.synced_sinks_n = sink_n;
        }

        // 2. Cold delta: append newly spilled cold records to their fixed position rows.
        const uint32_t cold_n = tl.cache->cold_n();
        uint32_t r0 = std::min(tl.synced_cold_n, cold_n);
        if (cold_n > r0) {
            std::vector<float> ck, cv;
            if (!tl.cache->decode_cold_records(r0, cold_n, ck, cv)) {
                throw std::runtime_error("llama_memory_tiered: failed to decode cold delta");
            }
            const uint32_t n_new = cold_n - r0;
            const uint32_t row0 = tl.cache->cold_pos_begin() + r0;
            std::vector<uint8_t> kb = pack_rows(type_k_stage, ck, n_new, n_embd_k_gqa);
            std::vector<uint8_t> vb = pack_rows(type_v_stage, cv, n_new, n_embd_v_gqa);
            ggml_backend_tensor_set(tl.k_stage, kb.data(), (size_t) row0 * k_row_bytes, kb.size());
            ggml_backend_tensor_set(tl.v_stage, vb.data(), (size_t) row0 * v_row_bytes, vb.size());
            tl.synced_cold_n = cold_n;
        }

        // 3. Hot positions < n_prev: already on GPU from earlier cpy_k writes unless missing after a rewind.
        const uint32_t hot_n = tl.cache->hot_n();
        uint32_t hot_begin = (n_prev > hot_n) ? (n_prev - hot_n) : 0;
        const uint32_t cold_end_pos = tl.cache->cold_pos_begin() + tl.cache->cold_n();
        if (hot_begin < cold_end_pos) hot_begin = cold_end_pos;
        bool missing_hot = false;
        for (uint32_t p = hot_begin; p < n_prev; ++p) {
            if (p >= tl.row_hot_valid.size() || !tl.row_hot_valid[p]) {
                missing_hot = true;
                break;
            }
        }
        if (missing_hot) {
            std::vector<float> kg, vg;
            std::vector<uint32_t> positions;
            if (!tl.cache->gather(kg, vg, positions)) {
                throw std::runtime_error("llama_memory_tiered: fallback gather failed");
            }
            // Upload missing hot positions in contiguous runs (rare; normally 0 missing).
            const size_t n_g = positions.size();
            std::vector<uint8_t> kb = pack_rows(type_k_stage, kg, (uint32_t) n_g, n_embd_k_gqa);
            std::vector<uint8_t> vb = pack_rows(type_v_stage, vg, (uint32_t) n_g, n_embd_v_gqa);

            size_t run_start = SIZE_MAX;
            for (size_t i = 0; i <= n_g; ++i) {
                bool need = false;
                uint32_t p = 0;
                if (i < n_g) {
                    p = positions[i];
                    need = (p >= hot_begin && p < n_prev && p < tl.row_hot_valid.size() && !tl.row_hot_valid[p] && p < n_kv);
                }
                if (need && run_start == SIZE_MAX) {
                    run_start = i;
                } else if (!need && run_start != SIZE_MAX) {
                    const size_t run_len = i - run_start;
                    const uint32_t dest_p = positions[run_start];
                    bool consecutive = true;
                    for (size_t q = 1; q < run_len; ++q) {
                        if (positions[run_start + q] != dest_p + q) consecutive = false;
                    }
                    if (consecutive) {
                        ggml_backend_tensor_set(tl.k_stage, kb.data() + run_start * k_row_bytes, (size_t) dest_p * k_row_bytes, run_len * k_row_bytes);
                        ggml_backend_tensor_set(tl.v_stage, vb.data() + run_start * v_row_bytes, (size_t) dest_p * v_row_bytes, run_len * v_row_bytes);
                        for (size_t q = 0; q < run_len; ++q) tl.row_hot_valid[dest_p + q] = 1;
                    } else {
                        for (size_t q = 0; q < run_len; ++q) {
                            const uint32_t pq = positions[run_start + q];
                            ggml_backend_tensor_set(tl.k_stage, kb.data() + (run_start + q) * k_row_bytes, (size_t) pq * k_row_bytes, k_row_bytes);
                            ggml_backend_tensor_set(tl.v_stage, vb.data() + (run_start + q) * v_row_bytes, (size_t) pq * v_row_bytes, v_row_bytes);
                            tl.row_hot_valid[pq] = 1;
                        }
                    }
                    run_start = SIZE_MAX;
                }
            }
        }

        // 4. Current ubatch rows are written by graph cpy_k/cpy_v at their position rows during compute.
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const uint32_t r = (uint32_t) tok_row[i];
            if (r < tl.row_hot_valid.size()) {
                tl.row_hot_valid[r] = 1;
                if (r + 1 > highest_row_seen_) highest_row_seen_ = r + 1;
            }
        }
    }

    if (attn_mask.raw && attn_mask.raw->buffer && ggml_backend_buffer_is_host(attn_mask.raw->buffer)) {
        ggml_tensor * dst = attn_mask.raw;
        GGML_ASSERT(dst->ne[0] == (int64_t) n_kv);
        GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens);
        GGML_ASSERT(dst->ne[2] == 1 && dst->ne[3] == 1);

        const uint32_t n_total = n_prev + n_tokens;
        std::vector<llama_pos> kpos(n_kv, -1);
        for (uint32_t j = 0; j < n_total && j < n_kv; ++j) {
            kpos[j] = static_cast<llama_pos>(j);
        }

        const bool causal = causal_attn;
        if (dst->type == GGML_TYPE_F16) {
            std::vector<float> frow(n_kv);
            ggml_fp16_t * out = reinterpret_cast<ggml_fp16_t *>(dst->data);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const llama_pos qp = ubatch->pos[t];
                for (uint32_t j = 0; j < n_kv; ++j) {
                    const bool allowed = (kpos[j] >= 0) && (!causal || kpos[j] <= qp);
                    frow[j] = allowed ? 0.0f : -INFINITY;
                }
                ggml_fp32_to_fp16_row(frow.data(), out + t*n_kv, n_kv);
            }
        } else {
            float * out = reinterpret_cast<float *>(dst->data);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const llama_pos qp = ubatch->pos[t];
                for (uint32_t j = 0; j < n_kv; ++j) {
                    const bool allowed = (kpos[j] >= 0) && (!causal || kpos[j] <= qp);
                    out[t*n_kv + j] = allowed ? 0.0f : -INFINITY;
                }
            }
        }
    }
}

void llama_memory_tiered::drain_front_slot() const {
    if (inflight_.empty()) {
        return;
    }
    ReadSlot * slot = inflight_.front();
    for (auto & kv : slot->events) {
        if (kv.second) ggml_backend_event_synchronize(kv.second);
    }

    const uint32_t n_rows = (uint32_t) slot->positions.size();
    for (size_t li = 0; li < layers.size(); ++li) {
        auto & tl = layers[li];
        const uint32_t nk = hparams.n_embd_k_gqa(tl.il);
        const uint32_t nv = hparams.n_embd_v_gqa(tl.il);
        if (n_rows == 0) continue;
        unpack_rows(tl.k_stage->type, slot->kbuf[li], n_rows, nk, slot->kf);
        unpack_rows(tl.v_stage->type, slot->vbuf[li], n_rows, nv, slot->vf);
        for (uint32_t i = 0; i < n_rows; ++i) {
            tl.cache->append(slot->kf.data() + static_cast<size_t>(i) * nk,
                             slot->vf.data() + static_cast<size_t>(i) * nv);
        }
    }

    slot->in_use = false;
    inflight_.pop_front();
}

void llama_memory_tiered::drain_pending_to_cache(size_t leave_inflight) const {
    while (inflight_.size() > leave_inflight) {
        drain_front_slot();
    }
}

void llama_memory_tiered::post_ubatch_append(llama_context * lctx, const llama_ubatch & ubatch, uint32_t /*n_prev*/) const {
    if (layers.empty() || ubatch.n_tokens == 0 || lctx == nullptr) {
        return;
    }

    // If all 4 ring slots are occupied, retire the oldest (from >=3 ubatches ago, already done on GPU).
    while (inflight_.size() >= 4) {
        drain_front_slot();
    }

    ReadSlot * slot = nullptr;
    for (auto & sp : read_slots_) {
        if (!sp->in_use) { slot = sp.get(); break; }
    }
    if (!slot) {
        drain_front_slot();
        for (auto & sp : read_slots_) {
            if (!sp->in_use) { slot = sp.get(); break; }
        }
    }
    if (!slot) return;

    slot->in_use = true;
    const uint32_t n_tokens = ubatch.n_tokens;
    slot->positions.resize(n_tokens);
    slot->rows.resize(n_tokens);

    std::vector<uint32_t> order(n_tokens);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return ubatch.pos[a] < ubatch.pos[b];
    });

    bool contiguous = true;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t p = static_cast<uint32_t>(ubatch.pos[order[i]]);
        slot->positions[i] = static_cast<llama_pos>(p);
        slot->rows[i] = is_l2_mode() ? last_l2_ub_rows_sorted[i] : p;
        if (i > 0) contiguous = contiguous && (slot->rows[i] == slot->rows[i - 1] + 1);
    }

    ggml_backend_sched_t sched = lctx->get_sched();
    std::map<ggml_backend_t, bool> used_backends;

    for (size_t li = 0; li < layers.size(); ++li) {
        auto & tl = layers[li];
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(tl.il);
        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(tl.il);
        const size_t kr = ggml_row_size(tl.k_stage->type, n_embd_k_gqa);
        const size_t vr = ggml_row_size(tl.v_stage->type, n_embd_v_gqa);
        const size_t kb = static_cast<size_t>(n_tokens) * kr;
        const size_t vb = static_cast<size_t>(n_tokens) * vr;

        if (slot->kbuf[li].capacity() < kb) slot->kbuf[li].reserve(kb);
        if (slot->vbuf[li].capacity() < vb) slot->vbuf[li].reserve(vb);
        slot->kbuf[li].resize(kb);
        slot->vbuf[li].resize(vb);

        auto * bkd = ggml_backend_sched_get_tensor_backend(sched, tl.k_stage);
        auto * bvv = ggml_backend_sched_get_tensor_backend(sched, tl.v_stage);
        if (contiguous) {
            ggml_backend_tensor_get_async(bkd, tl.k_stage, slot->kbuf[li].data(), static_cast<size_t>(slot->rows[0]) * kr, kb);
            ggml_backend_tensor_get_async(bvv, tl.v_stage, slot->vbuf[li].data(), static_cast<size_t>(slot->rows[0]) * vr, vb);
        } else {
            for (uint32_t i = 0; i < n_tokens; ++i) {
                ggml_backend_tensor_get_async(bkd, tl.k_stage, slot->kbuf[li].data() + (size_t) i * kr, static_cast<size_t>(slot->rows[i]) * kr, kr);
                ggml_backend_tensor_get_async(bvv, tl.v_stage, slot->vbuf[li].data() + (size_t) i * vr, static_cast<size_t>(slot->rows[i]) * vr, vr);
            }
        }
        used_backends[bkd] = true;
        used_backends[bvv] = true;
    }

    for (auto & kv : used_backends) {
        auto * b = kv.first;
        if (slot->events.find(b) == slot->events.end() || slot->events[b] == nullptr) {
            slot->events[b] = ggml_backend_event_new(ggml_backend_get_device(b));
        }
        ggml_backend_event_record(slot->events[b], b);
    }

    inflight_.push_back(slot);
}

void llama_memory_tiered::warm_l2_for_turn_now() const {
    if (!is_l2_mode() || layers.empty()) return;
    drain_pending_to_cache(0);
    l2_force_warm_once = true;
}

void llama_memory_tiered_context::warm_l2_for_turn(llama_context * /*lctx*/) {
    if (kv && !full) kv->warm_l2_for_turn_now();
}

void llama_memory_tiered::set_l2_turn_q_now(const std::map<uint32_t, std::vector<float>> & q_by_il) {
    if (l2_real_q.size() != layers.size()) l2_real_q.assign(layers.size(), {});
    for (auto & v : l2_real_q) v.clear();
    for (const auto & kv_pair : q_by_il) {
        auto it = map_layer_ids.find((int32_t) kv_pair.first);
        if (it != map_layer_ids.end() && it->second >= 0 && (size_t) it->second < l2_real_q.size()) {
            l2_real_q[it->second] = kv_pair.second;
        }
    }
    l2_real_q_valid = true;
}

void llama_memory_tiered::slow_refresh_l2_bounded_now() const {
    if (!is_l2_mode()) return;
    drain_pending_to_cache(0);
    l2_turn_frozen = false;
    l2_bounded_swaps_active = true;
    l2_force_warm_once = true;
}

void llama_memory_tiered_context::set_l2_turn_q(const std::map<uint32_t, std::vector<float>> & q_by_il) {
    if (kv && !full) kv->set_l2_turn_q_now(q_by_il);
}

void llama_memory_tiered_context::slow_refresh_l2_bounded(llama_context * /*lctx*/) {
    if (kv && !full) kv->slow_refresh_l2_bounded_now();
}

void llama_memory_tiered::prepare_l2_inputs(
        ggml_tensor * self_k_idxs,
        ggml_tensor * self_v_idxs,
        const llm_attn_mask & attn_mask,
        const llama_ubatch * ubatch,
        uint32_t /*n_prev_param*/) const {
    if (layers.empty()) return;

    // Non-blocking pipeline drain: only consume older completed readback slots, never stall on newest work.
    drain_pending_to_cache(1);

    const uint32_t cold_n = layers[0].cache->cold_n();
    const uint32_t hot_n = layers[0].cache->hot_n();
    const uint32_t full_blocks = cold_n / L2_BLOCK;
    const uint32_t n_tokens = ubatch->n_tokens;
    uint32_t l2_n_out = 0;
    if (ubatch && ubatch->output) {
        for (uint32_t i = 0; i < n_tokens; ++i) l2_n_out += (ubatch->output[i] != 0);
    } else {
        l2_n_out = n_tokens;
    }
    const bool l2_is_decode_like = (n_tokens > 0 && l2_n_out == n_tokens);
    if (l2_turn_frozen && n_tokens > 1 && !l2_is_decode_like && !l2_force_warm_once) {
        l2_turn_frozen = false;
    }
    const uint32_t n_res_rows = hkv_residual_tokens;
    const uint32_t hot_span = l2_hot_slots; // fixed modulo hot ring capacity (>= hot_window and >= n_ubatch)
    const uint32_t hot_keep = hkv_hot_window; // active hot window size
    const uint32_t hot_max_keep = std::min(hot_span, hot_keep);

    int64_t min_pos64 = INT64_MAX, max_pos64 = 0;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        min_pos64 = std::min(min_pos64, (int64_t) ubatch->pos[i]);
        max_pos64 = std::max(max_pos64, (int64_t) ubatch->pos[i] + 1);
    }
    const uint32_t prev_pos_end = (n_tokens > 0 && min_pos64 >= 0) ? (uint32_t) min_pos64 : layers[0].cache->next_pos();
    const uint32_t ub_end_max = (n_tokens > 0) ? (uint32_t) max_pos64 : prev_pos_end;
    const uint32_t win_lo = prev_pos_end > hot_max_keep ? prev_pos_end - hot_max_keep : 0;

    // 1. Incremental block mean K/V cache from cold records + hot K snapshot for scoring.
    std::vector<std::vector<float>> hot_ks(layers.size()), hot_vs(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        auto & tl = layers[li];
        const uint32_t nk = hparams.n_embd_k_gqa(tl.il);

        if (tl.cached_mean_blocks > full_blocks) {
            tl.block_mean_k.resize((size_t) full_blocks * nk);
            tl.block_mean_v.resize((size_t) full_blocks * nk);
            tl.cached_mean_blocks = full_blocks;
        }
        if (full_blocks > tl.cached_mean_blocks) {
            const uint32_t r0 = tl.cached_mean_blocks * L2_BLOCK;
            const uint32_t r1 = full_blocks * L2_BLOCK;
            std::vector<float> ck, cv;
            if (!tl.cache->decode_cold_records(r0, r1, ck, cv)) {
                throw std::runtime_error("llama_memory_tiered: L2 block mean decode failed");
            }
            const uint32_t n_blk = full_blocks - tl.cached_mean_blocks;
            tl.block_mean_k.resize((size_t) full_blocks * nk);
            tl.block_mean_v.resize((size_t) full_blocks * nk);
            for (uint32_t b = 0; b < n_blk; ++b) {
                float * dk = tl.block_mean_k.data() + (size_t) (tl.cached_mean_blocks + b) * nk;
                float * dv = tl.block_mean_v.data() + (size_t) (tl.cached_mean_blocks + b) * nk;
                std::fill(dk, dk + nk, 0.0f);
                std::fill(dv, dv + nk, 0.0f);
                const float * sk = ck.data() + (size_t) b * L2_BLOCK * nk;
                const float * sv = cv.data() + (size_t) b * L2_BLOCK * nk;
                for (uint32_t r = 0; r < L2_BLOCK; ++r) {
                    for (uint32_t d = 0; d < nk; ++d) { dk[d] += sk[r * nk + d]; dv[d] += sv[r * nk + d]; }
                }
                for (uint32_t d = 0; d < nk; ++d) { dk[d] /= (float) L2_BLOCK; dv[d] /= (float) L2_BLOCK; }
            }
            tl.cached_mean_blocks = full_blocks;
        }

        tl.cache->get_hot_rows(hot_ks[li], hot_vs[li]);
    }

    // 2. Cross-layer block scoring and joint L2 exact + residual block assignment every 4 steps (or after reset).
    l2_step_counter++;
    if (l2_force_warm_once || (!l2_turn_frozen && (!l2_initialized || (l2_step_counter % 4 == 1)))) {
        l2_initialized = true;
        const bool was_forced_warm = l2_force_warm_once;
        l2_force_warm_once = false;
        const bool was_bounded_swaps = l2_bounded_swaps_active;
        l2_bounded_swaps_active = false;
        std::vector<float> combined(full_blocks, hkv_layer_max_agg ? -1e9f : 0.0f);
        if (full_blocks > 0) {
            std::vector<float> ls(full_blocks, 0.0f);
            for (size_t li = 0; li < layers.size(); ++li) {
                const uint32_t nk = hparams.n_embd_k_gqa(layers[li].il);
                std::vector<float> probe(nk, 0.0f);
                const bool use_real_q = was_forced_warm && l2_real_q_valid && li < l2_real_q.size() && l2_real_q[li].size() == nk;
                const uint32_t n_probe = std::min<uint32_t>(hot_n, was_forced_warm ? 24u : 16u);
                if (use_real_q) {
                    probe = l2_real_q[li];
                } else if (n_probe > 0) {
                    const size_t base_off = (size_t) (hot_n - n_probe) * nk;
                    const auto & hk = hot_ks[li];
                    for (uint32_t r = 0; r < n_probe; ++r) {
                        const float * row = hk.data() + base_off + (size_t) r * nk;
                        for (uint32_t d = 0; d < nk; ++d) probe[d] += row[d];
                    }
                    for (uint32_t d = 0; d < nk; ++d) probe[d] /= (float) n_probe;
                }
                float max_abs = 1e-6f;
                const float * bm = layers[li].block_mean_k.data();
                for (uint32_t b = 0; b < full_blocks; ++b) {
                    const float * mb = bm + (size_t) b * nk;
                    float s = 0.0f;
                    for (uint32_t d = 0; d < nk; ++d) s += probe[d] * mb[d];
                    ls[b] = s;
                    if (std::fabs(s) > max_abs) max_abs = std::fabs(s);
                }
                for (uint32_t b = 0; b < full_blocks; ++b) {
                    if (hkv_layer_max_agg) combined[b] = std::max(combined[b], ls[b] / max_abs);
                    else combined[b] += ls[b] / max_abs;
                }
            }
        }

        std::vector<uint8_t> in_l2(full_blocks, 0), in_res(full_blocks, 0);
        for (int32_t b : l2_slot_block) if (b >= 0 && (uint32_t) b < full_blocks) in_l2[b] = 1;
        for (int32_t b : res_slot_block) if (b >= 0 && (uint32_t) b < full_blocks) in_res[b] = 1;

        std::vector<std::pair<float, int32_t>> ranked;
        ranked.reserve(full_blocks);
        for (uint32_t b = 0; b < full_blocks; ++b) {
            const float bonus = in_l2[b] ? 0.06f : (in_res[b] ? 0.03f : 0.0f);
            ranked.push_back({ combined[b] + bonus, (int32_t) b });
        }
        const size_t want = std::min((size_t) full_blocks, (size_t) (n_l2_blocks + n_res_rows));
        std::partial_sort(ranked.begin(), ranked.begin() + want, ranked.end(),
                [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) { return a.first > b.first; });

        // Choose L2 exact blocks first from ranked.
        std::vector<int32_t> pick_l2;
        std::vector<uint8_t> taken(full_blocks, 0);
        for (size_t i = 0; i < want && pick_l2.size() < n_l2_blocks; ++i) {
            const int32_t b = ranked[i].second;
            if (!taken[b]) { pick_l2.push_back(b); taken[b] = 1; }
        }
        if (was_bounded_swaps) {
            // Slow-loop bounded refresh: cap number of swapped L2 blocks per pass, with a small rotating exploration quota.
            std::vector<int32_t> old_valid;
            std::vector<uint8_t> in_old(full_blocks, 0);
            for (int32_t b : l2_slot_block) {
                if (b >= 0 && (uint32_t) b < full_blocks && !in_old[b]) { in_old[b] = 1; old_valid.push_back(b); }
            }
            std::vector<uint8_t> in_new(full_blocks, 0);
            for (int32_t b : pick_l2) if (b >= 0 && (uint32_t) b < full_blocks) in_new[b] = 1;

            std::vector<int32_t> newcomers, evictable;
            for (int32_t b : pick_l2) {
                if (b >= 0 && (uint32_t) b < full_blocks && !in_old[b]) newcomers.push_back(b);
            }
            std::sort(newcomers.begin(), newcomers.end(), [&](int32_t a, int32_t b) { return combined[a] != combined[b] ? combined[a] > combined[b] : a < b; });
            for (int32_t b : old_valid) if (!in_new[b]) evictable.push_back(b);
            std::sort(evictable.begin(), evictable.end(), [&](int32_t a, int32_t b) { return combined[a] != combined[b] ? combined[a] < combined[b] : a < b; });

            const size_t max_swaps = std::min((size_t) n_l2_blocks, std::max<size_t>((size_t) 4, (size_t) n_l2_blocks / 16));
            const size_t explore_k = std::min(max_swaps / 4, std::min((size_t) 8, evictable.size()));
            const size_t score_swaps = std::min(std::min(max_swaps - explore_k, newcomers.size()), evictable.size() - explore_k);

            std::vector<uint8_t> keep_old(full_blocks, 0);
            for (int32_t b : old_valid) keep_old[b] = 1;

            std::vector<int32_t> chosen_new;
            size_t ev_idx = 0;
            for (size_t k = 0; k < score_swaps && ev_idx < evictable.size() && k < newcomers.size(); ++k) {
                keep_old[evictable[ev_idx++]] = 0;
                chosen_new.push_back(newcomers[k]);
            }

            std::vector<int32_t> exp_new;
            size_t band_lo = std::min((size_t) full_blocks, (size_t) n_l2_blocks);
            size_t band_hi = std::min((size_t) full_blocks, std::max<size_t>((size_t) n_l2_blocks * 8, band_lo + 256));
            size_t band_w = band_hi > band_lo ? (band_hi - band_lo) : 1;
            std::vector<uint8_t> taken_final(full_blocks, 0);
            for (int32_t b : old_valid) if (keep_old[b]) taken_final[b] = 1;
            for (int32_t b : chosen_new) taken_final[b] = 1;

            size_t target_e = std::min(explore_k, evictable.size() - ev_idx);
            size_t probe_off = 0;
            while (exp_new.size() < target_e && probe_off < band_w * 2 && band_hi > band_lo) {
                const size_t rpos = band_lo + ((l2_slow_explore_cursor + probe_off) % band_w);
                if (rpos < ranked.size()) {
                    const int32_t b = ranked[rpos].second;
                    if (b >= 0 && (uint32_t) b < full_blocks && !taken_final[b]) {
                        keep_old[evictable[ev_idx++]] = 0;
                        exp_new.push_back(b);
                        taken_final[b] = 1;
                    }
                }
                ++probe_off;
            }
            if (band_w > 0) l2_slow_explore_cursor = (l2_slow_explore_cursor + explore_k) % band_w;

            std::vector<int32_t> final_pick;
            final_pick.reserve(n_l2_blocks);
            for (int32_t b : old_valid) if (keep_old[b]) final_pick.push_back(b);
            for (int32_t b : chosen_new) final_pick.push_back(b);
            for (int32_t b : exp_new) final_pick.push_back(b);
            pick_l2 = final_pick;
        }

        std::vector<int32_t> pick_res;
        for (size_t i = 0; i < want && pick_res.size() < n_res_rows; ++i) {
            const int32_t b = ranked[i].second;
            if (!taken[b]) { pick_res.push_back(b); taken[b] = 1; }
        }
        if (was_forced_warm) l2_real_q_valid = false;

        auto place_preserve = [](const std::vector<int32_t> & old_slots, const std::vector<int32_t> & picks, size_t n_slots) {
            std::vector<int32_t> out(n_slots, -1);
            std::vector<uint8_t> placed(picks.size(), 0);
            auto find_idx = [&](int32_t b) -> int {
                for (size_t i = 0; i < picks.size(); ++i) if (picks[i] == b) return (int) i;
                return -1;
            };
            for (size_t s = 0; s < n_slots; ++s) {
                if (s < old_slots.size() && old_slots[s] >= 0) {
                    int idx = find_idx(old_slots[s]);
                    if (idx >= 0 && !placed[idx]) { out[s] = picks[idx]; placed[idx] = 1; }
                }
            }
            size_t free_i = 0;
            for (size_t s = 0; s < n_slots; ++s) {
                if (out[s] != -1) continue;
                while (free_i < picks.size() && placed[free_i]) ++free_i;
                if (free_i < picks.size()) { out[s] = picks[free_i]; placed[free_i] = 1; }
            }
            return out;
        };

        l2_slot_block = place_preserve(l2_slot_block, pick_l2, n_l2_blocks);
        if (n_res_rows > 0) res_slot_block = place_preserve(res_slot_block, pick_res, n_res_rows);
        if (was_forced_warm) {
            l2_turn_frozen = true;
            LLAMA_LOG_INFO("%s: hkv L2 turn warmed and froze %zu L2 blocks (cold_n=%u)\n", __func__, l2_slot_block.size(), cold_n);
        }
    }

    // 3. Upload sinks, changed L2 blocks, changed residual moment rows, and any missing hot rows per layer.

    for (auto & tl : layers) {
        const uint32_t nk = hparams.n_embd_k_gqa(tl.il);
        const uint32_t nv = hparams.n_embd_v_gqa(tl.il);
        const size_t kr = ggml_row_size(type_k_stage, nk);
        const size_t vr = ggml_row_size(type_v_stage, nv);

        const uint32_t sink_n = tl.cache->sink_n();
        if (sink_n > tl.synced_sinks_n) {
            std::vector<float> sk, sv;
            tl.cache->get_sink_rows(sk, sv);
            const uint32_t s0 = tl.synced_sinks_n;
            std::vector<float> ksl(sk.begin() + (size_t) s0 * nk, sk.begin() + (size_t) sink_n * nk);
            std::vector<float> vsl(sv.begin() + (size_t) s0 * nv, sv.begin() + (size_t) sink_n * nv);
            std::vector<uint8_t> kb = pack_rows(type_k_stage, ksl, sink_n - s0, nk);
            std::vector<uint8_t> vb = pack_rows(type_v_stage, vsl, sink_n - s0, nv);
            ggml_backend_tensor_set(tl.k_stage, kb.data(), (size_t) s0 * kr, kb.size());
            ggml_backend_tensor_set(tl.v_stage, vb.data(), (size_t) s0 * vr, vb.size());
            tl.synced_sinks_n = sink_n;
        }

        if (tl.l2_gpu_slot_block.size() != n_l2_blocks) tl.l2_gpu_slot_block.assign(n_l2_blocks, -1);
        for (uint32_t s = 0; s < n_l2_blocks; ++s) {
            const int32_t b = l2_slot_block[s];
            if (b == tl.l2_gpu_slot_block[s]) continue;
            if (b >= 0) {
                const uint32_t r0 = (uint32_t) b * L2_BLOCK;
                const uint32_t r1 = std::min(cold_n, r0 + L2_BLOCK);
                if (r1 > r0) {
                    std::vector<float> ck, cv;
                    if (!tl.cache->decode_cold_records(r0, r1, ck, cv)) {
                        throw std::runtime_error("llama_memory_tiered: L2 slot upload decode failed");
                    }
                    const uint32_t n_b = r1 - r0;
                    std::vector<uint8_t> kb = pack_rows(type_k_stage, ck, n_b, nk);
                    std::vector<uint8_t> vb = pack_rows(type_v_stage, cv, n_b, nv);
                    ggml_backend_tensor_set(tl.k_stage, kb.data(), (size_t) (l2_base + s * L2_BLOCK) * kr, kb.size());
                    ggml_backend_tensor_set(tl.v_stage, vb.data(), (size_t) (l2_base + s * L2_BLOCK) * vr, vb.size());
                }
            }
            tl.l2_gpu_slot_block[s] = b;
        }

        if (n_res_rows > 0) {
            if (tl.res_gpu_block.size() != n_res_rows) tl.res_gpu_block.assign(n_res_rows, -1);
            for (uint32_t r = 0; r < n_res_rows; ++r) {
                const int32_t b = res_slot_block[r];
                if (b == tl.res_gpu_block[r]) continue;
                if (b >= 0 && (uint32_t) b < full_blocks) {
                    std::vector<float> km(tl.block_mean_k.begin() + (size_t) b * nk, tl.block_mean_k.begin() + (size_t) (b + 1) * nk);
                    std::vector<float> vm(tl.block_mean_v.begin() + (size_t) b * nk, tl.block_mean_v.begin() + (size_t) (b + 1) * nk);
                    std::vector<uint8_t> kb = pack_rows(type_k_stage, km, 1, nk);
                    std::vector<uint8_t> vb = pack_rows(type_v_stage, vm, 1, nv);
                    ggml_backend_tensor_set(tl.k_stage, kb.data(), (size_t) (res_base + r) * kr, kb.size());
                    ggml_backend_tensor_set(tl.v_stage, vb.data(), (size_t) (res_base + r) * vr, vb.size());
                }
                tl.res_gpu_block[r] = b;
            }
        }

        // Fallback: upload any active hot positions missing from GPU fixed modulo hot slots (e.g. after state restore).
        if (hot_vs[0].size() > 0 || !tl.row_hot_valid.empty()) {
            const uint32_t hk_rows = (uint32_t) (hot_ks[&tl - layers.data()].size() / nk);
            const uint32_t cache_next = tl.cache->next_pos();
            const uint32_t cache_hot_begin = (cache_next > hk_rows) ? (cache_next - hk_rows) : 0;
            for (uint32_t p = win_lo; p < prev_pos_end; ++p) {
                const uint32_t j = p % hot_span;
                const bool ok = (p < prev_pos_end && hot_slot_pos[j] == (llama_pos) p && tl.row_hot_valid[l2_hot_base + j]);
                if (!ok && p >= cache_hot_begin && p < cache_next) {
                    const size_t src_idx = (size_t) (p - cache_hot_begin) * nk;
                    std::vector<float> kr1(hot_ks[&tl - layers.data()].begin() + src_idx, hot_ks[&tl - layers.data()].begin() + src_idx + nk);
                    std::vector<float> vr1(hot_vs[&tl - layers.data()].begin() + src_idx, hot_vs[&tl - layers.data()].begin() + src_idx + nv);
                    std::vector<uint8_t> kb = pack_rows(type_k_stage, kr1, 1, nk);
                    std::vector<uint8_t> vb = pack_rows(type_v_stage, vr1, 1, nv);
                    ggml_backend_tensor_set(tl.k_stage, kb.data(), (size_t) (l2_hot_base + j) * kr, kb.size());
                    ggml_backend_tensor_set(tl.v_stage, vb.data(), (size_t) (l2_hot_base + j) * vr, vb.size());
                    hot_slot_pos[j] = (llama_pos) p;
                    tl.row_hot_valid[l2_hot_base + j] = 1;
                }
            }
        }
    }

    // 4. Current ubatch destination rows: fixed modulo hot slots, written by graph cpy_k/cpy_v during compute.
    std::vector<uint32_t> order(n_tokens);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return ubatch->pos[a] < ubatch->pos[b]; });

    std::vector<int64_t> tok_row(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t p = (uint32_t) ubatch->pos[i];
        const uint32_t slot_j = p % hot_span;
        const uint32_t row = l2_hot_base + slot_j;
        tok_row[i] = (int64_t) row;
        hot_slot_pos[slot_j] = (llama_pos) p;
        for (auto & tl : layers) tl.row_hot_valid[row] = 1;
    }

    last_l2_ub_rows_sorted.resize(n_tokens);
    for (uint32_t j = 0; j < n_tokens; ++j) last_l2_ub_rows_sorted[j] = (uint32_t) tok_row[order[j]];

    int64_t * kd = reinterpret_cast<int64_t *>(self_k_idxs->data);
    int64_t * vd = reinterpret_cast<int64_t *>(self_v_idxs->data);
    for (uint32_t i = 0; i < n_tokens; ++i) { kd[i] = tok_row[i]; vd[i] = tok_row[i]; }

    // 5. Mask: additive 0/-inf for exact tokens, additive log(n_b) for moment-residual summary rows.
    if (attn_mask.raw && attn_mask.raw->buffer && ggml_backend_buffer_is_host(attn_mask.raw->buffer)) {
        ggml_tensor * dst = attn_mask.raw;
        GGML_ASSERT(dst->ne[0] == (int64_t) n_stage);
        const uint32_t sink_n = layers[0].cache->sink_n();
        const uint32_t cold_pos_begin = layers[0].cache->cold_pos_begin();

        std::vector<llama_pos> kpos(n_stage, -1);
        std::vector<float> vbias(n_stage, -1.0f);
        for (uint32_t j = 0; j < sink_n && j < hkv_sink; ++j) kpos[j] = (llama_pos) j;

        for (uint32_t j = 0; j < hot_span; ++j) {
            const uint32_t row = l2_hot_base + j;
            const int64_t p = hot_slot_pos[j];
            bool valid = false;
            for (auto & tl : layers) {
                if (tl.row_hot_valid[row]) { valid = true; break; }
            }
            if (valid && p >= (int64_t) win_lo && p < (int64_t) ub_end_max) kpos[row] = (llama_pos) p;
        }

        for (uint32_t s = 0; s < n_l2_blocks; ++s) {
            const int32_t b = l2_slot_block[s];
            if (b < 0) continue;
            for (uint32_t j = 0; j < L2_BLOCK; ++j) {
                const uint32_t rec = (uint32_t) b * L2_BLOCK + j;
                if (rec < cold_n) kpos[l2_base + s * L2_BLOCK + j] = (llama_pos) (cold_pos_begin + rec);
            }
        }

        for (uint32_t r = 0; r < n_res_rows; ++r) {
            const int32_t b = res_slot_block[r];
            if (b < 0) continue;
            const uint32_t r0 = (uint32_t) b * L2_BLOCK;
            if (r0 >= cold_n) continue;
            const uint32_t n_b = std::min<uint32_t>(L2_BLOCK, cold_n - r0);
            vbias[res_base + r] = std::log((float) n_b); // additive log(n_b) makes softmax weight = n_b * exp(q.mu)
        }

        const bool causal = causal_attn;
        if (dst->type == GGML_TYPE_F16) {
            std::vector<float> frow(n_stage);
            ggml_fp16_t * out = reinterpret_cast<ggml_fp16_t *>(dst->data);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const llama_pos qp = ubatch->pos[t];
                for (uint32_t j = 0; j < n_stage; ++j) {
                    if (kpos[j] >= 0) frow[j] = (!causal || kpos[j] <= qp) ? 0.0f : -INFINITY;
                    else frow[j] = (vbias[j] >= 0.0f) ? vbias[j] : -INFINITY;
                }
                ggml_fp32_to_fp16_row(frow.data(), out + t * n_stage, n_stage);
            }
        } else {
            float * out = reinterpret_cast<float *>(dst->data);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const llama_pos qp = ubatch->pos[t];
                for (uint32_t j = 0; j < n_stage; ++j) {
                    if (kpos[j] >= 0) out[t * n_stage + j] = (!causal || kpos[j] <= qp) ? 0.0f : -INFINITY;
                    else out[t * n_stage + j] = (vbias[j] >= 0.0f) ? vbias[j] : -INFINITY;
                }
            }
        }
    }
}

llama_memory_tiered_context::llama_memory_tiered_context(llama_memory_status status) : status(status) {}

llama_memory_tiered_context::llama_memory_tiered_context(
        llama_memory_tiered * kv,
        std::unique_ptr<llama_memory_context_i> ctx_swa,
        bool full) :
    status(ctx_swa->get_status()),
    kv(kv),
    ctx_swa_owned(std::move(ctx_swa)),
    ctx_swa(static_cast<llama_kv_cache_context *>(ctx_swa_owned.get())),
    full(full) {
    if (full) {
        n_kv = kv->get_n_stage();
    }
}

bool llama_memory_tiered_context::next() {
    if (full || !ctx_swa) {
        return false;
    }
    return ctx_swa->next();
}

bool llama_memory_tiered_context::apply() {
    if (full) {
        return true;
    }
    if (!ctx_swa || !ctx_swa->apply()) {
        status = LLAMA_MEMORY_STATUS_FAILED_COMPUTE;
        return false;
    }
    update_n_kv();
    int64_t maxp = 0;
    const auto & ub = ctx_swa->get_ubatch();
    for (uint32_t i = 0; i < ub.n_tokens; ++i) maxp = std::max(maxp, static_cast<int64_t>(ub.pos[i]) + 1);
    if (maxp > (int64_t) kv->get_n_ctx_limit() || n_kv > kv->get_n_stage()) {
        status = LLAMA_MEMORY_STATUS_FAILED_COMPUTE;
        return false;
    }
    return true;
}

void llama_memory_tiered_context::refresh() {
    if (full || !ctx_swa) {
        return;
    }
    update_n_kv();
}

void llama_memory_tiered_context::update_n_kv() {
    const auto & ub = ctx_swa->get_ubatch();
    if (kv->is_l2_mode()) {
        n_prev_cur = kv->get_n_cached();
        n_kv = kv->get_n_stage();
        return;
    }
    int64_t minp = INT64_MAX, maxp = 0;
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        minp = std::min(minp, static_cast<int64_t>(ub.pos[i]));
        maxp = std::max(maxp, static_cast<int64_t>(ub.pos[i]) + 1);
    }
    n_prev_cur = (ub.n_tokens > 0 && minp >= 0) ? static_cast<uint32_t>(minp) : kv->get_n_cached();
    const uint32_t n_total = (ub.n_tokens > 0) ? std::max(n_prev_cur + ub.n_tokens, static_cast<uint32_t>(maxp)) : n_prev_cur;
    n_kv = std::min(kv->get_n_stage(), GGML_PAD(std::max<uint32_t>(256, n_total), 256));
}

void llama_memory_tiered_context::post_ubatch(llama_context * lctx) {
    if (full || !ctx_swa || status != LLAMA_MEMORY_STATUS_SUCCESS) {
        return;
    }
    kv->post_ubatch_append(lctx, ctx_swa->get_ubatch(), n_prev_cur);
}

const llama_ubatch & llama_memory_tiered_context::get_ubatch() const {
    return ctx_swa->get_ubatch();
}

const llama_kv_cache_context * llama_memory_tiered_context::get_swa_ctx() const {
    return ctx_swa;
}

ggml_tensor * llama_memory_tiered_context::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    return kv->get_k(ctx, il, n_kv);
}

ggml_tensor * llama_memory_tiered_context::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    return kv->get_v(ctx, il, n_kv);
}

ggml_tensor * llama_memory_tiered_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il);
}

ggml_tensor * llama_memory_tiered_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il);
}

void llama_memory_tiered_context::set_inputs_tiered(
        ggml_tensor * self_k_idxs, ggml_tensor * self_v_idxs, const llm_attn_mask & attn_mask, const llama_ubatch * ubatch) const {
    kv->prepare_tiered_inputs(self_k_idxs, self_v_idxs, attn_mask, ubatch, n_prev_cur, n_kv);
}
