// HorizonKV tiered cache unit tests — C++ port of horizonkv/torch_gqa.py tests.
// No model is loaded; the cache is a pure primitive driven with synthetic
// float K/V rows. Run via ctest (label: behavior).

#include "llama-tiered-cache.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++failures; \
    } \
} while (0)

static void fill_token(std::vector<float> & row, float base) {
    for (size_t i = 0; i < row.size(); ++i) {
        row[i] = base + static_cast<float>(i % 16) * 0.1f;
    }
}

int main() {
    namespace fs = std::filesystem;

    // 1. Sinks + hot ring, no disk archive.
    {
        llama_tiered_cache_params p;
        p.n_kv = 2; p.head_dim = 8; p.hot_window = 4; p.sink = 2; p.use_l4 = false;
        llama_tiered_cache c(p);
        std::vector<float> k(16), v(16);
        for (uint32_t t = 0; t < 6; ++t) {
            fill_token(k, 1.0f * t); fill_token(v, 10.0f + t);
            c.append(k.data(), v.data());
        }
        CHECK(c.size() == 6);
        CHECK(c.sink_n() == 2);
        CHECK(c.hot_n() == 4);
        CHECK(c.cold_n() == 0);
        std::vector<float> kg, vg; std::vector<uint32_t> pos;
        CHECK(c.gather(kg, vg, pos));
        CHECK(kg.size() == 6 * 16);
        CHECK(pos.size() == 6);
        for (uint32_t i = 0; i < 6; ++i) CHECK(pos[i] == i);
        // First token's first element: base 0 + 0*0.1 = 0.0
        CHECK(std::fabs(kg[0] - 0.0f) < 1e-6f);
        // Last token (t=5): first element = 5.0
        CHECK(std::fabs(kg[5 * 16] - 5.0f) < 1e-6f);
    }

    // 2. Spill to int8 disk cold archive.
    {
        fs::path dir = fs::current_path() / "tiered-cache-test-tmp";
        fs::remove_all(dir);
        llama_tiered_cache_params p;
        p.n_kv = 2; p.head_dim = 8; p.hot_window = 3; p.sink = 2; p.use_l4 = true;
        p.disk_dir = dir.string(); p.layer_idx = 7;
        llama_tiered_cache c(p);
        std::vector<float> k(16), v(16);
        std::vector<std::vector<float>> orig_k, orig_v;
        for (uint32_t t = 0; t < 8; ++t) {
            fill_token(k, 1.0f * t); fill_token(v, 10.0f + t);
            orig_k.push_back(k); orig_v.push_back(v);
            c.append(k.data(), v.data());
        }
        CHECK(c.size() == 8);
        CHECK(c.sink_n() == 2);
        CHECK(c.hot_n() == 3);
        CHECK(c.cold_n() == 3); // 8 - 2 sinks - 3 hot
        CHECK(fs::exists(dir / "layer_07.kv"));
        std::vector<float> kg, vg; std::vector<uint32_t> pos;
        CHECK(c.gather(kg, vg, pos));
        CHECK(pos.size() == 8);
        for (uint32_t i = 0; i < 8; ++i) CHECK(pos[i] == i);
        // Cold tokens (positions 2,3,4) must be close to originals (int8 error).
        for (uint32_t t = 2; t <= 4; ++t) {
            for (size_t e = 0; e < 16; ++e) {
                CHECK(std::fabs(kg[t * 16 + e] - orig_k[t][e]) < 0.05f);
                CHECK(std::fabs(vg[t * 16 + e] - orig_v[t][e]) < 0.05f);
            }
        }
        // Hot tokens (positions 5,6,7) must be exact.
        for (uint32_t t = 5; t <= 7; ++t) {
            for (size_t e = 0; e < 16; ++e) {
                CHECK(kg[t * 16 + e] == orig_k[t][e]);
                CHECK(vg[t * 16 + e] == orig_v[t][e]);
            }
        }
        c.clear();
        CHECK(c.size() == 0);
        CHECK(!fs::exists(dir / "layer_07.kv"));
        fs::remove_all(dir);
    }

    // 3. Quantize / dequantize round-trip.
    {
        std::vector<float> x = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f };
        std::vector<int8_t> q; std::vector<uint16_t> mins, scales;
        llama_tiered_quantize(x.data(), 1, 8, q, mins, scales);
        std::vector<float> out(8);
        llama_tiered_dequantize(q.data(), mins.data(), scales.data(), 1, 8, out.data());
        float max_err = 0.0f;
        for (size_t i = 0; i < 8; ++i) max_err = std::max(max_err, std::fabs(out[i] - x[i]));
        CHECK(max_err < 0.02f);
        // Constant head: min == max must not divide by zero.
        std::vector<float> flat(8, 1.5f);
        llama_tiered_quantize(flat.data(), 1, 8, q, mins, scales);
        llama_tiered_dequantize(q.data(), mins.data(), scales.data(), 1, 8, out.data());
        for (size_t i = 0; i < 8; ++i) CHECK(std::fabs(out[i] - 1.5f) < 0.01f);
    }

    // 4. Glimmer dimensions: 2 KV heads, head_dim 128, hot_window 512, sink 4.
    {
        llama_tiered_cache_params p;
        p.n_kv = 2; p.head_dim = 128; p.hot_window = 512; p.sink = 4; p.use_l4 = false;
        llama_tiered_cache c(p);
        // (4 + 512) * 2 * (2 * 128 * 4) bytes
        CHECK(c.resident_bytes() == static_cast<size_t>(516) * 2 * 1024);
        CHECK(c.record_size() == 2 * (2 * 128 + 4 * 2));
        std::vector<float> k(256, 0.25f), v(256, -0.5f);
        c.append(k.data(), v.data());
        CHECK(c.size() == 1);
        CHECK(c.sink_n() == 1);
    }

    // 5. fp16 cold archive: near-lossless spill, disk reload via state, and tail truncation.
    {
        fs::path dir = fs::current_path() / "tiered-cache-test-fp16";
        fs::remove_all(dir);
        llama_tiered_cache_params p;
        p.n_kv = 2; p.head_dim = 8; p.hot_window = 3; p.sink = 2; p.use_l4 = true;
        p.disk_dir = dir.string(); p.layer_idx = 3; p.cold_fp16 = true;
        std::vector<std::vector<float>> orig_k, orig_v;
        std::vector<float> ref_kg, ref_vg;
        std::vector<uint32_t> ref_pos;
        std::vector<uint8_t> state;
        {
            llama_tiered_cache c(p);
            for (uint32_t t = 0; t < 12; ++t) {
                std::vector<float> k(16), v(16);
                fill_token(k, 1.5f + 0.25f * t);
                fill_token(v, -3.0f + 0.5f * t);
                orig_k.push_back(k); orig_v.push_back(v);
                c.append(k.data(), v.data());
            }
            CHECK(c.size() == 12);
            CHECK(c.cold_n() == 7); // 12 - 2 sinks - 3 hot
            CHECK(c.record_size() == 64);
            CHECK(c.gather(ref_kg, ref_vg, ref_pos));
            CHECK(ref_pos.size() == 12);
            for (uint32_t t = 0; t < 12; ++t) {
                for (size_t e = 0; e < 16; ++e) {
                    CHECK(std::fabs(ref_kg[t * 16 + e] - orig_k[t][e]) < 0.02f);
                    CHECK(std::fabs(ref_vg[t * 16 + e] - orig_v[t][e]) < 0.02f);
                }
            }
            CHECK(c.save_state(state));
        }
        // First cache destructed above; now open a fresh cache on the same archive file.
        {
            llama_tiered_cache c2(p);
            CHECK(c2.load_state(state));
            std::vector<float> kg2, vg2; std::vector<uint32_t> pos2;
            CHECK(c2.gather(kg2, vg2, pos2));
            CHECK(kg2 == ref_kg && vg2 == ref_vg && pos2 == ref_pos);

            CHECK(c2.truncate(8));
            CHECK(c2.size() == 8 && c2.cold_n() == 3 && c2.hot_n() == 3 && c2.sink_n() == 2);
            CHECK(c2.gather(kg2, vg2, pos2));
            CHECK(pos2.size() == 8);
            for (uint32_t t = 0; t < 8; ++t) {
                CHECK(pos2[t] == t);
                for (size_t e = 0; e < 16; ++e) {
                    CHECK(std::fabs(kg2[t * 16 + e] - orig_k[t][e]) < 0.02f);
                }
            }

            for (uint32_t t = 8; t < 14; ++t) {
                std::vector<float> k(16), v(16);
                fill_token(k, 1.5f + 0.25f * t);
                fill_token(v, -3.0f + 0.5f * t);
                c2.append(k.data(), v.data());
            }
            CHECK(c2.truncate(1));
            CHECK(c2.size() == 1 && c2.cold_n() == 0 && c2.hot_n() == 0 && c2.sink_n() == 1);
            CHECK(c2.gather(kg2, vg2, pos2));
            CHECK(pos2.size() == 1);
            for (size_t e = 0; e < 16; ++e) CHECK(std::fabs(kg2[e] - orig_k[0][e]) < 1e-4f);
        }
        fs::remove_all(dir);
    }

    if (failures == 0) {
        std::printf("test-tiered-cache: all checks passed\n");
        return 0;
    }
    std::printf("test-tiered-cache: %d failures\n", failures);
    return 1;
}
