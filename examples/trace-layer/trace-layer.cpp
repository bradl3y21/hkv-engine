#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct trace_state {
    FILE * out = nullptr;
    FILE * manifest = nullptr;
    uint64_t offset = 0;
    uint64_t records = 0;
    std::vector<int> detail_layers;
};

static bool trace_selected(const trace_state & st, const char * name) {
    if (!name) {
        return false;
    }
    const std::string n = name;
    if (n.find("ffn_moe_logits-") == 0 ||
        n.find("ffn_moe_topk-") == 0 ||
        n.find("ffn_moe_weights-") == 0) {
        return true;
    }
    int layer = -1;
    for (const char * prefix : {"ffn_moe_out-", "ffn_moe_down-", "ffn_moe_inp-"}) {
        if (n.find(prefix) == 0) {
            const char * p = name + std::strlen(prefix);
            char * end = nullptr;
            const long value = std::strtol(p, &end, 10);
            if (end && *end == '\0') {
                layer = (int) value;
            }
        }
    }
    if (layer < 0) {
        return false;
    }
    for (int selected : st.detail_layers) {
        if (selected == layer) {
            return true;
        }
    }
    return false;
}

static bool trace_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (trace_state *) user_data;
    if (ask) {
        return trace_selected(*st, t->name);
    }
    if (!st->out || !st->manifest || !t->name) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> data(nbytes);
    ggml_backend_tensor_get(t, data.data(), 0, nbytes);

    const uint32_t name_len = (uint32_t) std::strlen(t->name);
    const int32_t ne[4] = { (int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3] };
    const int32_t type = (int32_t) t->type;
    const uint64_t size = (uint64_t) nbytes;

    std::fwrite(&name_len, sizeof(name_len), 1, st->out);
    std::fwrite(t->name, 1, name_len, st->out);
    std::fwrite(ne, sizeof(ne), 1, st->out);
    std::fwrite(&type, sizeof(type), 1, st->out);
    std::fwrite(&size, sizeof(size), 1, st->out);
    std::fwrite(data.data(), 1, nbytes, st->out);

    std::fprintf(st->manifest,
        "{\"offset\":%llu,\"name\":\"%s\",\"ne\":[%d,%d,%d,%d],\"type\":%d,\"bytes\":%llu}\n",
        (unsigned long long) st->offset, t->name, ne[0], ne[1], ne[2], ne[3], type, (unsigned long long) size);

    st->offset += sizeof(name_len) + name_len + sizeof(ne) + sizeof(type) + sizeof(size) + nbytes;
    st->records++;
    return true;
}

static bool trace_one(llama_context * ctx, const std::string & prompt, trace_state & st) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<llama_token> tokens = common_tokenize(ctx, prompt, add_bos, true);
    if (tokens.empty()) {
        return false;
    }
    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s : llama_process failed\n", __func__);
        return false;
    }
    return true;
}

static bool run(llama_context * ctx, const common_params & params, trace_state & st) {
    const char * prompts_env = std::getenv("TRACE_PROMPTS");
    if (!prompts_env || !*prompts_env) {
        LOG_INF("trace: single prompt, %zu chars\n", params.prompt.size());
        return trace_one(ctx, params.prompt, st);
    }

    std::ifstream file(prompts_env);
    if (!file) {
        LOG_ERR("cannot open TRACE_PROMPTS=%s\n", prompts_env);
        return false;
    }
    const char * start_env = std::getenv("TRACE_START");
    const char * max_env = std::getenv("TRACE_MAX_PROMPTS");
    const size_t start = start_env ? (size_t) std::strtoull(start_env, nullptr, 10) : 0;
    const size_t max_prompts = max_env ? (size_t) std::strtoull(max_env, nullptr, 10) : SIZE_MAX;

    std::string line;
    size_t seen = 0;
    size_t count = 0;
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        if (seen++ < start) {
            continue;
        }
        if (!trace_one(ctx, line, st)) {
            LOG_ERR("trace failed at prompt %zu\n", start + count);
            return false;
        }
        count++;
        if (count >= max_prompts) {
            break;
        }
    }
    LOG_INF("trace: processed %zu prompts from offset %zu\n", count, start);
    return count > 0;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    const char * dir_env = std::getenv("TRACE_DIR");
    const std::string dir = dir_env ? dir_env : "trace";
    const std::string bin_path = dir + "/trace.bin";
    const std::string manifest_path = dir + "/manifest.jsonl";

    trace_state st;
    const char * layers_env = std::getenv("TRACE_LAYERS");
    const std::string layers = layers_env ? layers_env : "20,45";
    size_t start = 0;
    while (start < layers.size()) {
        const size_t end = layers.find(',', start);
        const std::string part = layers.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!part.empty()) {
            st.detail_layers.push_back(std::atoi(part.c_str()));
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    LOG_INF("trace: detail layers = %s\n", layers.c_str());
    st.out = std::fopen(bin_path.c_str(), "wb");
    st.manifest = std::fopen(manifest_path.c_str(), "w");
    if (!st.out || !st.manifest) {
        LOG_ERR("failed to open trace outputs in %s\n", dir.c_str());
        return 1;
    }

    params.cb_eval = trace_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * ctx = llama_init->context();
    auto * model = llama_init->model();
    if (!ctx || !model) {
        LOG_ERR("failed to init\n");
        return 1;
    }

    const bool ok = run(ctx, params, st);
    llama_perf_context_print(ctx);

    std::fclose(st.out);
    std::fclose(st.manifest);
    llama_backend_free();
    return ok ? 0 : 1;
}
