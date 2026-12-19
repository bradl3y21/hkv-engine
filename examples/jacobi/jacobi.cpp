// Block Jacobi greedy decoding for the fork's layer-major engine.
//
// A block of K tokens is refined until the target model's argmax at every
// position matches the block. The fixed point is exactly the greedy sequence,
// so this is lossless. Each iteration is one prefill-like batch.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int32_t argmax(const float * p, int32_t n) {
    int32_t best = 0;
    float   v    = p[0];
    for (int32_t i = 1; i < n; ++i) {
        if (p[i] > v) {
            v    = p[i];
            best = i;
        }
    }
    return best;
}

// copy the tokens after the most recent earlier occurrence of the last n tokens
static std::vector<llama_token> ngram_guess(const std::vector<llama_token> & hist, int K, int n) {
    std::vector<llama_token> g(K, hist.back());
    if ((int) hist.size() < n + 2) {
        return g;
    }
    const size_t end = hist.size() - n;
    for (size_t i = end; i-- > 0; ) {
        bool same = true;
        for (int j = 0; j < n; ++j) {
            if (hist[i + j] != hist[end + j]) {
                same = false;
                break;
            }
        }
        if (!same) {
            continue;
        }
        for (int j = 0; j < K; ++j) {
            const size_t src = i + n + j;
            if (src >= hist.size()) {
                break;
            }
            g[j] = hist[src];
        }
        return g;
    }
    return g;
}

int main(int argc, char ** argv) {
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    if (!init || !init->model() || !init->context()) {
        LOG_ERR("%s: failed to load model or context\n", __func__);
        return 1;
    }

    llama_model   * model = init->model();
    llama_context * ctx   = init->context();

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t       n_ctx   = (int32_t) llama_n_ctx(ctx);

    const int K        = getenv("JACOBI_K")     ? atoi(getenv("JACOBI_K"))     : 512;
    const int n_iter   = getenv("JACOBI_ITERS") ? atoi(getenv("JACOBI_ITERS")) : 64;
    const int n_target = getenv("JACOBI_TOKENS")? atoi(getenv("JACOBI_TOKENS")): 1024;
    const int n_ngram  = getenv("JACOBI_N")     ? atoi(getenv("JACOBI_N"))     : 5;

    if (K < 2 || K > (int) llama_n_batch(ctx) || K > n_ctx / 2) {
        LOG_ERR("%s: bad block size %d (batch %u, ctx %d)\n", __func__, K, llama_n_batch(ctx), n_ctx);
        return 1;
    }

    const common_context_seq_rm_type rm_type = common_context_can_seq_rm(ctx);
    const bool use_seq_rm = rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    LOG_INF("%s: block %d, batch %u, ubatch %u, seq_rm type %d\n",
            __func__, K, llama_n_batch(ctx), llama_n_ubatch(ctx), (int) rm_type);

    std::vector<llama_token> inp = common_tokenize(ctx, params.prompt, true, true);
    if (inp.empty()) {
        LOG_ERR("%s: empty prompt\n", __func__);
        return 1;
    }
    if ((int) inp.size() + K + 2 > n_ctx) {
        LOG_ERR("%s: prompt too long (%d + %d > %d)\n", __func__, (int) inp.size(), K, n_ctx);
        return 1;
    }

    LOG_INF("%s: prompt %d tokens\n", __func__, (int) inp.size());

    const auto t_prompt0 = std::chrono::steady_clock::now();

    // prompt, last token output only
    {
        common_batch b(ctx);
        for (size_t i = 0; i < inp.size(); ++i) {
            b.add(inp[i], (llama_pos) i, 0, i + 1 == inp.size());
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            LOG_ERR("%s: prompt decode failed\n", __func__);
            return 1;
        }
    }

    const auto t_prompt1 = std::chrono::steady_clock::now();

    float * last_logits = llama_get_logits_ith(ctx, (int32_t) inp.size() - 1);
    if (last_logits == nullptr) {
        last_logits = llama_get_logits(ctx);
    }
    if (last_logits == nullptr) {
        LOG_ERR("%s: no logits for the prompt tail\n", __func__);
        return 1;
    }
    llama_token first = argmax(last_logits, n_vocab);

    std::vector<llama_token> history = inp;
    int32_t n_past = (int32_t) inp.size();
    int32_t n_done = 0;

    std::string out;

    LOG_INF("%s: prompt decode %.2fs, first token %d\n", __func__,
            std::chrono::duration<double>(t_prompt1 - t_prompt0).count(), first);

    // verify a supplied draft in one long target batch
    const char * draft_path = getenv("JACOBI_DRAFT");
    if (draft_path != nullptr && *draft_path != '\0') {
        std::ifstream f(draft_path, std::ios::binary);
        if (!f) {
            LOG_ERR("%s: cannot open draft %s\n", __func__, draft_path);
            return 1;
        }
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<llama_token> draft = common_tokenize(ctx, text, false, true);
        if (draft.empty()) {
            LOG_ERR("%s: empty draft\n", __func__);
            return 1;
        }
        if (n_past + (int32_t) draft.size() + 2 > n_ctx) {
            LOG_ERR("%s: draft too long (%d + %zu > %d)\n", __func__, n_past, draft.size(), n_ctx);
            return 1;
        }

        const auto t_draft0 = std::chrono::steady_clock::now();
        {
            common_batch b(ctx);
            for (size_t i = 0; i < draft.size(); ++i) {
                b.add(draft[i], (llama_pos) (n_past + i), 0, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                LOG_ERR("%s: draft decode failed\n", __func__);
                return 1;
            }
        }
        const auto t_draft1 = std::chrono::steady_clock::now();

        int accepted = 0;
        llama_token pred = first;
        if (draft[0] == pred) {
            accepted = 1;
            for (size_t i = 0; i + 1 < draft.size(); ++i) {
                const float * lg = llama_get_logits_ith(ctx, (int32_t) i);
                if (lg == nullptr) {
                    LOG_ERR("%s: no logits at draft position %zu\n", __func__, i);
                    return 1;
                }
                pred = argmax(lg, n_vocab);
                if (draft[i + 1] != pred) {
                    break;
                }
                accepted++;
            }
        }

        const double draft_secs = std::chrono::duration<double>(t_draft1 - t_draft0).count();
        const double total_secs = std::chrono::duration<double>(t_draft1 - t_prompt0).count();
        LOG_INF("%s: VERIFY draft=%zu accepted=%d first=%d draft_s=%.2f total_s=%.2f draft_tok_s=%.2f total_tok_s=%.2f\n",
                __func__, draft.size(), accepted, (int) first, draft_secs, total_secs,
                draft_secs > 0 ? accepted / draft_secs : 0.0,
                total_secs > 0 ? accepted / total_secs : 0.0);
        return 0;
    }

    const auto t_gen0 = std::chrono::steady_clock::now();

    int32_t block_idx = 0;
    while (n_done < n_target) {
        const int kb = std::min(K, n_target - n_done);
        if (n_past + kb + 2 > n_ctx) {
            break;
        }

        std::vector<llama_token> guess = ngram_guess(history, kb, n_ngram);
        guess[0] = first;

        common_prompt_checkpoint ckpt;
        if (!use_seq_rm) {
            ckpt.update_pos(n_past,
                    llama_memory_seq_pos_min(llama_get_memory(ctx), 0),
                    llama_memory_seq_pos_max(llama_get_memory(ctx), 0));
            ckpt.update_tgt(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }

        int  iters     = 0;
        bool converged = false;
        llama_token next_first = first;

        const auto t_block0 = std::chrono::steady_clock::now();

        for (; iters < n_iter; ++iters) {
            if (iters > 0) {
                if (use_seq_rm) {
                    llama_memory_seq_rm(llama_get_memory(ctx), 0, n_past, n_past + kb);
                } else if (!ckpt.load_tgt(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                    LOG_ERR("%s: checkpoint restore failed\n", __func__);
                    return 1;
                }
                LOG_INF("%s: rollback iter %d pos_max=%d\n", __func__, iters,
                        (int) llama_memory_seq_pos_max(llama_get_memory(ctx), 0));
            }

            common_batch b(ctx);
            for (int i = 0; i < kb; ++i) {
                b.add(guess[i], (llama_pos) (n_past + i), 0, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                LOG_ERR("%s: block decode failed at iter %d\n", __func__, iters);
                return 1;
            }

            bool changed = false;
            int  n_changed = 0;
            for (int i = 0; i + 1 < kb; ++i) {
                const float * lg = llama_get_logits_ith(ctx, i);
                if (lg == nullptr) {
                    LOG_ERR("%s: no logits at block %d\n", __func__, i);
                    return 1;
                }
                const llama_token id = argmax(lg, n_vocab);
                if (guess[i + 1] != id) {
                    guess[i + 1] = id;
                    changed = true;
                    n_changed++;
                }
            }
            LOG_INF("%s: iter %d changed %d\n", __func__, iters, n_changed);

            const float * lg_last = llama_get_logits_ith(ctx, kb - 1);
            next_first = lg_last ? argmax(lg_last, n_vocab) : guess[kb - 1];

            if (!changed) {
                converged = true;
                ++iters;
                break;
            }
        }

        const auto t_block1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t_block1 - t_block0).count();

        LOG_INF("%s: block %d K=%d iter=%d conv=%d %.3fs %.1f tok/s\n",
                __func__, block_idx, kb, iters, (int) converged, secs, secs > 0 ? kb / secs : 0.0);

        if (!converged) {
            LOG_ERR("%s: block did not converge in %d iterations\n", __func__, n_iter);
            return 2;
        }

        // the last decode left the KV cache with the fixed-point block
        for (int i = 0; i < kb; ++i) {
            history.push_back(guess[i]);
            out += common_token_to_piece(ctx, guess[i]);
            n_done++;
            if (llama_vocab_is_eog(vocab, guess[i])) {
                n_done = n_target;
                break;
            }
        }
        n_past += kb;
        first   = next_first;
        block_idx++;
    }

    const auto t_gen1 = std::chrono::steady_clock::now();
    const double gen_secs = std::chrono::duration<double>(t_gen1 - t_gen0).count();

    printf("%s", out.c_str());
    fflush(stdout);

    LOG_INF("%s: done %d tokens in %.2fs, %.2f tok/s, blocks %d\n",
            __func__, n_done, gen_secs, gen_secs > 0 ? n_done / gen_secs : 0.0, block_idx);

    return 0;
}
