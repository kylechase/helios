#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "server.hpp"

namespace halo {

// Apply repetition, frequency, and presence penalties to a top-K logit slice,
// writing re-sorted (descending) logits and token IDs into out_v / out_id.
// Follows standard OpenAI (presence/frequency) + Keskar/CTRL (repetition) semantics.
inline void apply_penalties_topK(
    const float* in_v, const int32_t* in_id, int n,
    float presence_penalty, float frequency_penalty, float repetition_penalty,
    const std::unordered_map<int32_t, int>& counts,
    float* out_v, int32_t* out_id)
{
    const bool use_rep = (repetition_penalty > 0.0f && std::fabs(repetition_penalty - 1.0f) > 1e-5f);
    for (int i = 0; i < n; ++i) {
        float v = in_v[i];
        int32_t id = in_id[i];
        auto it = counts.find(id);
        if (it != counts.end() && it->second > 0) {
            int c = it->second;
            if (use_rep) {
                v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
            }
            v -= frequency_penalty * float(c);
            v -= presence_penalty;
        }
        out_v[i] = v;
        out_id[i] = id;
    }
    // Insertion sort descending by logit value (n <= 32 -> ~50 ns)
    for (int i = 1; i < n; ++i) {
        float kv = out_v[i];
        int32_t ki = out_id[i];
        int j = i - 1;
        while (j >= 0 && out_v[j] < kv) {
            out_v[j + 1] = out_v[j];
            out_id[j + 1] = out_id[j];
            --j;
        }
        out_v[j + 1] = kv;
        out_id[j + 1] = ki;
    }
}

// Top-K softmax + min_p + top_p probability builder on CPU (vals sorted descending, n_cand <= 32).
inline int build_probs_topK_filtered(
    const float* vals, const int32_t* ids, int n_cand,
    float temp, int top_k, float top_p, float min_p, float probs[32])
{
    if (n_cand <= 0) {
        for (int i = 0; i < 32; ++i) probs[i] = 0.0f;
        return 0;
    }
    if (temp <= 0.0f) {
        probs[0] = 1.0f;
        for (int i = 1; i < 32; ++i) probs[i] = 0.0f;
        return 1;
    }
    int K = std::min(n_cand, (top_k > 0 && top_k < 32) ? top_k : 32);
    float mx = vals[0];
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = std::exp((vals[i] - mx) / temp);
        sum += probs[i];
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < K; ++i) probs[i] *= inv;
    for (int i = K; i < 32; ++i) probs[i] = 0.0f;

    // min_p filter (relative to peak probability probs[0], applied before top_p)
    if (min_p > 0.0f && min_p < 1.0f && K > 1) {
        float thresh = min_p * probs[0];
        int cut = 1; // always preserve at least the top token
        while (cut < K && probs[cut] >= thresh) ++cut;
        if (cut < K) {
            float nsum = 0.0f;
            for (int i = 0; i < cut; ++i) nsum += probs[i];
            for (int i = cut; i < 32; ++i) probs[i] = 0.0f;
            if (nsum > 0.0f) for (int i = 0; i < cut; ++i) probs[i] /= nsum;
            K = cut;
        }
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int cut = K;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
        float nsum = 0.0f;
        for (int i = 0; i < cut; ++i) nsum += probs[i];
        for (int i = cut; i < 32; ++i) probs[i] = 0.0f;
        if (nsum > 0.0f) for (int i = 0; i < cut; ++i) probs[i] /= nsum;
        K = cut;
    }
    (void)ids;
    return K;
}

// Compute OpenAI-compatible TokenLogprobInfo from top-K logits (T=1.0 log-softmax).
inline TokenLogprobInfo compute_token_logprob_from_topK(
    const float* vals, const int32_t* ids, int n,
    int32_t chosen_id, int top_n,
    const std::function<std::string(int32_t)>& decode_fn)
{
    TokenLogprobInfo info;
    info.token = decode_fn(chosen_id);
    if (n <= 0) {
        info.logprob = 0.0f;
        return info;
    }
    double mx = double(vals[0]);
    double sum_exp = 0.0;
    for (int i = 0; i < n; ++i) sum_exp += std::exp(double(vals[i]) - mx);
    double log_z = mx + std::log(std::max(sum_exp, 1e-30));

    bool found = false;
    for (int i = 0; i < n; ++i) {
        if (ids[i] == chosen_id) {
            info.logprob = float(double(vals[i]) - log_z);
            found = true;
            break;
        }
    }
    if (!found) {
        info.logprob = float(double(vals[n - 1]) - log_z - 1.0);
    }
    int k_out = std::min(n, std::clamp(top_n, 0, 20));
    info.top_logprobs.reserve(size_t(k_out));
    for (int i = 0; i < k_out; ++i) {
        TopLogprobEntry e;
        e.token = decode_fn(ids[i]);
        e.logprob = float(double(vals[i]) - log_z);
        info.top_logprobs.push_back(std::move(e));
    }
    return info;
}

// Streaming-safe stop sequence matcher with suffix holdback so stop sequences
// (even split across multiple tokens) are never leaked to SSE streams.
struct StopSequenceFilter {
    std::vector<std::string> stops;
    std::string buf;

    void reset(const std::vector<std::string>& stop_seqs) {
        stops.clear();
        for (const auto& s : stop_seqs) {
            if (!s.empty()) stops.push_back(s);
        }
        buf.clear();
    }

    bool active() const { return !stops.empty(); }
    const std::string& pending() const { return buf; }

    struct Result {
        std::string emit;
        bool stopped = false;
    };

    Result push(const std::string& piece) {
        Result r;
        if (stops.empty()) {
            r.emit = piece;
            return r;
        }
        buf += piece;
        size_t hit = std::string::npos;
        for (const auto& sw : stops) {
            size_t p = buf.find(sw);
            if (p != std::string::npos && p < hit) hit = p;
        }
        if (hit != std::string::npos) {
            if (hit > 0) r.emit = buf.substr(0, hit);
            buf.clear();
            r.stopped = true;
            return r;
        }
        size_t hold = 0;
        for (const auto& sw : stops) {
            if (sw.size() <= 1) continue;
            size_t max_k = std::min(buf.size(), sw.size() - 1);
            for (size_t k = max_k; k >= 1; --k) {
                if (k <= hold) break;
                if (buf.compare(buf.size() - k, k, sw, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        if (buf.size() > hold) {
            size_t emit_n = buf.size() - hold;
            r.emit = buf.substr(0, emit_n);
            buf.erase(0, emit_n);
        }
        return r;
    }

    std::string flush() {
        std::string out = std::move(buf);
        buf.clear();
        return out;
    }
};

} // namespace halo
