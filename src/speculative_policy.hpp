#pragma once
// Adaptive Draft-Depth Controller & O(1) Resume-Window Prompt Lookup
// Adapted from Gufo's MIT-licensed PromptLookup & DFlashLengthController (gufo-org/gufo)
// for Helios's native Qwen4 blk.40 MTP head and gfx1151 HIP-graph verification costs.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace halo {

class ResumePromptLookup {
public:
    static constexpr size_t kKeyTokens       = 3;
    static constexpr size_t kGreedyMinMatch  = 4;
    static constexpr size_t kSampledMinMatch = 14;
    static constexpr size_t kResumeMinMatch  = 4;
    static constexpr size_t kMaxMatch        = 64;
    static constexpr size_t kMaxCandidates   = 16;
    static constexpr size_t kResumeWindow    = 512;
    static constexpr size_t kResumeBack      = 8;
    static constexpr size_t kNoResume        = std::numeric_limits<size_t>::max();

    struct Bucket {
        std::array<uint32_t, kMaxCandidates> pos{};
        uint32_t count = 0; // total inserts; ring index is count % kMaxCandidates
    };

    void clear() {
        table_.clear();
        indexed_len_   = 0;
        resume_pos_    = kNoResume;
        request_start_ = kNoResume;
        first_step_    = true;
    }

    void begin_request(size_t prompt_len) {
        resume_pos_    = kNoResume;
        request_start_ = prompt_len;
        first_step_    = true;
    }

    // Incrementally index new committed tokens from `hist` in O(delta) time.
    // If `hist` shrank or reset (e.g. new session/restore), rebuild cleanly.
    void sync(const std::vector<int32_t>& hist) {
        if (hist.size() < indexed_len_) {
            table_.clear();
            indexed_len_ = 0;
        }
        // Check if history prefix changed on small rebuild
        if (indexed_len_ > 0 && hist.size() >= 3) {
            uint64_t k0 = pack_key(hist[0], hist[1], hist[2]);
            if (table_.find(k0) == table_.end()) {
                table_.clear();
                indexed_len_ = 0;
            }
        }
        size_t start = (indexed_len_ >= 2) ? indexed_len_ : 2;
        for (size_t i = start; i < hist.size(); ++i) {
            uint64_t key = pack_key(hist[i - 2], hist[i - 1], hist[i]);
            auto& b = table_[key];
            b.pos[b.count % kMaxCandidates] = uint32_t(i);
            b.count++;
        }
        indexed_len_ = hist.size();
    }

    // Propose up to `max_d` draft tokens continuing after `(hist..., cur_tok)`.
    // Returns number of proposed tokens, setting `matched_start_out` to the index
    // of the first proposed token in `hist` (for resume-window tracking).
    int propose(const std::vector<int32_t>& hist, int32_t cur_tok,
                bool is_greedy, int max_d, int32_t* drafts,
                size_t& matched_start_out) {
        matched_start_out = kNoResume;
        if (first_step_) {
            first_step_ = false;
            return 0;
        }
        if (max_d <= 0 || hist.size() < 4) return 0;
        sync(hist);

        const size_t n = hist.size();
        uint64_t key = pack_key(hist[n - 2], hist[n - 1], cur_tok);
        auto it = table_.find(key);
        if (it == table_.end()) return 0;

        const auto& b = it->second;
        const uint32_t stored = std::min<uint32_t>(b.count, uint32_t(kMaxCandidates));

        // Sampled requests only copy from prompt/context [0..request_start) so
        // freshly generated prose doesn't feed back weak patterns at temperature.
        const size_t max_src_pos = (!is_greedy && request_start_ != kNoResume && request_start_ <= n)
                                 ? request_start_ : n;

        size_t best_pos = kNoResume;
        size_t best_len = 0;
        bool best_in_resume = false;

        for (uint32_t r = 0; r < stored; ++r) {
            uint32_t slot = (b.count - 1 - r) % kMaxCandidates;
            size_t p = b.pos[slot]; // hist[p-2..p] == (hist[n-2], hist[n-1], cur_tok)
            if (p + 1 >= max_src_pos) continue; // need at least 1 continuation token
            if (p + 1 >= n) continue;

            // Verify exact 3-gram (guard against hash collisions)
            if (hist[p] != cur_tok || hist[p - 1] != hist[n - 1] || hist[p - 2] != hist[n - 2]) continue;

            // Extend backward up to kMaxMatch
            size_t mlen = 3;
            while (mlen < kMaxMatch && mlen <= p && (mlen + 1) <= n) {
                if (hist[p - mlen] != hist[n - mlen]) break;
                mlen++;
            }

            bool in_resume = false;
            if (resume_pos_ != kNoResume) {
                size_t lo = (resume_pos_ > kResumeBack) ? (resume_pos_ - kResumeBack) : 0;
                size_t hi = resume_pos_ + kResumeWindow;
                if (p + 1 >= lo && p + 1 <= hi) in_resume = true;
            }

            size_t req_len = in_resume ? kResumeMinMatch
                                       : (is_greedy ? kGreedyMinMatch : kSampledMinMatch);
            if (mlen < req_len) continue;

            // Prefer resume-window matches, then longer backward matches, then most recent
            if (best_pos == kNoResume ||
                (in_resume && !best_in_resume) ||
                (in_resume == best_in_resume && mlen > best_len)) {
                best_pos = p;
                best_len = mlen;
                best_in_resume = in_resume;
            }
        }

        if (best_pos == kNoResume) return 0;
        int k = 0;
        while (k < max_d && (best_pos + 1 + size_t(k)) < max_src_pos) {
            drafts[k] = hist[best_pos + 1 + size_t(k)];
            k++;
        }
        if (k > 0) matched_start_out = best_pos + 1;
        return k;
    }

    // Fast O(1) 4-gram suffix extension after MTP predicts `next_tok` following `(hist[-2], hist[-1], cur_tok)`.
    int propose_after_pair(const std::vector<int32_t>& hist, int32_t cur_tok, int32_t next_tok,
                           bool is_greedy, int max_d, int32_t* drafts) {
        if (max_d <= 0 || hist.size() < 4) return 0;
        sync(hist);
        const size_t n = hist.size();
        uint64_t key = pack_key(hist[n - 1], cur_tok, next_tok);
        auto it = table_.find(key);
        if (it == table_.end()) return 0;

        const auto& b = it->second;
        const uint32_t stored = std::min<uint32_t>(b.count, uint32_t(kMaxCandidates));
        const size_t max_src_pos = (!is_greedy && request_start_ != kNoResume && request_start_ <= n)
                                 ? request_start_ : n;
        for (uint32_t r = 0; r < stored; ++r) {
            uint32_t slot = (b.count - 1 - r) % kMaxCandidates;
            size_t p = b.pos[slot];
            if (p < 3 || p + 1 >= max_src_pos) continue;
            if (hist[p] == next_tok && hist[p - 1] == cur_tok &&
                hist[p - 2] == hist[n - 1] && hist[p - 3] == hist[n - 2]) {
                int k = 0;
                while (k < max_d && (p + 1 + size_t(k)) < max_src_pos) {
                    drafts[k] = hist[p + 1 + size_t(k)];
                    k++;
                }
                if (k > 0) return k;
            }
        }
        return 0;
    }

    // Update resume anchor after trunk verification.
    // Only copies that accept at least half their drafts (and >=2 tokens) arm the short resume gate.
    void observe(size_t matched_start, int drafted, int accepted) {
        if (matched_start != kNoResume && drafted > 0 && accepted >= 2 && accepted * 2 >= drafted) {
            resume_pos_ = matched_start + size_t(accepted);
        } else if (matched_start != kNoResume) {
            resume_pos_ = kNoResume;
        }
    }

    size_t resume_pos() const { return resume_pos_; }

private:
    static uint64_t pack_key(int32_t a, int32_t b, int32_t c) {
        // Mix three 18-bit Qwen4 token IDs into a collision-resistant 64-bit key
        uint64_t x = (uint64_t(uint32_t(a)) << 36) ^ (uint64_t(uint32_t(b)) << 18) ^ uint64_t(uint32_t(c));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return x;
    }

    std::unordered_map<uint64_t, Bucket> table_;
    size_t indexed_len_   = 0;
    size_t resume_pos_    = kNoResume;
    size_t request_start_ = kNoResume;
    bool   first_step_    = true;
};

// ============================================================================
// Online-Calibrated Step Latency Model for Speculative Draft Depth Selection
// Learns actual per-depth wall-clock step latencies (MTP draft + trunk verify
// + commit) across any backend/hardware/offload mode (Strix Halo, Panther Lake,
// Mode 3 NVMe MoE offload, etc.) while filtering out one-time graph-capture
// compilation spikes and smoothly interpolating/extrapolating unseen depths.
// ============================================================================
class DraftCostModel {
public:
    static constexpr int kMaxSingleDepth = 7; // d in 0..7 (T = 1..8)
    static constexpr int kMaxDualDepth   = 2; // d in 0..2 (T = 1+1..3+3)

    // Prior ratios from measured gfx1151 step latencies (used before first
    // observation and for proportional scaling when only 1 depth is seen).
    static constexpr float kPriorSingle[kMaxSingleDepth + 1] = {14.38f, 18.10f, 21.10f, 24.35f, 27.96f, 31.60f, 35.30f, 39.10f};
    static constexpr float kPriorDual[kMaxDualDepth + 1]     = {18.00f, 24.85f, 31.10f};

    DraftCostModel() { reset(); }

    void reset() {
        for (int i = 0; i <= kMaxSingleDepth; ++i) {
            single_ms_[i] = kPriorSingle[i]; single_n_[i] = 0; single_last_step_[i] = 0;
        }
        for (int i = 0; i <= kMaxDualDepth; ++i) {
            dual_ms_[i] = kPriorDual[i]; dual_n_[i] = 0; dual_last_step_[i] = 0;
        }
        single_steps_ = 0;
        dual_steps_   = 0;
    }

    void observe_step(bool dual_slot, int d, float step_ms) {
        const int max_d = dual_slot ? kMaxDualDepth : kMaxSingleDepth;
        if (d < 0 || d > max_d) return;
        if (!(step_ms > 0.5f && step_ms < 5000.0f)) return;

        float* ms        = dual_slot ? dual_ms_        : single_ms_;
        int*   n         = dual_slot ? dual_n_         : single_n_;
        int*   last_step = dual_slot ? dual_last_step_ : single_last_step_;
        int&   steps     = dual_slot ? dual_steps_     : single_steps_;
        const float* prior = dual_slot ? kPriorDual : kPriorSingle;

        // Check if any depth in this mode has already been observed
        int total_seen = 0;
        for (int i = 0; i <= max_d; ++i) total_seen += n[i];

        steps++;

        // Clear stale cold-cache / cold-JIT measurements on deeper depths that were only seen
        // a handful of times early on and now look wildly inflated relative to the warm baseline
        // (e.g. Mode 3 NVMe slab cold-start on Turn 1 poisoning d=2 so it is never re-probed).
        if (n[d] >= 12) {
            for (int j = d + 1; j <= max_d; ++j) {
                if (n[j] > 0 && n[j] <= 5 && (steps - last_step[j]) >= 32) {
                    float expected_ratio = (prior[d] > 0.0f) ? (prior[j] / prior[d]) : 1.25f;
                    if (ms[j] > 1.65f * ms[d] * expected_ratio) {
                        n[j] = 0;
                    }
                }
            }
        }

        if (n[d] == 0) {
            // If we already have warm measurements at other depths, reject an obvious
            // cold graph-capture spike (> 2.5x estimated latency) on first hit of depth d.
            if (total_seen >= 2) {
                float est[kMaxSingleDepth + 1];
                get_costs(dual_slot, est);
                if (step_ms > 2.5f * est[d]) return;
            }
            ms[d] = step_ms;
            n[d]  = 1;
            last_step[d] = steps;
            // On the very first observation in this mode, proportionally scale unseen priors
            if (total_seen == 0 && prior[d] > 0.0f) {
                float scale = step_ms / prior[d];
                for (int i = 0; i <= max_d; ++i) {
                    if (i != d) ms[i] = prior[i] * scale;
                }
            }
            return;
        }

        // Self-heal if sample #1 was itself a cold graph-capture spike (e.g. 600ms -> 52ms)
        if (n[d] == 1 && step_ms < 0.60f * ms[d]) {
            ms[d] = step_ms;
            last_step[d] = steps;
            if (total_seen == 1 && prior[d] > 0.0f) {
                float scale = step_ms / prior[d];
                for (int i = 0; i <= max_d; ++i) {
                    if (i != d) ms[i] = prior[i] * scale;
                }
            }
            return;
        }

        // Reject transient OS / graph-capture stalls once warm
        if (n[d] >= 2 && step_ms > 1.8f * ms[d]) return;

        n[d]++;
        last_step[d] = steps;
        float alpha = (n[d] <= 5) ? (1.0f / float(n[d])) : 0.15f;
        if (n[d] <= 6 && step_ms < 0.65f * ms[d]) alpha = 0.50f;
        ms[d] = (1.0f - alpha) * ms[d] + alpha * step_ms;
    }

    // Fill out[0..max_d] with calibrated, monotonic step latency estimates (ms).
    void get_costs(bool dual_slot, float* out) const {
        const int max_d = dual_slot ? kMaxDualDepth : kMaxSingleDepth;
        const float* ms    = dual_slot ? dual_ms_ : single_ms_;
        const int*   n     = dual_slot ? dual_n_  : single_n_;
        const float* prior = dual_slot ? kPriorDual : kPriorSingle;

        // Collect observed depths
        int obs_idx[kMaxSingleDepth + 1];
        int n_obs = 0;
        for (int i = 0; i <= max_d; ++i) {
            if (n[i] > 0) obs_idx[n_obs++] = i;
        }

        if (n_obs == 0) {
            for (int i = 0; i <= max_d; ++i) out[i] = prior[i];
            return;
        }

        if (n_obs == 1) {
            int k = obs_idx[0];
            float scale = ms[k] / prior[k];
            for (int i = 0; i <= max_d; ++i) out[i] = prior[i] * scale;
        } else {
            // Compute clamped marginal slope across the observed span for safe extrapolation
            int lo = obs_idx[0];
            int hi = obs_idx[n_obs - 1];
            float raw_slope = (ms[hi] - ms[lo]) / float(hi - lo);
            float min_slope = std::max(0.5f, ms[lo] * 0.04f);
            float max_slope = std::max(min_slope, ms[lo] * 0.70f);
            float global_slope = std::clamp(raw_slope, min_slope, max_slope);

            for (int i = 0; i <= max_d; ++i) {
                if (n[i] > 0) {
                    out[i] = ms[i];
                } else if (i < lo) {
                    // Extrapolate downward, floored at positive fraction of lo
                    out[i] = std::max(ms[lo] * 0.40f, ms[lo] - global_slope * float(lo - i));
                } else if (i > hi) {
                    // Extrapolate upward using observed marginal cost per draft token
                    out[i] = ms[hi] + global_slope * float(i - hi);
                } else {
                    // Linearly interpolate between nearest observed neighbors
                    int l = lo, r = hi;
                    for (int j = 0; j < n_obs; ++j) {
                        if (obs_idx[j] < i) l = obs_idx[j];
                        if (obs_idx[j] > i) { r = obs_idx[j]; break; }
                    }
                    float t = float(i - l) / float(r - l);
                    out[i] = ms[l] + t * (ms[r] - ms[l]);
                }
            }
        }

        // Enforce strict monotonicity so measurement jitter never makes d+1 look cheaper than d
        for (int i = 1; i <= max_d; ++i) {
            float min_next = out[i - 1] * 1.01f;
            if (out[i] < min_next) out[i] = min_next;
        }
    }

    int observations(bool dual_slot, int d) const {
        const int max_d = dual_slot ? kMaxDualDepth : kMaxSingleDepth;
        if (d < 0 || d > max_d) return 0;
        return dual_slot ? dual_n_[d] : single_n_[d];
    }

    int total_observations(bool dual_slot) const {
        const int max_d = dual_slot ? kMaxDualDepth : kMaxSingleDepth;
        const int* n = dual_slot ? dual_n_ : single_n_;
        int s = 0;
        for (int i = 0; i <= max_d; ++i) s += n[i];
        return s;
    }

private:
    float single_ms_[kMaxSingleDepth + 1];
    int   single_n_[kMaxSingleDepth + 1];
    int   single_last_step_[kMaxSingleDepth + 1];
    float dual_ms_[kMaxDualDepth + 1];
    int   dual_n_[kMaxDualDepth + 1];
    int   dual_last_step_[kMaxDualDepth + 1];
    int   single_steps_ = 0;
    int   dual_steps_   = 0;
};

// ============================================================================
// Adaptive MTP Draft-Depth Controller (online-calibrated cost curve)
// Maximizes expected emitted tokens per ms: (1 + sum_{k=1..d} p^k) / cost(d),
// with censored full-acceptance upward probing.
// ============================================================================
class AdaptiveDraftController {
public:
    static constexpr int kMaxSingleDepth = DraftCostModel::kMaxSingleDepth; // T=5 decode graph
    static constexpr int kMaxDualDepth   = DraftCostModel::kMaxDualDepth;   // T=3+3 dual graph

    void set_cost_model(const DraftCostModel* m) { cost_model_ = m; }

    void reset() {
        ema_acc_          = 1.45f; // ~59% initial per-token acceptance -> starts at d=2
        full_streak_      = 0;
        last_censored_    = false;
    }

    int choose_depth(int max_limit, bool dual_slot = false, const DraftCostModel* override_model = nullptr) const {
        int cap = std::min(max_limit, dual_slot ? kMaxDualDepth : kMaxSingleDepth);
        if (cap <= 1) return std::max(0, cap);

        float costs[kMaxSingleDepth + 1];
        const DraftCostModel* cm = override_model ? override_model : cost_model_;
        if (cm) {
            cm->get_costs(dual_slot, costs);
        } else {
            const float* prior = dual_slot ? DraftCostModel::kPriorDual : DraftCostModel::kPriorSingle;
            const int max_d = dual_slot ? kMaxDualDepth : kMaxSingleDepth;
            for (int i = 0; i <= max_d; ++i) costs[i] = prior[i];
        }

        // Geometric survival parameter p from running mean accepted tokens:
        // E[acc] = p / (1 - p)  =>  p = E[acc] / (E[acc] + 1)
        float p = std::clamp(ema_acc_ / (ema_acc_ + 1.0f), 0.15f, 0.96f);
        // Censored full-acceptance probe: if the last step(s) accepted ALL drafts,
        // probe upward quickly rather than getting stuck below the true run length.
        if (last_censored_ && full_streak_ >= 2) {
            p = std::min(0.97f, std::max(0.88f, p + 0.15f));
        } else if (last_censored_ && full_streak_ == 1) {
            p = std::min(0.95f, p + 0.06f);
        }

        float survival = 1.0f;
        float expected = 1.0f;
        float best_tps = expected / costs[0];
        int   best_d   = 1; // always draft at least 1 when cap >= 1 so acceptance stays observable
        for (int d = 1; d <= cap; ++d) {
            survival *= p;
            expected += survival;
            float tps = expected / costs[d];
            if (d == 1 || tps > best_tps) {
                best_tps = tps;
                best_d   = d;
            }
        }
        return best_d;
    }

    void observe(int drafted, int accepted) {
        if (drafted <= 0) return;
        bool full = (accepted >= drafted);
        if (full) {
            full_streak_++;
            last_censored_ = true;
            // Full acceptance is right-censored: true geometric run is likely > drafted
            float target = float(accepted) + 0.95f;
            ema_acc_ = 0.72f * ema_acc_ + 0.28f * target;
        } else {
            full_streak_ = 0;
            last_censored_ = false;
            ema_acc_ = 0.80f * ema_acc_ + 0.20f * float(accepted);
        }
        ema_acc_ = std::clamp(ema_acc_, 0.15f, 8.5f);
    }

    float ema_accepted() const { return ema_acc_; }

private:
    const DraftCostModel* cost_model_ = nullptr;
    float ema_acc_       = 1.45f;
    int   full_streak_   = 0;
    bool  last_censored_ = false;
};

} // namespace halo
