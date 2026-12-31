#include "kernels.cuh"
#include "vision.cuh"
#include "tokenizer.hpp"
#include "server.hpp"
#include "mirage_hip.cuh"
#include "ple_cache.hpp"
#include "moe_cache.hpp"
#include "prefix_disk_cache.hpp"
#include "speculative_policy.hpp"
#include "json_schema_constraint.hpp"
#include "paged_kv.hpp"
#include "sampling_utils.hpp"
#include "lora.hpp"
#include "dflash.hpp"
#include "muse_glimmer_hip.cuh"
#include "nemochonk_hip.cuh"
#include "dory2_hip.cuh"
#include "admin_api.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace halo {

struct WeightRef {
    std::string    name;
    const uint8_t* ptr = nullptr;
    uint32_t       type = 0;
    int64_t        K = 0, N = 0, E = 1;
    size_t         row_bytes = 0, exp_stride = 0;

    void bind(const TensorView& tv) {
        name = tv.name;
        ptr = reinterpret_cast<const uint8_t*>(tv.data);
        type = tv.type;
        K = tv.ne[0]; N = tv.ne[1];
        E = (tv.n_dims >= 3) ? tv.ne[2] : 1;
        row_bytes = ggml_row_bytes(type, K);
        exp_stride = row_bytes * size_t(N);
    }
};

struct LayerWeights {
    bool is_recr = false;
    bool is_ple  = false;

    const float* hc_attn_norm = nullptr;
    WeightRef    hc_attn_down_inject, hc_attn_up;
    const float* hc_ffn_norm = nullptr;
    WeightRef    hc_ffn_down_inject, hc_ffn_up;

    WeightRef       ple_key, ple_value;
    const float*    ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    const float*    ple_conv1d = nullptr;

    WeightRef    wqkv_z, ssm_beta_alpha, ssm_out;
    const float* ssm_conv1d = nullptr, *ssm_dt = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;

    WeightRef    wq, wk, wv, wo;
    const float* attn_q_norm = nullptr, *attn_k_norm = nullptr;
    WeightRef    idx_q_proj, idx_k_proj;
    const float* idx_q_norm = nullptr, *idx_k_norm = nullptr;

    WeightRef    ffn_gate_inp;
    const float* ffn_gate_inp_shexp = nullptr;
    WeightRef    ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    WeightRef    ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // MTP-only (blk.40)
    WeightRef    nextn_eh_proj, nextn_hc_head_down, nextn_hc_head_up;
    const float* nextn_enorm = nullptr, *nextn_hnorm = nullptr, *nextn_hc_head_norm = nullptr;
};

struct Qwen4Engine {
    static constexpr int MAX_VERIFY = 8; // up to DFlash2 block_size=8 (1 anchor + 7 drafts) or 2 slots x 4 tokens!
    static constexpr int MAX_SNAP   = 8; // per-slot snapshot limit!

    GGUFFile gguf_main;
    GGUFFile gguf_ple;
    Qwen4VisionEncoder vision;
    bool     host_registered = false;

    int n_layer = 40, n_layer_all = 41;
    int n_recr = 30, n_qsa = 10;
    int n_embd = 2048, hc = 4, hc_dim = 8192, hc_lr = 256, n_vocab = 248320;
    int gdn_n_kh = 16, gdn_n_vh = 32;
    int gdn_qkv_dim = 8192, gdn_z_dim = 4096, gdn_qkvz_dim = 12288, gdn_ba_dim = 64;
    int qsa_n_qh = 16, qsa_n_kv = 2, qsa_q_dim = 4096, qsa_qfull_dim = 8192;
    int moe_n_exp = 256, moe_top_k = 8, moe_ff = 512, moe_sh_ff = 512;
    bool has_mtp = true;
    uint8_t* d_repack_stage = nullptr;
    static constexpr size_t REPACK_STAGE_BYTES = 64ULL << 20;
    std::unordered_set<const void*> fused_gpu_ptrs;
    float eps = 1e-6f, freq_base = 10000000.0f;
    int max_ctx = 262144, max_batch = 2048;

    int ple_ngram = 3, ple_heads_per_ngram = 8, ple_n_heads = 16, ple_head_dim = 128;
    int64_t ple_eos = 248044;
    std::vector<uint64_t> ple_mult, ple_offsets, ple_vocabs;
    const uint8_t* ple_table_ptr = nullptr;
    uint32_t ple_tensor_type = GGML_Q8_0;
    size_t ple_row_bytes = 0;

    // Mode 1: Engram/PLE offload configuration & cache
    enum PleMode { PLE_RAM = 0, PLE_LAZY = 1, PLE_NVME = 2 };
    PleMode     ple_mode       = PLE_RAM;
    size_t      ple_cache_mb   = 512;
    bool        ple_use_uring  = true;
    PleRowCache ple_cache;
    std::vector<PleRowCache::RowReq> ple_reqs_scratch;

    // Mode 3: NVMe-backed MoE expert LRU slab configuration & cache
    bool        moe_offload_enabled  = false;
    double      moe_cache_gb         = 10.0;
    std::string moe_cache_file;
    bool        moe_prefetch         = true;
    bool        moe_slab_registered  = false;
    MoeExpertCache moe_cache;
    int32_t*    h_uniq_exp_pin       = nullptr;
    int32_t*    h_n_uniq_pin         = nullptr;
    int32_t*    h_slot_ids_pin       = nullptr;
    hipEvent_t  ev_moe_dedup         = nullptr;

    // Mode 4: Active quant profile & modes (for /v1/memory telemetry)
    std::string active_quant_profile = "q4";
    int         active_dense_q4_mode = 3;
    int         active_moe_q4_mode   = 3;
    int         active_lm_q4_mode    = 3;

    TensorView tok_embd_tv;
    std::vector<uint8_t> tok_embd_ram; // resident RAM copy so MADV_DONTNEED never faults token_embd.weight!
    const float* out_hc_norm = nullptr;
    WeightRef    out_hc_down, out_hc_up, lm_head, lm_head_draft;
    int          draft_n_vocab = 0;
    std::vector<int32_t> h_draft_to_full;
    std::vector<LayerWeights> layers; // 0..39 trunk + 40 MTP
    std::vector<void*> repacked_allocs;

    hipStream_t stream = nullptr;
    hipEvent_t ev_tok_copied = nullptr, ev_ple_copied = nullptr;
    bool ev_tok_pending = false, ev_ple_pending = false;
    rocblas_handle blas = nullptr;

    // Reusable buffers
    float* d_tok_emb = nullptr, *d_ple_emb = nullptr, *d_res_hc = nullptr, *d_xn = nullptr;
    float* d_lo_inj = nullptr, *d_lo = nullptr, *d_inj = nullptr, *d_hc_gate = nullptr;
    float* d_cur = nullptr, *d_block_out = nullptr;
    block_q8_1_act* d_x_q8 = nullptr;
    block_q8_1_act* d_lo_q8 = nullptr;
    block_q8_1_act* d_sh_q8 = nullptr;
    block_q8_1_act* d_moe_q8 = nullptr;
    int32_t* d_uniq_exp = nullptr;
    int8_t*  d_uniq_cnt = nullptr;
    int8_t*  d_uniq_toks = nullptr;
    int8_t*  d_uniq_slots = nullptr;
    int32_t* d_n_uniq = nullptr;
    const float* last_q8_src = nullptr;
    int last_q8_K = 0, last_q8_T = 0;
    const float* last_fp16_src = nullptr;
    int last_fp16_K = 0, last_fp16_T = 0;
    const float* last_q8t_src = nullptr;
    int last_q8t_K = 0, last_q8t_T = 0, last_q8t_gs = 0;

    float* d_ple_k = nullptr, *d_ple_v = nullptr, *d_ple_gated = nullptr, *d_ple_norm = nullptr;
    float* d_ple_conv_state = nullptr;
    StateSlot* d_state_slots = nullptr;
    std::vector<StateSlot> h_state_slots_init, h_state_slots_cur;
    std::vector<int> gdn_slot_idx; // maps il -> 0..29

    float* d_qkvz = nullptr, *d_qkv_conv = nullptr, *d_ba = nullptr;
    float* d_beta = nullptr, *d_gate = nullptr, *d_gdn_out = nullptr;
    float* d_gdn_replay_qkv[2]  = {nullptr, nullptr};
    float* d_gdn_replay_beta[2] = {nullptr, nullptr};
    float* d_gdn_replay_gate[2] = {nullptr, nullptr};
    int    last_verify_T[2]     = {1, 1};
    std::vector<float*>    d_gdn_conv_states, d_gdn_ssm_states;

    // Chunkwise WY WMMA-FP16 Gated DeltaNet scratch (C=64)
    __half *d_gdn_Q_raw = nullptr, *d_gdn_K_raw = nullptr, *d_gdn_Q_dec = nullptr;
    __half *d_gdn_K_bg  = nullptr, *d_gdn_V_beta = nullptr, *d_gdn_K_end = nullptr;
    __half *d_gdn_W_wy  = nullptr, *d_gdn_U_wy   = nullptr, *d_gdn_O_ch  = nullptr;
    __half *d_gdn_KK    = nullptr, *d_gdn_QK     = nullptr, *d_gdn_M     = nullptr, *d_gdn_Attn = nullptr;
    __half *d_gdn_S_fp16 = nullptr, *d_gdn_dS_fp16 = nullptr;
    float  *d_gdn_G_cum = nullptr, *d_gdn_g_end  = nullptr;

    int32_t* d_pos0 = nullptr, *d_pos1 = nullptr;
    int32_t* d_mtp_slot = nullptr, *d_mtp_slot1 = nullptr;
    int32_t* d_mtp_slots = nullptr, *d_mtp_slots1 = nullptr; // [8] per-step KV slots for GPU-chained MTP
    MtpChainParams* d_mtp_params = nullptr;                  // [2] greedy/sampled chain params (slot 0 & 1)
    int32_t* d_mtp_picked = nullptr, *h_mtp_picked = nullptr; // [8] picked draft_idx per chained step
    uint8_t* d_draft_tok_emb = nullptr;                      // GPU copy of draft_n_vocab rows of token_embd
    size_t   draft_tok_rb = 0;
    hipGraphExec_t decode_graphs[MAX_VERIFY + 1][2][4] = {};
    hipGraphExec_t decode_graphs_s1[MAX_VERIFY + 1][2][4] = {};
    hipGraphExec_t mtp_graph[2] = {};
    hipGraphExec_t mtp_s1_graph[2] = {};
    hipGraphExec_t mtp_chain_graph[2][MAX_VERIFY][2] = {}; // [sid][K in 2..7][sp_m]
    float draft_temp_scale = 0.75f;
    hipGraphExec_t dual_graphs[4][4][2][2] = {};
    hipGraphExec_t mtp_2slot_graph = nullptr;
    hipGraphExec_t mtp_2slot_chain2_graph = nullptr;         // 2-step GPU-chained 2-slot MTP graph
    hipGraphExec_t catchup_graphs[2][MAX_VERIFY] = {};
    hipGraphExec_t catchup_h0_graphs[2] = {};
    bool last_topk_graphed = false;
    bool last_step_captured_graph = false;

    float* d_q_full = nullptr, *d_q = nullptr, *d_attn_gate = nullptr;
    float* d_k = nullptr, *d_v = nullptr, *d_attn_out = nullptr;
    float* d_idx_q = nullptr, *d_idx_k_raw = nullptr, *d_idx_scores = nullptr;
    int32_t* d_top_pools = nullptr;
    bool kv_q8 = false;
    std::vector<__half*> d_k_caches, d_v_caches;
    std::vector<int8_t*> d_k_q8_caches, d_v_q8_caches;
    std::vector<__half*> d_k_q8_scales, d_v_q8_scales;
    std::vector<float*>  d_idx_raw_caches, d_idx_pool_caches;

    // MTP scratch
    float* d_mtp_h     = nullptr; // [8192] current h_trunk for MTP
    float* d_mtp_enorm = nullptr; // [2048]
    float* d_mtp_hnorm = nullptr; // [8192]
    float* d_mtp_ehcat = nullptr; // [4096 * 4]
    float* d_mtp_res   = nullptr; // [8192]

    // MoE buffers
    float*   d_rtr_logits = nullptr;
    int32_t* d_top_idx    = nullptr;
    float*   d_top_w      = nullptr;
    float*   d_sh_gate    = nullptr;
    float*   d_moe_inter  = nullptr;
    int32_t* d_exp_offsets  = nullptr, *h_exp_offsets = nullptr;
    int32_t* d_active_ids   = nullptr, *h_active_ids  = nullptr;
    int32_t* d_pad_to_pair  = nullptr, *d_pair_to_pad = nullptr;
    MoETask* d_moe_tasks    = nullptr;
    int32_t* d_n_tasks      = nullptr;
    __half*  d_x_pad_fp16   = nullptr, *d_gu_pad_fp16 = nullptr;
    __half*  d_inter_pad_fp16 = nullptr, *d_down_pad_fp16 = nullptr;
    __half** d_A_ptrs_gu = nullptr, **d_B_ptrs_gu = nullptr, **d_C_ptrs_gu = nullptr;
    __half** d_A_ptrs_dn = nullptr, **d_B_ptrs_dn = nullptr, **d_C_ptrs_dn = nullptr;
    __half** h_A_ptrs_gu = nullptr, **h_B_ptrs_gu = nullptr, **h_C_ptrs_gu = nullptr;
    __half** h_A_ptrs_dn = nullptr, **h_B_ptrs_dn = nullptr, **h_C_ptrs_dn = nullptr;
    float*   d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_out = nullptr;

    // Dense QSA prefill scratch + Split-KV Flash-Decoding scratch (1.57 MB MALL-hot!)
    __half* d_q_h_fp16 = nullptr, *d_k_h_fp16 = nullptr, *d_v_h_fp16 = nullptr;
    __half* d_attn_s_fp16 = nullptr, *d_attn_o_fp16 = nullptr;
    float*  d_qsa_part_o = nullptr, *d_qsa_part_ml = nullptr;

    __half* d_w_fp16 = nullptr;
    __half* d_x_fp16 = nullptr;
    __half* d_xn_fp16 = nullptr;
    __half* d_y_fp16 = nullptr;
    float*   d_logits = nullptr; // [n_vocab * MAX_VERIFY]
    int32_t* d_argmax_i = nullptr, *h_argmax_i = nullptr;
    float*   d_topk_val = nullptr, *h_topk_val = nullptr;
    int32_t* d_topk_idx = nullptr, *h_topk_idx = nullptr;
    float*   d_topk_tmp_val = nullptr;
    int32_t* d_topk_tmp_idx = nullptr;
    float*   h_tok_emb = nullptr, *h_ple_emb = nullptr;

    // Dual-Slot Prompt Prefix Cache (Slot 0 + Slot 1; KV caches stay in place; ~63 MB/slot for PLE + 30 GDN states!)
    std::vector<int32_t> cached_prefix_tokens[2];
    int cached_mtp_kv_len[2] = {0, 0};
    float* d_cache_mtp_h[2] = {nullptr, nullptr};
    float* d_cache_ple_conv[2] = {nullptr, nullptr};
    std::vector<float*> d_cache_gdn_conv[2], d_cache_gdn_ssm[2];

    // Tier-1.5 In-RAM Multi-Session Prefix Cache & Tier-2 Persistent NVMe DiskStore
    size_t          cache_ram_mb = 1024;
    PrefixRamCache  ram_cache;
    std::string     cache_disk_dir;
    double          cache_disk_gb = 32.0;
    PrefixDiskCache disk_cache;

    // Runtime LoRA Adapters (0 overhead when active_lora_idx < 0; hot-swappable per request!)
    struct GpuLoraModule {
        float* d_A = nullptr; // [rank, in_dim]
        float* d_B = nullptr; // [out_dim, rank]
        int rank = 0, in_dim = 0, out_dim = 0;
        float scale = 1.0f;   // alpha / rank
    };
    struct GpuLoraAdapter {
        std::string name, path, format;
        float default_scale = 1.0f;
        int min_rank = 0, max_rank = 0;
        std::unordered_map<std::string, GpuLoraModule> mods;
    };
    std::vector<GpuLoraAdapter> loras;
    std::vector<void*> lora_gpu_allocs;
    int    active_lora_idx = -1;
    float  active_lora_scale = 1.0f;
    float* d_lora_tmp = nullptr;
    size_t lora_tmp_cap = 0;

    // Native DFlash2 parallel block-diffusion drafter state
    struct DFlashLayerGPU {
        float*    input_ln       = nullptr;
        float*    post_attn_ln   = nullptr;
        float*    q_norm         = nullptr;
        float*    k_norm         = nullptr;
        float*    attn_conv_base = nullptr; // [2 * taps * H] FP32
        float*    mlp_conv_base  = nullptr; // [2 * taps * H] FP32
        uint16_t* attn_conv_proj = nullptr; // [NC * H] BF16 (always exact)
        uint16_t* mlp_conv_proj  = nullptr; // [NC * H] BF16 (always exact)
        WeightRef q_proj, k_proj, v_proj, o_proj;
        WeightRef gate_proj, up_proj, down_proj;
    };
    bool dflash_enabled = false;
    int  dflash_quant_mode = 2; // 0=bf16, 1=q8 (HALO_Q8_0), 2=q4 (HALO_Q4_1 gs=32)
    float dflash_conf_thresh = 0.45f; // cumulative-prob optimal stopping threshold (0 = always full block_size-1)
    DFlashCheckpoint dflash_ckpt;
    std::vector<int> dflash_capture_slot;
    std::vector<DFlashLayerGPU> dflash_layers;
    WeightRef d_df_fc_w;
    float*    d_df_hidden_norm = nullptr;
    float*    d_df_final_norm  = nullptr;
    uint16_t* d_df_sel_proj    = nullptr;
    int32_t*  d_df_cpos        = nullptr;
    hipGraphExec_t dflash_draft_graph[2] = {nullptr, nullptr};
    std::vector<uint16_t*> d_df_k_cache[2];
    std::vector<uint16_t*> d_df_v_cache[2];
    std::vector<uint16_t*> d_df_cache_k[2];
    std::vector<uint16_t*> d_df_cache_v[2];
    int dflash_kv_pos[2]        = {0, 0};
    int cached_dflash_kv_pos[2] = {0, 0};
    float*    d_dflash_aux   = nullptr; // [max_batch * num_ctx * H] FP32
    uint16_t* d_df_x_bf16    = nullptr; // [512 * num_ctx * H] BF16
    float*    d_df_ctx_proj  = nullptr; // [512 * H] FP32
    float*    d_df_ctx_h     = nullptr; // [512 * H] FP32
    float*    d_df_ctx_k     = nullptr; // [512 * KV] FP32
    float*    d_df_ctx_v     = nullptr; // [512 * KV] FP32
    float*    d_df_res       = nullptr; // [MAX_VERIFY * H] FP32
    float*    d_df_h         = nullptr; // [MAX_VERIFY * H] FP32
    float*    d_df_hconv     = nullptr; // [MAX_VERIFY * H] FP32
    float*    d_df_coeff     = nullptr; // [MAX_VERIFY * NC] FP32
    float*    d_df_q         = nullptr; // [MAX_VERIFY * Q] FP32
    float*    d_df_k         = nullptr; // [MAX_VERIFY * KV] FP32
    float*    d_df_v         = nullptr; // [MAX_VERIFY * KV] FP32
    float*    d_df_attn      = nullptr; // [MAX_VERIFY * Q] FP32
    float*    d_df_o         = nullptr; // [MAX_VERIFY * H] FP32
    float*    d_df_gate      = nullptr; // [MAX_VERIFY * I] FP32
    float*    d_df_up        = nullptr; // [MAX_VERIFY * I] FP32
    float*    d_df_mid       = nullptr; // [MAX_VERIFY * I] FP32
    float*    d_df_proj_h    = nullptr; // [MAX_VERIFY * R] FP32
    float*    h_df_proj_h    = nullptr; // pinned [MAX_VERIFY * R] FP32

    bool load_lora_adapter(const std::string& path, float scale = 1.0f, const std::string& name = "") {
        LoraAdapter cpu_ad;
        std::string err;
        if (!cpu_ad.load(path, scale, name, &err)) {
            fprintf(stderr, "[helios-lora] ERROR: %s\n", err.c_str());
            return false;
        }
        GpuLoraAdapter ga;
        ga.name = cpu_ad.name;
        ga.path = cpu_ad.path;
        ga.format = cpu_ad.format;
        ga.default_scale = cpu_ad.default_scale;
        ga.min_rank = cpu_ad.min_rank;
        ga.max_rank = cpu_ad.max_rank;
        size_t total_bytes = 0;
        for (const auto& m : cpu_ad.modules) {
            GpuLoraModule gm;
            gm.rank = m.rank; gm.in_dim = m.in_dim; gm.out_dim = m.out_dim; gm.scale = m.scale;
            size_t ba = m.A.size() * sizeof(float);
            size_t bb = m.B.size() * sizeof(float);
            HIP_CHECK(hipMalloc(&gm.d_A, ba));
            HIP_CHECK(hipMalloc(&gm.d_B, bb));
            lora_gpu_allocs.push_back(gm.d_A);
            lora_gpu_allocs.push_back(gm.d_B);
            HIP_CHECK(hipMemcpy(gm.d_A, m.A.data(), ba, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(gm.d_B, m.B.data(), bb, hipMemcpyHostToDevice));
            total_bytes += ba + bb;
            ga.mods[m.target] = gm;
        }
        fprintf(stderr, "[helios-lora] Loaded adapter '%s' (%s, %zu modules, rank=%d..%d, scale=%.2f, %.2f MiB VRAM)\n",
                ga.name.c_str(), ga.format.c_str(), ga.mods.size(), ga.min_rank, ga.max_rank,
                ga.default_scale, total_bytes / (1024.0 * 1024.0));
        loras.push_back(std::move(ga));
        return true;
    }

    void resolve_lora(const GenRequest& req, int& idx_out, float& scale_out) const {
        idx_out = -1;
        scale_out = 0.0f;
        if (loras.empty()) return;
        if (req.lora_name == "none" || req.lora_scale == 0.0f) return;
        if (!req.lora_name.empty()) {
            for (size_t i = 0; i < loras.size(); ++i) {
                if (loras[i].name == req.lora_name) { idx_out = int(i); break; }
            }
            if (idx_out < 0) return;
        } else {
            idx_out = 0; // default to first --lora adapter when loaded
        }
        scale_out = (req.lora_scale >= 0.0f) ? req.lora_scale : loras[size_t(idx_out)].default_scale;
        if (std::fabs(scale_out) < 1e-6f) idx_out = -1;
    }

    std::string loras_json() const {
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < loras.size(); ++i) {
            if (i) oss << ",";
            const auto& a = loras[i];
            oss << "{\"id\":\"" << json_escape(a.name) << "\",\"object\":\"lora\",\"format\":\""
                << json_escape(a.format) << "\",\"modules\":" << a.mods.size()
                << ",\"min_rank\":" << a.min_rank << ",\"max_rank\":" << a.max_rank
                << ",\"default_scale\":" << a.default_scale << "}";
        }
        oss << "]}";
        return oss.str();
    }

    void apply_lora_if_active(const WeightRef& W, const float* X, float* Y, int T, float proj_scale) {
        if (active_lora_idx < 0 || !Y || !X || W.name.empty()) return;
        const auto& mods = loras[size_t(active_lora_idx)].mods;
        auto it = mods.find(W.name);
        if (it == mods.end()) return;
        const auto& m = it->second;
        if (m.in_dim != int(W.K) || m.out_dim != int(W.N) || m.rank <= 0) return;
        size_t need = size_t(T) * size_t(m.rank);
        if (need > lora_tmp_cap) {
            size_t cap = std::max(need, size_t(4096) * size_t(m.rank));
            HIP_CHECK(hipMalloc(&d_lora_tmp, cap * sizeof(float)));
            lora_gpu_allocs.push_back(d_lora_tmp);
            lora_tmp_cap = cap;
        }
        k_lora_down<<<dim3(m.rank, T), 256, 0, stream>>>(X, m.d_A, d_lora_tmp, m.in_dim, m.rank);
        k_lora_up_add<<<dim3((m.out_dim + 255) / 256, T), 256, 0, stream>>>(
            d_lora_tmp, m.d_B, Y, m.out_dim, m.rank, proj_scale * active_lora_scale * m.scale);
    }

    Qwen4Tokenizer tokenizer;

    int cur_pos = 0;
    int mtp_kv_len = 0; // how many positions in blk.40 KV cache are populated
    std::vector<int32_t> token_history;

    // Optional Slot 1 state bank for 2-slot continuous batching (--serve)
    bool has_slot1 = false;
    int  s1_cur_pos = 0, s1_mtp_kv_len = 0;
    std::vector<int32_t> s1_token_history;
    float* s1_ple_conv_state = nullptr;
    StateSlot* s1_state_slots = nullptr;
    std::vector<StateSlot> s1_state_slots_init, s1_state_slots_cur;
    std::vector<float*>  s1_gdn_conv_states, s1_gdn_ssm_states;
    std::vector<__half*> s1_k_caches, s1_v_caches;
    std::vector<int8_t*> s1_k_q8_caches, s1_v_q8_caches;
    std::vector<__half*> s1_k_q8_scales, s1_v_q8_scales;
    std::vector<float*>  s1_idx_raw_caches, s1_idx_pool_caches;
    float* s1_mtp_h = nullptr;

    bool profiling = false;
    bool use_moe_q8 = true;
    double prof_ple = 0, prof_hc = 0, prof_gdn_proj = 0, prof_gdn_rec = 0;
    double prof_qsa_idx = 0, prof_qsa_proj = 0, prof_qsa_attn = 0;
    double prof_moe_rtr = 0, prof_moe_gu = 0, prof_moe_dn = 0, prof_lm = 0;

    void reset_prof() {
        prof_ple = prof_hc = prof_gdn_proj = prof_gdn_rec = 0;
        prof_qsa_idx = prof_qsa_proj = prof_qsa_attn = 0;
        prof_moe_rtr = prof_moe_gu = prof_moe_dn = prof_lm = 0;
    }
    void print_prof(const char* tag, int n_tok) const {
        double tot = prof_ple + prof_hc + prof_gdn_proj + prof_gdn_rec + prof_qsa_idx +
                     prof_qsa_proj + prof_qsa_attn + prof_moe_rtr + prof_moe_gu + prof_moe_dn + prof_lm;
        fprintf(stderr,
            "[prof %s (%d tok, tot=%.1f ms, %.1f t/s)]\n"
            "  HC:       %6.2f ms (%4.1f%%)\n"
            "  PLE:      %6.2f ms (%4.1f%%)\n"
            "  GDN proj: %6.2f ms (%4.1f%%) | GDN rec:  %6.2f ms (%4.1f%%)\n"
            "  QSA proj: %6.2f ms (%4.1f%%) | QSA idx:  %6.2f ms (%4.1f%%) | QSA attn: %6.2f ms (%4.1f%%)\n"
            "  MoE rtr:  %6.2f ms (%4.1f%%) | MoE GU:   %6.2f ms (%4.1f%%) | MoE DN:   %6.2f ms (%4.1f%%)\n"
            "  LM head:  %6.2f ms (%4.1f%%)\n",
            tag, n_tok, tot, n_tok * 1000.0 / tot,
            prof_hc, 100*prof_hc/tot, prof_ple, 100*prof_ple/tot,
            prof_gdn_proj, 100*prof_gdn_proj/tot, prof_gdn_rec, 100*prof_gdn_rec/tot,
            prof_qsa_proj, 100*prof_qsa_proj/tot, prof_qsa_idx, 100*prof_qsa_idx/tot, prof_qsa_attn, 100*prof_qsa_attn/tot,
            prof_moe_rtr, 100*prof_moe_rtr/tot, prof_moe_gu, 100*prof_moe_gu/tot, prof_moe_dn, 100*prof_moe_dn/tot,
            prof_lm, 100*prof_lm/tot);
    }
    double sync_ms(std::chrono::steady_clock::time_point& tp) {
        if (!profiling) return 0.0;
        HIP_CHECK(hipStreamSynchronize(stream));
        auto now = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
        return ms;
    }

    static const char* qmode_name(int m) {
        switch (m) {
            case 0: return "none";
            case 1: return "q4_1";
            case 2: return "q4_0";
            case 3: return "q4_1_64";
            case 4: return "q4_0_64";
            default: return "unknown";
        }
    }

    static const char* ple_mode_name(PleMode m) {
        switch (m) {
            case PLE_RAM:  return "ram";
            case PLE_LAZY: return "lazy";
            case PLE_NVME: return "nvme";
            default:       return "ram";
        }
    }

    std::string memory_json() const {
        char buf[2048];
        std::string pd = disk_cache.stats_json();
        std::string pr = ram_cache.stats_json();
        std::snprintf(buf, sizeof(buf),
            "{\"max_ctx\":%d,\"kv_quant\":\"%s\",\"quant\":{\"profile\":\"%s\",\"dense\":\"%s\",\"moe\":\"%s\",\"lm\":\"%s\"},"
            "\"ple\":{\"mode\":\"%s\",\"cache_mb\":%zu,\"resident_mb\":%.1f,"
            "\"lookups\":%llu,\"hit_rate\":%.4f,\"nvme_reads\":%llu,\"io_ms\":%.2f,"
            "\"using_uring\":%s,\"is_direct\":%s},"
            "\"moe_offload\":{\"enabled\":%s,\"budget_gb\":%.2f,\"slab_gb\":%.2f,"
            "\"num_slots\":%d,\"resident_experts\":%d,\"lookups\":%llu,\"misses\":%llu,"
            "\"hit_rate\":%.4f,\"evictions\":%llu,\"prefetches\":%llu,\"io_ms\":%.2f,"
            "\"using_uring\":%s,\"is_direct\":%s},"
            "\"prefix_ram\":%s,\"prefix_disk\":%s}",
            max_ctx, kv_q8 ? "q8_0" : "fp16",
            active_quant_profile.c_str(), qmode_name(active_dense_q4_mode),
            qmode_name(active_moe_q4_mode), qmode_name(active_lm_q4_mode),
            ple_mode_name(ple_mode), ple_cache_mb,
            ple_mode == PLE_NVME ? (ple_cache.resident_ram_bytes() / (1024.0 * 1024.0))
                                 : (gguf_ple.file_size / (1024.0 * 1024.0)),
            (unsigned long long)ple_cache.total_lookups, ple_cache.hit_rate(),
            (unsigned long long)ple_cache.total_nvme_reads, ple_cache.total_io_ms,
            ple_cache.reader.using_uring ? "true" : "false",
            ple_cache.reader.is_direct ? "true" : "false",
            moe_offload_enabled ? "true" : "false", moe_cache_gb,
            moe_cache.slab_bytes / double(1024ULL * 1024ULL * 1024ULL),
            moe_cache.num_slots, moe_cache.resident_count(),
            (unsigned long long)moe_cache.total_lookups, (unsigned long long)moe_cache.total_misses,
            moe_cache.hit_rate(), (unsigned long long)moe_cache.total_evictions,
            (unsigned long long)moe_cache.total_prefetches, moe_cache.total_io_ms,
            moe_cache.reader.using_uring ? "true" : "false",
            moe_cache.reader.is_direct ? "true" : "false",
            pr.c_str(), pd.c_str());
        return buf;
    }

    ~Qwen4Engine() {
        if (d_repack_stage) { (void)hipFree(d_repack_stage); d_repack_stage = nullptr; }
        for (void* p : lora_gpu_allocs) (void)hipFree(p);
        lora_gpu_allocs.clear();
        disk_cache.shutdown();
        if (moe_slab_registered && moe_cache.slab_ptr) {
            (void)hipHostUnregister(moe_cache.slab_ptr);
            moe_slab_registered = false;
        }
        moe_cache.shutdown();
        ple_cache.shutdown();
    }

    bool in_any_mmap(const void* p) const {
        if (!p) return false;
        const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
        for (const auto& pt : gguf_main.parts) {
            if (!pt.mapped || pt.mapped == MAP_FAILED) continue;
            const uint8_t* m0 = reinterpret_cast<const uint8_t*>(pt.mapped);
            if (b >= m0 && b < m0 + pt.file_size) return true;
        }
        return false;
    }

    const uint8_t* stage_src_to_gpu(const uint8_t* ptr, size_t nbytes) {
        if (!ptr || nbytes == 0 || host_registered || !in_any_mmap(ptr)) return ptr;
        HIP_CHECK(hipMemcpyAsync(d_repack_stage, ptr, nbytes, hipMemcpyHostToDevice, stream));
        return d_repack_stage;
    }

    void free_if_fused_gpu(const void* ptr) {
        if (!ptr) return;
        auto it = fused_gpu_ptrs.find(ptr);
        if (it != fused_gpu_ptrs.end()) {
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipFree(const_cast<void*>(ptr)));
            fused_gpu_ptrs.erase(it);
        }
    }

    void drop_mmap_pages(const void* ptr, size_t len) const {
        if (!ptr || len < 8192) return;
        uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t b = a + len;
        uintptr_t a_up = (a + 4095ULL) & ~4095ULL;
        uintptr_t b_dn = b & ~4095ULL;
        if (b_dn <= a_up) return;
        size_t clen = size_t(b_dn - a_up);
        madvise(reinterpret_cast<void*>(a_up), clen, MADV_DONTNEED);
        for (const auto& pt : gguf_main.parts) {
            if (!pt.mapped || pt.mapped == MAP_FAILED || pt.fd < 0) continue;
            uintptr_t m0 = reinterpret_cast<uintptr_t>(pt.mapped);
            if (a_up >= m0 && b_dn <= m0 + pt.file_size) {
                posix_fadvise(pt.fd, off_t(a_up - m0), off_t(clen), POSIX_FADV_DONTNEED);
                break;
            }
        }
    }

    void load(const std::string& main_path, const std::string& ple_path, int max_ctx_len = 262144, int max_b = 2048, int n_slots = 1,
              int dense_q4_mode = 1, uint32_t dense_mask = 0x3Du, int draft_vocab_n = 65536, int moe_q4_mode = 1, int lm_q4_mode = 0,
              const std::string& mtp_path = "") {
        max_ctx = max_ctx_len;
        max_batch = max_b;
        has_slot1 = (n_slots >= 2);
        active_dense_q4_mode = dense_q4_mode;
        active_moe_q4_mode   = moe_q4_mode;
        active_lm_q4_mode    = lm_q4_mode;
        auto t0 = std::chrono::steady_clock::now();

        gguf_main.open(main_path, true, true, !ple_path.empty());
        if (!mtp_path.empty() && mtp_path != "none") {
            gguf_main.open_merge(mtp_path);
        }
        gguf_ple.open(ple_path, false, ple_mode != PLE_NVME);
        if (moe_q4_mode == 0 && !moe_offload_enabled) {
            for (const auto& pt : gguf_main.parts) {
                if (pt.mapped && pt.mapped != MAP_FAILED && pt.file_size > 0) {
                    HIP_CHECK(hipHostRegister(pt.mapped, pt.file_size, hipHostRegisterReadOnly));
                }
            }
            host_registered = true;
        } else {
            host_registered = false;
            HIP_CHECK(hipMalloc(&d_repack_stage, REPACK_STAGE_BYTES));
        }
        if (ple_mode == PLE_RAM) {
            madvise(gguf_ple.mapped, gguf_ple.file_size, MADV_RANDOM);
            // Single-call MADV_POPULATE_READ (2.3s, zero mmap_lock contention -> eliminates ~2 ms/step minor faults!)
            madvise(gguf_ple.mapped, gguf_ple.file_size, 22);
        } else if (ple_mode == PLE_LAZY) {
            madvise(gguf_ple.mapped, gguf_ple.file_size, MADV_RANDOM);
        }

        n_embd = int(gguf_main.kv_u64.at("qwen4exp.embedding_length"));
        hc     = int(gguf_main.kv_u64.at("qwen4exp.hyper_connection.count"));
        hc_lr  = int(gguf_main.kv_u64.at("qwen4exp.hyper_connection.low_rank"));
        hc_dim = hc * n_embd;
        eps    = float(gguf_main.kv_f64.at("qwen4exp.attention.layer_norm_rms_epsilon"));
        freq_base   = float(gguf_main.kv_f64.at("qwen4exp.rope.freq_base"));
        int raw_blocks = int(gguf_main.kv_u64.at("qwen4exp.block_count"));
        int nextn_meta = gguf_main.kv_u64.count("qwen4exp.nextn_predict_layers")
                       ? int(gguf_main.kv_u64.at("qwen4exp.nextn_predict_layers")) : 0;
        if (gguf_main.has("blk." + std::to_string(raw_blocks) + ".nextn.eh_proj.weight")) {
            n_layer = raw_blocks;
            n_layer_all = raw_blocks + 1;
        } else if (nextn_meta > 0 && gguf_main.has("blk." + std::to_string(raw_blocks - nextn_meta) + ".nextn.eh_proj.weight")) {
            n_layer = raw_blocks - nextn_meta;
            n_layer_all = raw_blocks;
        } else {
            n_layer = raw_blocks;
            n_layer_all = raw_blocks;
        }
        has_mtp = (n_layer_all > n_layer);

        ple_ngram           = int(gguf_main.kv_u64.at("qwen4exp.ple.ngram_size"));
        ple_heads_per_ngram = int(gguf_main.kv_u64.at("qwen4exp.ple.heads_per_ngram"));
        ple_n_heads         = (ple_ngram - 1) * ple_heads_per_ngram;
        ple_head_dim        = int(gguf_main.kv_u64.at("qwen4exp.embedding_length_per_layer_input"));
        ple_eos             = gguf_main.kv_u64.count("qwen4exp.ple.eos_token_id")
                            ? int64_t(gguf_main.kv_u64.at("qwen4exp.ple.eos_token_id"))
                            : (gguf_main.kv_u64.count("tokenizer.ggml.eos_token_id")
                               ? int64_t(gguf_main.kv_u64.at("tokenizer.ggml.eos_token_id")) : 248044LL);
        ple_mult            = gguf_main.kv_u64_arr.at("qwen4exp.ple.layer_multipliers");
        ple_offsets         = gguf_main.kv_u64_arr.at("qwen4exp.ple.head_offsets");
        ple_vocabs          = gguf_main.kv_u64_arr.at("qwen4exp.ple.head_vocab_sizes");

        const auto& ple_tv = gguf_ple.get("per_layer_token_embd.weight");
        ple_tensor_type = ple_tv.type;
        ple_table_ptr = reinterpret_cast<const uint8_t*>(ple_tv.data);
        ple_row_bytes = ggml_row_bytes(ple_tv.type, ple_tv.ne[0]);
        if (ple_mode == PLE_NVME) {
            uint64_t ple_file_off = uint64_t(gguf_ple.data_offset) + uint64_t(ple_tv.offset);
            if (!ple_cache.init(ple_path, ple_file_off, ple_tv.type, ple_head_dim, ple_cache_mb, ple_use_uring, true)) {
                throw std::runtime_error("Failed to initialize PLE NVMe cache for: " + ple_path);
            }
            fprintf(stderr, "[helios] Mode 1 PLE NVMe cache: %.1f MiB RAM (%zu sets x 4 ways, uring=%s, direct=%s, file=%.2f GB)\n",
                    ple_cache.resident_ram_bytes() / (1024.0 * 1024.0), ple_cache.num_sets,
                    ple_cache.reader.using_uring ? "yes" : "pread-fallback",
                    ple_cache.reader.is_direct ? "O_DIRECT" : "buffered",
                    gguf_ple.file_size / 1e9);
        }

        tok_embd_tv = gguf_main.get("token_embd.weight");
        n_vocab = int(tok_embd_tv.ne[1]);
        out_hc_norm = reinterpret_cast<const float*>(gguf_main.get("output_hc_norm.weight").data);
        out_hc_down.bind(gguf_main.get("output_hc_down.weight"));
        out_hc_up.bind(gguf_main.get("output_hc_up.weight"));
        lm_head.bind(gguf_main.get("output.weight"));

        auto bind_or_fuse_rows = [&](WeightRef& dst, const std::string& fused_name,
                                     const std::string& a_name, const std::string& b_name) {
            if (gguf_main.has(fused_name)) {
                dst.bind(gguf_main.get(fused_name));
                return;
            }
            const auto& tv_a = gguf_main.get(a_name);
            const auto& tv_b = gguf_main.get(b_name);
            int64_t K = tv_a.ne[0], Na = tv_a.ne[1], Nb = tv_b.ne[1];
            uint32_t out_type = tv_a.type;
            size_t rb = ggml_row_bytes(out_type, K);
            size_t bytes_a = rb * size_t(Na);
            size_t bytes_b = rb * size_t(Nb);
            uint8_t* gpu_buf = nullptr;
            HIP_CHECK(hipMalloc(&gpu_buf, bytes_a + bytes_b));
            fused_gpu_ptrs.insert(gpu_buf);
            HIP_CHECK(hipMemcpy(gpu_buf, tv_a.data, bytes_a, hipMemcpyHostToDevice));
            if (tv_b.type == out_type) {
                HIP_CHECK(hipMemcpy(gpu_buf + bytes_a, tv_b.data, bytes_b, hipMemcpyHostToDevice));
            } else if (out_type == GGML_Q8_0 && tv_b.type == GGML_F32) {
                std::vector<uint8_t> qb(bytes_b);
                const float* fb = reinterpret_cast<const float*>(tv_b.data);
                for (int64_t r = 0; r < Nb; ++r) {
                    quantize_row_q8_0_host(fb + r * K, qb.data() + size_t(r) * rb, K);
                }
                HIP_CHECK(hipMemcpy(gpu_buf + bytes_a, qb.data(), bytes_b, hipMemcpyHostToDevice));
            } else if (out_type == GGML_Q8_0 && tv_b.type == GGML_F16) {
                std::vector<float> tmp_f(static_cast<size_t>(K));
                std::vector<uint8_t> qb(bytes_b);
                const uint16_t* hb = reinterpret_cast<const uint16_t*>(tv_b.data);
                for (int64_t r = 0; r < Nb; ++r) {
                    for (int64_t c = 0; c < K; ++c) tmp_f[c] = fp16_to_fp32_host(hb[r * K + c]);
                    quantize_row_q8_0_host(tmp_f.data(), qb.data() + size_t(r) * rb, K);
                }
                HIP_CHECK(hipMemcpy(gpu_buf + bytes_a, qb.data(), bytes_b, hipMemcpyHostToDevice));
            } else if (out_type == GGML_Q8_0 && tv_b.type == GGML_BF16) {
                std::vector<float> tmp_f(static_cast<size_t>(K));
                std::vector<uint8_t> qb(bytes_b);
                const uint16_t* bb = reinterpret_cast<const uint16_t*>(tv_b.data);
                for (int64_t r = 0; r < Nb; ++r) {
                    dequant_row_bf16_host(bb + r * K, tmp_f.data(), K);
                    quantize_row_q8_0_host(tmp_f.data(), qb.data() + size_t(r) * rb, K);
                }
                HIP_CHECK(hipMemcpy(gpu_buf + bytes_a, qb.data(), bytes_b, hipMemcpyHostToDevice));
            } else {
                throw std::runtime_error("Unsupported split-tensor fuse types: " + a_name + " + " + b_name);
            }
            dst.name = fused_name;
            dst.ptr = gpu_buf;
            dst.type = out_type;
            dst.K = K;
            dst.N = Na + Nb;
            dst.E = 1;
            dst.row_bytes = rb;
            dst.exp_stride = bytes_a + bytes_b;
        };

        auto upload_conv_f32 = [&](const TensorView& tv) -> const float* {
            size_t n = 1;
            for (uint32_t d = 0; d < tv.n_dims; ++d) n *= size_t(tv.ne[d]);
            std::vector<float> tmp(n);
            if (tv.type == GGML_F32) {
                std::memcpy(tmp.data(), tv.data, n * sizeof(float));
            } else if (tv.type == GGML_F16) {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(tv.data);
                for (size_t i = 0; i < n; ++i) tmp[i] = fp16_to_fp32_host(h[i]);
            } else if (tv.type == GGML_BF16) {
                dequant_row_bf16_host(tv.data, tmp.data(), int64_t(n));
            } else {
                throw std::runtime_error("Unsupported ple_conv1d type: " + std::to_string(tv.type));
            }
            float* dst = nullptr;
            HIP_CHECK(hipMalloc(&dst, n * sizeof(float)));
            repacked_allocs.push_back(dst);
            HIP_CHECK(hipMemcpy(dst, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice));
            return dst;
        };

        bool has_recr_arr = gguf_main.kv_u64_arr.count("qwen4exp.attention.recurrent_layers") > 0;
        bool has_comp_arr = gguf_main.kv_u64_arr.count("qwen4exp.attention.compress_ratios") > 0;
        layers.resize(n_layer_all);
        n_recr = 0; n_qsa = 0;
        for (int il = 0; il < n_layer_all; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            if (il < n_layer) {
                if (has_recr_arr)      L.is_recr = (gguf_main.kv_u64_arr.at("qwen4exp.attention.recurrent_layers")[il] != 0);
                else if (has_comp_arr) L.is_recr = (gguf_main.kv_u64_arr.at("qwen4exp.attention.compress_ratios")[il] == 0);
                else                   L.is_recr = gguf_main.has(p + "ssm_out.weight");
                if (L.is_recr) n_recr++; else n_qsa++;
            } else {
                L.is_recr = false;
            }
            L.is_ple = gguf_main.has(p + "ple_key.weight");

            L.hc_attn_norm = reinterpret_cast<const float*>(gguf_main.get(p + "hc_attn_norm.weight").data);
            bind_or_fuse_rows(L.hc_attn_down_inject, p + "hc_attn_down_inject.weight", p + "hc_attn_down.weight", p + "hc_attn_inject.weight");
            L.hc_attn_up.bind(gguf_main.get(p + "hc_attn_up.weight"));
            L.hc_ffn_norm = reinterpret_cast<const float*>(gguf_main.get(p + "hc_ffn_norm.weight").data);
            bind_or_fuse_rows(L.hc_ffn_down_inject, p + "hc_ffn_down_inject.weight", p + "hc_ffn_down.weight", p + "hc_ffn_inject.weight");
            L.hc_ffn_up.bind(gguf_main.get(p + "hc_ffn_up.weight"));

            if (L.is_ple) {
                L.ple_key.bind(gguf_main.get(p + "ple_key.weight"));
                L.ple_value.bind(gguf_main.get(p + "ple_value.weight"));
                L.ple_norm_key   = reinterpret_cast<const float*>(gguf_main.get(p + "ple_norm_key.weight").data);
                L.ple_norm_query = reinterpret_cast<const float*>(gguf_main.get(p + "ple_norm_query.weight").data);
                L.ple_norm_conv  = reinterpret_cast<const float*>(gguf_main.get(p + "ple_norm_conv.weight").data);
                L.ple_conv1d     = upload_conv_f32(gguf_main.get(p + "ple_conv1d.weight"));
            }
            if (L.is_recr) {
                bind_or_fuse_rows(L.wqkv_z, p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight");
                bind_or_fuse_rows(L.ssm_beta_alpha, p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight");
                L.ssm_conv1d = reinterpret_cast<const float*>(gguf_main.get(p + "ssm_conv1d.weight").data);
                L.ssm_dt     = reinterpret_cast<const float*>(gguf_main.get(p + "ssm_dt.bias").data);
                L.ssm_a      = reinterpret_cast<const float*>(gguf_main.get(p + "ssm_a").data);
                L.ssm_norm   = reinterpret_cast<const float*>(gguf_main.get(p + "ssm_norm.weight").data);
                L.ssm_out.bind(gguf_main.get(p + "ssm_out.weight"));
            } else {
                L.wq.bind(gguf_main.get(p + "attn_q.weight"));
                L.wk.bind(gguf_main.get(p + "attn_k.weight"));
                L.wv.bind(gguf_main.get(p + "attn_v.weight"));
                L.wo.bind(gguf_main.get(p + "attn_output.weight"));
                L.attn_q_norm = reinterpret_cast<const float*>(gguf_main.get(p + "attn_q_norm.weight").data);
                L.attn_k_norm = reinterpret_cast<const float*>(gguf_main.get(p + "attn_k_norm.weight").data);
                if (gguf_main.has(p + "indexer.q_proj.weight")) {
                    L.idx_q_proj.bind(gguf_main.get(p + "indexer.q_proj.weight"));
                    L.idx_k_proj.bind(gguf_main.get(p + "indexer.k_proj.weight"));
                    L.idx_q_norm = reinterpret_cast<const float*>(gguf_main.get(p + "indexer.q_norm.weight").data);
                    L.idx_k_norm = reinterpret_cast<const float*>(gguf_main.get(p + "indexer.k_norm.weight").data);
                }
            }
            L.ffn_gate_inp.bind(gguf_main.get(p + "ffn_gate_inp.weight"));
            L.ffn_gate_inp_shexp = reinterpret_cast<const float*>(gguf_main.get(p + "ffn_gate_inp_shexp.weight").data);
            L.ffn_gate_exps.bind(gguf_main.get(p + "ffn_gate_exps.weight"));
            L.ffn_up_exps.bind(gguf_main.get(p + "ffn_up_exps.weight"));
            L.ffn_down_exps.bind(gguf_main.get(p + "ffn_down_exps.weight"));
            L.ffn_gate_shexp.bind(gguf_main.get(p + "ffn_gate_shexp.weight"));
            L.ffn_up_shexp.bind(gguf_main.get(p + "ffn_up_shexp.weight"));
            L.ffn_down_shexp.bind(gguf_main.get(p + "ffn_down_shexp.weight"));

            if (il >= n_layer) {
                L.nextn_eh_proj.bind(gguf_main.get(p + "nextn.eh_proj.weight"));
                L.nextn_enorm        = reinterpret_cast<const float*>(gguf_main.get(p + "nextn.enorm.weight").data);
                L.nextn_hnorm        = reinterpret_cast<const float*>(gguf_main.get(p + "nextn.hnorm.weight").data);
                L.nextn_hc_head_norm = reinterpret_cast<const float*>(gguf_main.get(p + "nextn.hc_head_norm.weight").data);
                L.nextn_hc_head_down.bind(gguf_main.get(p + "nextn.hc_head_down.weight"));
                L.nextn_hc_head_up.bind(gguf_main.get(p + "nextn.hc_head_up.weight"));
            }
        }

        // Read dynamic GDN / QSA / MoE dimensions from GGUF metadata & bound tensors
        gdn_n_kh     = gguf_main.kv_u64.count("qwen4exp.ssm.group_count")      ? int(gguf_main.kv_u64.at("qwen4exp.ssm.group_count"))      : 16;
        gdn_n_vh     = gguf_main.kv_u64.count("qwen4exp.ssm.time_step_rank")   ? int(gguf_main.kv_u64.at("qwen4exp.ssm.time_step_rank"))   : 32;
        gdn_qkv_dim  = 2 * gdn_n_kh * 128 + gdn_n_vh * 128;
        gdn_z_dim    = gdn_n_vh * 128;
        gdn_qkvz_dim = gdn_qkv_dim + gdn_z_dim;
        gdn_ba_dim   = 2 * gdn_n_vh;
        qsa_n_qh     = gguf_main.kv_u64.count("qwen4exp.attention.head_count")    ? int(gguf_main.kv_u64.at("qwen4exp.attention.head_count"))    : 16;
        qsa_n_kv     = gguf_main.kv_u64.count("qwen4exp.attention.head_count_kv") ? int(gguf_main.kv_u64.at("qwen4exp.attention.head_count_kv")) : 2;
        qsa_q_dim    = qsa_n_qh * 256;
        qsa_qfull_dim = 2 * qsa_q_dim;
        moe_n_exp    = int(layers[0].ffn_gate_exps.E);
        moe_top_k    = gguf_main.kv_u64.count("qwen4exp.expert_used_count") ? int(gguf_main.kv_u64.at("qwen4exp.expert_used_count")) : 8;
        moe_ff       = int(layers[0].ffn_gate_exps.N);
        moe_sh_ff    = int(layers[0].ffn_gate_shexp.N);

        HIP_CHECK(hipStreamCreate(&stream));
        HIP_CHECK(hipEventCreateWithFlags(&ev_tok_copied, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_ple_copied, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_moe_dedup,  hipEventDisableTiming));
        ROCBLAS_CHECK(rocblas_create_handle(&blas));
        ROCBLAS_CHECK(rocblas_set_stream(blas, stream));

        auto alloc_f = [&](size_t n) { float* p = nullptr; HIP_CHECK(hipMalloc(&p, n * sizeof(float))); return p; };
        auto alloc_h = [&](size_t n) { __half* p = nullptr; HIP_CHECK(hipMalloc(&p, n * sizeof(__half))); return p; };

        size_t B = size_t(max_batch);
        size_t q8_max_k = size_t(std::max({hc_dim, gdn_z_dim, qsa_q_dim}));
        d_tok_emb = alloc_f(size_t(n_embd) * B); d_ple_emb = alloc_f(size_t(n_embd) * B);
        d_res_hc  = alloc_f(size_t(hc_dim) * B); d_xn      = alloc_f(size_t(hc_dim) * B);
        d_lo_inj  = alloc_f(size_t(hc_lr + hc) * B); d_lo  = alloc_f(size_t(hc_lr) * B);
        d_inj     = alloc_f(size_t(hc) * B);     d_hc_gate = alloc_f(size_t(hc_dim) * B);
        d_cur     = alloc_f(size_t(n_embd) * B); d_block_out = alloc_f(size_t(n_embd) * B);
        HIP_CHECK(hipMalloc(&d_x_q8,  (q8_max_k / 32) * B * sizeof(block_q8_1_act)));
        HIP_CHECK(hipMalloc(&d_lo_q8, size_t(hc_lr / 32)  * B * sizeof(block_q8_1_act)));
        HIP_CHECK(hipMalloc(&d_sh_q8, size_t(moe_sh_ff / 32) * MAX_VERIFY * sizeof(block_q8_1_act)));
        HIP_CHECK(hipMalloc(&d_moe_q8, size_t(moe_ff / 32) * size_t(moe_top_k + 1) * MAX_VERIFY * sizeof(block_q8_1_act)));
        HIP_CHECK(hipMalloc(&d_uniq_exp,   size_t(moe_top_k * MAX_VERIFY) * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_uniq_cnt,   size_t(moe_top_k * MAX_VERIFY) * sizeof(int8_t)));
        HIP_CHECK(hipMalloc(&d_uniq_toks,  size_t(moe_top_k * MAX_VERIFY * MAX_VERIFY) * sizeof(int8_t)));
        HIP_CHECK(hipMalloc(&d_uniq_slots, size_t(moe_top_k * MAX_VERIFY * MAX_VERIFY) * sizeof(int8_t)));
        HIP_CHECK(hipMalloc(&d_n_uniq,     sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_uniq_exp_pin, size_t(moe_top_k * MAX_VERIFY) * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_n_uniq_pin,   sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_slot_ids_pin, size_t(moe_n_exp) * sizeof(int32_t)));

        d_ple_k = alloc_f(size_t(hc_dim) * B); d_ple_v = alloc_f(size_t(n_embd) * B);
        d_ple_gated = alloc_f(size_t(hc_dim) * B); d_ple_norm = alloc_f(size_t(hc_dim) * B);
        d_ple_conv_state = alloc_f(size_t(9) * hc_dim);
        HIP_CHECK(hipMalloc(&d_pos0, sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_pos1, sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_mtp_slot, sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_mtp_slot1, sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_mtp_slots, 8 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_mtp_slots1, 8 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_mtp_params, 2 * sizeof(MtpChainParams)));
        HIP_CHECK(hipMalloc(&d_mtp_picked, 8 * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_mtp_picked, 8 * sizeof(int32_t)));

        d_qkvz = alloc_f(size_t(gdn_qkvz_dim) * B); d_qkv_conv = alloc_f(size_t(gdn_qkv_dim) * B);
        d_ba = alloc_f(size_t(gdn_ba_dim) * B); d_beta = alloc_f(size_t(gdn_n_vh) * B); d_gate = alloc_f(size_t(gdn_n_vh) * B);
        d_gdn_out = alloc_f(size_t(gdn_z_dim) * B);

        d_q_full = alloc_f(size_t(qsa_qfull_dim) * B); d_q = alloc_f(size_t(qsa_q_dim) * B); d_attn_gate = alloc_f(size_t(qsa_q_dim) * B);
        d_k = alloc_f(size_t(qsa_n_kv * 256) * B); d_v = alloc_f(size_t(qsa_n_kv * 256) * B); d_attn_out = alloc_f(size_t(qsa_q_dim) * B);
        d_idx_q = alloc_f(512 * B); d_idx_k_raw = alloc_f(128 * B);
        d_idx_scores = alloc_f(size_t(max_ctx / 4) * B);
        HIP_CHECK(hipMalloc(&d_top_pools, size_t(512) * B * sizeof(int32_t)));

        d_mtp_h     = alloc_f(size_t(hc_dim));
        d_mtp_enorm = alloc_f(size_t(n_embd) * 2);
        d_mtp_hnorm = alloc_f(size_t(hc_dim) * 2);
        d_mtp_ehcat = alloc_f(size_t(2 * n_embd) * hc * 2);
        d_mtp_res   = alloc_f(size_t(hc_dim) * 2);

        d_rtr_logits = alloc_f(size_t(moe_n_exp) * B);
        HIP_CHECK(hipMalloc(&d_top_idx, size_t(moe_top_k) * B * sizeof(int32_t)));
        d_top_w = alloc_f(size_t(moe_top_k) * B); d_sh_gate = alloc_f(B);
        d_moe_inter = alloc_f(size_t(moe_ff) * size_t(moe_top_k + 1) * MAX_VERIFY);
        size_t max_pad = size_t(moe_top_k) * B + size_t(moe_n_exp) * 128;
        bool need_rocblas_moe = (moe_offload_enabled || moe_q4_mode == 0);
        size_t moe_act_rows = need_rocblas_moe ? max_pad : (size_t(moe_top_k) * B);
        size_t max_tiles = max_pad / 16;
        HIP_CHECK(hipMalloc(&d_exp_offsets,    size_t(2 * moe_n_exp + 2) * sizeof(int32_t)));
        HIP_CHECK(hipMemset(d_exp_offsets, 0,  size_t(2 * moe_n_exp + 2) * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_exp_offsets, size_t(moe_n_exp + 1) * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_active_ids,     size_t(moe_n_exp) * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_active_ids,  size_t(moe_n_exp) * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_pad_to_pair,    moe_act_rows * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_pair_to_pad,    size_t(moe_top_k) * B * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_moe_tasks,      4096 * sizeof(MoETask)));
        HIP_CHECK(hipMalloc(&d_n_tasks,        sizeof(int32_t)));
        if (need_rocblas_moe) {
            d_x_pad_fp16  = alloc_h(size_t(n_embd) * max_pad);
            d_gu_pad_fp16 = alloc_h(size_t(2 * moe_ff) * max_pad);
            auto alloc_pp_d = [&](size_t n) { __half** p = nullptr; HIP_CHECK(hipMalloc(&p, n * sizeof(__half*))); return p; };
            auto alloc_pp_h = [&](size_t n) { __half** p = nullptr; HIP_CHECK(hipHostMalloc(&p, n * sizeof(__half*))); return p; };
            d_A_ptrs_gu = alloc_pp_d(max_tiles); d_B_ptrs_gu = alloc_pp_d(max_tiles); d_C_ptrs_gu = alloc_pp_d(max_tiles);
            d_A_ptrs_dn = alloc_pp_d(max_tiles); d_B_ptrs_dn = alloc_pp_d(max_tiles); d_C_ptrs_dn = alloc_pp_d(max_tiles);
            h_A_ptrs_gu = alloc_pp_h(max_tiles); h_B_ptrs_gu = alloc_pp_h(max_tiles); h_C_ptrs_gu = alloc_pp_h(max_tiles);
            h_A_ptrs_dn = alloc_pp_h(max_tiles); h_B_ptrs_dn = alloc_pp_h(max_tiles); h_C_ptrs_dn = alloc_pp_h(max_tiles);
        }
        d_inter_pad_fp16 = alloc_h(size_t(moe_ff) * moe_act_rows);
        d_down_pad_fp16  = alloc_h(size_t(n_embd) * moe_act_rows);
        d_sh_g = alloc_f(size_t(moe_sh_ff) * B); d_sh_u = alloc_f(size_t(moe_sh_ff) * B); d_sh_out = alloc_f(size_t(n_embd) * B);

        // Split-KV Flash-Decoding scratch (MALL-hot!)
        d_qsa_part_o  = alloc_f(size_t(MAX_VERIFY) * size_t(qsa_n_qh) * 16 * 256);
        d_qsa_part_ml = alloc_f(size_t(MAX_VERIFY) * size_t(qsa_n_qh) * 16 * 2);

        d_w_fp16  = alloc_h(size_t(8) * 1024 * 2048); // 32 MB (MALL-tiled)
        d_x_fp16  = alloc_h(size_t(hc_dim) * B);
        d_xn_fp16 = alloc_h(size_t(hc_dim) * B);
        d_y_fp16  = alloc_h(size_t(std::max(gdn_qkvz_dim, qsa_qfull_dim)) * B);

        d_logits = alloc_f(size_t(n_vocab) * MAX_VERIFY);
        HIP_CHECK(hipMalloc(&d_argmax_i, MAX_VERIFY * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_argmax_i, MAX_VERIFY * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_topk_val, 32 * MAX_VERIFY * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_topk_val, 32 * MAX_VERIFY * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_topk_idx, 32 * MAX_VERIFY * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_topk_idx, 32 * MAX_VERIFY * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_topk_tmp_val, 1024 * MAX_VERIFY * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_topk_tmp_idx, 1024 * MAX_VERIFY * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_tok_emb, size_t(n_embd) * B * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_ple_emb, size_t(n_embd) * B * sizeof(float)));

        int n_cache_banks = has_slot1 ? 2 : 1;
        for (int b = 0; b < n_cache_banks; ++b) {
            d_cache_mtp_h[b] = alloc_f(size_t(hc_dim));
            d_cache_ple_conv[b] = alloc_f(size_t(9) * hc_dim);
            d_cache_gdn_conv[b].resize(n_layer, nullptr);
            d_cache_gdn_ssm[b].resize(n_layer, nullptr);
            for (int il = 0; il < n_layer; ++il) {
                if (layers[il].is_recr) {
                    d_cache_gdn_conv[b][il] = alloc_f(size_t(3) * gdn_qkv_dim);
                    d_cache_gdn_ssm[b][il]  = alloc_f(size_t(128) * 128 * gdn_n_vh);
                }
            }
        }
        tokenizer.init(gguf_main.vocab, gguf_main.merges, gguf_main.token_type);

        d_gdn_conv_states.resize(n_layer_all, nullptr);
        d_gdn_ssm_states.resize(n_layer_all, nullptr);
        d_k_caches.resize(n_layer_all, nullptr);        d_v_caches.resize(n_layer_all, nullptr);
        d_k_q8_caches.resize(n_layer_all, nullptr);     d_v_q8_caches.resize(n_layer_all, nullptr);
        d_k_q8_scales.resize(n_layer_all, nullptr);     d_v_q8_scales.resize(n_layer_all, nullptr);
        d_idx_raw_caches.resize(n_layer_all, nullptr);  d_idx_pool_caches.resize(n_layer_all, nullptr);
        gdn_slot_idx.assign(n_layer_all, -1);

        // Slot 0 = PLE conv; Slots 1..n_recr = GDN conv; Slots (1+n_recr)..(2*n_recr) = GDN SSM
        h_state_slots_init.resize(size_t(1 + 2 * n_recr));
        h_state_slots_init[0].cur = d_ple_conv_state;
        for (int s = 0; s < MAX_SNAP; ++s) h_state_slots_init[0].snap[s] = alloc_f(size_t(9) * hc_dim);

        int g_idx = 0;
        for (int il = 0; il < n_layer_all; ++il) {
            if (layers[il].is_recr) {
                gdn_slot_idx[il] = g_idx;
                d_gdn_conv_states[il] = alloc_f(size_t(3) * gdn_qkv_dim);
                d_gdn_ssm_states[il]  = alloc_f(size_t(128) * 128 * gdn_n_vh);
                h_state_slots_init[1 + g_idx].cur          = d_gdn_conv_states[il];
                h_state_slots_init[1 + n_recr + g_idx].cur = d_gdn_ssm_states[il];
                for (int s = 0; s < MAX_SNAP; ++s) {
                    h_state_slots_init[1 + g_idx].snap[s]          = alloc_f(size_t(3) * gdn_qkv_dim);
                    h_state_slots_init[1 + n_recr + g_idx].snap[s] = (s < 2) ? alloc_f(size_t(128) * 128 * gdn_n_vh) : nullptr;
                }
                g_idx++;
            } else {
                if (kv_q8) {
                    HIP_CHECK(hipMalloc(&d_k_q8_caches[il], size_t(max_ctx) * qsa_n_kv * 256));
                    HIP_CHECK(hipMalloc(&d_v_q8_caches[il], size_t(max_ctx) * qsa_n_kv * 256));
                    d_k_q8_scales[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 8);
                    d_v_q8_scales[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 8);
                } else {
                    d_k_caches[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 256);
                    d_v_caches[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 256);
                }
                d_idx_raw_caches[il]  = alloc_f(size_t(max_ctx) * 128);
                d_idx_pool_caches[il] = alloc_f(size_t(max_ctx / 4) * 128);
            }
        }
        HIP_CHECK(hipMalloc(&d_state_slots, h_state_slots_init.size() * sizeof(StateSlot)));
        d_gdn_replay_qkv[0]  = alloc_f(size_t(n_recr) * MAX_SNAP * gdn_qkv_dim);
        d_gdn_replay_beta[0] = alloc_f(size_t(n_recr) * MAX_SNAP * gdn_n_vh);
        d_gdn_replay_gate[0] = alloc_f(size_t(n_recr) * MAX_SNAP * gdn_n_vh);
        reset_state();

        if (has_slot1) {
            s1_ple_conv_state = alloc_f(size_t(9) * hc_dim);
            s1_mtp_h = alloc_f(size_t(hc_dim));
            s1_gdn_conv_states.resize(n_layer_all, nullptr);
            s1_gdn_ssm_states.resize(n_layer_all, nullptr);
            s1_k_caches.resize(n_layer_all, nullptr);        s1_v_caches.resize(n_layer_all, nullptr);
            s1_k_q8_caches.resize(n_layer_all, nullptr);     s1_v_q8_caches.resize(n_layer_all, nullptr);
            s1_k_q8_scales.resize(n_layer_all, nullptr);     s1_v_q8_scales.resize(n_layer_all, nullptr);
            s1_idx_raw_caches.resize(n_layer_all, nullptr);  s1_idx_pool_caches.resize(n_layer_all, nullptr);
            s1_state_slots_init.resize(size_t(1 + 2 * n_recr));
            s1_state_slots_init[0].cur = s1_ple_conv_state;
            for (int s = 0; s < MAX_SNAP; ++s) s1_state_slots_init[0].snap[s] = alloc_f(size_t(9) * hc_dim);
            int g1 = 0;
            for (int il = 0; il < n_layer_all; ++il) {
                if (layers[il].is_recr) {
                    s1_gdn_conv_states[il] = alloc_f(size_t(3) * gdn_qkv_dim);
                    s1_gdn_ssm_states[il]  = alloc_f(size_t(128) * 128 * gdn_n_vh);
                    s1_state_slots_init[1 + g1].cur          = s1_gdn_conv_states[il];
                    s1_state_slots_init[1 + n_recr + g1].cur = s1_gdn_ssm_states[il];
                    for (int s = 0; s < MAX_SNAP; ++s) {
                        s1_state_slots_init[1 + g1].snap[s]          = alloc_f(size_t(3) * gdn_qkv_dim);
                        s1_state_slots_init[1 + n_recr + g1].snap[s] = (s < 2) ? alloc_f(size_t(128) * 128 * gdn_n_vh) : nullptr;
                    }
                    g1++;
                } else {
                    if (kv_q8) {
                        HIP_CHECK(hipMalloc(&s1_k_q8_caches[il], size_t(max_ctx) * qsa_n_kv * 256));
                        HIP_CHECK(hipMalloc(&s1_v_q8_caches[il], size_t(max_ctx) * qsa_n_kv * 256));
                        s1_k_q8_scales[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 8);
                        s1_v_q8_scales[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 8);
                    } else {
                        s1_k_caches[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 256);
                        s1_v_caches[il] = alloc_h(size_t(max_ctx) * qsa_n_kv * 256);
                    }
                    s1_idx_raw_caches[il]  = alloc_f(size_t(max_ctx) * 128);
                    s1_idx_pool_caches[il] = alloc_f(size_t(max_ctx / 4) * 128);
                }
            }
            HIP_CHECK(hipMalloc(&s1_state_slots, s1_state_slots_init.size() * sizeof(StateSlot)));
            d_gdn_replay_qkv[1]  = alloc_f(size_t(n_recr) * MAX_SNAP * gdn_qkv_dim);
            d_gdn_replay_beta[1] = alloc_f(size_t(n_recr) * MAX_SNAP * gdn_n_vh);
            d_gdn_replay_gate[1] = alloc_f(size_t(n_recr) * MAX_SNAP * gdn_n_vh);
            reset_slot(1);
        }

        if (dense_q4_mode > 0) {
            repack_dense_weights(dense_q4_mode, dense_mask);
        }
        if (lm_q4_mode > 0) {
            size_t ls = 0, la = 0;
            repack_to_q4(lm_head, lm_q4_mode, ls, la);
            HIP_CHECK(hipStreamSynchronize(stream));
            fprintf(stderr, "[helios] repacked full LM head -> %s (%.1f MB, %.1f MB/tok saved)\n",
                    lm_q4_mode == 4 ? "HALO_Q4_0_64" : (lm_q4_mode == 3 ? "HALO_Q4_1_64" : (lm_q4_mode == 2 ? "HALO_Q4_0" : "HALO_Q4_1")), la / 1e6, ls / 1e6);
        }
        build_draft_lm_head(draft_vocab_n);
        if (moe_offload_enabled) {
            setup_moe_offload(main_path, moe_q4_mode);
            // Repack MTP layer in RAM so MTP speculative drafting stays 100% HIP-graphed!
            if (moe_q4_mode > 0) {
                size_t alloc = 0, old_b = 0;
                for (int il = n_layer; il < n_layer_all; ++il) {
                    repack_moe_tensor(layers[il].ffn_gate_exps, moe_q4_mode, alloc, old_b);
                    repack_moe_tensor(layers[il].ffn_up_exps,   moe_q4_mode, alloc, old_b);
                    repack_moe_tensor(layers[il].ffn_down_exps, moe_q4_mode, alloc, old_b);
                }
                HIP_CHECK(hipStreamSynchronize(stream));
            }
            release_repacked_mmap(/*skip_trunk_moe=*/true);
            bind_moe_offload_slab();
        } else {
            if (moe_q4_mode > 0) {
                repack_moe_exps(moe_q4_mode);
            }
            // Fix Mode 4 hybrid leak: release mmap whenever MoE was repacked (even if dense_q4_mode == 0)!
            if (moe_q4_mode > 0) {
                release_repacked_mmap(/*skip_trunk_moe=*/false);
            }
        }
        build_draft_tok_emb();

        if (cache_ram_mb > 0) {
            ram_cache.init(uint64_t(cache_ram_mb) * 1024ULL * 1024ULL, kv_q8 ? 1u : 0u);
        }
        if (!cache_disk_dir.empty() && cache_disk_gb > 0.0) {
            std::string bname = std::filesystem::path(main_path).filename().string();
            uint64_t fp = PrefixDiskCache::compute_model_fp(bname, gguf_main.file_size, n_layer, n_vocab, max_ctx);
            uint64_t budget = uint64_t(cache_disk_gb * 1024.0 * 1024.0 * 1024.0);
            disk_cache.init(cache_disk_dir, budget, fp, kv_q8 ? 1u : 0u);
        }

        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "[helios] loaded %d+%d layers (D=%d hc=%dx%d gdn=%dv qsa=%dq moe=%dx%d@top%d, main %.2f GB, ple %s %.2f GB, kv=%s, moe_offload=%s) in %.1f ms\n",
                n_layer, n_layer_all - n_layer, n_embd, hc, hc_lr, gdn_n_vh, qsa_n_qh, moe_n_exp, moe_ff, moe_top_k,
                gguf_main.file_size / 1e9,
                ple_mode_name(ple_mode), gguf_ple.file_size / 1e9,
                kv_q8 ? "q8_0" : "fp16",
                moe_offload_enabled ? "nvme" : "off",
                std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    // Move remaining small GPU-accessed tensors out of mmap, then unregister + MADV_DONTNEED mmap!
    void release_repacked_mmap(bool skip_trunk_moe = false) {
        auto tr0 = std::chrono::steady_clock::now();
        size_t moved = 0;
        auto in_mmap = [&](const void* p) { return in_any_mmap(p); };
        auto move_raw = [&](const void*& ptr, size_t nbytes) {
            if (!ptr || !in_mmap(ptr) || nbytes == 0) return;
            void* dst = nullptr;
            HIP_CHECK(hipMalloc(&dst, nbytes));
            repacked_allocs.push_back(dst);
            HIP_CHECK(hipMemcpyAsync(dst, ptr, nbytes, hipMemcpyHostToDevice, stream));
            ptr = dst;
            moved += nbytes;
        };
        auto tv_bytes = [&](const std::string& name) -> size_t {
            const auto& tv = gguf_main.get(name);
            size_t rows = 1;
            for (uint32_t d = 1; d < tv.n_dims; ++d) rows *= size_t(tv.ne[d]);
            return ggml_row_bytes(tv.type, tv.ne[0]) * rows;
        };
        auto move_f_tv = [&](const float*& p, const std::string& name) {
            if (!p || !in_mmap(p)) return;
            const void* vp = p; move_raw(vp, tv_bytes(name)); p = reinterpret_cast<const float*>(vp);
        };
        auto move_w = [&](WeightRef& W) {
            if (!W.ptr || !in_mmap(W.ptr)) return;
            size_t nb = W.exp_stride * size_t(W.E);
            const void* vp = W.ptr; move_raw(vp, nb); W.ptr = reinterpret_cast<const uint8_t*>(vp);
        };

        move_f_tv(out_hc_norm, "output_hc_norm.weight");
        move_w(out_hc_down); move_w(out_hc_up);
        move_w(lm_head);
        if (tok_embd_tv.data && in_mmap(tok_embd_tv.data)) {
            size_t tb = tv_bytes("token_embd.weight");
            tok_embd_ram.resize(tb);
            std::memcpy(tok_embd_ram.data(), tok_embd_tv.data, tb);
            tok_embd_tv.data = tok_embd_ram.data();
            moved += tb;
        }
        for (int il = 0; il < n_layer_all; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            move_f_tv(L.hc_attn_norm, p + "hc_attn_norm.weight"); move_w(L.hc_attn_down_inject); move_w(L.hc_attn_up);
            move_f_tv(L.hc_ffn_norm,  p + "hc_ffn_norm.weight");  move_w(L.hc_ffn_down_inject);  move_w(L.hc_ffn_up);
            if (L.is_ple) {
                move_w(L.ple_key); move_w(L.ple_value);
                move_f_tv(L.ple_norm_key,   p + "ple_norm_key.weight");
                move_f_tv(L.ple_norm_query, p + "ple_norm_query.weight");
                move_f_tv(L.ple_norm_conv,  p + "ple_norm_conv.weight");
            }
            if (L.is_recr) {
                move_w(L.wqkv_z); move_w(L.ssm_beta_alpha); move_w(L.ssm_out);
                move_f_tv(L.ssm_conv1d, p + "ssm_conv1d.weight");
                move_f_tv(L.ssm_dt,     p + "ssm_dt.bias");
                move_f_tv(L.ssm_a,      p + "ssm_a");
                move_f_tv(L.ssm_norm,   p + "ssm_norm.weight");
            } else {
                move_w(L.wq); move_w(L.wk); move_w(L.wv); move_w(L.wo);
                move_f_tv(L.attn_q_norm, p + "attn_q_norm.weight");
                move_f_tv(L.attn_k_norm, p + "attn_k_norm.weight");
                if (L.idx_q_proj.ptr) {
                    move_w(L.idx_q_proj); move_w(L.idx_k_proj);
                    move_f_tv(L.idx_q_norm,  p + "indexer.q_norm.weight");
                    move_f_tv(L.idx_k_norm,  p + "indexer.k_norm.weight");
                }
            }
            move_w(L.ffn_gate_inp);
            move_f_tv(L.ffn_gate_inp_shexp, p + "ffn_gate_inp_shexp.weight");
            if (!skip_trunk_moe || il >= n_layer) {
                move_w(L.ffn_gate_exps); move_w(L.ffn_up_exps); move_w(L.ffn_down_exps);
            }
            move_w(L.ffn_gate_shexp); move_w(L.ffn_up_shexp); move_w(L.ffn_down_shexp);
            if (il >= n_layer) {
                move_w(L.nextn_eh_proj); move_w(L.nextn_hc_head_down); move_w(L.nextn_hc_head_up);
                move_f_tv(L.nextn_enorm,        p + "nextn.enorm.weight");
                move_f_tv(L.nextn_hnorm,        p + "nextn.hnorm.weight");
                move_f_tv(L.nextn_hc_head_norm, p + "nextn.hc_head_norm.weight");
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        if (host_registered) {
            for (const auto& pt : gguf_main.parts) {
                if (pt.mapped && pt.mapped != MAP_FAILED) {
                    HIP_CHECK(hipHostUnregister(pt.mapped));
                }
            }
            host_registered = false;
        }
        if (d_repack_stage) {
            HIP_CHECK(hipFree(d_repack_stage));
            d_repack_stage = nullptr;
        }
        gguf_main.release_data_mmaps();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        fprintf(stderr, "[helios] released %.2f GB old mmap (moved %.1f MB remaining GPU tensors in %.1f ms)\n",
                gguf_main.file_size / 1e9, moved / 1e6, ms);
    }

    // Repack 3D MoE expert tensors [K, N, E] -> per-row SoA HALO_Q4_{0,1,1_64,0_64} (100% aligned & memory-safe!)
    void repack_moe_tensor(WeightRef& W, int mode, size_t& alloc_bytes, size_t& old_bytes) {
        if (!W.ptr || W.E <= 1 || (W.K % 32) != 0) return;
        uint32_t target_type = (mode == 4 && (W.K % 64) == 0) ? GGML_HALO_Q4_0_64
                             : ((mode == 3 && (W.K % 64) == 0) ? GGML_HALO_Q4_1_64
                             : ((mode == 2) ? GGML_HALO_Q4_0 : GGML_HALO_Q4_1));
        size_t new_rb = ggml_row_bytes(target_type, W.K);
        size_t new_es = new_rb * size_t(W.N);
        size_t new_tot = new_es * size_t(W.E);
        const uint8_t* old_ptr = W.ptr;
        size_t old_tot = W.exp_stride * size_t(W.E);
        old_bytes += old_tot;
        uint8_t* dst = nullptr;
        HIP_CHECK(hipMalloc(&dst, new_tot));
        repacked_allocs.push_back(dst);

        // Process experts in MALL-hot tiles (<= 16 MB in d_w_fp16 and <= REPACK_STAGE_BYTES in staging!)
        int max_e_fp16  = std::max(1, int((16ULL << 20) / (size_t(W.N) * size_t(W.K) * 2)));
        int max_e_stage = std::max(1, int(REPACK_STAGE_BYTES / std::max<size_t>(1, W.exp_stride)));
        int max_e = std::min(max_e_fp16, max_e_stage);
        for (int e0 = 0; e0 < int(W.E); e0 += max_e) {
            int ne = std::min(max_e, int(W.E) - e0);
            int nr = ne * int(W.N);
            const uint8_t* src_tile = stage_src_to_gpu(old_ptr + size_t(e0) * W.exp_stride, size_t(ne) * W.exp_stride);
            k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                src_tile, W.type, W.row_bytes, d_w_fp16, int(W.K), nr);
            if (target_type == GGML_HALO_Q4_0_64) {
                k_repack_to_halo_q4_0_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                    dst + size_t(e0) * new_es, new_rb, int(W.K), nr);
            } else if (target_type == GGML_HALO_Q4_1_64) {
                k_repack_to_halo_q4_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                    dst + size_t(e0) * new_es, new_rb, int(W.K), nr);
            } else if (target_type == GGML_HALO_Q4_0) {
                k_repack_to_halo_q4<false><<<(nr + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                    dst + size_t(e0) * new_es, new_rb, int(W.K), nr);
            } else {
                k_repack_to_halo_q4<true><<<(nr + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                    dst + size_t(e0) * new_es, new_rb, int(W.K), nr);
            }
        }
        if (!host_registered && in_any_mmap(old_ptr)) {
            HIP_CHECK(hipStreamSynchronize(stream));
            drop_mmap_pages(old_ptr, old_tot);
        }
        W.ptr = dst;
        W.type = target_type;
        W.row_bytes = new_rb;
        W.exp_stride = new_es;
        alloc_bytes += new_tot;
    }

    void repack_moe_exps(int mode) {
        auto tr0 = std::chrono::steady_clock::now();
        size_t alloc = 0, old_b = 0;
        // Repack ALL layers including MTP (exact trunk verify guarantees 0 quality loss, ~30% faster MTP!)
        for (int il = 0; il < n_layer_all; ++il) {
            auto& L = layers[il];
            repack_moe_tensor(L.ffn_gate_exps, mode, alloc, old_b);
            repack_moe_tensor(L.ffn_up_exps,   mode, alloc, old_b);
            repack_moe_tensor(L.ffn_down_exps, mode, alloc, old_b);
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        fprintf(stderr, "[helios] repacked %d layers MoE experts -> %s: %.2f GB (was %.2f GB) in %.1f ms\n",
                n_layer_all, mode == 4 ? "HALO_Q4_0_64" : (mode == 3 ? "HALO_Q4_1_64" : (mode == 2 ? "HALO_Q4_0" : "HALO_Q4_1")), alloc / 1e9, old_b / 1e9, ms);
    }

    // Mode 3: Build (once, streaming 1 layer at a time with ~450 MB peak RAM) or validate .halo_moe cache file
    void setup_moe_offload(const std::string& main_path, int moe_q4_mode) {
        if (moe_cache_file.empty()) {
            moe_cache_file = main_path + ".halo_moe_m" + std::to_string(moe_q4_mode);
        }
        HaloMoeFileHeader existing{};
        if (MoeExpertCache::validate_cache_file(moe_cache_file, gguf_main.file_size, n_layer, moe_n_exp, moe_q4_mode, existing)) {
            fprintf(stderr, "[helios] Mode 3 MoE cache hit: reusing %s (slot_stride=%llu B)\n",
                    moe_cache_file.c_str(), (unsigned long long)existing.slot_stride);
            return;
        }
        auto t0 = std::chrono::steady_clock::now();
        std::string tmp_path = moe_cache_file + ".tmp";
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) throw std::runtime_error("Cannot create Mode 3 .halo_moe cache file: " + tmp_path);

        HaloMoeFileHeader hdr{};
        std::memcpy(hdr.magic, HALO_MOE_MAGIC, 8);
        hdr.version = HALO_MOE_VERSION;
        hdr.n_layers = uint32_t(n_layer);
        hdr.n_experts = uint32_t(moe_n_exp);
        hdr.moe_q4_mode = uint32_t(moe_q4_mode);
        hdr.src_file_size = gguf_main.file_size;

        uint64_t cur_file_off = HALO_MOE_HEADER_DISK_BYTES;
        uint64_t max_bundle = 0;

        auto repack_layer_tmp = [&](const WeightRef& W, int mode, std::vector<uint8_t>& host_out,
                                    uint32_t& out_type, size_t& out_rb, size_t& out_es) {
            if (mode <= 0) {
                out_type = W.type;
                out_rb   = W.row_bytes;
                out_es   = W.exp_stride;
                host_out.clear();
                return;
            }
            uint32_t target_type = (mode == 4 && (W.K % 64) == 0) ? GGML_HALO_Q4_0_64
                                 : ((mode == 3 && (W.K % 64) == 0) ? GGML_HALO_Q4_1_64
                                 : ((mode == 2) ? GGML_HALO_Q4_0 : GGML_HALO_Q4_1));
            out_type = target_type;
            out_rb   = ggml_row_bytes(target_type, W.K);
            out_es   = out_rb * size_t(W.N);
            size_t tot = out_es * size_t(W.E);
            uint8_t* dst = nullptr;
            HIP_CHECK(hipMalloc(&dst, tot));
            int max_e_fp16  = std::max(1, int((16ULL << 20) / (size_t(W.N) * size_t(W.K) * 2)));
            int max_e_stage = std::max(1, int(REPACK_STAGE_BYTES / std::max<size_t>(1, W.exp_stride)));
            int max_e = std::min(max_e_fp16, max_e_stage);
            for (int e0 = 0; e0 < int(W.E); e0 += max_e) {
                int ne = std::min(max_e, int(W.E) - e0);
                int nr = ne * int(W.N);
                const uint8_t* src_tile = stage_src_to_gpu(W.ptr + size_t(e0) * W.exp_stride, size_t(ne) * W.exp_stride);
                k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                    src_tile, W.type, W.row_bytes, d_w_fp16, int(W.K), nr);
                if (target_type == GGML_HALO_Q4_0_64) {
                    k_repack_to_halo_q4_0_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                        dst + size_t(e0) * out_es, out_rb, int(W.K), nr);
                } else if (target_type == GGML_HALO_Q4_1_64) {
                    k_repack_to_halo_q4_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                        dst + size_t(e0) * out_es, out_rb, int(W.K), nr);
                } else if (target_type == GGML_HALO_Q4_0) {
                    k_repack_to_halo_q4<false><<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                        dst + size_t(e0) * out_es, out_rb, int(W.K), nr);
                } else {
                    k_repack_to_halo_q4<true><<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                        dst + size_t(e0) * out_es, out_rb, int(W.K), nr);
                }
            }
            host_out.resize(tot);
            HIP_CHECK(hipMemcpyAsync(host_out.data(), dst, tot, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipFree(dst));
            if (!host_registered && in_any_mmap(W.ptr)) {
                drop_mmap_pages(W.ptr, W.exp_stride * size_t(W.E));
            }
        };

        std::vector<uint8_t> tmp_g, tmp_u, tmp_d;
        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[il];
            auto& m = hdr.layers[il];
            size_t rb_g = 0, es_g = 0, rb_u = 0, es_u = 0, rb_d = 0, es_d = 0;
            repack_layer_tmp(L.ffn_gate_exps, moe_q4_mode, tmp_g, m.type_gate, rb_g, es_g);
            repack_layer_tmp(L.ffn_up_exps,   moe_q4_mode, tmp_u, m.type_up,   rb_u, es_u);
            repack_layer_tmp(L.ffn_down_exps, moe_q4_mode, tmp_d, m.type_down, rb_d, es_d);
            m.gate_rb = rb_g; m.up_rb = rb_u; m.down_rb = rb_d;
            m.gate_bytes = es_g; m.up_bytes = es_u; m.down_bytes = es_d;
            m.gate_off = 0;
            m.up_off   = ((m.gate_bytes + 63ULL) & ~63ULL);
            m.down_off = ((m.up_off + m.up_bytes + 63ULL) & ~63ULL);
            m.bundle_bytes = MoeExpertCache::align4k(size_t(m.down_off + m.down_bytes));
            m.layer_file_off = cur_file_off;
            max_bundle = std::max(max_bundle, m.bundle_bytes);

            const uint8_t* gp = (moe_q4_mode > 0) ? tmp_g.data() : L.ffn_gate_exps.ptr;
            const uint8_t* up = (moe_q4_mode > 0) ? tmp_u.data() : L.ffn_up_exps.ptr;
            const uint8_t* dp = (moe_q4_mode > 0) ? tmp_d.data() : L.ffn_down_exps.ptr;
            MoeExpertCache::write_layer_bundles(fd, m, moe_n_exp, gp, up, dp);
            cur_file_off += m.bundle_bytes * uint64_t(moe_n_exp);
        }
        hdr.slot_stride = MoeExpertCache::align4k(size_t(max_bundle));
        MoeExpertCache::write_header(fd, hdr);
        ::fsync(fd);
        ::close(fd);
        if (::rename(tmp_path.c_str(), moe_cache_file.c_str()) != 0) {
            throw std::runtime_error("Failed to rename Mode 3 .halo_moe cache file into place");
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios] Mode 3 built %s (%.2f GB, %d layers, slot_stride=%llu B) in %.1fs\n",
                moe_cache_file.c_str(), cur_file_off / 1e9, n_layer, (unsigned long long)hdr.slot_stride, sec);
    }

    void bind_moe_offload_slab() {
        if (!moe_cache.init_from_file(moe_cache_file, moe_cache_gb, ple_use_uring, true, moe_prefetch, -1)) {
            throw std::runtime_error("Failed to initialize Mode 3 MoeExpertCache from: " + moe_cache_file);
        }
        HIP_CHECK(hipHostRegister(moe_cache.slab_ptr, moe_cache.slab_bytes, hipHostRegisterMapped));
        moe_slab_registered = true;
        for (int il = 0; il < n_layer; ++il) {
            auto& L = layers[il];
            const auto& m = moe_cache.hdr.layers[il];
            L.ffn_gate_exps.ptr        = moe_cache.layer_gate_base(il);
            L.ffn_gate_exps.type       = m.type_gate;
            L.ffn_gate_exps.row_bytes  = size_t(m.gate_rb);
            L.ffn_gate_exps.exp_stride = moe_cache.slot_stride;

            L.ffn_up_exps.ptr          = moe_cache.layer_up_base(il);
            L.ffn_up_exps.type         = m.type_up;
            L.ffn_up_exps.row_bytes    = size_t(m.up_rb);
            L.ffn_up_exps.exp_stride   = moe_cache.slot_stride;

            L.ffn_down_exps.ptr        = moe_cache.layer_down_base(il);
            L.ffn_down_exps.type       = m.type_down;
            L.ffn_down_exps.row_bytes  = size_t(m.down_rb);
            L.ffn_down_exps.exp_stride = moe_cache.slot_stride;
        }
        fprintf(stderr, "[helios] Mode 3 MoE UMA LRU slab: %.2f GiB (%d / %d experts, uring=%s, direct=%s, prefetch=%s)\n",
                moe_cache.slab_bytes / double(1024ULL * 1024ULL * 1024ULL),
                moe_cache.num_slots, n_layer * moe_n_exp,
                moe_cache.reader.using_uring ? "yes" : "pread-fallback",
                moe_cache.reader.is_direct ? "O_DIRECT" : "buffered",
                moe_prefetch ? "on" : "off");
    }

    // Split Mode 3 expert slot resolution so GPU-resident shared expert overlaps with NVMe I/O!
    void begin_moe_dedup_readback(int T) {
        int cap = moe_top_k * T;
        HIP_CHECK(hipMemcpyAsync(h_n_uniq_pin, d_n_uniq, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_uniq_exp_pin, d_uniq_exp, size_t(cap) * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipEventRecord(ev_moe_dedup, stream));
    }

    void finish_moe_dedup_slots(int il, int T) {
        if (!moe_offload_enabled || il < 0 || il >= n_layer) return;
        int cap = moe_top_k * T;
        HIP_CHECK(hipEventSynchronize(ev_moe_dedup));
        int nu = std::clamp(*h_n_uniq_pin, 0, cap);
        moe_cache.resolve_experts(il, h_uniq_exp_pin, nu, h_slot_ids_pin, /*is_prefill=*/false);
        for (int i = nu; i < cap; ++i) h_slot_ids_pin[i] = -1;
        HIP_CHECK(hipMemcpyAsync(d_uniq_exp, h_slot_ids_pin, size_t(cap) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    }

    void resolve_moe_dedup_slots(int il, int T) {
        if (!moe_offload_enabled || il < 0 || il >= n_layer) return;
        begin_moe_dedup_readback(T);
        finish_moe_dedup_slots(il, T);
    }

    // Build fast draft-only LM head (top-N BPE tokens + special tokens 248040..248103 in HALO_Q4_1)!
    // Trunk verification ALWAYS uses the full 248,320-vocab lm_head -> 100% lossless!
    void build_draft_lm_head(int req_vocab) {
        if (req_vocab <= 0 || req_vocab >= n_vocab) {
            lm_head_draft = lm_head;
            draft_n_vocab = n_vocab;
            h_draft_to_full.resize(n_vocab);
            std::iota(h_draft_to_full.begin(), h_draft_to_full.end(), 0);
            return;
        }
        auto t0 = std::chrono::steady_clock::now();
        int n_spec = 64; // covers 248040..248103 (<|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>, vision)
        int spec_start = 248040;
        if (spec_start + n_spec > n_vocab) n_spec = std::max(0, n_vocab - spec_start);
        draft_n_vocab = std::max(1024, (req_vocab + 63) & ~63);
        int n_base = draft_n_vocab - n_spec;
        h_draft_to_full.resize(draft_n_vocab);
        for (int i = 0; i < n_base; ++i) h_draft_to_full[i] = i;
        for (int i = 0; i < n_spec; ++i) h_draft_to_full[n_base + i] = spec_start + i;

        // Repack draft rows (0..n_base-1 + special 248040..248103) -> HALO_Q4_1_64 (4.50 bpw vs 6.56 bpw Q6_K)!
        uint32_t d_type = GGML_HALO_Q4_1_64;
        size_t new_rb = ggml_row_bytes(d_type, lm_head.K);
        size_t new_b  = new_rb * size_t(draft_n_vocab);
        uint8_t* dst  = nullptr;
        HIP_CHECK(hipMalloc(&dst, new_b));
        repacked_allocs.push_back(dst);
        int tile_fp16  = std::max(1, int((16ULL << 20) / (size_t(lm_head.K) * 2)));
        int tile_stage = std::max(1, int(REPACK_STAGE_BYTES / std::max<size_t>(1, lm_head.row_bytes)));
        int tile_N = std::min(tile_fp16, tile_stage);
        auto pack_span = [&](int src_r0, int dst_r0, int cnt) {
            for (int off = 0; off < cnt; off += tile_N) {
                int nr = std::min(tile_N, cnt - off);
                const uint8_t* src_tile = stage_src_to_gpu(
                    lm_head.ptr + size_t(src_r0 + off) * lm_head.row_bytes, size_t(nr) * lm_head.row_bytes);
                k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                    src_tile, lm_head.type, lm_head.row_bytes,
                    d_w_fp16, int(lm_head.K), nr);
                k_repack_to_halo_q4_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(lm_head.K) * 2,
                    dst + size_t(dst_r0 + off) * new_rb, new_rb, int(lm_head.K), nr);
            }
        };
        pack_span(0, 0, n_base);
        if (n_spec > 0) pack_span(spec_start, n_base, n_spec);
        HIP_CHECK(hipStreamSynchronize(stream));
        lm_head_draft.ptr = dst;
        lm_head_draft.type = d_type;
        lm_head_draft.K = lm_head.K;
        lm_head_draft.N = draft_n_vocab;
        lm_head_draft.E = 1;
        lm_head_draft.row_bytes = new_rb;
        lm_head_draft.exp_stride = new_b;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios] built fast draft LM head (%d vocab, HALO_Q4_1_64, %.1f MB vs %.1f MB full) in %.1f ms\n",
                draft_n_vocab, new_b / 1e6, (lm_head.row_bytes * size_t(lm_head.N)) / 1e6, ms);
    }

    // Build compact GPU copy of ONLY the draft_n_vocab rows of token_embd (~18-34 MB)
    // so multi-step GPU-chained MTP graphs never need CPU round-trips between draft steps!
    void build_draft_tok_emb() {
        if (!tok_embd_tv.data || draft_n_vocab <= 0 || h_draft_to_full.size() < size_t(draft_n_vocab)) return;
        if (tok_embd_tv.type != GGML_IQ4_NL && tok_embd_tv.type != GGML_Q8_0) return;
        auto t0 = std::chrono::steady_clock::now();
        draft_tok_rb = ggml_row_bytes(tok_embd_tv.type, n_embd);
        size_t total_b = draft_tok_rb * size_t(draft_n_vocab);
        std::vector<uint8_t> staging(total_b);
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(tok_embd_tv.data);
        for (int i = 0; i < draft_n_vocab; ++i) {
            std::memcpy(staging.data() + size_t(i) * draft_tok_rb,
                        src_base + size_t(h_draft_to_full[i]) * draft_tok_rb,
                        draft_tok_rb);
        }
        HIP_CHECK(hipMalloc(&d_draft_tok_emb, total_b));
        repacked_allocs.push_back(d_draft_tok_emb);
        HIP_CHECK(hipMemcpy(d_draft_tok_emb, staging.data(), total_b, hipMemcpyHostToDevice));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios] built GPU draft token_embd table (%d rows, %.1f MB) in %.1f ms\n",
                draft_n_vocab, total_b / 1e6, ms);
    }

    void repack_to_f16(WeightRef& W, size_t& saved_bytes, size_t& alloc_bytes) {
        if (!W.ptr || W.type == GGML_F16) return;
        const uint8_t* old_ptr = W.ptr;
        size_t old_b = W.row_bytes * size_t(W.N);
        size_t new_rb = size_t(W.K) * 2;
        size_t new_b = new_rb * size_t(W.N);
        __half* dst = nullptr;
        HIP_CHECK(hipMalloc(&dst, new_b));
        repacked_allocs.push_back(dst);
        int tile_N = std::max(1, int(REPACK_STAGE_BYTES / std::max<size_t>(1, W.row_bytes)));
        for (int r0 = 0; r0 < int(W.N); r0 += tile_N) {
            int nr = std::min(tile_N, int(W.N) - r0);
            const uint8_t* src_tile = stage_src_to_gpu(old_ptr + size_t(r0) * W.row_bytes, size_t(nr) * W.row_bytes);
            k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(src_tile, W.type, W.row_bytes, dst + size_t(r0) * size_t(W.K), int(W.K), nr);
        }
        free_if_fused_gpu(old_ptr);
        W.ptr = reinterpret_cast<const uint8_t*>(dst);
        W.type = GGML_F16;
        W.row_bytes = new_rb;
        W.exp_stride = new_b;
        alloc_bytes += new_b;
        if (old_b > new_b) saved_bytes += (old_b - new_b);
    }

    void repack_to_q4(WeightRef& W, int mode, size_t& saved_bytes, size_t& alloc_bytes) {
        if (!W.ptr || (W.K % 32) != 0) return;
        uint32_t target_type = (mode == 4 && (W.K % 64) == 0) ? GGML_HALO_Q4_0_64
                             : ((mode == 3 && (W.K % 64) == 0) ? GGML_HALO_Q4_1_64
                             : ((mode == 2) ? GGML_HALO_Q4_0 : GGML_HALO_Q4_1));
        if (W.type == target_type) return;
        const uint8_t* old_ptr = W.ptr;
        size_t old_b = W.row_bytes * size_t(W.N);
        size_t new_rb = ggml_row_bytes(target_type, W.K);
        size_t new_b = new_rb * size_t(W.N);
        uint8_t* dst = nullptr;
        HIP_CHECK(hipMalloc(&dst, new_b));
        repacked_allocs.push_back(dst);
        auto launch_repack = [&](const uint8_t* src, uint32_t stype, size_t srb, uint8_t* dptr, int nr) {
            if (target_type == GGML_HALO_Q4_0_64) k_repack_to_halo_q4_0_64<<<(nr + 3) / 4, 128, 0, stream>>>(src, stype, srb, dptr, new_rb, int(W.K), nr);
            else if (target_type == GGML_HALO_Q4_1_64) k_repack_to_halo_q4_64<<<(nr + 3) / 4, 128, 0, stream>>>(src, stype, srb, dptr, new_rb, int(W.K), nr);
            else if (target_type == GGML_HALO_Q4_0) k_repack_to_halo_q4<false><<<(nr + 3) / 4, 128, 0, stream>>>(src, stype, srb, dptr, new_rb, int(W.K), nr);
            else k_repack_to_halo_q4<true><<<(nr + 3) / 4, 128, 0, stream>>>(src, stype, srb, dptr, new_rb, int(W.K), nr);
        };
        int tile_stage = std::max(1, int(REPACK_STAGE_BYTES / std::max<size_t>(1, W.row_bytes)));
        if (W.type == GGML_Q8_0 || W.type == GGML_F16 || W.type == GGML_F32 || W.type == GGML_BF16 || W.type == GGML_Q5_1) {
            for (int r0 = 0; r0 < int(W.N); r0 += tile_stage) {
                int nr = std::min(tile_stage, int(W.N) - r0);
                const uint8_t* src_tile = stage_src_to_gpu(old_ptr + size_t(r0) * W.row_bytes, size_t(nr) * W.row_bytes);
                launch_repack(src_tile, W.type, W.row_bytes, dst + size_t(r0) * new_rb, nr);
            }
        } else {
            // Dequant in tiles <= 16MB into d_w_fp16 then quantize -> HALO_Q4
            int tile_fp16 = std::max(1, int((16ULL << 20) / (size_t(W.K) * 2)));
            int tile_N = std::min(tile_fp16, tile_stage);
            for (int r0 = 0; r0 < int(W.N); r0 += tile_N) {
                int nr = std::min(tile_N, int(W.N) - r0);
                const uint8_t* src_tile = stage_src_to_gpu(old_ptr + size_t(r0) * W.row_bytes, size_t(nr) * W.row_bytes);
                k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                    src_tile, W.type, W.row_bytes, d_w_fp16, int(W.K), nr);
                launch_repack(reinterpret_cast<const uint8_t*>(d_w_fp16), GGML_F16, size_t(W.K) * 2,
                              dst + size_t(r0) * new_rb, nr);
            }
        }
        free_if_fused_gpu(old_ptr);
        if (!host_registered && in_any_mmap(old_ptr) && old_b >= (32ULL << 20)) {
            HIP_CHECK(hipStreamSynchronize(stream));
            drop_mmap_pages(old_ptr, old_b);
        }
        W.ptr = dst;
        W.type = target_type;
        W.row_bytes = new_rb;
        W.exp_stride = new_b;
        alloc_bytes += new_b;
        if (old_b > new_b) saved_bytes += (old_b - new_b);
    }

    void repack_to_q8_soa(WeightRef& W, size_t& alloc_bytes) {
        if (!W.ptr || W.type != GGML_Q8_0 || (W.K % 32) != 0) return;
        const uint8_t* old_ptr = W.ptr;
        size_t new_rb = ggml_row_bytes(GGML_HALO_Q8_0, W.K);
        size_t new_b  = new_rb * size_t(W.N);
        uint8_t* dst  = nullptr;
        HIP_CHECK(hipMalloc(&dst, new_b));
        repacked_allocs.push_back(dst);
        int tile_stage = std::max(1, int(REPACK_STAGE_BYTES / std::max<size_t>(1, W.row_bytes)));
        for (int r0 = 0; r0 < int(W.N); r0 += tile_stage) {
            int nr = std::min(tile_stage, int(W.N) - r0);
            const uint8_t* src_tile = stage_src_to_gpu(old_ptr + size_t(r0) * W.row_bytes, size_t(nr) * W.row_bytes);
            k_repack_to_halo_q8_0<<<(nr + 3) / 4, 128, 0, stream>>>(src_tile, W.row_bytes, dst + size_t(r0) * new_rb, new_rb, int(W.K), nr);
        }
        free_if_fused_gpu(old_ptr);
        W.ptr = dst;
        W.type = GGML_HALO_Q8_0;
        W.row_bytes = new_rb;
        W.exp_stride = new_b;
        alloc_bytes += new_b;
    }

    void repack_dense_weights(int mode, uint32_t mask) {
        auto tr0 = std::chrono::steady_clock::now();
        size_t saved = 0, alloc = 0;
        for (int il = 0; il < n_layer; ++il) {
            auto& L = layers[il];
            if (mask & 1u) { // GDN proj (wqkv_z + ssm_out; bit 7 (0x80) uses HALO_Q4_1_64 for extra -64MB/step!)
                if (L.is_recr) {
                    int gdn_m = (mask & 128u) ? ((mode == 4) ? 4 : 3) : mode;
                    repack_to_q4(L.wqkv_z, gdn_m, saved, alloc);
                    repack_to_q4(L.ssm_out, gdn_m, saved, alloc);
                }
            }
            if (mask & 2u) { // HC down + up -> Q4
                repack_to_q4(L.hc_attn_down_inject, mode, saved, alloc);
                repack_to_q4(L.hc_attn_up, mode, saved, alloc);
                repack_to_q4(L.hc_ffn_down_inject, mode, saved, alloc);
                repack_to_q4(L.hc_ffn_up, mode, saved, alloc);
            } else if (mask & 64u) { // HC w_down_inj lossless HALO_Q8_0, HC w_up -> HALO_Q4_1 (gs=32 asym, saves 73MB/step + 35ms prefill!)
                repack_to_q8_soa(L.hc_attn_down_inject, alloc);
                repack_to_q4(L.hc_attn_up, 1, saved, alloc);
                repack_to_q8_soa(L.hc_ffn_down_inject, alloc);
                repack_to_q4(L.hc_ffn_up, 1, saved, alloc);
            } else { // Keep HC 100% lossless bit-identical, repacked to aligned SoA HALO_Q8_0!
                repack_to_q8_soa(L.hc_attn_down_inject, alloc);
                repack_to_q8_soa(L.hc_attn_up, alloc);
                repack_to_q8_soa(L.hc_ffn_down_inject, alloc);
                repack_to_q8_soa(L.hc_ffn_up, alloc);
            }
            if (mask & 4u) { // QSA wq + wo
                if (!L.is_recr) {
                    repack_to_q4(L.wq, mode, saved, alloc);
                    repack_to_q4(L.wo, mode, saved, alloc);
                }
            }
            if (mask & 8u) { // MoE shared expert
                repack_to_q4(L.ffn_gate_shexp, mode, saved, alloc);
                repack_to_q4(L.ffn_up_shexp, mode, saved, alloc);
                repack_to_q4(L.ffn_down_shexp, mode, saved, alloc);
            }
            if (mask & 16u) { // MoE router F32 -> F16
                repack_to_f16(L.ffn_gate_inp, saved, alloc);
            }
            if (mask & 32u) { // QSA wk/wv + PLE key/value
                if (!L.is_recr) {
                    repack_to_q4(L.wk, mode, saved, alloc);
                    repack_to_q4(L.wv, mode, saved, alloc);
                }
                if (L.is_ple) {
                    repack_to_q4(L.ple_key, mode, saved, alloc);
                    repack_to_q4(L.ple_value, mode, saved, alloc);
                }
            }
        }
        if (mask & 2u) {
            repack_to_q4(out_hc_down, mode, saved, alloc);
            repack_to_q4(out_hc_up, mode, saved, alloc);
        } else if (mask & 64u) {
            repack_to_q8_soa(out_hc_down, alloc);
            repack_to_q4(out_hc_up, 1, saved, alloc);
        } else {
            repack_to_q8_soa(out_hc_down, alloc);
            repack_to_q8_soa(out_hc_up, alloc);
        }
        if ((mask & 16u) && n_layer_all > n_layer) {
            auto& M = layers[n_layer];
            repack_to_f16(M.ffn_gate_inp, saved, alloc);
            repack_to_q4(M.nextn_eh_proj, mode, saved, alloc);
            repack_to_q4(M.nextn_hc_head_down, mode, saved, alloc);
            repack_to_q4(M.nextn_hc_head_up, mode, saved, alloc);
            repack_to_q4(M.hc_attn_down_inject, mode, saved, alloc);
            repack_to_q4(M.hc_attn_up, mode, saved, alloc);
            repack_to_q4(M.hc_ffn_down_inject, mode, saved, alloc);
            repack_to_q4(M.hc_ffn_up, mode, saved, alloc);
            repack_to_q4(M.wq, mode, saved, alloc);
            repack_to_q4(M.wk, mode, saved, alloc);
            repack_to_q4(M.wv, mode, saved, alloc);
            repack_to_q4(M.wo, mode, saved, alloc);
            repack_to_q4(M.ffn_gate_shexp, mode, saved, alloc);
            repack_to_q4(M.ffn_up_shexp, mode, saved, alloc);
            repack_to_q4(M.ffn_down_shexp, mode, saved, alloc);
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        fprintf(stderr, "[helios] repacked dense weights -> %s (mask=0x%x): %.1f MB allocated, %.1f MB/tok saved in %.1f ms\n",
                (mode == 4 ? "HALO_Q4_0_64" : (mode == 3 ? "HALO_Q4_1_64" : (mode == 2 ? "HALO_Q4_0" : "HALO_Q4_1"))), mask, alloc / 1e6, saved / 1e6, ms);
    }

    void reset_slot(int sid) {
        if (sid == 0) { reset_state(); return; }
        s1_cur_pos = 0;
        s1_mtp_kv_len = 0;
        dflash_kv_pos[1] = 0;
        s1_token_history.clear();
        invalidate_q8();
        s1_state_slots_cur = s1_state_slots_init;
        HIP_CHECK(hipMemcpyAsync(s1_state_slots, s1_state_slots_init.data(),
                                 s1_state_slots_init.size() * sizeof(StateSlot), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemsetAsync(s1_ple_conv_state, 0, size_t(9) * hc_dim * sizeof(float), stream));
        for (int il = 0; il < n_layer; ++il) {
            if (layers[il].is_recr) {
                HIP_CHECK(hipMemsetAsync(s1_gdn_conv_states[il], 0, size_t(3) * gdn_qkv_dim * sizeof(float), stream));
                HIP_CHECK(hipMemsetAsync(s1_gdn_ssm_states[il], 0, size_t(128) * 128 * gdn_n_vh * sizeof(float), stream));
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    void reset_state() {
        cur_pos = 0;
        mtp_kv_len = 0;
        dflash_kv_pos[0] = 0;
        token_history.clear();
        invalidate_q8();
        h_state_slots_cur = h_state_slots_init;
        HIP_CHECK(hipMemcpyAsync(d_state_slots, h_state_slots_init.data(),
                                 h_state_slots_init.size() * sizeof(StateSlot), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemsetAsync(d_ple_conv_state, 0, size_t(9) * hc_dim * sizeof(float), stream));
        for (int il = 0; il < n_layer; ++il) {
            if (layers[il].is_recr) {
                HIP_CHECK(hipMemsetAsync(d_gdn_conv_states[il], 0, size_t(3) * gdn_qkv_dim * sizeof(float), stream));
                HIP_CHECK(hipMemsetAsync(d_gdn_ssm_states[il], 0, size_t(128) * 128 * gdn_n_vh * sizeof(float), stream));
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    void invalidate_q8() { last_q8_src = nullptr; last_fp16_src = nullptr; last_q8t_src = nullptr; }

    void ensure_q8(const float* X, int K, int T) {
        if (last_q8_src == X && last_q8_K == K && last_q8_T == T) return;
        k_quantize_x_q8_1<<<dim3(((K >> 5) + 3) / 4, T), 128, 0, stream>>>(X, d_x_q8, K);
        last_q8_src = X; last_q8_K = K; last_q8_T = T;
    }

    void ensure_x_fp16(const float* X, int K, int T) {
        if (last_fp16_src == X && last_fp16_K == K && last_fp16_T == T) return;
        size_t nx = size_t(K) * size_t(T);
        k_f32_to_fp16<<<((nx + 3) / 4 + 255) / 256, 256, 0, stream>>>(X, d_x_fp16, nx);
        last_fp16_src = X; last_fp16_K = K; last_fp16_T = T;
        last_q8t_src = nullptr;
    }

    void ensure_x_q8_tile(const float* X, int K, int T, int gs) {
        ensure_x_fp16(X, K, T);
        if (last_q8t_src == X && last_q8t_K == K && last_q8t_T == T && last_q8t_gs == gs) return;
        int n_tt = (T + 15) >> 4;
        if (gs == 64) {
            k_quantize_fp16_to_q8_tile<64><<<dim3(K >> 6, n_tt), 64, 0, stream>>>(
                d_x_fp16, reinterpret_cast<uint8_t*>(d_w_fp16), T, K);
        } else {
            k_quantize_fp16_to_q8_tile<32><<<dim3(((K >> 5) + 1) >> 1, n_tt), 64, 0, stream>>>(
                d_x_fp16, reinterpret_cast<uint8_t*>(d_w_fp16), T, K);
        }
        last_q8t_src = X; last_q8t_K = K; last_q8t_T = T; last_q8t_gs = gs;
    }

    // Native RDNA 3.5 WMMA FP16xFP16 -> FP16 (F32 compute = 19.6 TFLOPs, 4x faster than FP16->F32!)
    void gemm_fp16(const __half* W_fp16, const __half* X_fp16, float* Y_f32, int N, int T, int K, float scale = 1.0f, __half* Y_fp16 = nullptr) {
        float alpha = scale, beta = 0.0f;
        __half* dst_h = (Y_f32 == nullptr && Y_fp16 != nullptr) ? Y_fp16 : d_y_fp16;
        ROCBLAS_CHECK(rocblas_gemm_ex(
            blas, rocblas_operation_transpose, rocblas_operation_none,
            N, T, K, &alpha,
            W_fp16, rocblas_datatype_f16_r, K,
            X_fp16, rocblas_datatype_f16_r, K,
            &beta,
            dst_h, rocblas_datatype_f16_r, N,
            dst_h, rocblas_datatype_f16_r, N,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        if (Y_f32) {
            size_t ny = size_t(N) * size_t(T);
            k_fp16_to_f32<<<((ny + 3) / 4 + 255) / 256, 256, 0, stream>>>(dst_h, Y_f32, ny);
        }
    }

    bool can_linear_fp16(const WeightRef& W, int T) const {
        if (T <= MAX_VERIFY || active_lora_idx >= 0) return false;
        if (size_t(W.K) * size_t(W.N) > size_t(64) * 1024 * 2048) return false;
        if (ggml_is_halo_q4(W.type) && (W.K % 32 == 0)) {
            int gs = (W.type == GGML_HALO_Q4_1_64 || W.type == GGML_HALO_Q4_0_64) ? 64 : 32;
            size_t tile_b = (gs == 64) ? 1152 : 640;
            size_t q8_bytes = size_t((T + 15) >> 4) * size_t(W.K / gs) * tile_b;
            return (W.N >= 512 && T >= 64 && (W.K % 64 == 0) && q8_bytes <= (32ULL << 20));
        }
        return true;
    }

    // Dispatches multi-token register-reused GEMV (T <= 5) or native WMMA FP16->FP16 GEMM (T > 5)!
    void linear(const WeightRef& W, const float* X, float* Y, int T, float scale = 1.0f, const block_q8_1_act* Xq_override = nullptr, __half* Y_fp16 = nullptr) {
        if (T <= MAX_VERIFY || size_t(W.K) * size_t(W.N) > size_t(64) * 1024 * 2048) {
            const block_q8_1_act* xq = Xq_override;
            bool use_q6k_q8 = (W.type == GGML_Q6_K && W.N >= 16384);
            if (!xq && (ggml_uses_q8_1(W.type) || use_q6k_q8)) { ensure_q8(X, int(W.K), T); xq = d_x_q8; }
            bool use_ksplit = (W.N <= 1024 && W.K >= 1024 &&
                               (ggml_uses_q8_1(W.type) || W.type == GGML_F16 || W.type == GGML_F32 || W.type == GGML_BF16));
            auto launch = [&](auto mt_tag) {
                constexpr int MT = decltype(mt_tag)::value;
                if (use_q6k_q8) {
                    k_gemv_q6_K_q8_1_mt<MT><<<(int(W.N) + 7) / 8, 128, 0, stream>>>(
                        reinterpret_cast<const block_q6_K*>(W.ptr), xq, Y, int(W.K), int(W.N), T, scale);
                } else if (use_ksplit && W.type == GGML_HALO_Q8_0) {
                    k_gemv_halo_q8_2row_ksplit_mt<MT><<<(int(W.N) + 1) / 2, 256, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                } else if (use_ksplit && ggml_is_halo_q4(W.type) && W.N >= 160 && (W.K & 1023) == 0) {
                    auto launch_q4_ks = [&](auto qm_tag) {
                        constexpr int QM = decltype(qm_tag)::value;
                        if (W.K <= 2048) k_gemv_halo_q4_2row_ksplit_mt<MT, QM, 2><<<(int(W.N) + 1) / 2, 64, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                        else             k_gemv_halo_q4_2row_ksplit_mt<MT, QM, 4><<<(int(W.N) + 1) / 2, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                    };
                    if (W.type == GGML_HALO_Q4_0_64)      launch_q4_ks(std::integral_constant<int, 3>{});
                    else if (W.type == GGML_HALO_Q4_1_64) launch_q4_ks(std::integral_constant<int, 2>{});
                    else if (W.type == GGML_HALO_Q4_1)    launch_q4_ks(std::integral_constant<int, 1>{});
                    else                                  launch_q4_ks(std::integral_constant<int, 0>{});
                } else if (use_ksplit) {
                    k_gemv_ksplit_mt<MT><<<int(W.N), 256, 0, stream>>>(W.ptr, W.type, W.row_bytes, X, xq, Y, int(W.K), int(W.N), T, scale);
                } else if (W.type == GGML_HALO_Q4_0_64 && W.N >= 1024 && T == 1) {
                    k_gemv_halo_q4_4row_t1<3><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_1_64 && W.N >= 1024 && T == 1) {
                    k_gemv_halo_q4_4row_t1<2><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_1 && W.N >= 1024 && T == 1) {
                    k_gemv_halo_q4_4row_t1<1><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_0 && W.N >= 1024 && T == 1) {
                    k_gemv_halo_q4_4row_t1<0><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_0_64 && W.N >= 2048 && (MT == 2 || MT == 3) && T == MT) {
                    k_gemv_halo_q4_4row_mt<MT, 3><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_1_64 && W.N >= 2048 && (MT == 2 || MT == 3) && T == MT) {
                    k_gemv_halo_q4_4row_mt<MT, 2><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_1 && W.N >= 2048 && (MT == 2 || MT == 3) && T == MT) {
                    k_gemv_halo_q4_4row_mt<MT, 1><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_0 && W.N >= 2048 && (MT == 2 || MT == 3) && T == MT) {
                    k_gemv_halo_q4_4row_mt<MT, 0><<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_HALO_Q4_0_64 && W.N >= 1024) {
                    k_gemv_halo_q4_2row_mt<MT, 3><<<(int(W.N) + 7) / 8, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                } else if (W.type == GGML_HALO_Q4_1_64 && W.N >= 1024) {
                    k_gemv_halo_q4_2row_mt<MT, 2><<<(int(W.N) + 7) / 8, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                } else if (W.type == GGML_HALO_Q4_1 && W.N >= 1024) {
                    k_gemv_halo_q4_2row_mt<MT, 1><<<(int(W.N) + 7) / 8, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                } else if (W.type == GGML_HALO_Q4_0 && W.N >= 1024) {
                    k_gemv_halo_q4_2row_mt<MT, 0><<<(int(W.N) + 7) / 8, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                } else if (W.type == GGML_Q8_0 && W.N >= 1024 && T == 1) {
                    k_gemv_q8_0_4row_t1<<<(int(W.N) + 15) / 16, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), scale);
                } else if (W.type == GGML_Q8_0 && W.N >= 1024) {
                    k_gemv_q8_0_2row_mt<MT><<<(int(W.N) + 7) / 8, 128, 0, stream>>>(W.ptr, W.row_bytes, xq, Y, int(W.K), int(W.N), T, scale);
                } else {
                    k_gemv_quant_mt<MT><<<(int(W.N) + 3) / 4, 128, 0, stream>>>(W.ptr, W.type, W.row_bytes, X, xq, Y, int(W.K), int(W.N), T, scale);
                }
            };
            if (T == 1)      launch(std::integral_constant<int, 1>{});
            else if (T == 2) launch(std::integral_constant<int, 2>{});
            else if (T == 3) launch(std::integral_constant<int, 3>{});
            else if (T == 4) launch(std::integral_constant<int, 4>{});
            else if (T == 5) launch(std::integral_constant<int, 5>{});
            else             launch(std::integral_constant<int, MAX_VERIFY>{});
        } else {
            int N_tot = int(W.N), K_tot = int(W.K);
            if (ggml_is_halo_q4(W.type) && (K_tot % 32 == 0)) {
                int gs = (W.type == GGML_HALO_Q4_1_64 || W.type == GGML_HALO_Q4_0_64) ? 64 : 32;
                size_t tile_b = (gs == 64) ? 1152 : 640;
                size_t q8_bytes = size_t((T + 15) >> 4) * size_t(K_tot / gs) * tile_b;
                if (N_tot >= 512 && T >= 64 && (K_tot % 64 == 0) && q8_bytes <= (32ULL << 20)) {
                    ensure_x_q8_tile(X, K_tot, T, gs);
                    dim3 grid((N_tot + 127) / 128, (T + 127) / 128);
                    auto launch_w4a8 = [&](auto qm_tag) {
                        constexpr int QM = decltype(qm_tag)::value;
                        if (Y == nullptr) {
                            __half* dst_h = Y_fp16 ? Y_fp16 : d_y_fp16;
                            k_gemm_halo_q4_w4a8_128x128<QM, true><<<grid, 256, 0, stream>>>(
                                W.ptr, W.row_bytes, reinterpret_cast<const uint8_t*>(d_w_fp16),
                                nullptr, dst_h, N_tot, T, K_tot, scale);
                        } else {
                            k_gemm_halo_q4_w4a8_128x128<QM, false><<<grid, 256, 0, stream>>>(
                                W.ptr, W.row_bytes, reinterpret_cast<const uint8_t*>(d_w_fp16),
                                Y, nullptr, N_tot, T, K_tot, scale);
                        }
                    };
                    if (W.type == GGML_HALO_Q4_0_64)      launch_w4a8(std::integral_constant<int, 3>{});
                    else if (W.type == GGML_HALO_Q4_1_64) launch_w4a8(std::integral_constant<int, 2>{});
                    else if (W.type == GGML_HALO_Q4_1)    launch_w4a8(std::integral_constant<int, 1>{});
                    else                                  launch_w4a8(std::integral_constant<int, 0>{});
                    return;
                }
                ensure_x_fp16(X, K_tot, T);
                auto launch_wmma = [&](auto qm_tag) {
                    constexpr int QM = decltype(qm_tag)::value;
                    if (N_tot >= 512 && T >= 128) {
                        dim3 grid((N_tot + 127) / 128, (T + 127) / 128);
                        k_gemm_halo_q4_wmma_128x128<QM><<<grid, 256, 0, stream>>>(W.ptr, W.row_bytes, d_x_fp16, Y, N_tot, T, K_tot, scale);
                    } else {
                        dim3 grid((N_tot + 63) / 64, (T + 63) / 64);
                        k_gemm_halo_q4_wmma_64x64<QM><<<grid, 128, 0, stream>>>(W.ptr, W.row_bytes, d_x_fp16, Y, N_tot, T, K_tot, scale);
                    }
                };
                if (W.type == GGML_HALO_Q4_0_64)      launch_wmma(std::integral_constant<int, 3>{});
                else if (W.type == GGML_HALO_Q4_1_64) launch_wmma(std::integral_constant<int, 2>{});
                else if (W.type == GGML_HALO_Q4_1)    launch_wmma(std::integral_constant<int, 1>{});
                else                                  launch_wmma(std::integral_constant<int, 0>{});
                if (active_lora_idx >= 0) apply_lora_if_active(W, X, Y, T, scale);
                return;
            }
            ensure_x_fp16(X, K_tot, T);
            last_q8t_src = nullptr;
            size_t full_bytes = size_t(N_tot) * size_t(K_tot) * 2;
            if (full_bytes <= (16ULL << 20)) {
                k_dequant_to_fp16<<<dim3((N_tot + 3) / 4), 128, 0, stream>>>(W.ptr, W.type, W.row_bytes, d_w_fp16, K_tot, N_tot);
                gemm_fp16(d_w_fp16, d_x_fp16, Y, N_tot, T, K_tot, scale, Y_fp16);
            } else {
                // MALL-cache tiled dequant + GEMM (keeps FP16 weight tile <= 16 MB inside Strix Halo's 32 MB MALL!)
                int tile_N = std::max(256, int((16ULL << 20) / (size_t(K_tot) * 2)) & ~255);
                float alpha = scale, beta = 0.0f;
                __half* dst_h = (Y == nullptr && Y_fp16 != nullptr) ? Y_fp16 : d_y_fp16;
                for (int r0 = 0; r0 < N_tot; r0 += tile_N) {
                    int nr = std::min(tile_N, N_tot - r0);
                    k_dequant_to_fp16<<<dim3((nr + 3) / 4), 128, 0, stream>>>(
                        W.ptr + size_t(r0) * W.row_bytes, W.type, W.row_bytes, d_w_fp16, K_tot, nr);
                    ROCBLAS_CHECK(rocblas_gemm_ex(
                        blas, rocblas_operation_transpose, rocblas_operation_none,
                        nr, T, K_tot, &alpha,
                        d_w_fp16, rocblas_datatype_f16_r, K_tot,
                        d_x_fp16, rocblas_datatype_f16_r, K_tot,
                        &beta,
                        dst_h + r0, rocblas_datatype_f16_r, N_tot,
                        dst_h + r0, rocblas_datatype_f16_r, N_tot,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                }
                if (Y) {
                    size_t ny = size_t(N_tot) * size_t(T);
                    k_fp16_to_f32<<<((ny + 3) / 4 + 255) / 256, 256, 0, stream>>>(dst_h, Y, ny);
                }
            }
        }
        if (active_lora_idx >= 0) apply_lora_if_active(W, X, Y, T, scale);
    }

    // Core HC projection body (assumes d_xn + optional d_x_q8/d_x_fp16 are ALREADY populated!):
    // Decode T<=5: 2 kernels; Prefill T>5: direct FP16->FP16 pipeline (zero FP16<->F32 roundtrips!)
    void hc_mix_from_xn(const WeightRef& w_down_inj, const WeightRef& w_up,
                        float* mixed_out, bool has_inj, int T, bool write_f32 = true)
    {
        float inv_hc = 1.0f / float(hc);
        if (T <= MAX_VERIFY) {
            bool want_q8 = ggml_uses_q8_1(w_down_inj.type);
            float* lo_buf = has_inj ? d_lo_inj : d_lo;
            int lo_stride = has_inj ? (hc_lr + hc) : hc_lr;
            linear(w_down_inj, d_xn, lo_buf, T, inv_hc, want_q8 ? d_x_q8 : nullptr);
            if ((w_up.type == GGML_HALO_Q8_0 || ggml_is_halo_q4(w_up.type)) && hc == 4 && hc_lr == 256) {
                if (T == 1)      k_hc_up_from_lo_inj_mt<1><<<n_embd / 8, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, lo_buf, lo_stride, d_xn, mixed_out, n_embd, T);
                else if (T <= 3) k_hc_up_from_lo_inj_mt<3><<<n_embd / 8, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, lo_buf, lo_stride, d_xn, mixed_out, n_embd, T);
                else if (T == 4) k_hc_up_from_lo_inj_mt<4><<<n_embd / 8, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, lo_buf, lo_stride, d_xn, mixed_out, n_embd, T);
                else if (T == 5) k_hc_up_from_lo_inj_mt<5><<<n_embd / 8, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, lo_buf, lo_stride, d_xn, mixed_out, n_embd, T);
                else             k_hc_up_from_lo_inj_mt<MAX_VERIFY><<<n_embd / 8, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, lo_buf, lo_stride, d_xn, mixed_out, n_embd, T);
            } else {
                k_hc_lo_silu_q8<<<T, 256, 0, stream>>>(lo_buf, lo_stride, d_lo, d_lo_q8, hc_lr);
                if (T == 1)      k_hc_up_silu_gated_mean_mt<1><<<n_embd / 4, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, d_lo, d_lo_q8, d_xn, mixed_out, n_embd, hc, hc_lr, T);
                else if (T <= 3) k_hc_up_silu_gated_mean_mt<3><<<n_embd / 4, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, d_lo, d_lo_q8, d_xn, mixed_out, n_embd, hc, hc_lr, T);
                else if (T == 4) k_hc_up_silu_gated_mean_mt<4><<<n_embd / 4, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, d_lo, d_lo_q8, d_xn, mixed_out, n_embd, hc, hc_lr, T);
                else if (T == 5) k_hc_up_silu_gated_mean_mt<5><<<n_embd / 4, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, d_lo, d_lo_q8, d_xn, mixed_out, n_embd, hc, hc_lr, T);
                else             k_hc_up_silu_gated_mean_mt<MAX_VERIFY><<<n_embd / 4, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, d_lo, d_lo_q8, d_xn, mixed_out, n_embd, hc, hc_lr, T);
            }
            invalidate_q8();
        } else {
            // Direct FP16 pipeline: d_xn_fp16 ALREADY holds normalized xn (no FP32 d_xn written/read!)
            int N_dn = int(w_down_inj.N);
            float* out_f32_ptr = write_f32 ? mixed_out : nullptr;
            auto launch_hc_up_wmma_lr = [&]<int LR>() {
                dim3 ug(n_embd / 64, (T + 63) / 64);
                if (w_up.type == GGML_HALO_Q8_0) {
                    k_hc_up_gated_mean_wmma_q8_tiled<LR><<<ug, 256, 0, stream>>>(w_up.ptr, w_up.row_bytes, d_w_fp16, d_xn_fp16, out_f32_ptr, d_x_fp16, n_embd, T);
                } else if (w_up.type == GGML_HALO_Q4_0_64) {
                    k_hc_up_gated_mean_wmma_q4_tiled<3, LR><<<ug, 256, 0, stream>>>(w_up.ptr, w_up.row_bytes, d_w_fp16, d_xn_fp16, out_f32_ptr, d_x_fp16, n_embd, T);
                } else if (w_up.type == GGML_HALO_Q4_1_64) {
                    k_hc_up_gated_mean_wmma_q4_tiled<2, LR><<<ug, 256, 0, stream>>>(w_up.ptr, w_up.row_bytes, d_w_fp16, d_xn_fp16, out_f32_ptr, d_x_fp16, n_embd, T);
                } else if (w_up.type == GGML_HALO_Q4_1) {
                    k_hc_up_gated_mean_wmma_q4_tiled<1, LR><<<ug, 256, 0, stream>>>(w_up.ptr, w_up.row_bytes, d_w_fp16, d_xn_fp16, out_f32_ptr, d_x_fp16, n_embd, T);
                } else {
                    k_hc_up_gated_mean_wmma_q4_tiled<0, LR><<<ug, 256, 0, stream>>>(w_up.ptr, w_up.row_bytes, d_w_fp16, d_xn_fp16, out_f32_ptr, d_x_fp16, n_embd, T);
                }
            };
            auto launch_hc_up_wmma = [&]() {
                k_hc_split_silu_fp16_in<<<T, 256, 0, stream>>>(d_y_fp16, has_inj ? d_lo_inj : nullptr, d_w_fp16, hc_lr, has_inj ? hc : 0);
                if (hc_lr == 320) launch_hc_up_wmma_lr.template operator()<320>();
                else              launch_hc_up_wmma_lr.template operator()<256>();
                last_q8_src = nullptr; last_q8t_src = nullptr;
                last_fp16_src = mixed_out; last_fp16_K = n_embd; last_fp16_T = T;
            };
            bool up_wmma_ok = (w_up.type == GGML_HALO_Q8_0 || ggml_is_halo_q4(w_up.type)) && hc == 4 && (hc_lr == 256 || hc_lr == 320);
            if (w_down_inj.type == GGML_HALO_Q8_0 && up_wmma_ok && hc_dim == 8192 && hc_lr == 256 && T >= 64) {
                // Single-pass FUSED W8A8 INT8-WMMA HC down_inject + SiLU (r-outer, 2x matrix-core rate!)
                k_hc_down_inj_w8a8_256x32<<<(T + 31) / 32, 256, 0, stream>>>(
                    w_down_inj.ptr, w_down_inj.row_bytes, d_xn_fp16, d_w_fp16,
                    has_inj ? d_lo_inj : nullptr, T, hc_dim, inv_hc, has_inj);
                launch_hc_up_wmma_lr.template operator()<256>();
                last_q8_src = nullptr; last_q8t_src = nullptr;
                last_fp16_src = mixed_out; last_fp16_K = n_embd; last_fp16_T = T;
                return;
            }
            if (w_down_inj.type == GGML_HALO_Q8_0 && up_wmma_ok && hc_dim == 10240 && hc_lr == 320 && T >= 64) {
                // FUSED W8A8 INT8-WMMA HC down_inject + SiLU for Qwen3.8-Flash-Next (hc_lr=320, 2x160 tiles)
                k_hc_down_inj_w8a8_tile160x32<<<dim3((T + 31) / 32, 2), 256, 0, stream>>>(
                    w_down_inj.ptr, w_down_inj.row_bytes, d_xn_fp16, d_w_fp16,
                    has_inj ? d_lo_inj : nullptr, T, hc_dim, inv_hc, has_inj);
                launch_hc_up_wmma_lr.template operator()<320>();
                last_q8_src = nullptr; last_q8t_src = nullptr;
                last_fp16_src = mixed_out; last_fp16_K = n_embd; last_fp16_T = T;
                return;
            }
            last_q8t_src = nullptr;
            k_dequant_to_fp16<<<(N_dn + 3) / 4, 128, 0, stream>>>(w_down_inj.ptr, w_down_inj.type, w_down_inj.row_bytes, d_w_fp16, int(w_down_inj.K), N_dn);
            float alpha = inv_hc, beta = 0.0f;
            ROCBLAS_CHECK(rocblas_gemm_ex(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                N_dn, T, hc_dim, &alpha,
                d_w_fp16,  rocblas_datatype_f16_r, hc_dim,
                d_xn_fp16, rocblas_datatype_f16_r, hc_dim,
                &beta,
                d_y_fp16, rocblas_datatype_f16_r, N_dn,
                d_y_fp16, rocblas_datatype_f16_r, N_dn,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            if (up_wmma_ok) {
                launch_hc_up_wmma();
                return;
            }
            // SiLU directly from d_y_fp16 -> d_x_fp16 (lo_fp16) + copy inj to d_lo_inj!
            k_hc_split_silu_fp16_in<<<T, hc_lr, 0, stream>>>(d_y_fp16, has_inj ? d_lo_inj : nullptr, d_x_fp16, hc_lr, has_inj ? hc : 0);
            // hc_up directly from d_x_fp16 -> d_y_fp16 (gate_fp16)
            k_dequant_to_fp16<<<(hc_dim + 3) / 4, 128, 0, stream>>>(w_up.ptr, w_up.type, w_up.row_bytes, d_w_fp16, hc_lr, hc_dim);
            float a1 = 1.0f;
            ROCBLAS_CHECK(rocblas_gemm_ex(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                hc_dim, T, hc_lr, &a1,
                d_w_fp16, rocblas_datatype_f16_r, hc_lr,
                d_x_fp16, rocblas_datatype_f16_r, hc_lr,
                &beta,
                d_y_fp16, rocblas_datatype_f16_r, hc_dim,
                d_y_fp16, rocblas_datatype_f16_r, hc_dim,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            // Fused gated_mean directly from d_xn_fp16 & d_y_fp16 -> writes BOTH mixed_out (F32) AND d_x_fp16!
            k_hc_gated_mean_fp16<<<dim3(n_embd / 256, T), 256, 0, stream>>>(d_xn_fp16, d_y_fp16, mixed_out, d_x_fp16, n_embd, hc, T);
            last_q8_src = nullptr; last_q8t_src = nullptr;
            last_fp16_src = mixed_out; last_fp16_K = n_embd; last_fp16_T = T;
        }
    }

    void hc_mix(const float* res_hc, const float* w_norm, const WeightRef& w_down_inj, const WeightRef& w_up,
                float* mixed_out, bool has_inj, int T, bool write_f32 = true)
    {
        bool want_q8 = (T <= MAX_VERIFY && ggml_uses_q8_1(w_down_inj.type));
        bool want_fp16 = (T > MAX_VERIFY);
        if (want_fp16) {
            k_grouped_rmsnorm_fp16<<<dim3(hc, T), 256, 0, stream>>>(res_hc, w_norm, d_xn_fp16, hc, eps, n_embd);
        } else {
            k_grouped_rmsnorm_q8<<<dim3(hc, T), 256, 0, stream>>>(
                res_hc, w_norm, want_fp16 ? nullptr : d_xn, want_q8 ? d_x_q8 : nullptr, want_fp16 ? d_xn_fp16 : nullptr, n_embd, hc, eps);
        }
        last_q8_src   = want_q8 ? d_xn : nullptr; last_q8_K = hc_dim; last_q8_T = T;
        last_fp16_src = nullptr; last_q8t_src = nullptr;
        hc_mix_from_xn(w_down_inj, w_up, mixed_out, has_inj, T, write_f32);
    }

    // Fused combine(prev_out) + norm(next) + hc_mix: ONLY 3 kernels instead of 6!
    void hc_combine_and_mix(float* res_hc, const float* prev_out, const float* w_norm,
                            const WeightRef& w_down_inj, const WeightRef& w_up,
                            float* mixed_out, bool has_inj, int T, bool defer_res = false, bool write_f32 = true, bool prev_out_fp16 = false)
    {
        bool want_q8 = (T <= MAX_VERIFY && ggml_uses_q8_1(w_down_inj.type));
        bool want_fp16 = (T > MAX_VERIFY);
        if (want_fp16) {
            if (defer_res && hc == 4) {
                if (prev_out_fp16) k_hc_combine_defer_norm_fp16<true><<<T, 256, 0, stream>>>(res_hc, prev_out, d_lo_inj, w_norm, d_xn_fp16, d_inj, hc_lr, eps, n_embd);
                else               k_hc_combine_defer_norm_fp16<false><<<T, 256, 0, stream>>>(res_hc, prev_out, d_lo_inj, w_norm, d_xn_fp16, d_inj, hc_lr, eps, n_embd);
            } else {
                k_hc_combine_and_norm_fp16<<<dim3(hc, T), 256, 0, stream>>>(res_hc, prev_out, d_lo_inj, w_norm, d_xn_fp16, hc, hc_lr, eps, n_embd);
            }
        } else {
            k_hc_combine_and_norm_q8<<<dim3(hc, T), 256, 0, stream>>>(
                res_hc, prev_out, d_lo_inj, w_norm, want_fp16 ? nullptr : d_xn, want_q8 ? d_x_q8 : nullptr, want_fp16 ? d_xn_fp16 : nullptr, n_embd, hc, hc_lr, eps);
        }
        last_q8_src   = want_q8 ? d_xn : nullptr; last_q8_K = hc_dim; last_q8_T = T;
        last_fp16_src = nullptr; last_q8t_src = nullptr;
        hc_mix_from_xn(w_down_inj, w_up, mixed_out, has_inj, T, write_f32);
    }

    template<typename XT>
    void launch_moe_top_softmax(const float* logits, const XT* X, const float* w_sh, int T) {
        if (moe_n_exp == 512 && moe_top_k == 10) {
            k_moe_top8_softmax<XT, 512, 10><<<T, 32, 0, stream>>>(logits, X, w_sh, d_top_idx, d_top_w, d_sh_gate, n_embd);
        } else {
            k_moe_top8_softmax<XT, 256, 8><<<T, 32, 0, stream>>>(logits, X, w_sh, d_top_idx, d_top_w, d_sh_gate, n_embd);
        }
    }

    void prepare_tok_host(const int32_t* tokens, int T, int dst_off = 0,
                          const std::unordered_map<int, const float*>* img_embs = nullptr, int prompt_off = 0) {
        size_t tok_rb = ggml_row_bytes(tok_embd_tv.type, n_embd);
        const uint8_t* tok_base = reinterpret_cast<const uint8_t*>(tok_embd_tv.data);
        for (int i = 0; i < T; ++i) {
            float* dst = h_tok_emb + size_t(dst_off + i) * n_embd;
            if (img_embs) {
                auto it = img_embs->find(prompt_off + i);
                if (it != img_embs->end()) {
                    memcpy(dst, it->second, size_t(n_embd) * sizeof(float));
                    continue;
                }
            }
            const uint8_t* row = tok_base + size_t(tokens[i]) * tok_rb;
            if (tok_embd_tv.type == GGML_IQ4_NL) dequant_row_iq4_nl_host(row, dst, n_embd);
            else dequant_row_q8_0_host(row, dst, n_embd);
        }
    }

    void prepare_ple_host(const int32_t* tokens, int T, int hist_base, const std::vector<int32_t>* hist_ptr = nullptr, int dst_off = 0) {
        const auto& hist = hist_ptr ? *hist_ptr : token_history;
        if (ple_mode == PLE_NVME) {
            ple_reqs_scratch.resize(size_t(T) * size_t(ple_n_heads));
            size_t q = 0;
            for (int i = 0; i < T; ++i) {
                int64_t ctx[4];
                ctx[0] = tokens[i];
                bool cut = false;
                int gpos = hist_base + i;
                for (int s = 1; s < ple_ngram; ++s) {
                    int prev_idx = gpos - s;
                    int64_t pt = (cut || prev_idx < 0) ? -1 : hist[prev_idx];
                    cut = cut || (pt < 0) || (pt == ple_eos);
                    ctx[s] = cut ? ple_eos : pt;
                }
                float* dst_ple = h_ple_emb + size_t(dst_off + i) * (ple_n_heads * ple_head_dim);
                for (int n = 2; n <= ple_ngram; ++n) {
                    uint64_t mixed = uint64_t(ctx[0]) * ple_mult[0];
                    for (int j = 1; j < n; ++j) mixed ^= uint64_t(ctx[j]) * ple_mult[j];
                    int base_h = (n - 2) * ple_heads_per_ngram;
                    for (int g = 0; g < ple_heads_per_ngram; ++g) {
                        int hi = base_h + g;
                        uint64_t r = (mixed % ple_vocabs[hi]) + ple_offsets[hi];
                        ple_reqs_scratch[q++] = {r, dst_ple + hi * ple_head_dim};
                    }
                }
            }
            ple_cache.fetch_and_dequant_batch(ple_reqs_scratch.data(), int(q));
            return;
        }
        auto work = [&](int i_beg, int i_end) {
            for (int i = i_beg; i < i_end; ++i) {
                int64_t ctx[4];
                ctx[0] = tokens[i];
                bool cut = false;
                int gpos = hist_base + i;
                for (int s = 1; s < ple_ngram; ++s) {
                    int prev_idx = gpos - s;
                    int64_t pt = (cut || prev_idx < 0) ? -1 : hist[prev_idx];
                    cut = cut || (pt < 0) || (pt == ple_eos);
                    ctx[s] = cut ? ple_eos : pt;
                }
                float* dst_ple = h_ple_emb + size_t(dst_off + i) * (ple_n_heads * ple_head_dim);
                for (int n = 2; n <= ple_ngram; ++n) {
                    uint64_t mixed = uint64_t(ctx[0]) * ple_mult[0];
                    for (int j = 1; j < n; ++j) mixed ^= uint64_t(ctx[j]) * ple_mult[j];
                    int base_h = (n - 2) * ple_heads_per_ngram;
                    for (int g = 0; g < ple_heads_per_ngram; ++g) {
                        int hi = base_h + g;
                        uint64_t r = (mixed % ple_vocabs[hi]) + ple_offsets[hi];
                        if (ple_tensor_type == GGML_Q4_0) {
                            dequant_row_q4_0_host(ple_table_ptr + r * ple_row_bytes, dst_ple + hi * ple_head_dim, ple_head_dim);
                        } else if (ple_tensor_type == GGML_Q5_1) {
                            dequant_row_q5_1_host(ple_table_ptr + r * ple_row_bytes, dst_ple + hi * ple_head_dim, ple_head_dim);
                        } else if (ple_tensor_type == GGML_IQ4_NL) {
                            dequant_row_iq4_nl_host(ple_table_ptr + r * ple_row_bytes, dst_ple + hi * ple_head_dim, ple_head_dim);
                        } else if (ple_tensor_type == GGML_BF16) {
                            dequant_row_bf16_host(ple_table_ptr + r * ple_row_bytes, dst_ple + hi * ple_head_dim, ple_head_dim);
                        } else {
                            dequant_row_q8_0_host(ple_table_ptr + r * ple_row_bytes, dst_ple + hi * ple_head_dim, ple_head_dim);
                        }
                    }
                }
            }
        };
        if (T >= 128) {
            constexpr int NTH = 8;
            std::thread th[NTH - 1];
            int chunk = (T + NTH - 1) / NTH;
            for (int t = 1; t < NTH; ++t) {
                int b = t * chunk, e = std::min(T, b + chunk);
                th[t - 1] = std::thread(work, b, e);
            }
            work(0, std::min(T, chunk));
            for (int t = 1; t < NTH; ++t) th[t - 1].join();
        } else {
            work(0, T);
        }
    }

    // Zero-Sync Grouped Fused HALO_Q4 WMMA MoE Prefill (fallback to hipBLASLt for non-HALO_Q4 or Mode 3 offload!)
    void run_moe_prefill_hipblaslt(const LayerWeights& L, int T, std::chrono::steady_clock::time_point& tp, int il = -1, bool skip_unpermute = false, bool sh_out_fp16 = false) {
        bool offload_layer = (moe_offload_enabled && il >= 0 && il < n_layer);
        if (!offload_layer && ggml_is_halo_q4(L.ffn_gate_exps.type) &&
            L.ffn_up_exps.type == L.ffn_gate_exps.type && L.ffn_down_exps.type == L.ffn_gate_exps.type)
        {
            int total_pairs = moe_top_k * T;
            int max_tasks = std::min(4096, moe_n_exp + (total_pairs + 127) / 128);
            ensure_x_fp16(d_cur, n_embd, T); // cache hit from FFN HC Up (zero X_pad copy!)
            k_moe_hist_64<<<64, 256, 0, stream>>>(d_top_idx, d_exp_offsets, total_pairs, moe_n_exp);
            k_moe_prefix_and_tasks<<<1, 256, 0, stream>>>(d_exp_offsets, d_exp_offsets + moe_n_exp, d_moe_tasks, d_n_tasks, moe_n_exp);
            k_moe_scatter_pairs<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
                d_top_idx, d_exp_offsets + moe_n_exp, d_pad_to_pair, d_pair_to_pad, total_pairs);
            auto launch_gu = [&](auto qm_tag) {
                constexpr int QM = decltype(qm_tag)::value;
                k_moe_gu_pair_wmma_128<QM><<<dim3(moe_ff / 64, max_tasks), 256, 0, stream>>>(
                    L.ffn_gate_exps.ptr, L.ffn_up_exps.ptr, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                    d_x_fp16, d_pad_to_pair, d_moe_tasks, d_n_tasks, d_inter_pad_fp16, n_embd, moe_ff, moe_top_k);
            };
            if (L.ffn_gate_exps.type == GGML_HALO_Q4_0_64)      launch_gu(std::integral_constant<int, 3>{});
            else if (L.ffn_gate_exps.type == GGML_HALO_Q4_1_64) launch_gu(std::integral_constant<int, 2>{});
            else if (L.ffn_gate_exps.type == GGML_HALO_Q4_1)    launch_gu(std::integral_constant<int, 1>{});
            else                                                launch_gu(std::integral_constant<int, 0>{});
            last_q8t_src = nullptr;
            linear(L.ffn_gate_shexp, d_cur, d_sh_g, T);
            linear(L.ffn_up_shexp,   d_cur, d_sh_u, T);
            k_silu_mul_inplace<<<(size_t(moe_sh_ff) * T + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, size_t(moe_sh_ff) * T);
            prof_moe_gu += sync_ms(tp);

            auto launch_dn = [&](auto qm_tag) {
                constexpr int QM = decltype(qm_tag)::value;
                k_moe_dn_wmma<QM><<<dim3(n_embd / 128, max_tasks), 256, 0, stream>>>(
                    L.ffn_down_exps.ptr, L.ffn_down_exps.row_bytes, L.ffn_down_exps.exp_stride,
                    d_inter_pad_fp16, d_moe_tasks, d_n_tasks, d_down_pad_fp16, n_embd, moe_ff);
            };
            if (L.ffn_down_exps.type == GGML_HALO_Q4_0_64)      launch_dn(std::integral_constant<int, 3>{});
            else if (L.ffn_down_exps.type == GGML_HALO_Q4_1_64) launch_dn(std::integral_constant<int, 2>{});
            else if (L.ffn_down_exps.type == GGML_HALO_Q4_1)    launch_dn(std::integral_constant<int, 1>{});
            else                                                launch_dn(std::integral_constant<int, 0>{});
            invalidate_q8();
            linear(L.ffn_down_shexp, d_sh_g, sh_out_fp16 ? nullptr : d_sh_out, T, 1.0f, nullptr,
                   sh_out_fp16 ? reinterpret_cast<__half*>(d_sh_out) : nullptr);
            if (!skip_unpermute) {
                k_moe_unpermute_reduce_fp16<<<dim3((n_embd + 255) / 256, T), 256, 0, stream>>>(
                    d_down_pad_fp16, d_pair_to_pad, d_top_w, d_sh_out, d_sh_gate, d_block_out, T, n_embd, moe_top_k);
            }
            prof_moe_dn += sync_ms(tp);
            return;
        }
        k_moe_build_padded_buckets<<<1, 256, 0, stream>>>(d_top_idx, d_exp_offsets, d_pad_to_pair, d_pair_to_pad, T, moe_n_exp, moe_top_k);
        HIP_CHECK(hipMemcpyAsync(h_exp_offsets, d_exp_offsets, size_t(moe_n_exp + 1) * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        int total_pad = h_exp_offsets[moe_n_exp];
        k_moe_gather_x_padded_fp16<<<dim3((n_embd + 1023) / 1024, total_pad), 256, 0, stream>>>(d_cur, d_pad_to_pair, d_x_pad_fp16, total_pad, n_embd, moe_top_k);

        int n_act = 0;
        for (int e = 0; e < moe_n_exp; ++e) {
            if (h_exp_offsets[e + 1] > h_exp_offsets[e]) h_active_ids[n_act++] = e;
        }
        if (offload_layer) {
            moe_cache.resolve_experts(il, h_active_ids, n_act, h_slot_ids_pin, /*is_prefill=*/true);
            HIP_CHECK(hipMemcpyAsync(d_active_ids, h_slot_ids_pin, n_act * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_active_ids, h_active_ids, n_act * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        }

        // MALL-cache tiled MoE Prefill (stays <= 16MB in 32MB MALL!)
        int BE_GU = std::max(1, int((16ULL << 20) / (size_t(2 * moe_ff) * size_t(n_embd) * 2)));
        int BE_DN = std::max(1, int((16ULL << 20) / (size_t(n_embd) * size_t(moe_ff) * 2)));
        struct BatchSpan { int a0, nb, t128_beg, t128_cnt, t64_beg, t64_cnt, t32_beg, t32_cnt, t16_beg, t16_cnt; };
        std::vector<BatchSpan> spans_gu, spans_dn;
        spans_gu.reserve((n_act + BE_GU - 1) / BE_GU);
        spans_dn.reserve((n_act + BE_DN - 1) / BE_DN);
        int cur_gu = 0;
        auto push_gu = [&](int b, int r) {
            h_A_ptrs_gu[cur_gu] = d_w_fp16 + size_t(b) * size_t(2 * moe_ff) * size_t(n_embd);
            h_B_ptrs_gu[cur_gu] = d_x_pad_fp16 + size_t(r) * size_t(n_embd);
            h_C_ptrs_gu[cur_gu] = d_gu_pad_fp16 + size_t(r) * size_t(2 * moe_ff);
            cur_gu++;
        };
        for (int a0 = 0; a0 < n_act; a0 += BE_GU) {
            int nb = std::min(BE_GU, n_act - a0);
            int t128_beg = cur_gu;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg >= 128) for (int r = beg; r < end; r += 128) push_gu(b, r); }
            int t128_cnt = cur_gu - t128_beg;
            int t64_beg = cur_gu;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg == 64) push_gu(b, beg); }
            int t64_cnt = cur_gu - t64_beg;
            int t32_beg = cur_gu;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg == 32) push_gu(b, beg); }
            int t32_cnt = cur_gu - t32_beg;
            int t16_beg = cur_gu;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg == 16) push_gu(b, beg); }
            spans_gu.push_back({a0, nb, t128_beg, t128_cnt, t64_beg, t64_cnt, t32_beg, t32_cnt, t16_beg, cur_gu - t16_beg});
        }

        int cur_dn = 0;
        auto push_dn = [&](int b, int r) {
            h_A_ptrs_dn[cur_dn] = d_w_fp16 + size_t(b) * size_t(n_embd) * size_t(moe_ff);
            h_B_ptrs_dn[cur_dn] = d_inter_pad_fp16 + size_t(r) * size_t(moe_ff);
            h_C_ptrs_dn[cur_dn] = d_down_pad_fp16 + size_t(r) * size_t(n_embd);
            cur_dn++;
        };
        for (int a0 = 0; a0 < n_act; a0 += BE_DN) {
            int nb = std::min(BE_DN, n_act - a0);
            int t128_beg = cur_dn;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg >= 128) for (int r = beg; r < end; r += 128) push_dn(b, r); }
            int t128_cnt = cur_dn - t128_beg;
            int t64_beg = cur_dn;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg == 64) push_dn(b, beg); }
            int t64_cnt = cur_dn - t64_beg;
            int t32_beg = cur_dn;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg == 32) push_dn(b, beg); }
            int t32_cnt = cur_dn - t32_beg;
            int t16_beg = cur_dn;
            for (int b = 0; b < nb; ++b) { int e = h_active_ids[a0+b], beg = h_exp_offsets[e], end = h_exp_offsets[e+1]; if (end - beg == 16) push_dn(b, beg); }
            spans_dn.push_back({a0, nb, t128_beg, t128_cnt, t64_beg, t64_cnt, t32_beg, t32_cnt, t16_beg, cur_dn - t16_beg});
        }

        HIP_CHECK(hipMemcpyAsync(d_A_ptrs_gu, h_A_ptrs_gu, cur_gu * sizeof(__half*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_B_ptrs_gu, h_B_ptrs_gu, cur_gu * sizeof(__half*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_C_ptrs_gu, h_C_ptrs_gu, cur_gu * sizeof(__half*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_A_ptrs_dn, h_A_ptrs_dn, cur_dn * sizeof(__half*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_B_ptrs_dn, h_B_ptrs_dn, cur_dn * sizeof(__half*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_C_ptrs_dn, h_C_ptrs_dn, cur_dn * sizeof(__half*), hipMemcpyHostToDevice, stream));

        float alpha = 1.0f, beta = 0.0f;
        auto run_batched = [&](__half** Ap, __half** Bp, __half** Cp, int N, int M, int K, int beg, int cnt) {
            if (cnt <= 0) return;
            ROCBLAS_CHECK(rocblas_gemm_batched_ex(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                N, M, K, &alpha,
                Ap + beg, rocblas_datatype_f16_r, K,
                Bp + beg, rocblas_datatype_f16_r, K,
                &beta,
                Cp + beg, rocblas_datatype_f16_r, N,
                Cp + beg, rocblas_datatype_f16_r, N,
                cnt, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        };
        for (size_t s = 0; s < spans_gu.size(); ++s) {
            auto& sp = spans_gu[s];
            k_dequant_active_gu_fp16<<<dim3(moe_ff / 4, sp.nb), 128, 0, stream>>>(
                L.ffn_gate_exps.ptr, L.ffn_gate_exps.type, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                L.ffn_up_exps.ptr,   L.ffn_up_exps.type,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride,
                d_active_ids + sp.a0, d_w_fp16, n_embd, moe_ff);
            run_batched(d_A_ptrs_gu, d_B_ptrs_gu, d_C_ptrs_gu, 2 * moe_ff, 128, n_embd, sp.t128_beg, sp.t128_cnt);
            run_batched(d_A_ptrs_gu, d_B_ptrs_gu, d_C_ptrs_gu, 2 * moe_ff,  64, n_embd, sp.t64_beg,  sp.t64_cnt);
            run_batched(d_A_ptrs_gu, d_B_ptrs_gu, d_C_ptrs_gu, 2 * moe_ff,  32, n_embd, sp.t32_beg,  sp.t32_cnt);
            run_batched(d_A_ptrs_gu, d_B_ptrs_gu, d_C_ptrs_gu, 2 * moe_ff,  16, n_embd, sp.t16_beg,  sp.t16_cnt);
        }
        k_silu_mul_gu_fp16<<<dim3((moe_ff + 255) / 256, total_pad), 256, 0, stream>>>(d_gu_pad_fp16, d_inter_pad_fp16, total_pad, moe_ff);

        last_q8t_src = nullptr;
        linear(L.ffn_gate_shexp, d_cur, d_sh_g, T);
        linear(L.ffn_up_shexp,   d_cur, d_sh_u, T);
        k_silu_mul_inplace<<<(size_t(moe_sh_ff) * T + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, size_t(moe_sh_ff) * T);
        prof_moe_gu += sync_ms(tp);

        for (size_t s = 0; s < spans_dn.size(); ++s) {
            auto& sp = spans_dn[s];
            k_dequant_active_experts_fp16<<<dim3(n_embd / 4, sp.nb), 128, 0, stream>>>(
                L.ffn_down_exps.ptr, L.ffn_down_exps.type, L.ffn_down_exps.row_bytes, L.ffn_down_exps.exp_stride,
                d_active_ids + sp.a0, d_w_fp16, moe_ff, n_embd);
            run_batched(d_A_ptrs_dn, d_B_ptrs_dn, d_C_ptrs_dn, n_embd, 128, moe_ff, sp.t128_beg, sp.t128_cnt);
            run_batched(d_A_ptrs_dn, d_B_ptrs_dn, d_C_ptrs_dn, n_embd,  64, moe_ff, sp.t64_beg,  sp.t64_cnt);
            run_batched(d_A_ptrs_dn, d_B_ptrs_dn, d_C_ptrs_dn, n_embd,  32, moe_ff, sp.t32_beg,  sp.t32_cnt);
            run_batched(d_A_ptrs_dn, d_B_ptrs_dn, d_C_ptrs_dn, n_embd,  16, moe_ff, sp.t16_beg,  sp.t16_cnt);
        }
        invalidate_q8();
        linear(L.ffn_down_shexp, d_sh_g, sh_out_fp16 ? nullptr : d_sh_out, T, 1.0f, nullptr,
               sh_out_fp16 ? reinterpret_cast<__half*>(d_sh_out) : nullptr);
        if (!skip_unpermute) {
            k_moe_unpermute_reduce_fp16<<<dim3((n_embd + 255) / 256, T), 256, 0, stream>>>(
                d_down_pad_fp16, d_pair_to_pad, d_top_w, d_sh_out, d_sh_gate, d_block_out, T, n_embd, moe_top_k);
        }
        prof_moe_dn += sync_ms(tp);
    }

    // 100% Native WMMA Chunkwise WY Gated DeltaNet (ZERO rocBLAS launches! Exact FP32 state S in VGPRs!)
    void run_gdn_chunkwise_wy(int gi, int T, StateSlot* state_slots = nullptr) {
        StateSlot* ss = state_slots ? state_slots : d_state_slots;
        int n_chunks = T / 64;
        k_gdn_chunk_prep_fp16<<<dim3(gdn_n_vh, n_chunks), 128, 0, stream>>>(
            d_qkv_conv, d_beta, d_gate,
            d_gdn_Q_raw, d_gdn_K_raw, d_gdn_Q_dec, d_gdn_K_bg,
            d_gdn_V_beta, d_gdn_K_end, d_gdn_G_cum, d_gdn_g_end, n_chunks, gdn_n_vh);

        // Phase 1: SINGLE-KERNEL Fused WMMA (KK + QK + triangular invert + W_wy + U_wy -> 0 KK/QK/M DRAM!)
        k_gdn_phase1_wmma<<<dim3(gdn_n_vh, n_chunks), 128, 0, stream>>>(
            d_gdn_K_raw, d_gdn_Q_raw, d_gdn_K_bg, d_gdn_V_beta, d_beta, d_gdn_G_cum,
            d_gdn_W_wy, d_gdn_U_wy, d_gdn_Attn);

        // Phase 2: SINGLE-KERNEL Fused WMMA Flash-GDN (exact FP32 state S in VGPRs!)
        k_gdn_phase2_wmma<<<dim3(4, gdn_n_vh), 128, 0, stream>>>(
            ss + (1 + n_recr + gi), d_gdn_W_wy, d_gdn_U_wy, d_gdn_Q_dec, d_gdn_K_end,
            d_gdn_Attn, d_gdn_g_end, d_gdn_out, n_chunks);
    }

    // Fused Causal WMMA FlashAttention-2 QSA Prefill (FP16 or Q8_0 KV, direct FP16 or FP32 output!)
    template<typename OT = float>
    void run_qsa_dense_prefill(int il, int pos0, int T, int sid = 0, OT* out_override = nullptr, const __half* qfull_fp16 = nullptr) {
        OT* dst = out_override ? out_override : reinterpret_cast<OT*>(d_attn_out);
        if (kv_q8) {
            const int8_t* kq = (sid == 0) ? d_k_q8_caches[il] : s1_k_q8_caches[il];
            const int8_t* vq = (sid == 0) ? d_v_q8_caches[il] : s1_v_q8_caches[il];
            const __half* ks = (sid == 0) ? d_k_q8_scales[il] : s1_k_q8_scales[il];
            const __half* vs = (sid == 0) ? d_v_q8_scales[il] : s1_v_q8_scales[il];
            k_qsa_flash2_wmma<true, OT><<<dim3((T + 31) / 32, qsa_n_qh), 128, 0, stream>>>(
                d_q, d_attn_gate, kq, vq, dst, pos0, T, ks, vs, qfull_fp16, qsa_n_qh);
        } else {
            __half* kc = (sid == 0) ? d_k_caches[il] : s1_k_caches[il];
            __half* vc = (sid == 0) ? d_v_caches[il] : s1_v_caches[il];
            k_qsa_flash2_wmma<false, OT><<<dim3((T + 31) / 32, qsa_n_qh), 128, 0, stream>>>(
                d_q, d_attn_gate, kc, vc, dst, pos0, T, nullptr, nullptr, qfull_fp16, qsa_n_qh);
        }
    }

    // Unified FP16 / Q8_0 QSA KV store & attention helpers
    template<typename QT = float>
    void qsa_store_kv(int il, int sid, const QT* q_full, const float* k_in, const float* v_in,
                      const float* w_qn, const float* w_kn, float* q_out, float* gate_out,
                      const int32_t* dp, int pos0_imm, int T) {
        if (kv_q8) {
            int8_t* kq = (sid == 0) ? d_k_q8_caches[il] : s1_k_q8_caches[il];
            int8_t* vq = (sid == 0) ? d_v_q8_caches[il] : s1_v_q8_caches[il];
            __half* ks = (sid == 0) ? d_k_q8_scales[il] : s1_k_q8_scales[il];
            __half* vs = (sid == 0) ? d_v_q8_scales[il] : s1_v_q8_scales[il];
            k_qsa_qk_norm_rope_store_q8<QT><<<dim3(qsa_n_qh + qsa_n_kv, T), 256, 0, stream>>>(
                q_full, k_in, v_in, w_qn, w_kn, q_out, gate_out, kq, ks, vq, vs, dp, pos0_imm, freq_base, eps, qsa_n_qh);
        } else {
            __half* kc = (sid == 0) ? d_k_caches[il] : s1_k_caches[il];
            __half* vc = (sid == 0) ? d_v_caches[il] : s1_v_caches[il];
            k_qsa_qk_norm_rope_store<QT><<<dim3(qsa_n_qh + qsa_n_kv, T), 256, 0, stream>>>(
                q_full, k_in, v_in, w_qn, w_kn, q_out, gate_out, kc, vc, dp, pos0_imm, freq_base, eps, qsa_n_qh);
        }
    }

    template<int NS>
    void qsa_attend_gqa8_split(int il, int sid, const float* q_in, const int32_t* top_pools,
                               const int32_t* dp, int pos0_imm, bool use_sparse, int T) {
        int g_blks = ((qsa_n_qh >> 1) + 7) >> 3;
        if (kv_q8) {
            const int8_t* kq = (sid == 0) ? d_k_q8_caches[il] : s1_k_q8_caches[il];
            const int8_t* vq = (sid == 0) ? d_v_q8_caches[il] : s1_v_q8_caches[il];
            const __half* ks = (sid == 0) ? d_k_q8_scales[il] : s1_k_q8_scales[il];
            const __half* vs = (sid == 0) ? d_v_q8_scales[il] : s1_v_q8_scales[il];
            k_qsa_sparse_gqa8_split_q8<NS><<<dim3(2 * g_blks, NS, T), 256, 0, stream>>>(
                q_in, kq, ks, vq, vs, top_pools, d_qsa_part_o, d_qsa_part_ml, dp, pos0_imm, use_sparse, qsa_n_qh);
        } else {
            const __half* kc = (sid == 0) ? d_k_caches[il] : s1_k_caches[il];
            const __half* vc = (sid == 0) ? d_v_caches[il] : s1_v_caches[il];
            k_qsa_sparse_gqa8_split<NS><<<dim3(2 * g_blks, NS, T), 256, 0, stream>>>(
                q_in, kc, vc, top_pools, d_qsa_part_o, d_qsa_part_ml, dp, pos0_imm, use_sparse, qsa_n_qh);
        }
    }

    void qsa_attend_gqa8(int il, int sid, const float* q_in, const float* gate_in,
                         const int32_t* top_pools, float* out_buf, block_q8_1_act* out_q8,
                         const int32_t* dp, int pos0_imm, bool use_sparse, int T) {
        int g_blks = ((qsa_n_qh >> 1) + 7) >> 3;
        if (kv_q8) {
            const int8_t* kq = (sid == 0) ? d_k_q8_caches[il] : s1_k_q8_caches[il];
            const int8_t* vq = (sid == 0) ? d_v_q8_caches[il] : s1_v_q8_caches[il];
            const __half* ks = (sid == 0) ? d_k_q8_scales[il] : s1_k_q8_scales[il];
            const __half* vs = (sid == 0) ? d_v_q8_scales[il] : s1_v_q8_scales[il];
            k_qsa_sparse_gqa8_q8<<<dim3(2 * g_blks, T), 256, 0, stream>>>(
                q_in, gate_in, kq, ks, vq, vs, top_pools, out_buf, out_q8, dp, pos0_imm, use_sparse, qsa_n_qh);
        } else {
            const __half* kc = (sid == 0) ? d_k_caches[il] : s1_k_caches[il];
            const __half* vc = (sid == 0) ? d_v_caches[il] : s1_v_caches[il];
            k_qsa_sparse_gqa8<<<dim3(2 * g_blks, T), 256, 0, stream>>>(
                q_in, gate_in, kc, vc, top_pools, out_buf, out_q8, dp, pos0_imm, use_sparse, qsa_n_qh);
        }
    }

    void extract_topk32(int V, int T) {
        if (!last_topk_graphed) {
            k_topk32_stage1<<<dim3(32, T), 256, 0, stream>>>(d_logits, V, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<T, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        }
        last_topk_graphed = false;
        HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, size_t(T) * 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, size_t(T) * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    void run_moe_decode(const LayerWeights& L, int T, std::chrono::steady_clock::time_point& tp, int il = -1) {
        bool offload_layer = (moe_offload_enabled && il >= 0 && il < n_layer);
        int q8_ff_blks = ((moe_ff / 32) + 3) / 4;
        int q8_sh_blks = ((moe_sh_ff / 32) + 3) / 4;
        // Ultra-fast unified HALO_Q4_{0,1,1_64,0_64} MoE path (also supports Q8_0/HALO_Q8_0 shared expert in Mode 4 hybrid!)
        bool is_halo_q4 = ggml_is_halo_q4(L.ffn_gate_exps.type) &&
                          (L.ffn_up_exps.type == L.ffn_gate_exps.type) &&
                          (L.ffn_down_exps.type == L.ffn_gate_exps.type) &&
                          ggml_uses_q8_1(L.ffn_gate_shexp.type) &&
                          (ggml_is_halo_q4(L.ffn_down_shexp.type) || L.ffn_down_shexp.type == GGML_Q8_0 || L.ffn_down_shexp.type == GGML_HALO_Q8_0);
        if (is_halo_q4) {
            ensure_q8(d_cur, n_embd, T);
            bool sh_same = (L.ffn_gate_shexp.type == L.ffn_gate_exps.type && L.ffn_down_shexp.type == L.ffn_down_exps.type);
            k_moe_dedup_small_t<<<1, 32, 0, stream>>>(d_top_idx, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots, d_n_uniq, T, moe_top_k);
            if (offload_layer) begin_moe_dedup_readback(T);
            auto dispatch_qmode = [&](auto fn) {
                if (L.ffn_gate_exps.type == GGML_HALO_Q4_0_64)      fn(std::integral_constant<int, 3>{});
                else if (L.ffn_gate_exps.type == GGML_HALO_Q4_1_64) fn(std::integral_constant<int, 2>{});
                else if (L.ffn_gate_exps.type == GGML_HALO_Q4_1)    fn(std::integral_constant<int, 1>{});
                else                                                fn(std::integral_constant<int, 0>{});
            };
            if (T == 1 && sh_same && !offload_layer) {
                dispatch_qmode([&](auto qm_tag) {
                    constexpr int QM = decltype(qm_tag)::value;
                    k_moe_gate_up_silu_t1_halo_q4<QM><<<dim3(moe_ff / 4, moe_top_k + 1), 128, 0, stream>>>(
                        d_x_q8, d_top_idx,
                        L.ffn_gate_exps.ptr, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                        L.ffn_up_exps.ptr,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride,
                        L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.row_bytes,
                        L.ffn_up_shexp.ptr,   L.ffn_up_shexp.row_bytes, d_moe_inter, n_embd, moe_ff, moe_top_k);
                });
            } else {
                auto launch_sh_gu = [&](auto mt_tag) {
                    constexpr int MT = decltype(mt_tag)::value;
                    k_moe_shexp_gate_up_silu_mt<MT><<<moe_sh_ff / 4, 128, 0, stream>>>(
                        d_cur, d_x_q8,
                        L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.type, L.ffn_gate_shexp.row_bytes,
                        L.ffn_up_shexp.ptr,   L.ffn_up_shexp.type,   L.ffn_up_shexp.row_bytes,
                        d_moe_inter, T, n_embd, moe_ff, moe_top_k);
                };
                if (T == 1)      launch_sh_gu(std::integral_constant<int, 1>{});
                else if (T == 2) launch_sh_gu(std::integral_constant<int, 2>{});
                else if (T == 3) launch_sh_gu(std::integral_constant<int, 3>{});
                else if (T == 4) launch_sh_gu(std::integral_constant<int, 4>{});
                else if (T == 5) launch_sh_gu(std::integral_constant<int, 5>{});
                else             launch_sh_gu(std::integral_constant<int, MAX_VERIFY>{});
                // Overlap GPU shared-expert GEMV with host striped NVMe fetch of missed routed experts!
                if (offload_layer) finish_moe_dedup_slots(il, T);
                auto launch_gu_dd = [&](auto mc_tag) {
                    constexpr int MC = decltype(mc_tag)::value;
                    dispatch_qmode([&](auto qm_tag) {
                        constexpr int QM = decltype(qm_tag)::value;
                        k_moe_gate_up_dedup_halo_q4<MC, QM><<<dim3(moe_ff / 8, moe_top_k * T), 128, 0, stream>>>(
                            d_x_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots,
                            L.ffn_gate_exps.ptr, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                            L.ffn_up_exps.ptr,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride, d_moe_inter, n_embd, moe_ff, moe_top_k);
                    });
                };
                if (T <= 2)      launch_gu_dd(std::integral_constant<int, 2>{});
                else if (T == 3) launch_gu_dd(std::integral_constant<int, 3>{});
                else if (T == 4) launch_gu_dd(std::integral_constant<int, 4>{});
                else if (T == 5) launch_gu_dd(std::integral_constant<int, 5>{});
                else             launch_gu_dd(std::integral_constant<int, MAX_VERIFY>{});
            }
            prof_moe_gu += sync_ms(tp);
            k_quantize_moe_all_q8_1<<<dim3(q8_ff_blks, moe_top_k + 1, T), 128, 0, stream>>>(d_moe_inter, d_moe_q8, moe_ff, moe_top_k);
            auto launch_dn = [&](auto mt_tag) {
                constexpr int MT = decltype(mt_tag)::value;
                dispatch_qmode([&](auto qm_tag) {
                    constexpr int QM = decltype(qm_tag)::value;
                    k_moe_down_dedup_halo_q4<MT, QM><<<n_embd / 8, 64, 0, stream>>>(
                        d_moe_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots, d_n_uniq, d_top_w, d_sh_gate,
                        L.ffn_down_exps.ptr, L.ffn_down_exps.row_bytes, L.ffn_down_exps.exp_stride,
                        L.ffn_down_shexp.ptr, L.ffn_down_shexp.type, L.ffn_down_shexp.row_bytes, d_block_out, T, n_embd, moe_ff, moe_top_k);
                });
            };
            if (T == 1)      launch_dn(std::integral_constant<int, 1>{});
            else if (T == 2) launch_dn(std::integral_constant<int, 2>{});
            else if (T == 3) launch_dn(std::integral_constant<int, 3>{});
            else if (T == 4) launch_dn(std::integral_constant<int, 4>{});
            else if (T == 5) launch_dn(std::integral_constant<int, 5>{});
            else             launch_dn(std::integral_constant<int, MAX_VERIFY>{});
            if (offload_layer) moe_cache.prefetch_next_layer(il + 1);
            prof_moe_dn += sync_ms(tp);
            return;
        }
        bool can_q8 = use_moe_q8 &&
                      (L.ffn_gate_exps.type == GGML_Q4_K || L.ffn_gate_exps.type == GGML_Q5_K || L.ffn_gate_exps.type == GGML_Q8_0) &&
                      (L.ffn_gate_exps.type == L.ffn_up_exps.type) &&
                      (L.ffn_down_exps.type == GGML_Q6_K || L.ffn_down_exps.type == GGML_Q5_K || L.ffn_down_exps.type == GGML_Q5_1 || L.ffn_down_exps.type == GGML_Q8_0) &&
                      ggml_uses_q8_1(L.ffn_down_shexp.type);
        if (can_q8 || ggml_uses_q8_1(L.ffn_gate_shexp.type) || ggml_uses_q8_1(L.ffn_up_shexp.type)) ensure_q8(d_cur, n_embd, T);
        if (can_q8) {
            // Fast Q8_1 sudot4 path for native Q4_K / Q5_K / Q5_1 / Q8_0 MoE (both T=1 draft AND T>1!)
            k_moe_dedup_small_t<<<1, 32, 0, stream>>>(d_top_idx, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots, d_n_uniq, T, moe_top_k);
            if (offload_layer) resolve_moe_dedup_slots(il, T);
            auto launch_sh_gu = [&](auto mt_tag) {
                constexpr int MT = decltype(mt_tag)::value;
                k_moe_shexp_gate_up_silu_mt<MT><<<moe_sh_ff / 4, 128, 0, stream>>>(
                    d_cur, d_x_q8,
                    L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.type, L.ffn_gate_shexp.row_bytes,
                    L.ffn_up_shexp.ptr,   L.ffn_up_shexp.type,   L.ffn_up_shexp.row_bytes,
                    d_moe_inter, T, n_embd, moe_ff, moe_top_k);
            };
            if (T == 1)      launch_sh_gu(std::integral_constant<int, 1>{});
            else if (T <= 3) launch_sh_gu(std::integral_constant<int, 3>{});
            else             launch_sh_gu(std::integral_constant<int, MAX_VERIFY>{});
            if (T == 1) {
                k_moe_gate_up_dedup_q8_1_2row<1><<<dim3(moe_ff / 8, moe_top_k), 128, 0, stream>>>(
                    d_x_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots,
                    L.ffn_gate_exps.ptr, L.ffn_gate_exps.type, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                    L.ffn_up_exps.ptr,   L.ffn_up_exps.type,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride,
                    d_moe_inter, n_embd, moe_ff, moe_top_k);
            } else if (T <= 3) {
                k_moe_gate_up_dedup_q8_1_2row<3><<<dim3(moe_ff / 8, moe_top_k * T), 128, 0, stream>>>(
                    d_x_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots,
                    L.ffn_gate_exps.ptr, L.ffn_gate_exps.type, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                    L.ffn_up_exps.ptr,   L.ffn_up_exps.type,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride,
                    d_moe_inter, n_embd, moe_ff, moe_top_k);
            } else {
                k_moe_gate_up_dedup_q8_1_2row<MAX_VERIFY><<<dim3(moe_ff / 8, moe_top_k * T), 128, 0, stream>>>(
                    d_x_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots,
                    L.ffn_gate_exps.ptr, L.ffn_gate_exps.type, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                    L.ffn_up_exps.ptr,   L.ffn_up_exps.type,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride,
                    d_moe_inter, n_embd, moe_ff, moe_top_k);
            }
            prof_moe_gu += sync_ms(tp);
            k_quantize_moe_all_q8_1<<<dim3(q8_ff_blks, moe_top_k + 1, T), 128, 0, stream>>>(d_moe_inter, d_moe_q8, moe_ff, moe_top_k);
            auto launch_dn_q8 = [&](auto mt_tag) {
                constexpr int MT = decltype(mt_tag)::value;
                k_moe_down_dedup_q8_1<MT><<<n_embd / 8, 128, 0, stream>>>(
                    d_moe_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots, d_n_uniq, d_top_w, d_sh_gate,
                    L.ffn_down_exps.ptr, L.ffn_down_exps.type, L.ffn_down_exps.row_bytes, L.ffn_down_exps.exp_stride,
                    L.ffn_down_shexp.ptr, L.ffn_down_shexp.type, L.ffn_down_shexp.row_bytes,
                    d_block_out, T, n_embd, moe_ff, moe_top_k);
            };
            if (T == 1)      launch_dn_q8(std::integral_constant<int, 1>{});
            else if (T <= 3) launch_dn_q8(std::integral_constant<int, 3>{});
            else             launch_dn_q8(std::integral_constant<int, MAX_VERIFY>{});
            if (offload_layer) moe_cache.prefetch_next_layer(il + 1);
            prof_moe_dn += sync_ms(tp);
            return;
        }
        if (T == 1 && !offload_layer) {
            k_moe_gate_up_silu_t1<<<dim3(moe_ff / 4, moe_top_k + 1), 128, 0, stream>>>(
                d_cur, d_x_q8, d_top_idx,
                L.ffn_gate_exps.ptr, L.ffn_gate_exps.type, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
                L.ffn_up_exps.ptr,   L.ffn_up_exps.type,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride,
                L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.type, L.ffn_gate_shexp.row_bytes,
                L.ffn_up_shexp.ptr,   L.ffn_up_shexp.type,   L.ffn_up_shexp.row_bytes,
                d_moe_inter, n_embd, moe_ff, moe_top_k);
            prof_moe_gu += sync_ms(tp);
            if (ggml_uses_q8_1(L.ffn_down_shexp.type)) {
                k_quantize_moe_sh_q8_1<<<dim3(q8_sh_blks, 1), 128, 0, stream>>>(d_moe_inter, d_sh_q8, moe_ff, moe_top_k);
            }
            k_moe_down_reduce_t1<<<n_embd / 4, 128, 0, stream>>>(
                d_moe_inter, d_sh_q8, d_top_idx, d_top_w, d_sh_gate,
                L.ffn_down_exps.ptr, L.ffn_down_exps.type, L.ffn_down_exps.row_bytes, L.ffn_down_exps.exp_stride,
                L.ffn_down_shexp.ptr, L.ffn_down_shexp.type, L.ffn_down_shexp.row_bytes,
                d_block_out, n_embd, moe_ff, moe_top_k);
            prof_moe_dn += sync_ms(tp);
            return;
        }
        k_moe_dedup_small_t<<<1, 32, 0, stream>>>(d_top_idx, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots, d_n_uniq, T, moe_top_k);
        if (offload_layer) resolve_moe_dedup_slots(il, T);
        auto launch_sh_gu = [&](auto mt_tag) {
            constexpr int MT = decltype(mt_tag)::value;
            k_moe_shexp_gate_up_silu_mt<MT><<<moe_sh_ff / 4, 128, 0, stream>>>(
                d_cur, d_x_q8,
                L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.type, L.ffn_gate_shexp.row_bytes,
                L.ffn_up_shexp.ptr,   L.ffn_up_shexp.type,   L.ffn_up_shexp.row_bytes,
                d_moe_inter, T, n_embd, moe_ff, moe_top_k);
        };
        if (T <= 3) launch_sh_gu(std::integral_constant<int, 3>{});
        else        launch_sh_gu(std::integral_constant<int, MAX_VERIFY>{});
        k_moe_gate_up_dedup_fast<<<dim3(moe_ff / 4, moe_top_k * T), 128, 0, stream>>>(
            d_cur, d_x_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots,
            L.ffn_gate_exps.ptr, L.ffn_gate_exps.type, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.exp_stride,
            L.ffn_up_exps.ptr,   L.ffn_up_exps.type,   L.ffn_up_exps.row_bytes,   L.ffn_up_exps.exp_stride,
            d_moe_inter, n_embd, moe_ff, moe_top_k);
        prof_moe_gu += sync_ms(tp);

        if (ggml_uses_q8_1(L.ffn_down_shexp.type)) {
            k_quantize_moe_sh_q8_1<<<dim3(q8_sh_blks, T), 128, 0, stream>>>(d_moe_inter, d_sh_q8, moe_ff, moe_top_k);
        }
        auto launch_dn = [&](auto mt_tag) {
            constexpr int MT = decltype(mt_tag)::value;
            k_moe_down_dedup_fast<MT><<<n_embd / 4, 128, 0, stream>>>(
                d_moe_inter, d_sh_q8, d_uniq_exp, d_uniq_cnt, d_uniq_toks, d_uniq_slots, d_n_uniq, d_top_w, d_sh_gate,
                L.ffn_down_exps.ptr, L.ffn_down_exps.type, L.ffn_down_exps.row_bytes, L.ffn_down_exps.exp_stride,
                L.ffn_down_shexp.ptr, L.ffn_down_shexp.type, L.ffn_down_shexp.row_bytes,
                d_block_out, T, n_embd, moe_ff, moe_top_k);
        };
        if (T <= 3) launch_dn(std::integral_constant<int, 3>{});
        else        launch_dn(std::integral_constant<int, MAX_VERIFY>{});
        if (offload_layer) moe_cache.prefetch_next_layer(il + 1);
        prof_moe_dn += sync_ms(tp);
    }

    // Pure-GPU trunk + head enqueue (100% HIP-Graph-capturable when use_dev_pos=true & sid==0!)
    void enqueue_trunk_and_head(int T, int pos0_imm, bool use_dev_pos, bool use_sparse,
                                bool compute_logits, bool save_snaps, std::chrono::steady_clock::time_point& tp, int sid = 0,
                                bool skip_mtp_catchup = false, bool use_split_qsa = true, int dev_score_blocks_cap = 0)
    {
        StateSlot* st_slots = (sid == 0) ? d_state_slots : s1_state_slots;
        const auto& ir_arr  = (sid == 0) ? d_idx_raw_caches : s1_idx_raw_caches;
        const auto& ip_arr  = (sid == 0) ? d_idx_pool_caches : s1_idx_pool_caches;
        float* mtp_h_dst    = (sid == 0) ? d_mtp_h : s1_mtp_h;

        const int32_t* dp = use_dev_pos ? ((sid == 0) ? d_pos0 : d_pos1) : nullptr;
        int max_pools = max_ctx / 4;
        int n_new_pools = use_dev_pos ? 2 : ((pos0_imm + T) / 4 - pos0_imm / 4);
        int score_stride = use_dev_pos ? max_pools : ((pos0_imm + T) / 4);
        int full_score_blocks = (max_pools + 3) / 4;
        int score_blocks = use_dev_pos
            ? ((dev_score_blocks_cap > 0 && dev_score_blocks_cap < full_score_blocks) ? dev_score_blocks_cap : full_score_blocks)
            : ((score_stride + 3) / 4);

        invalidate_q8();
        k_hc_init<<<dim3(n_embd / 256, T), 256, 0, stream>>>(d_tok_emb, d_res_hc, n_embd, hc, T);

        bool xn_preloaded = false;
        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[il];

            if (L.is_ple) {
                invalidate_q8();
                linear(L.ple_key, d_ple_emb, d_ple_k, T);
                linear(L.ple_value, d_ple_emb, d_ple_v, T);
                k_ple_gate_and_norm<<<dim3(hc, T), 256, 0, stream>>>(
                    d_ple_k, d_ple_v, d_res_hc,
                    L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                    d_ple_gated, d_ple_norm, n_embd, hc, eps);
                k_ple_dilated_conv_add<<<hc_dim / 256, 256, 0, stream>>>(
                    d_res_hc, d_ple_gated, d_ple_norm, L.ple_conv1d,
                    st_slots + 0, save_snaps, hc_dim, T);
                prof_ple += sync_ms(tp);
                xn_preloaded = false;
            }

            int df_cap = dflash_enabled ? dflash_capture_slot[il] : -1;
            bool need_cur_f32 = (T <= MAX_VERIFY || active_lora_idx >= 0 || df_cap >= 0);
            if (xn_preloaded) {
                hc_mix_from_xn(L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, T, /*write_f32=*/need_cur_f32);
                xn_preloaded = false;
            } else {
                hc_mix(d_res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, T, /*write_f32=*/need_cur_f32);
            }
            if (df_cap >= 0 && d_dflash_aux) {
                int n_cap = int(dflash_ckpt.cfg.target_layer_ids.size());
                k_dflash_capture_aux<<<dim3(n_embd / 256, T), 256, 0, stream>>>(
                    d_cur, d_dflash_aux, T, n_embd, n_cap, df_cap);
            }
            prof_hc += sync_ms(tp);

            bool defer_hc = (T > MAX_VERIFY && hc == 4);
            bool attn_out_fp16 = (defer_hc && can_linear_fp16(L.is_recr ? L.ssm_out : L.wo, T));
            if (L.is_recr) {
                int gi = gdn_slot_idx[il];
                int gdn_qkv_blks = gdn_qkv_dim / 128;
                bool qkvz_direct_fp16 = (!save_snaps && active_lora_idx < 0 && T >= 64 && ggml_is_halo_q4(L.wqkv_z.type) && (L.wqkv_z.K % 64 == 0));
                if (qkvz_direct_fp16) {
                    // Run ssm_beta_alpha FIRST so wqkv_z leaves its FP16 output intact in d_y_fp16
                    linear(L.ssm_beta_alpha, d_cur, d_ba, T);
                    linear(L.wqkv_z, d_cur, nullptr, T);
                    prof_gdn_proj += sync_ms(tp);
                    k_gdn_conv_silu_prefill_fp16<<<dim3(gdn_qkv_blks, (T + 31) / 32), 128, 0, stream>>>(
                        d_y_fp16, L.ssm_conv1d, st_slots + (1 + gi), reinterpret_cast<__half*>(d_qkv_conv), T, gdn_n_vh);
                    k_gdn_conv_state_save_fp16<<<gdn_qkv_blks, 128, 0, stream>>>(d_y_fp16, st_slots + (1 + gi), T, gdn_n_vh);
                    k_gdn_prefill_fused_fp16<true><<<gdn_n_vh, 256, 0, stream>>>(
                        d_qkv_conv, d_y_fp16, d_ba, L.ssm_a, L.ssm_dt, L.ssm_norm,
                        st_slots + (1 + n_recr + gi), d_x_fp16, T, eps, gdn_n_vh);
                    prof_gdn_rec += sync_ms(tp);
                    last_q8_src = nullptr; last_q8t_src = nullptr;
                    last_fp16_src = d_gdn_out; last_fp16_K = gdn_z_dim; last_fp16_T = T;
                    linear(L.ssm_out, d_gdn_out, attn_out_fp16 ? nullptr : d_block_out, T, 1.0f, nullptr,
                           attn_out_fp16 ? reinterpret_cast<__half*>(d_block_out) : nullptr);
                    prof_gdn_proj += sync_ms(tp);
                } else if (!save_snaps && T >= 64) {
                    linear(L.wqkv_z, d_cur, d_qkvz, T);
                    linear(L.ssm_beta_alpha, d_cur, d_ba, T);
                    prof_gdn_proj += sync_ms(tp);
                    k_gdn_conv_silu_prefill<<<dim3(gdn_qkv_blks, (T + 31) / 32), 128, 0, stream>>>(
                        d_qkvz, L.ssm_conv1d, st_slots + (1 + gi), d_qkv_conv, T, gdn_n_vh);
                    k_gdn_conv_state_save<<<gdn_qkv_blks, 128, 0, stream>>>(d_qkvz, st_slots + (1 + gi), T, gdn_n_vh);
                    k_gdn_prefill_fused_fp16<false><<<gdn_n_vh, 256, 0, stream>>>(
                        d_qkv_conv, d_qkvz, d_ba, L.ssm_a, L.ssm_dt, L.ssm_norm,
                        st_slots + (1 + n_recr + gi), d_x_fp16, T, eps, gdn_n_vh);
                    prof_gdn_rec += sync_ms(tp);
                    last_q8_src = nullptr; last_q8t_src = nullptr;
                    last_fp16_src = d_gdn_out; last_fp16_K = gdn_z_dim; last_fp16_T = T;
                    linear(L.ssm_out, d_gdn_out, attn_out_fp16 ? nullptr : d_block_out, T, 1.0f, nullptr,
                           attn_out_fp16 ? reinterpret_cast<__half*>(d_block_out) : nullptr);
                    prof_gdn_proj += sync_ms(tp);
                } else {
                    linear(L.wqkv_z, d_cur, d_qkvz, T);
                    linear(L.ssm_beta_alpha, d_cur, d_ba, T);
                    prof_gdn_proj += sync_ms(tp);
                    float* qkv_c = (save_snaps && d_gdn_replay_qkv[sid])  ? (d_gdn_replay_qkv[sid]  + size_t(gi) * MAX_SNAP * gdn_qkv_dim) : d_qkv_conv;
                    float* b_buf = (save_snaps && d_gdn_replay_beta[sid]) ? (d_gdn_replay_beta[sid] + size_t(gi) * MAX_SNAP * gdn_n_vh)    : d_beta;
                    float* g_buf = (save_snaps && d_gdn_replay_gate[sid]) ? (d_gdn_replay_gate[sid] + size_t(gi) * MAX_SNAP * gdn_n_vh)    : d_gate;
                    k_gdn_conv_l2_gates<<<gdn_qkv_blks, 128, 0, stream>>>(
                        d_qkvz, L.ssm_conv1d, d_ba, L.ssm_dt, L.ssm_a,
                        st_slots + (1 + gi), save_snaps, qkv_c, b_buf, g_buf, T, eps, gdn_n_vh);
                    k_gdn_recurrent<<<dim3(gdn_n_vh, 8), 128, 0, stream>>>(
                        qkv_c, b_buf, g_buf, st_slots + (1 + n_recr + gi), save_snaps, d_gdn_out, T, gdn_n_vh);
                    bool out_q8 = (T <= MAX_VERIFY && ggml_uses_q8_1(L.ssm_out.type));
                    k_gdn_norm_gate_q8<<<dim3(gdn_n_vh, T), 128, 0, stream>>>(
                        d_gdn_out, out_q8 ? d_x_q8 : nullptr, d_qkvz, L.ssm_norm, eps, gdn_n_vh);
                    prof_gdn_rec += sync_ms(tp);
                    if (out_q8) { last_q8_src = d_gdn_out; last_q8_K = gdn_z_dim; last_q8_T = T; }
                    else invalidate_q8();
                    linear(L.ssm_out, d_gdn_out, attn_out_fp16 ? nullptr : d_block_out, T, 1.0f, out_q8 ? d_x_q8 : nullptr,
                           attn_out_fp16 ? reinterpret_cast<__half*>(d_block_out) : nullptr);
                    prof_gdn_proj += sync_ms(tp);
                }
            } else {
                linear(L.idx_k_proj, d_cur, d_idx_k_raw, T);
                k_qsa_idx_store_and_pool<<<T, 128, 0, stream>>>(d_idx_k_raw, ir_arr[il], dp, pos0_imm, T);
                if (n_new_pools > 0) {
                    k_qsa_idx_build_pools<<<n_new_pools, 128, 0, stream>>>(
                        ir_arr[il], L.idx_k_norm, ip_arr[il], dp, pos0_imm, T, freq_base, eps);
                }
                if (use_sparse) {
                    linear(L.idx_q_proj, d_cur, d_idx_q, T);
                    k_qsa_idx_q_norm_rope<<<dim3(4, T), 128, 0, stream>>>(d_idx_q, L.idx_q_norm, dp, pos0_imm, freq_base, eps);
                    if (!use_dev_pos && T >= 64) {
                        int n_pool = (pos0_imm + T) / 4;
                        k_qsa_idx_score_wmma<<<dim3((n_pool + 63) / 64, (T + 63) / 64), 128, 0, stream>>>(
                            d_idx_q, ip_arr[il], d_idx_scores, pos0_imm, T, score_stride);
                    } else {
                        k_qsa_idx_score<<<dim3(score_blocks, T), 128, 0, stream>>>(
                            d_idx_q, ip_arr[il], d_idx_scores, dp, pos0_imm, T, score_stride);
                    }
                    k_qsa_select_top512_pools<<<T, 256, 0, stream>>>(d_idx_scores, d_top_pools, score_stride, dp, pos0_imm);
                }
                prof_qsa_idx += sync_ms(tp);

                bool q_direct_fp16 = (!save_snaps && active_lora_idx < 0 && T >= 64 && ggml_is_halo_q4(L.wq.type) && (L.wq.K % 64 == 0));
                bool gate_in_qfull = (q_direct_fp16 && !use_dev_pos && (!use_sparse || qsa_n_qh == 16 || qsa_n_qh == 24));
                if (q_direct_fp16) {
                    // Run wk & wv FIRST so wq leaves its FP16 output intact in d_y_fp16
                    linear(L.wk, d_cur, d_k, T);
                    linear(L.wv, d_cur, d_v, T);
                    linear(L.wq, d_cur, nullptr, T);
                    prof_qsa_proj += sync_ms(tp);
                    qsa_store_kv<__half>(il, sid, d_y_fp16, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                                         d_q, gate_in_qfull ? nullptr : d_attn_gate, dp, pos0_imm, T);
                } else {
                    linear(L.wq, d_cur, d_q_full, T);
                    linear(L.wk, d_cur, d_k, T);
                    linear(L.wv, d_cur, d_v, T);
                    prof_qsa_proj += sync_ms(tp);
                    qsa_store_kv<float>(il, sid, d_q_full, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                                        d_q, d_attn_gate, dp, pos0_imm, T);
                }
                const __half* gate_qfull = gate_in_qfull ? d_y_fp16 : nullptr;
                bool out_q8 = (T <= MAX_VERIFY && ggml_uses_q8_1(L.wo.type));
                bool qsa_fp16_out = false;
                if (!use_sparse && T >= 64 && !use_dev_pos) {
                    if (active_lora_idx < 0) {
                        run_qsa_dense_prefill<__half>(il, pos0_imm, T, sid, d_x_fp16, gate_qfull);
                        qsa_fp16_out = true;
                    } else {
                        run_qsa_dense_prefill<float>(il, pos0_imm, T, sid, d_attn_out, gate_qfull);
                    }
                } else if (use_sparse && T >= 64 && !use_dev_pos && (qsa_n_qh == 16 || qsa_n_qh == 24)) {
                    auto launch_sp = [&](auto* dst_ptr) {
                        using OT = std::remove_pointer_t<decltype(dst_ptr)>;
                        auto call_g = [&]<int G>() {
                            constexpr int NQ = (G == 8) ? 4 : 2;
                            int grid_x = 2 * ((T + NQ - 1) / NQ);
                            if (kv_q8) {
                                const int8_t* kq = (sid == 0) ? d_k_q8_caches[il] : s1_k_q8_caches[il];
                                const int8_t* vq = (sid == 0) ? d_v_q8_caches[il] : s1_v_q8_caches[il];
                                const __half* ks = (sid == 0) ? d_k_q8_scales[il] : s1_k_q8_scales[il];
                                const __half* vs = (sid == 0) ? d_v_q8_scales[il] : s1_v_q8_scales[il];
                                k_qsa_sparse_flash2_wmma_4q<true, OT, G><<<grid_x, 256, 0, stream>>>(
                                    d_q, d_attn_gate, kq, vq, d_top_pools, dst_ptr, pos0_imm, T, ks, vs, gate_qfull);
                            } else {
                                const __half* kc = (sid == 0) ? d_k_caches[il] : s1_k_caches[il];
                                const __half* vc = (sid == 0) ? d_v_caches[il] : s1_v_caches[il];
                                k_qsa_sparse_flash2_wmma_4q<false, OT, G><<<grid_x, 256, 0, stream>>>(
                                    d_q, d_attn_gate, kc, vc, d_top_pools, dst_ptr, pos0_imm, T, nullptr, nullptr, gate_qfull);
                            }
                        };
                        if (qsa_n_qh == 24) call_g.template operator()<12>();
                        else                call_g.template operator()<8>();
                    };
                    if (active_lora_idx < 0) { launch_sp(d_x_fp16); qsa_fp16_out = true; }
                    else                     { launch_sp(d_attn_out); }
                } else if (T <= MAX_VERIFY && use_split_qsa) {
                    // Split-KV Flash-Decoding GQA (kv >= 512): NS=16 for T=1, NS=8 for T>=2
                    if (T == 1) {
                        qsa_attend_gqa8_split<16>(il, sid, d_q, use_sparse ? d_top_pools : nullptr, dp, pos0_imm, use_sparse, 1);
                        k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, 1), 256, 0, stream>>>(
                            d_qsa_part_o, d_qsa_part_ml, d_attn_gate, d_attn_out, out_q8 ? d_x_q8 : nullptr, qsa_n_qh);
                    } else {
                        qsa_attend_gqa8_split<8>(il, sid, d_q, use_sparse ? d_top_pools : nullptr, dp, pos0_imm, use_sparse, T);
                        k_qsa_gqa8_reduce<8><<<dim3(qsa_n_qh, T), 256, 0, stream>>>(
                            d_qsa_part_o, d_qsa_part_ml, d_attn_gate, d_attn_out, out_q8 ? d_x_q8 : nullptr, qsa_n_qh);
                    }
                } else {
                    // Single-kernel GQA (short ctx < 512, short prefill < 64, or sparse prefill with qsa_n_qh != 16)
                    qsa_attend_gqa8(il, sid, d_q, d_attn_gate, use_sparse ? d_top_pools : nullptr,
                                    d_attn_out, out_q8 ? d_x_q8 : nullptr, dp, pos0_imm, use_sparse, T);
                }
                prof_qsa_attn += sync_ms(tp);
                if (qsa_fp16_out) {
                    last_q8_src = nullptr; last_q8t_src = nullptr;
                    last_fp16_src = d_attn_out; last_fp16_K = qsa_q_dim; last_fp16_T = T;
                } else if (out_q8) { last_q8_src = d_attn_out; last_q8_K = qsa_q_dim; last_q8_T = T; }
                else invalidate_q8();
                linear(L.wo, d_attn_out, attn_out_fp16 ? nullptr : d_block_out, T, 1.0f, out_q8 ? d_x_q8 : nullptr,
                       attn_out_fp16 ? reinterpret_cast<__half*>(d_block_out) : nullptr);
                prof_qsa_proj += sync_ms(tp);
            }

            // Fused combine(attn_out) + ffn_hc_norm + ffn_hc_mix
            // In prefill (T > MAX_VERIFY), defer res_hc writeback and fuse MoE unpermute+reduce into the FFN combine!
            bool ffn_x_fp16_only = (T > MAX_VERIFY && active_lora_idx < 0 && !moe_offload_enabled &&
                                    (n_embd == 2048 || n_embd == 2560) && hc == 4 && (hc_lr == 256 || hc_lr == 320) &&
                                    (L.hc_ffn_up.type == GGML_HALO_Q8_0 || ggml_is_halo_q4(L.hc_ffn_up.type)) &&
                                    ggml_is_halo_q4(L.ffn_gate_exps.type) &&
                                    L.ffn_up_exps.type == L.ffn_gate_exps.type &&
                                    L.ffn_down_exps.type == L.ffn_gate_exps.type);
            hc_combine_and_mix(d_res_hc, d_block_out, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, true, T, defer_hc, !ffn_x_fp16_only, attn_out_fp16);
            prof_hc += sync_ms(tp);

            linear(L.ffn_gate_inp, d_cur, d_rtr_logits, T);
            if (ffn_x_fp16_only) {
                launch_moe_top_softmax<__half>(d_rtr_logits, d_x_fp16, L.ffn_gate_inp_shexp, T);
            } else {
                launch_moe_top_softmax<float>(d_rtr_logits, d_cur, L.ffn_gate_inp_shexp, T);
            }
            prof_moe_rtr += sync_ms(tp);

            bool sh_out_fp16 = (defer_hc && can_linear_fp16(L.ffn_down_shexp, T));
            if (T <= MAX_VERIFY) run_moe_decode(L, T, tp, il);
            else run_moe_prefill_hipblaslt(L, T, tp, il, defer_hc, sh_out_fp16);

            // Fuse combine(moe_out) + next layer's hc_attn_norm whenever next layer is not PLE!
            if (defer_hc) {
                auto launch_combine_moe = [&](auto wn_tag) {
                    constexpr bool WN = decltype(wn_tag)::value;
                    const float* nw = WN ? layers[il + 1].hc_attn_norm : nullptr;
                    __half*      ny = WN ? d_xn_fp16 : nullptr;
                    if (attn_out_fp16 && sh_out_fp16)       k_hc_combine_moe_and_norm_fp16<WN, true,  true ><<<T, 256, 0, stream>>>(d_res_hc, d_block_out, d_inj, d_down_pad_fp16, d_pair_to_pad, d_top_w, d_sh_out, d_sh_gate, d_lo_inj, nw, ny, hc_lr, eps, n_embd, moe_top_k);
                    else if (attn_out_fp16 && !sh_out_fp16) k_hc_combine_moe_and_norm_fp16<WN, true,  false><<<T, 256, 0, stream>>>(d_res_hc, d_block_out, d_inj, d_down_pad_fp16, d_pair_to_pad, d_top_w, d_sh_out, d_sh_gate, d_lo_inj, nw, ny, hc_lr, eps, n_embd, moe_top_k);
                    else if (!attn_out_fp16 && sh_out_fp16) k_hc_combine_moe_and_norm_fp16<WN, false, true ><<<T, 256, 0, stream>>>(d_res_hc, d_block_out, d_inj, d_down_pad_fp16, d_pair_to_pad, d_top_w, d_sh_out, d_sh_gate, d_lo_inj, nw, ny, hc_lr, eps, n_embd, moe_top_k);
                    else                                    k_hc_combine_moe_and_norm_fp16<WN, false, false><<<T, 256, 0, stream>>>(d_res_hc, d_block_out, d_inj, d_down_pad_fp16, d_pair_to_pad, d_top_w, d_sh_out, d_sh_gate, d_lo_inj, nw, ny, hc_lr, eps, n_embd, moe_top_k);
                };
                if (il + 1 < n_layer && !layers[il + 1].is_ple) {
                    launch_combine_moe(std::true_type{});
                    last_q8_src = nullptr;
                    last_fp16_src = nullptr; last_q8t_src = nullptr;
                    xn_preloaded = true;
                } else {
                    launch_combine_moe(std::false_type{});
                }
            } else if (il + 1 < n_layer && !layers[il + 1].is_ple) {
                bool nq8 = (T <= MAX_VERIFY && ggml_uses_q8_1(layers[il + 1].hc_attn_down_inject.type));
                bool nfp16 = (T > MAX_VERIFY);
                if (nfp16) {
                    k_hc_combine_and_norm_fp16<<<dim3(hc, T), 256, 0, stream>>>(
                        d_res_hc, d_block_out, d_lo_inj, layers[il + 1].hc_attn_norm, d_xn_fp16, hc, hc_lr, eps, n_embd);
                } else {
                    k_hc_combine_and_norm_q8<<<dim3(hc, T), 256, 0, stream>>>(
                        d_res_hc, d_block_out, d_lo_inj, layers[il + 1].hc_attn_norm,
                        nfp16 ? nullptr : d_xn, nq8 ? d_x_q8 : nullptr, nfp16 ? d_xn_fp16 : nullptr, n_embd, hc, hc_lr, eps);
                }
                last_q8_src   = nq8 ? d_xn : nullptr; last_q8_K = hc_dim; last_q8_T = T;
                last_fp16_src = nullptr; last_q8t_src = nullptr;
                xn_preloaded = true;
            } else {
                k_hc_combine_from_loinj<<<dim3(n_embd / 32, T), 32, 0, stream>>>(d_res_hc, d_block_out, d_lo_inj, n_embd, hc, hc_lr, T);
            }
            prof_hc += sync_ms(tp);
        }

        // Attention-only K/V prompt catch-up for blk.40 (MTP head) so blk.40 sees full prompt context on token 0!
        if (!skip_mtp_catchup && !save_snaps && !use_dev_pos && n_layer_all > n_layer) {
            int& mlen = (sid == 0) ? mtp_kv_len : s1_mtp_kv_len;
            if (pos0_imm + T <= 4096) {
                if (pos0_imm == 0) mlen = 0;
                else if (mlen == pos0_imm - 1) {
                    mtp_kv_catchup_from_dev(d_tok_emb, mtp_h_dst, mlen, sid);
                    mlen++;
                }
                if (T >= 2) {
                    mtp_kv_catchup_batch(d_tok_emb + size_t(n_embd), d_res_hc, T - 1, mlen, sid);
                    mlen += (T - 1);
                }
                k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_res_hc + size_t(T - 1) * hc_dim, mtp_h_dst, hc_dim);
            } else if (compute_logits && T >= 2) {
                // Long prompt (> 4096): populate blk.40 KV with final <= 1024 tokens (question/tail) so blk.40 stays fast!
                int n_cu = std::min(T - 1, 1024);
                int st = (T - 1) - n_cu;
                mlen = 0;
                mtp_kv_catchup_batch(d_tok_emb + size_t(st + 1) * n_embd, d_res_hc + size_t(st) * hc_dim, n_cu, 0, sid);
                mlen = n_cu;
                k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_res_hc + size_t(T - 1) * hc_dim, mtp_h_dst, hc_dim);
            }
        }

        if (compute_logits) {
            if (save_snaps) {
                hc_mix(d_res_hc, out_hc_norm, out_hc_down, out_hc_up, d_cur, false, T);
                prof_hc += sync_ms(tp);
                linear(lm_head, d_cur, d_logits, T, 1.0f);
                prof_lm += sync_ms(tp);
            } else {
                const float* last_res = d_res_hc + size_t(T - 1) * hc_dim;
                k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(last_res, mtp_h_dst, hc_dim);
                hc_mix(last_res, out_hc_norm, out_hc_down, out_hc_up, d_cur, false, 1);
                prof_hc += sync_ms(tp);
                linear(lm_head, d_cur, d_logits, 1, 1.0f);
                prof_lm += sync_ms(tp);
            }
        }
    }

    // Run trunk forward pass for T tokens on slot sid (0 uses captured HIP Graphs for decode T <= MAX_VERIFY!).
    void forward_chunk(const int32_t* tokens, int T, bool compute_logits, bool save_snaps = false, int sid = 0,
                       bool skip_mtp_catchup = false, const std::unordered_map<int, const float*>* img_embs = nullptr, int prompt_off = 0) {
        auto tp = std::chrono::steady_clock::now();
        auto& hist = (sid == 0) ? token_history : s1_token_history;
        int&  cpos = (sid == 0) ? cur_pos       : s1_cur_pos;
        int hist_base = int(hist.size());
        for (int i = 0; i < T; ++i) hist.push_back(tokens[i]);

        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(tokens, T, 0, img_embs, prompt_off);
        HIP_CHECK(hipMemcpyAsync(d_tok_emb, h_tok_emb, size_t(T) * n_embd * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;

        if (ev_ple_pending) { HIP_CHECK(hipEventSynchronize(ev_ple_copied)); ev_ple_pending = false; }
        prepare_ple_host(tokens, T, hist_base, &hist, 0);
        HIP_CHECK(hipMemcpyAsync(d_ple_emb, h_ple_emb, size_t(T) * n_embd * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_ple_copied, stream));
        ev_ple_pending = true;

        int pos0 = cpos;
        bool use_sparse = (pos0 + T - 1 >= 2048);

        if (!profiling && !moe_offload_enabled && active_lora_idx < 0 && compute_logits && T <= MAX_VERIFY) {
            int32_t* d_p = (sid == 0) ? d_pos0 : d_pos1;
            HIP_CHECK(hipMemcpyAsync(d_p, &pos0, sizeof(int32_t), hipMemcpyHostToDevice, stream));
            int kv_mode = use_sparse ? ((pos0 + T < 8192) ? 2 : 3) : ((pos0 >= 512) ? 1 : 0);
            int score_cap = (kv_mode == 2) ? 512 : 0; // 8x fewer QSA index blocks for 2K..8K contexts!
            hipGraphExec_t& gx = (sid == 0) ? decode_graphs[T][save_snaps ? 1 : 0][kv_mode]
                                            : decode_graphs_s1[T][save_snaps ? 1 : 0][kv_mode];
            if (!gx) {
                last_step_captured_graph = true;
                HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                enqueue_trunk_and_head(T, 0, true, use_sparse, true, save_snaps, tp, sid, false, kv_mode >= 1, score_cap);
                int topk_T = save_snaps ? T : 1;
                k_topk32_stage1<<<dim3(32, topk_T), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
                k_topk32_stage2<<<topk_T, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
                hipGraph_t g = nullptr;
                HIP_CHECK(hipStreamEndCapture(stream, &g));
                HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
            }
            HIP_CHECK(hipGraphLaunch(gx, stream));
        invalidate_q8();
            last_topk_graphed = true;
        } else {
            last_topk_graphed = false;
            enqueue_trunk_and_head(T, pos0, false, use_sparse, compute_logits, save_snaps, tp, sid, skip_mtp_catchup, pos0 >= 512);
        }

        if (save_snaps) last_verify_T[sid] = T;
        cpos += T;
        if (dflash_enabled && !save_snaps) {
            dflash_append_ctx_kv(pos0, T, sid, 0);
        }
    }

    // True 2-Slot Batched Trunk+Head Forward (shares 100% of HC/GDN-proj/QSA-proj/MoE/LM-head across both slots!)
    // Tokens [0..T0-1] = Slot 0, Tokens [T0..T0+T1-1] = Slot 1. Always saves snapshots for speculative verify.
    void forward_2slot(const int32_t* tok0, int T0, const int32_t* tok1, int T1) {
        int T = T0 + T1;
        auto tp = std::chrono::steady_clock::now();
        int hb0 = int(token_history.size());
        int hb1 = int(s1_token_history.size());
        for (int i = 0; i < T0; ++i) token_history.push_back(tok0[i]);
        for (int i = 0; i < T1; ++i) s1_token_history.push_back(tok1[i]);

        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(tok0, T0, 0);
        prepare_tok_host(tok1, T1, T0);
        HIP_CHECK(hipMemcpyAsync(d_tok_emb, h_tok_emb, size_t(T) * n_embd * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;

        if (ev_ple_pending) { HIP_CHECK(hipEventSynchronize(ev_ple_copied)); ev_ple_pending = false; }
        prepare_ple_host(tok0, T0, hb0, &token_history, 0);
        prepare_ple_host(tok1, T1, hb1, &s1_token_history, T0);
        HIP_CHECK(hipMemcpyAsync(d_ple_emb, h_ple_emb, size_t(T) * n_embd * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_ple_copied, stream));
        ev_ple_pending = true;

        int pos0 = cur_pos, pos1 = s1_cur_pos;
        bool sp0 = (pos0 + T0 - 1 >= 2048);
        bool sp1 = (pos1 + T1 - 1 >= 2048);
        HIP_CHECK(hipMemcpyAsync(d_pos0, &pos0, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_pos1, &pos1, sizeof(int32_t), hipMemcpyHostToDevice, stream));

        int max_pools = max_ctx / 4;
        int sb_max = (max_pools + 3) / 4;
        auto enqueue_dual = [&]() {
            invalidate_q8();
            k_hc_init<<<dim3(n_embd / 256, T), 256, 0, stream>>>(d_tok_emb, d_res_hc, n_embd, hc, T);

            bool xn_preloaded = false;
            for (int il = 0; il < n_layer; ++il) {
                const auto& L = layers[il];

                if (L.is_ple) {
                    invalidate_q8();
                    linear(L.ple_key, d_ple_emb, d_ple_k, T);
                    linear(L.ple_value, d_ple_emb, d_ple_v, T);
                    k_ple_gate_and_norm<<<dim3(hc, T), 256, 0, stream>>>(
                        d_ple_k, d_ple_v, d_res_hc,
                        L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                        d_ple_gated, d_ple_norm, n_embd, hc, eps);
                    k_ple_dilated_conv_add<<<hc_dim / 256, 256, 0, stream>>>(
                        d_res_hc, d_ple_gated, d_ple_norm, L.ple_conv1d, d_state_slots + 0, true, hc_dim, T0);
                    k_ple_dilated_conv_add<<<hc_dim / 256, 256, 0, stream>>>(
                        d_res_hc + size_t(T0) * hc_dim, d_ple_gated + size_t(T0) * hc_dim, d_ple_norm + size_t(T0) * hc_dim,
                        L.ple_conv1d, s1_state_slots + 0, true, hc_dim, T1);
                    xn_preloaded = false;
                }

                if (xn_preloaded) {
                    hc_mix_from_xn(L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, T);
                    xn_preloaded = false;
                } else {
                    hc_mix(d_res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, T);
                }
                if (dflash_enabled && dflash_capture_slot[il] >= 0 && d_dflash_aux) {
                    int n_cap = int(dflash_ckpt.cfg.target_layer_ids.size());
                    k_dflash_capture_aux<<<dim3(n_embd / 256, T), 256, 0, stream>>>(
                        d_cur, d_dflash_aux, T, n_embd, n_cap, dflash_capture_slot[il]);
                }

                if (L.is_recr) {
                    int gi = gdn_slot_idx[il];
                    int gdn_qkv_blks = gdn_qkv_dim / 128;
                    linear(L.wqkv_z, d_cur, d_qkvz, T);
                    linear(L.ssm_beta_alpha, d_cur, d_ba, T);
                    float* qkv0 = d_gdn_replay_qkv[0]  + size_t(gi) * MAX_SNAP * gdn_qkv_dim;
                    float* b0   = d_gdn_replay_beta[0] + size_t(gi) * MAX_SNAP * gdn_n_vh;
                    float* g0   = d_gdn_replay_gate[0] + size_t(gi) * MAX_SNAP * gdn_n_vh;
                    float* qkv1 = d_gdn_replay_qkv[1]  + size_t(gi) * MAX_SNAP * gdn_qkv_dim;
                    float* b1   = d_gdn_replay_beta[1] + size_t(gi) * MAX_SNAP * gdn_n_vh;
                    float* g1   = d_gdn_replay_gate[1] + size_t(gi) * MAX_SNAP * gdn_n_vh;
                    k_gdn_conv_l2_gates<<<gdn_qkv_blks, 128, 0, stream>>>(
                        d_qkvz, L.ssm_conv1d, d_ba, L.ssm_dt, L.ssm_a,
                        d_state_slots + (1 + gi), true, qkv0, b0, g0, T0, eps, gdn_n_vh);
                    k_gdn_recurrent<<<dim3(gdn_n_vh, 8), 128, 0, stream>>>(
                        qkv0, b0, g0, d_state_slots + (1 + n_recr + gi), true, d_gdn_out, T0, gdn_n_vh);
                    k_gdn_conv_l2_gates<<<gdn_qkv_blks, 128, 0, stream>>>(
                        d_qkvz + size_t(T0) * gdn_qkvz_dim, L.ssm_conv1d, d_ba + size_t(T0) * gdn_ba_dim, L.ssm_dt, L.ssm_a,
                        s1_state_slots + (1 + gi), true, qkv1, b1, g1, T1, eps, gdn_n_vh);
                    k_gdn_recurrent<<<dim3(gdn_n_vh, 8), 128, 0, stream>>>(
                        qkv1, b1, g1, s1_state_slots + (1 + n_recr + gi), true, d_gdn_out + size_t(T0) * gdn_z_dim, T1, gdn_n_vh);

                    bool out_q8 = ggml_uses_q8_1(L.ssm_out.type);
                    k_gdn_norm_gate_q8<<<dim3(gdn_n_vh, T), 128, 0, stream>>>(
                        d_gdn_out, out_q8 ? d_x_q8 : nullptr, d_qkvz, L.ssm_norm, eps, gdn_n_vh);
                    if (out_q8) { last_q8_src = d_gdn_out; last_q8_K = gdn_z_dim; last_q8_T = T; }
                    else invalidate_q8();
                    linear(L.ssm_out, d_gdn_out, d_block_out, T, 1.0f, out_q8 ? d_x_q8 : nullptr);
                } else {
                    linear(L.idx_k_proj, d_cur, d_idx_k_raw, T);
                    if (sp0 || sp1) linear(L.idx_q_proj, d_cur, d_idx_q, T);
                    linear(L.wq, d_cur, d_q_full, T);
                    linear(L.wk, d_cur, d_k, T);
                    linear(L.wv, d_cur, d_v, T);

                    bool out_q8 = ggml_uses_q8_1(L.wo.type);
                    auto run_qsa_slot = [&](int slot_id, int off, int Ts, const int32_t* d_p, bool sp,
                                            float* ir, float* ip) {
                        k_qsa_idx_store_and_pool<<<Ts, 128, 0, stream>>>(d_idx_k_raw + size_t(off) * 128, ir, d_p, 0, Ts);
                        k_qsa_idx_build_pools<<<2, 128, 0, stream>>>(ir, L.idx_k_norm, ip, d_p, 0, Ts, freq_base, eps);
                        if (sp) {
                            k_qsa_idx_q_norm_rope<<<dim3(4, Ts), 128, 0, stream>>>(d_idx_q + size_t(off) * 512, L.idx_q_norm, d_p, 0, freq_base, eps);
                            k_qsa_idx_score<<<dim3(sb_max, Ts), 128, 0, stream>>>(d_idx_q + size_t(off) * 512, ip, d_idx_scores, d_p, 0, Ts, max_pools);
                            k_qsa_select_top512_pools<<<Ts, 256, 0, stream>>>(d_idx_scores, d_top_pools + size_t(off) * 512, max_pools, d_p, 0);
                        }
                        qsa_store_kv(il, slot_id,
                            d_q_full + size_t(off) * qsa_qfull_dim, d_k + size_t(off) * (qsa_n_kv * 256), d_v + size_t(off) * (qsa_n_kv * 256),
                            L.attn_q_norm, L.attn_k_norm, d_q + size_t(off) * qsa_q_dim, d_attn_gate + size_t(off) * qsa_q_dim,
                            d_p, 0, Ts);
                        qsa_attend_gqa8_split<16>(il, slot_id,
                            d_q + size_t(off) * qsa_q_dim,
                            sp ? (d_top_pools + size_t(off) * 512) : nullptr,
                            d_p, 0, sp, Ts);
                        k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, Ts), 256, 0, stream>>>(
                            d_qsa_part_o, d_qsa_part_ml, d_attn_gate + size_t(off) * qsa_q_dim,
                            d_attn_out + size_t(off) * qsa_q_dim,
                            out_q8 ? (d_x_q8 + size_t(off) * (qsa_q_dim / 32)) : nullptr, qsa_n_qh);
                    };
                    run_qsa_slot(0, 0,  T0, d_pos0, sp0, d_idx_raw_caches[il],  d_idx_pool_caches[il]);
                    run_qsa_slot(1, T0, T1, d_pos1, sp1, s1_idx_raw_caches[il], s1_idx_pool_caches[il]);

                    if (out_q8) { last_q8_src = d_attn_out; last_q8_K = qsa_q_dim; last_q8_T = T; }
                    else invalidate_q8();
                    linear(L.wo, d_attn_out, d_block_out, T, 1.0f, out_q8 ? d_x_q8 : nullptr);
                }

                hc_combine_and_mix(d_res_hc, d_block_out, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, true, T);
                linear(L.ffn_gate_inp, d_cur, d_rtr_logits, T);
                launch_moe_top_softmax<float>(d_rtr_logits, d_cur, L.ffn_gate_inp_shexp, T);
                run_moe_decode(L, T, tp, il);

                if (il + 1 < n_layer && !layers[il + 1].is_ple) {
                    bool nq8 = ggml_uses_q8_1(layers[il + 1].hc_attn_down_inject.type);
                    k_hc_combine_and_norm_q8<<<dim3(hc, T), 256, 0, stream>>>(
                        d_res_hc, d_block_out, d_lo_inj, layers[il + 1].hc_attn_norm,
                        d_xn, nq8 ? d_x_q8 : nullptr, nullptr, n_embd, hc, hc_lr, eps);
                    last_q8_src = nq8 ? d_xn : nullptr; last_q8_K = hc_dim; last_q8_T = T;
                    last_fp16_src = nullptr;
                    xn_preloaded = true;
                } else {
                    k_hc_combine_from_loinj<<<dim3(n_embd / 32, T), 32, 0, stream>>>(d_res_hc, d_block_out, d_lo_inj, n_embd, hc, hc_lr, T);
                }
            }
            hc_mix(d_res_hc, out_hc_norm, out_hc_down, out_hc_up, d_cur, false, T);
            linear(lm_head, d_cur, d_logits, T, 1.0f);
            k_topk32_stage1<<<dim3(32, T), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<T, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        };
        if (moe_offload_enabled) {
            enqueue_dual();
        } else {
            hipGraphExec_t& gx = dual_graphs[T0][T1][sp0 ? 1 : 0][sp1 ? 1 : 0];
            if (!gx) {
                last_step_captured_graph = true;
                HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                enqueue_dual();
                hipGraph_t g = nullptr;
                HIP_CHECK(hipStreamEndCapture(stream, &g));
                HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
            }
            HIP_CHECK(hipGraphLaunch(gx, stream));
        invalidate_q8();
        }
        last_topk_graphed = true;
        last_verify_T[0] = T0;
        last_verify_T[1] = T1;
        cur_pos    += T0;
        s1_cur_pos += T1;
    }

    // Zero-copy GPU-side pointer-swap commit (endpoints-only GDN SSM snapshots + exact batched mid replay!)
    void commit_snapshot(int pos0, int acc_idx, int sid = 0, int res_off = 0) {
        auto& h_slots = (sid == 0) ? h_state_slots_cur : s1_state_slots_cur;
        StateSlot* ds = (sid == 0) ? d_state_slots     : s1_state_slots;
        float* mh     = (sid == 0) ? d_mtp_h           : s1_mtp_h;
        int& cpos     = (sid == 0) ? cur_pos           : s1_cur_pos;
        auto& hist    = (sid == 0) ? token_history     : s1_token_history;

        // Conv states (0..n_recr): always O(1) pointer swap
        int n_conv = 1 + n_recr;
        int ssm_off = 1 + n_recr;
        for (int i = 0; i < n_conv; ++i) {
            std::swap(h_slots[i].cur, h_slots[i].snap[acc_idx]);
        }
        k_commit_snapshot_ptrs<<<1, 64, 0, stream>>>(ds, n_conv, acc_idx);

        // GDN SSM states (ssm_off .. ssm_off + n_recr - 1): O(1) swap for endpoints; exact batched replay for middle
        int vt = last_verify_T[sid];
        if (acc_idx == 0) {
            for (int i = ssm_off; i < ssm_off + n_recr; ++i) std::swap(h_slots[i].cur, h_slots[i].snap[0]);
            k_commit_snapshot_ptrs<<<1, 64, 0, stream>>>(ds + ssm_off, n_recr, 0);
        } else if (vt > 1 && acc_idx == vt - 1) {
            for (int i = ssm_off; i < ssm_off + n_recr; ++i) std::swap(h_slots[i].cur, h_slots[i].snap[1]);
            k_commit_snapshot_ptrs<<<1, 64, 0, stream>>>(ds + ssm_off, n_recr, 1);
        } else {
            k_gdn_replay_mid<<<dim3(gdn_n_vh, 8, n_recr), 128, 0, stream>>>(
                d_gdn_replay_qkv[sid], d_gdn_replay_beta[sid], d_gdn_replay_gate[sid],
                ds + ssm_off, acc_idx, MAX_SNAP, gdn_n_vh);
        }
        k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_res_hc + size_t(res_off + acc_idx) * hc_dim, mh, hc_dim);
        cpos = pos0 + acc_idx + 1;
        hist.resize(cpos);
        if (dflash_enabled) {
            dflash_append_ctx_kv(pos0, acc_idx + 1, sid, res_off);
        }
    }

    // ========================================================================
    // Native DFlash2 Drafter Methods (HIP)
    // ========================================================================
    void load_dflash(const std::string& dir) {
        auto t0 = std::chrono::steady_clock::now();
        dflash_ckpt.open(dir);
        const auto& cfg = dflash_ckpt.cfg;
        if (cfg.hidden_size != n_embd) {
            throw std::runtime_error("DFlash2 hidden_size mismatch with target model");
        }
        if (cfg.block_size > MAX_VERIFY) {
            throw std::runtime_error("DFlash2 block_size exceeds MAX_VERIFY");
        }

        dflash_capture_slot.assign(n_layer, -1);
        auto cap_ids = cfg.capture_layer_ids();
        for (size_t i = 0; i < cap_ids.size(); ++i) {
            int il = cap_ids[i];
            if (il < 0 || il >= n_layer) {
                throw std::runtime_error("DFlash2 capture layer out of range: " + std::to_string(il));
            }
            dflash_capture_slot[il] = int(i);
        }

        auto upload_bf16 = [&](const uint16_t* src, size_t n) -> uint16_t* {
            uint16_t* p = nullptr;
            HIP_CHECK(hipMalloc(&p, n * sizeof(uint16_t)));
            HIP_CHECK(hipMemcpy(p, src, n * sizeof(uint16_t), hipMemcpyHostToDevice));
            return p;
        };
        auto upload_df_linear = [&](const uint16_t* src, int N, int K, const char* name) -> WeightRef {
            WeightRef w;
            w.name = name; w.K = K; w.N = N; w.E = 1;
            uint16_t* d_bf = upload_bf16(src, size_t(N) * K);
            if (dflash_quant_mode == 0 || (K % 32 != 0)) {
                w.ptr = reinterpret_cast<const uint8_t*>(d_bf);
                w.type = GGML_BF16;
                w.row_bytes = size_t(K) * 2;
                w.exp_stride = w.row_bytes * size_t(N);
                return w;
            }
            uint32_t dt = (dflash_quant_mode == 1) ? GGML_HALO_Q8_0 : GGML_HALO_Q4_1;
            size_t rb = ggml_row_bytes(dt, K);
            uint8_t* dst = nullptr;
            HIP_CHECK(hipMalloc(&dst, rb * size_t(N)));
            if (dt == GGML_HALO_Q8_0) {
                k_repack_bf16_to_halo_q8_0<<<(N + 3) / 4, 128, 0, stream>>>(d_bf, dst, rb, K, N);
            } else {
                k_repack_to_halo_q4<true><<<(N + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_bf), GGML_BF16, size_t(K) * 2, dst, rb, K, N);
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipFree(d_bf));
            w.ptr = dst; w.type = dt; w.row_bytes = rb; w.exp_stride = rb * size_t(N);
            return w;
        };
        auto upload_f32_from_bf16 = [&](const uint16_t* src, size_t n) -> float* {
            auto v = DFlashCheckpoint::bf16_to_f32_vec(src, n);
            float* p = nullptr;
            HIP_CHECK(hipMalloc(&p, n * sizeof(float)));
            HIP_CHECK(hipMemcpy(p, v.data(), n * sizeof(float), hipMemcpyHostToDevice));
            return p;
        };
        auto alloc_f_df = [&](size_t n) -> float* {
            float* p = nullptr;
            HIP_CHECK(hipMalloc(&p, n * sizeof(float)));
            return p;
        };

        const size_t H   = cfg.hidden_size;
        const size_t I   = cfg.intermediate_size;
        const size_t Q   = size_t(cfg.num_attention_heads) * cfg.head_dim;
        const size_t KV  = size_t(cfg.num_key_value_heads) * cfg.head_dim;
        const size_t HD  = cfg.head_dim;
        const size_t T   = cfg.conv_kernel_size;
        const size_t G   = cfg.conv_num_groups();
        const size_t NC  = 2 * T * G;
        const size_t R   = cfg.selector_rank;
        const size_t CF  = size_t(cfg.num_context_features()) * H;
        const size_t SWA = cfg.sliding_window;

        d_df_fc_w        = upload_df_linear(dflash_ckpt.fc_weight, int(H), int(CF), "dflash.fc");
        d_df_hidden_norm = upload_f32_from_bf16(dflash_ckpt.hidden_norm, H);
        d_df_final_norm  = upload_f32_from_bf16(dflash_ckpt.final_norm, H);
        d_df_sel_proj    = upload_bf16(dflash_ckpt.sel_hidden_proj, R * H);
        HIP_CHECK(hipMalloc(&d_df_cpos, sizeof(int32_t)));

        dflash_layers.resize(cfg.num_hidden_layers);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& H_L = dflash_ckpt.layers[l];
            auto& G_L = dflash_layers[l];
            G_L.input_ln       = upload_f32_from_bf16(H_L.input_layernorm, H);
            G_L.post_attn_ln   = upload_f32_from_bf16(H_L.post_attn_layernorm, H);
            G_L.q_norm         = upload_f32_from_bf16(H_L.q_norm, HD);
            G_L.k_norm         = upload_f32_from_bf16(H_L.k_norm, HD);
            G_L.attn_conv_base = upload_f32_from_bf16(H_L.attn_conv_base, 2 * T * H);
            G_L.mlp_conv_base  = upload_f32_from_bf16(H_L.mlp_conv_base, 2 * T * H);
            G_L.attn_conv_proj = upload_bf16(H_L.attn_conv_proj, NC * H);
            G_L.mlp_conv_proj  = upload_bf16(H_L.mlp_conv_proj, NC * H);
            G_L.q_proj         = upload_df_linear(H_L.q_proj,    int(Q),  int(H), "dflash.q");
            G_L.k_proj         = upload_df_linear(H_L.k_proj,    int(KV), int(H), "dflash.k");
            G_L.v_proj         = upload_df_linear(H_L.v_proj,    int(KV), int(H), "dflash.v");
            G_L.o_proj         = upload_df_linear(H_L.o_proj,    int(H),  int(Q), "dflash.o");
            G_L.gate_proj      = upload_df_linear(H_L.gate_proj, int(I),  int(H), "dflash.gate");
            G_L.up_proj        = upload_df_linear(H_L.up_proj,   int(I),  int(H), "dflash.up");
            G_L.down_proj      = upload_df_linear(H_L.down_proj, int(H),  int(I), "dflash.down");
        }

        int n_slots_alloc = has_slot1 ? 2 : 1;
        for (int sid = 0; sid < n_slots_alloc; ++sid) {
            d_df_k_cache[sid].resize(cfg.num_hidden_layers);
            d_df_v_cache[sid].resize(cfg.num_hidden_layers);
            d_df_cache_k[sid].resize(cfg.num_hidden_layers);
            d_df_cache_v[sid].resize(cfg.num_hidden_layers);
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                HIP_CHECK(hipMalloc(&d_df_k_cache[sid][l], SWA * KV * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_df_v_cache[sid][l], SWA * KV * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_df_cache_k[sid][l], SWA * KV * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_df_cache_v[sid][l], SWA * KV * sizeof(uint16_t)));
            }
            dflash_kv_pos[sid] = 0;
            cached_dflash_kv_pos[sid] = 0;
        }

        d_dflash_aux  = alloc_f_df(size_t(max_batch) * CF);
        HIP_CHECK(hipMalloc(&d_df_x_bf16, size_t(512) * CF * sizeof(uint16_t)));
        d_df_ctx_proj = alloc_f_df(size_t(512) * H);
        d_df_ctx_h    = alloc_f_df(size_t(512) * H);
        d_df_ctx_k    = alloc_f_df(size_t(512) * KV);
        d_df_ctx_v    = alloc_f_df(size_t(512) * KV);
        d_df_res      = alloc_f_df(size_t(MAX_VERIFY) * H);
        d_df_h        = alloc_f_df(size_t(MAX_VERIFY) * H);
        d_df_hconv    = alloc_f_df(size_t(MAX_VERIFY) * H);
        d_df_coeff    = alloc_f_df(size_t(MAX_VERIFY) * NC);
        d_df_q        = alloc_f_df(size_t(MAX_VERIFY) * Q);
        d_df_k        = alloc_f_df(size_t(MAX_VERIFY) * KV);
        d_df_v        = alloc_f_df(size_t(MAX_VERIFY) * KV);
        d_df_attn     = alloc_f_df(size_t(MAX_VERIFY) * Q);
        d_df_o        = alloc_f_df(size_t(MAX_VERIFY) * H);
        d_df_gate     = alloc_f_df(size_t(MAX_VERIFY) * I);
        d_df_up       = alloc_f_df(size_t(MAX_VERIFY) * I);
        d_df_mid      = alloc_f_df(size_t(MAX_VERIFY) * I);
        d_df_proj_h   = alloc_f_df(size_t(MAX_VERIFY) * R);
        HIP_CHECK(hipHostMalloc(&h_df_proj_h, size_t(MAX_VERIFY) * R * sizeof(float)));

        dflash_enabled = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const char* qname = (dflash_quant_mode == 0) ? "bf16" : ((dflash_quant_mode == 1) ? "q8" : "q4");
        fprintf(stderr,
                "[helios-dflash] Loaded %s (layers=%d, block=%d, swa=%d, taps=%d, quant=%s, sel=r%d/k%d, caps=[",
                dir.c_str(), cfg.num_hidden_layers, cfg.block_size, cfg.sliding_window,
                cfg.conv_kernel_size, qname, cfg.selector_rank, cfg.selector_top_k);
        for (size_t i = 0; i < cap_ids.size(); ++i) fprintf(stderr, "%s%d", i ? "," : "", cap_ids[i]);
        fprintf(stderr, "]) in %.1f ms\n", ms);
    }

    void dflash_linear_bf16(const uint16_t* W_bf16, const float* X, float* Y, int N, int K, int T) {
        if (T <= MAX_VERIFY) {
            const uint8_t* Wp = reinterpret_cast<const uint8_t*>(W_bf16);
            size_t rb = size_t(K) * sizeof(uint16_t);
            auto launch = [&](auto mt_tag) {
                constexpr int MT = decltype(mt_tag)::value;
                if (N <= 512) {
                    k_gemv_ksplit_mt<MT><<<N, 256, 0, stream>>>(Wp, GGML_BF16, rb, X, nullptr, Y, K, N, T, 1.0f);
                } else {
                    k_gemv_quant_mt<MT><<<(N + 3) / 4, 128, 0, stream>>>(Wp, GGML_BF16, rb, X, nullptr, Y, K, N, T, 1.0f);
                }
            };
            if (T == 1)      launch(std::integral_constant<int, 1>{});
            else if (T == 2) launch(std::integral_constant<int, 2>{});
            else if (T == 3) launch(std::integral_constant<int, 3>{});
            else if (T == 4) launch(std::integral_constant<int, 4>{});
            else if (T == 5) launch(std::integral_constant<int, 5>{});
            else             launch(std::integral_constant<int, MAX_VERIFY>{});
        } else {
            // Chunk T in <= 512 slices using native BF16 rocBLAS GEMM -> FP32 output (zero FP16 overflow!)
            float alpha = 1.0f, beta = 0.0f;
            for (int t0 = 0; t0 < T; t0 += 512) {
                int nt = std::min(512, T - t0);
                size_t nx = size_t(nt) * size_t(K);
                k_f32_to_bf16<<<(nx + 255) / 256, 256, 0, stream>>>(X + size_t(t0) * K, d_df_x_bf16, nx);
                ROCBLAS_CHECK(rocblas_gemm_ex(
                    blas, rocblas_operation_transpose, rocblas_operation_none,
                    N, nt, K, &alpha,
                    W_bf16,      rocblas_datatype_bf16_r, K,
                    d_df_x_bf16, rocblas_datatype_bf16_r, K,
                    &beta,
                    Y + size_t(t0) * N, rocblas_datatype_f32_r, N,
                    Y + size_t(t0) * N, rocblas_datatype_f32_r, N,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            }
        }
    }

    void dflash_linear(const WeightRef& W, const float* X, float* Y, int T) {
        if (W.type == GGML_BF16) {
            dflash_linear_bf16(reinterpret_cast<const uint16_t*>(W.ptr), X, Y, int(W.N), int(W.K), T);
        } else {
            linear(W, X, Y, T, 1.0f);
        }
    }

    void dflash_append_ctx_kv(int pos0, int N, int sid = 0, int aux_row_off = 0) {
        if (!dflash_enabled || N <= 0) return;
        const auto& cfg = dflash_ckpt.cfg;
        const int H   = cfg.hidden_size;
        const int CF  = cfg.num_context_features() * H;
        const int SWA = cfg.sliding_window;

        // Only the last SWA tokens of [pos0 .. pos0+N-1] survive in the sliding-window ring buffer.
        int skip = std::max(0, N - SWA);
        int eff_pos0 = pos0 + skip;
        int eff_N    = N - skip;
        int eff_off  = aux_row_off + skip;

        // Chunk <= 256 so d_x_fp16 (8192*B) & W4A8 q8_tile (<=32MB) always have generous headroom even at K=10240.
        for (int off = 0; off < eff_N; off += 256) {
            int nt = std::min(256, eff_N - off);
            const float* aux_ptr = d_dflash_aux + size_t(eff_off + off) * CF;
            invalidate_q8();
            dflash_linear(d_df_fc_w, aux_ptr, d_df_ctx_proj, nt);
            k_dflash_rmsnorm_f32<<<nt, 256, 0, stream>>>(d_df_ctx_proj, d_df_hidden_norm, d_df_ctx_h, nt, H, cfg.rms_norm_eps);
            invalidate_q8();
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                const auto& L = dflash_layers[l];
                dflash_linear(L.k_proj, d_df_ctx_h, d_df_ctx_k, nt);
                dflash_linear(L.v_proj, d_df_ctx_h, d_df_ctx_v, nt);
                k_dflash_ctx_kv_store<<<dim3(cfg.num_key_value_heads, nt), cfg.head_dim / 2, 0, stream>>>(
                    d_df_ctx_k, d_df_ctx_v, L.k_norm,
                    d_df_k_cache[sid][l], d_df_v_cache[sid][l],
                    eff_pos0 + off, nt, cfg.num_key_value_heads, cfg.head_dim, SWA,
                    cfg.rms_norm_eps, double(cfg.rope_theta));
            }
        }
        if (pos0 == dflash_kv_pos[sid]) {
            dflash_kv_pos[sid] = pos0 + N;
        }
        invalidate_q8();
    }

    void enqueue_dflash_draft_body(int sid) {
        const auto& cfg = dflash_ckpt.cfg;
        const int B    = cfg.block_size;
        const int n_pr = B - 1;
        const int H    = cfg.hidden_size;
        const int I    = cfg.intermediate_size;
        const int n_qh = cfg.num_attention_heads;
        const int n_kv = cfg.num_key_value_heads;
        const int hd   = cfg.head_dim;
        const int taps = cfg.conv_kernel_size;
        const int G    = cfg.conv_num_groups();
        const int NC   = 2 * taps * G;
        const int R    = cfg.selector_rank;
        const int SWA  = cfg.sliding_window;

        k_dflash_rmsnorm_f32<<<B, 256, 0, stream>>>(d_df_res, dflash_layers[0].input_ln, d_df_h, B, H, cfg.rms_norm_eps);

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& L = dflash_layers[l];
            // Attention sublayer (conv_proj stays exact BF16; q/k/v/o use repacked WeightRef!)
            dflash_linear_bf16(L.attn_conv_proj, d_df_h, d_df_coeff, NC, H, B);
            k_dflash_conv_prepare<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                d_df_coeff, d_df_h, L.attn_conv_base, d_df_hconv, B, H, taps, G);
            invalidate_q8();
            dflash_linear(L.q_proj, d_df_hconv, d_df_q, B);
            dflash_linear(L.k_proj, d_df_hconv, d_df_k, B);
            dflash_linear(L.v_proj, d_df_hconv, d_df_v, B);
            k_dflash_block_qk_norm_rope<<<dim3(n_qh + n_kv, B), hd / 2, 0, stream>>>(
                d_df_q, d_df_k, L.q_norm, L.k_norm, d_df_cpos, B, n_qh, n_kv, hd, cfg.rms_norm_eps, double(cfg.rope_theta));
            k_dflash_attn_causal_swa<<<dim3(n_qh, B), 128, 0, stream>>>(
                d_df_q, d_df_k_cache[sid][l], d_df_v_cache[sid][l], d_df_k, d_df_v, d_df_attn,
                d_df_cpos, B, n_qh, n_kv, SWA);
            invalidate_q8();
            dflash_linear(L.o_proj, d_df_attn, d_df_o, B);
            k_dflash_conv_finish_add_rmsnorm<<<B, 256, 0, stream>>>(
                d_df_o, d_df_coeff, L.attn_conv_base + size_t(taps) * H,
                d_df_res, L.post_attn_ln, d_df_h, d_df_res, B, H, taps, G, cfg.rms_norm_eps);

            // MLP sublayer
            dflash_linear_bf16(L.mlp_conv_proj, d_df_h, d_df_coeff, NC, H, B);
            k_dflash_conv_prepare<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                d_df_coeff, d_df_h, L.mlp_conv_base, d_df_hconv, B, H, taps, G);
            invalidate_q8();
            dflash_linear(L.gate_proj, d_df_hconv, d_df_gate, B);
            dflash_linear(L.up_proj,   d_df_hconv, d_df_up,   B);
            k_dflash_swiglu<<<(B * I + 255) / 256, 256, 0, stream>>>(d_df_gate, d_df_up, d_df_mid, B * I);
            invalidate_q8();
            dflash_linear(L.down_proj, d_df_mid, d_df_o, B);
            const float* next_nw = (l + 1 < cfg.num_hidden_layers) ? dflash_layers[l + 1].input_ln : d_df_final_norm;
            k_dflash_conv_finish_add_rmsnorm<<<B, 256, 0, stream>>>(
                d_df_o, d_df_coeff, L.mlp_conv_base + size_t(taps) * H,
                d_df_res, next_nw, d_df_h, d_df_res, B, H, taps, G, cfg.rms_norm_eps);
        }

        // Target LM head + top-32 + selector hidden_projection on slots 1..B-1
        const float* pred_h = d_df_h + H;
        invalidate_q8();
        linear(lm_head, pred_h, d_logits, n_pr, 1.0f);
        k_topk32_stage1<<<dim3(32, n_pr), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
        k_topk32_stage2<<<n_pr, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        dflash_linear_bf16(d_df_sel_proj, pred_h, d_df_proj_h, R, H, n_pr);
        invalidate_q8();
    }

    int dflash_draft_block(
        int32_t anchor_tok, int max_draft, float temperature, std::mt19937_64& rng, int sid,
        int32_t* draft_out, float q_probs_out[][32], int32_t q_ids_out[][32], int q_K_out[])
    {
        const auto& cfg = dflash_ckpt.cfg;
        const int B    = cfg.block_size;
        const int n_pr = B - 1;
        const int H    = cfg.hidden_size;
        const int R    = cfg.selector_rank;
        const int cpos = (sid == 0) ? cur_pos : s1_cur_pos;

        int32_t block_ids[MAX_VERIFY];
        block_ids[0] = anchor_tok;
        for (int i = 1; i < B; ++i) block_ids[i] = cfg.mask_token_id;

        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(block_ids, B, 0);
        HIP_CHECK(hipMemcpyAsync(d_df_res, h_tok_emb, size_t(B) * H * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;
        HIP_CHECK(hipMemcpyAsync(d_df_cpos, &cpos, sizeof(int32_t), hipMemcpyHostToDevice, stream));

        hipGraphExec_t& gx = dflash_draft_graph[sid];
        if (!gx) {
            HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            enqueue_dflash_draft_body(sid);
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamEndCapture(stream, &g));
            HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
        }
        HIP_CHECK(hipGraphLaunch(gx, stream));
        invalidate_q8();

        HIP_CHECK(hipMemcpyAsync(h_topk_val,  d_topk_val,  size_t(n_pr) * 32 * sizeof(float),   hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk_idx,  d_topk_idx,  size_t(n_pr) * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_df_proj_h, d_df_proj_h, size_t(n_pr) * R  * sizeof(float),   hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        int32_t full_draft[MAX_VERIFY];
        float confs[MAX_VERIFY] = {};
        dflash_ckpt.select_candidates_cpu(
            anchor_tok, n_pr, h_topk_idx, h_topk_val, 32, h_df_proj_h,
            temperature, rng, full_draft, q_probs_out, q_ids_out, q_K_out, confs);

        int n_ret = std::min(max_draft, n_pr);
        if (dflash_conf_thresh > 0.0f && n_ret > 1) {
            // Exact cumulative-probability optimal stopping: only pay marginal target MoE verify cost
            // for slot e when E[reach slot e] = prod_{i=0..e} conf[i] >= dflash_conf_thresh!
            float cum_p = 1.0f;
            int cut = 1; // always verify at least 1 draft when n_ret >= 1
            for (int e = 0; e < n_ret; ++e) {
                cum_p *= confs[e];
                if (e == 0) { cut = 1; continue; }
                if (cum_p >= dflash_conf_thresh) cut = e + 1;
                else break;
            }
            n_ret = cut;
        }
        for (int i = 0; i < n_ret; ++i) draft_out[i] = full_draft[i];
        return n_ret;
    }

    // Fast attention-K/V-only catch-up for blk.40 from device pointers (zero host copy!)
    void mtp_kv_catchup_from_dev(const float* d_emb, const float* d_h_prev, int slot, int sid = 0, const int32_t* d_slot_ptr = nullptr) {
        const auto& L = layers[n_layer];
        k_rmsnorm_1d<<<1, 256, 0, stream>>>(d_emb, L.nextn_enorm, d_mtp_enorm, n_embd, eps);
        k_grouped_rmsnorm_q8<<<dim3(hc, 1), 256, 0, stream>>>(d_h_prev, L.nextn_hnorm, d_mtp_hnorm, nullptr, nullptr, n_embd, hc, eps);
        k_mtp_concat<<<dim3(n_embd / 256, hc, 1), 256, 0, stream>>>(d_mtp_enorm, d_mtp_hnorm, d_mtp_ehcat, n_embd, hc, 1);
        invalidate_q8();
        linear(L.nextn_eh_proj, d_mtp_ehcat, d_mtp_res, 4, 1.0f);
        hc_mix(d_mtp_res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, 1);
        linear(L.wk, d_cur, d_k, 1);
        linear(L.wv, d_cur, d_v, 1);
        qsa_store_kv(n_layer, sid, d_q_full, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                     d_q, d_attn_gate, d_slot_ptr, d_slot_ptr ? 0 : slot, 1);
    }

    // HIP-Graphed zero-copy blk.40 KV catch-up directly from d_tok_emb[tok_idx] & d_res_hc[tok_idx - 1] (or d_mtp_h if use_h0)!
    void mtp_kv_catchup_graphed(int tok_idx, int slot, int sid = 0, bool use_h0 = false) {
        int32_t* d_sl = (sid == 0) ? d_mtp_slot : d_mtp_slot1;
        HIP_CHECK(hipMemcpyAsync(d_sl, &slot, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        hipGraphExec_t& gx = use_h0 ? catchup_h0_graphs[sid] : catchup_graphs[sid][tok_idx];
        if (!gx) {
            last_step_captured_graph = true;
            const float* hp = use_h0 ? ((sid == 0) ? d_mtp_h : s1_mtp_h) : (d_res_hc + size_t(tok_idx - 1) * hc_dim);
            HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            mtp_kv_catchup_from_dev(
                d_tok_emb + size_t(tok_idx) * n_embd, hp, 0, sid, d_sl);
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamEndCapture(stream, &g));
            HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
        }
        HIP_CHECK(hipGraphLaunch(gx, stream));
        invalidate_q8();
    }

    // Batched attention-K/V-only catch-up for blk.40 during prompt prefill (skips Q/attn/wo/MoE/lm_head!)
    // Uses existing scratch buffers (d_cur, d_xn, d_qkvz, d_q_full, d_k, d_v); never modifies d_res_hc or d_tok_emb!
    void mtp_kv_catchup_batch(const float* d_emb_start, const float* d_h_start, int N_pairs, int slot0, int sid = 0) {
        const auto& L = layers[n_layer];
        for (int p0 = 0; p0 < N_pairs; p0 += 512) {
            int M = std::min(512, N_pairs - p0);
            k_rmsnorm_1d<<<M, 256, 0, stream>>>(d_emb_start + size_t(p0) * n_embd, L.nextn_enorm, d_cur, n_embd, eps);
            k_grouped_rmsnorm_q8<<<dim3(hc, M), 256, 0, stream>>>(d_h_start + size_t(p0) * hc_dim, L.nextn_hnorm, d_xn, nullptr, nullptr, n_embd, hc, eps);
            k_mtp_concat<<<dim3(n_embd / 256, hc, M), 256, 0, stream>>>(d_cur, d_xn, d_qkvz, n_embd, hc, M);
            invalidate_q8();
            linear(L.nextn_eh_proj, d_qkvz, d_q_full, 4 * M, 1.0f);
            hc_mix(d_q_full, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, M);
            linear(L.wk, d_cur, d_k, M);
            linear(L.wv, d_cur, d_v, M);
            qsa_store_kv(n_layer, sid, d_q_full, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                         d_q, d_attn_gate, nullptr, slot0 + p0, M);
        }
        invalidate_q8();
    }

    // Fast attention-K/V-only catch-up for blk.40 (no Q/attn/wo/MoE/lm_head!) so blk.40 KV has zero holes!
    void mtp_kv_catchup_one(int32_t tok_in, const float* d_h_prev, int slot, int sid = 0) {
        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(&tok_in, 1, 0);
        HIP_CHECK(hipMemcpyAsync(d_tok_emb, h_tok_emb, size_t(n_embd) * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;
        mtp_kv_catchup_from_dev(d_tok_emb, d_h_prev, slot, sid);
    }

    // Batched 2-Slot MTP Draft (runs blk.40 + LM head ONCE at T=2 for BOTH slots simultaneously!)
    // Produces top-32 logits for slot 0 in d_logits[0] and slot 1 in d_logits[1]!
    void mtp_draft_2slot_logits(int32_t tok0, int32_t tok1) {
        const auto& L = layers[n_layer];
        int32_t toks[2] = {tok0, tok1};
        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(toks, 2, 0);
        HIP_CHECK(hipMemcpyAsync(d_tok_emb, h_tok_emb, size_t(2) * n_embd * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;

        int sl0 = mtp_kv_len++, sl1 = s1_mtp_kv_len++;
        HIP_CHECK(hipMemcpyAsync(d_mtp_slot,  &sl0, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_mtp_slot1, &sl1, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!mtp_2slot_graph) {
            last_step_captured_graph = true;
            HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            invalidate_q8();
            k_rmsnorm_1d<<<2, 256, 0, stream>>>(d_tok_emb, L.nextn_enorm, d_mtp_enorm, n_embd, eps);
            k_grouped_rmsnorm_q8<<<dim3(hc, 1), 256, 0, stream>>>(d_mtp_h,  L.nextn_hnorm, d_mtp_hnorm,          nullptr, nullptr, n_embd, hc, eps);
            k_grouped_rmsnorm_q8<<<dim3(hc, 1), 256, 0, stream>>>(s1_mtp_h, L.nextn_hnorm, d_mtp_hnorm + hc_dim, nullptr, nullptr, n_embd, hc, eps);
            k_mtp_concat<<<dim3(n_embd / 256, hc, 2), 256, 0, stream>>>(d_mtp_enorm, d_mtp_hnorm, d_mtp_ehcat, n_embd, hc, 2);
            linear(L.nextn_eh_proj, d_mtp_ehcat,                  d_mtp_res,          4, 1.0f);
            linear(L.nextn_eh_proj, d_mtp_ehcat + hc * 2 * n_embd, d_mtp_res + hc_dim, 4, 1.0f);

            hc_mix(d_mtp_res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, 2);
            linear(L.wq, d_cur, d_q_full, 2);
            linear(L.wk, d_cur, d_k, 2);
            linear(L.wv, d_cur, d_v, 2);
            qsa_store_kv(n_layer, 0, d_q_full, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                         d_q, d_attn_gate, d_mtp_slot, 0, 1);
            qsa_attend_gqa8_split<16>(n_layer, 0, d_q, nullptr, d_mtp_slot, 0, false, 1);
            k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, 1), 256, 0, stream>>>(
                d_qsa_part_o, d_qsa_part_ml, d_attn_gate, d_attn_out, nullptr, qsa_n_qh);
            qsa_store_kv(n_layer, 1, d_q_full + qsa_qfull_dim, d_k + qsa_n_kv * 256, d_v + qsa_n_kv * 256, L.attn_q_norm, L.attn_k_norm,
                         d_q + qsa_q_dim, d_attn_gate + qsa_q_dim, d_mtp_slot1, 0, 1);
            qsa_attend_gqa8_split<16>(n_layer, 1, d_q + qsa_q_dim, nullptr, d_mtp_slot1, 0, false, 1);
            k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, 1), 256, 0, stream>>>(
                d_qsa_part_o, d_qsa_part_ml, d_attn_gate + qsa_q_dim, d_attn_out + qsa_q_dim, nullptr, qsa_n_qh);
            invalidate_q8();
            linear(L.wo, d_attn_out, d_block_out, 2);

            hc_combine_and_mix(d_mtp_res, d_block_out, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, true, 2);
            linear(L.ffn_gate_inp, d_cur, d_rtr_logits, 2);
            launch_moe_top_softmax<float>(d_rtr_logits, d_cur, L.ffn_gate_inp_shexp, 2);
            auto dummy_tp = std::chrono::steady_clock::now();
            run_moe_decode(L, 2, dummy_tp);
            k_hc_combine_from_loinj<<<dim3(n_embd / 32, 2), 32, 0, stream>>>(d_mtp_res, d_block_out, d_lo_inj, n_embd, hc, hc_lr, 2);

            k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_mtp_res,          d_mtp_h,  hc_dim);
            k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_mtp_res + hc_dim, s1_mtp_h, hc_dim);
            hc_mix(d_mtp_res, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up, d_cur, false, 2);
            linear(lm_head_draft, d_cur, d_logits, 2, 1.0f);
            k_topk32_stage1<<<dim3(32, 2), 256, 0, stream>>>(d_logits, draft_n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<2, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamEndCapture(stream, &g));
            HIP_CHECK(hipGraphInstantiate(&mtp_2slot_graph, g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
        }
        HIP_CHECK(hipGraphLaunch(mtp_2slot_graph, stream));
        last_topk_graphed = true;
    }

    // GPU-Chained 2-step 2-slot MTP Draft: runs BOTH slots x 2 steps in ONE captured graph & ONE sync!
    void mtp_draft_2slot_chain2(
        int32_t tok0, int32_t tok1,
        float temp0, int top_k0, float top_p0, float min_p0, std::mt19937_64& rng0,
        float temp1, int top_k1, float top_p1, float min_p1, std::mt19937_64& rng1,
        int32_t out_tok0[2], int32_t out_tok1[2],
        float qp0[2][32], int32_t qi0[2][32], int qk0[2], float conf0[2],
        float qp1[2][32], int32_t qi1[2][32], int qk1[2], float conf1[2])
    {
        const auto& L = layers[n_layer];
        int32_t toks[2] = {tok0, tok1};
        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(toks, 2, 0);
        HIP_CHECK(hipMemcpyAsync(d_tok_emb, h_tok_emb, size_t(2) * n_embd * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;

        int32_t sl0[2] = {mtp_kv_len, mtp_kv_len + 1};
        int32_t sl1[2] = {s1_mtp_kv_len, s1_mtp_kv_len + 1};
        mtp_kv_len += 2;
        s1_mtp_kv_len += 2;
        HIP_CHECK(hipMemcpyAsync(d_mtp_slots,  sl0, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_mtp_slots1, sl1, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        std::uniform_real_distribution<float> udist(0.0f, 1.0f);
        MtpChainParams params[2] = {};
        params[0].temp = temp0; params[0].top_p = top_p0; params[0].min_p = min_p0; params[0].top_k = top_k0;
        params[1].temp = temp1; params[1].top_p = top_p1; params[1].min_p = min_p1; params[1].top_k = top_k1;
        for (int s = 0; s < 2; ++s) {
            params[0].u[s] = (temp0 > 0.0f) ? udist(rng0) : 0.0f;
            params[1].u[s] = (temp1 > 0.0f) ? udist(rng1) : 0.0f;
        }
        HIP_CHECK(hipMemcpyAsync(d_mtp_params, params, 2 * sizeof(MtpChainParams), hipMemcpyHostToDevice, stream));

        if (!mtp_2slot_chain2_graph) {
            last_step_captured_graph = true;
            HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            for (int step = 0; step < 2; ++step) {
                const int32_t* p_sl0 = d_mtp_slots  + step;
                const int32_t* p_sl1 = d_mtp_slots1 + step;
                float*   tv_dst = d_topk_val + size_t(step * 2) * 32;
                int32_t* ti_dst = d_topk_idx + size_t(step * 2) * 32;
                invalidate_q8();
                k_rmsnorm_1d<<<2, 256, 0, stream>>>(d_tok_emb, L.nextn_enorm, d_mtp_enorm, n_embd, eps);
                k_grouped_rmsnorm_q8<<<dim3(hc, 1), 256, 0, stream>>>(d_mtp_h,  L.nextn_hnorm, d_mtp_hnorm,          nullptr, nullptr, n_embd, hc, eps);
                k_grouped_rmsnorm_q8<<<dim3(hc, 1), 256, 0, stream>>>(s1_mtp_h, L.nextn_hnorm, d_mtp_hnorm + hc_dim, nullptr, nullptr, n_embd, hc, eps);
                k_mtp_concat<<<dim3(n_embd / 256, hc, 2), 256, 0, stream>>>(d_mtp_enorm, d_mtp_hnorm, d_mtp_ehcat, n_embd, hc, 2);
                linear(L.nextn_eh_proj, d_mtp_ehcat,                  d_mtp_res,          4, 1.0f);
                linear(L.nextn_eh_proj, d_mtp_ehcat + hc * 2 * n_embd, d_mtp_res + hc_dim, 4, 1.0f);

                hc_mix(d_mtp_res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, 2);
                linear(L.wq, d_cur, d_q_full, 2);
                linear(L.wk, d_cur, d_k, 2);
                linear(L.wv, d_cur, d_v, 2);
                qsa_store_kv(n_layer, 0, d_q_full, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                             d_q, d_attn_gate, p_sl0, 0, 1);
                qsa_attend_gqa8_split<16>(n_layer, 0, d_q, nullptr, p_sl0, 0, false, 1);
                k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, 1), 256, 0, stream>>>(
                    d_qsa_part_o, d_qsa_part_ml, d_attn_gate, d_attn_out, nullptr, qsa_n_qh);
                qsa_store_kv(n_layer, 1, d_q_full + qsa_qfull_dim, d_k + qsa_n_kv * 256, d_v + qsa_n_kv * 256, L.attn_q_norm, L.attn_k_norm,
                             d_q + qsa_q_dim, d_attn_gate + qsa_q_dim, p_sl1, 0, 1);
                qsa_attend_gqa8_split<16>(n_layer, 1, d_q + qsa_q_dim, nullptr, p_sl1, 0, false, 1);
                k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, 1), 256, 0, stream>>>(
                    d_qsa_part_o, d_qsa_part_ml, d_attn_gate + qsa_q_dim, d_attn_out + qsa_q_dim, nullptr, qsa_n_qh);
                invalidate_q8();
                linear(L.wo, d_attn_out, d_block_out, 2);

                hc_combine_and_mix(d_mtp_res, d_block_out, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, true, 2);
                linear(L.ffn_gate_inp, d_cur, d_rtr_logits, 2);
                launch_moe_top_softmax<float>(d_rtr_logits, d_cur, L.ffn_gate_inp_shexp, 2);
                auto dummy_tp = std::chrono::steady_clock::now();
                run_moe_decode(L, 2, dummy_tp);
                k_hc_combine_from_loinj<<<dim3(n_embd / 32, 2), 32, 0, stream>>>(d_mtp_res, d_block_out, d_lo_inj, n_embd, hc, hc_lr, 2);

                k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_mtp_res,          d_mtp_h,  hc_dim);
                k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_mtp_res + hc_dim, s1_mtp_h, hc_dim);
                hc_mix(d_mtp_res, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up, d_cur, false, 2);
                linear(lm_head_draft, d_cur, d_logits, 2, 1.0f);
                k_topk32_stage1<<<dim3(32, 2), 256, 0, stream>>>(d_logits, draft_n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
                k_topk32_stage2<<<2, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, tv_dst, ti_dst);
                k_mtp_pick_and_embed<<<2, 256, 0, stream>>>(
                    tv_dst, ti_dst, d_mtp_params, step,
                    d_mtp_picked + step * 2,
                    d_draft_tok_emb, tok_embd_tv.type, draft_tok_rb,
                    (step == 0) ? d_tok_emb : nullptr, n_embd);
            }
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamEndCapture(stream, &g));
            HIP_CHECK(hipGraphInstantiate(&mtp_2slot_chain2_graph, g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
        }
        HIP_CHECK(hipGraphLaunch(mtp_2slot_chain2_graph, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk_val,   d_topk_val,   4 * 32 * sizeof(float),   hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk_idx,   d_topk_idx,   4 * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_mtp_picked, d_mtp_picked, 4 * sizeof(int32_t),      hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        last_topk_graphed = false;

        for (int d = 0; d < 2; ++d) {
            const float*   v0 = h_topk_val + (d * 2 + 0) * 32;
            const int32_t* i0 = h_topk_idx + (d * 2 + 0) * 32;
            const float*   v1 = h_topk_val + (d * 2 + 1) * 32;
            const int32_t* i1 = h_topk_idx + (d * 2 + 1) * 32;
            for (int k = 0; k < 32; ++k) qi0[d][k] = h_draft_to_full[i0[k]];
            for (int k = 0; k < 32; ++k) qi1[d][k] = h_draft_to_full[i1[k]];
            out_tok0[d] = h_draft_to_full[h_mtp_picked[d * 2 + 0]];
            out_tok1[d] = h_draft_to_full[h_mtp_picked[d * 2 + 1]];
            if (temp0 <= 0.0f) {
                float cp[32]; build_probs_top32(v0, qi0[d], 0.7f, 32, 1.0f, cp);
                conf0[d] = cp[0]; qi0[d][0] = out_tok0[d]; qp0[d][0] = 1.0f; qk0[d] = 1;
            } else {
                qk0[d] = build_probs_top32(v0, qi0[d], temp0, top_k0, top_p0, qp0[d], min_p0);
                float c = 0.0f; for (int j = 0; j < qk0[d]; ++j) if (qi0[d][j] == out_tok0[d]) { c = qp0[d][j]; break; }
                conf0[d] = c;
            }
            if (temp1 <= 0.0f) {
                float cp[32]; build_probs_top32(v1, qi1[d], 0.7f, 32, 1.0f, cp);
                conf1[d] = cp[0]; qi1[d][0] = out_tok1[d]; qp1[d][0] = 1.0f; qk1[d] = 1;
            } else {
                qk1[d] = build_probs_top32(v1, qi1[d], temp1, top_k1, top_p1, qp1[d], min_p1);
                float c = 0.0f; for (int j = 0; j < qk1[d]; ++j) if (qi1[d][j] == out_tok1[d]) { c = qp1[d][j]; break; }
                conf1[d] = c;
            }
        }
    }

    // Run 1 step of built-in MTP head (blk.40): given (tok_in, d_mtp_h), predicts next token and updates d_mtp_h!
    int32_t mtp_draft_one(int32_t tok_in, int /*pos*/) {
        mtp_draft_logits_slot(tok_in, 0);
        int32_t pred = 0;
        HIP_CHECK(hipMemcpyAsync(&pred, d_topk_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        last_topk_graphed = false;
        return h_draft_to_full[pred];
    }

    // Prompt-lookup 4-gram drafter (zero GPU cost! supports both slot 0 and slot 1!)
    int prompt_lookup_draft(int32_t last_tok, int32_t* drafts, int max_d, int sid = 0) const {
        const auto& hist = (sid == 0) ? token_history : s1_token_history;
        int n = int(hist.size());
        if (n < 6 || max_d <= 0) return 0;
        int32_t a = hist[n - 3], b = hist[n - 2], c = hist[n - 1], d = last_tok;
        for (int i = n - 5; i >= 0; --i) {
            if (hist[i] == a && hist[i + 1] == b && hist[i + 2] == c && hist[i + 3] == d) {
                int k = 0;
                while (k < max_d && (i + 4 + k) < n) {
                    drafts[k] = hist[i + 4 + k];
                    k++;
                }
                if (k > 0) return k;
            }
        }
        return 0;
    }

    // MTP-confirmed 4-gram (or 3-gram) suffix extension: matches (hist[-2], hist[-1], cur_tok, next_tok) or 3-gram -> continuation tokens!
    int prompt_lookup_after_pair(int32_t cur_tok, int32_t next_tok, int32_t* drafts, int max_d, int sid = 0, bool allow_3gram = false) const {
        const auto& hist = (sid == 0) ? token_history : s1_token_history;
        int n = int(hist.size());
        if (n < 6 || max_d <= 0) return 0;
        int32_t a = hist[n - 2], b = hist[n - 1], c = cur_tok, d = next_tok;
        for (int i = n - 5; i >= 0; --i) {
            if (hist[i] == a && hist[i + 1] == b && hist[i + 2] == c && hist[i + 3] == d) {
                int k = 0;
                while (k < max_d && (i + 4 + k) < n) {
                    drafts[k] = hist[i + 4 + k];
                    k++;
                }
                if (k > 0) return k;
            }
        }
        if (allow_3gram) {
            int max_3 = std::min(3, max_d);
            for (int i = n - 4; i >= 0; --i) {
                if (hist[i] == b && hist[i + 1] == c && hist[i + 2] == d) {
                    int k = 0;
                    while (k < max_3 && (i + 3 + k) < n) {
                        drafts[k] = hist[i + 3 + k];
                        k++;
                    }
                    if (k > 0) return k;
                }
            }
        }
        return 0;
    }

    int32_t sample_greedy(int vn = -1) {
        int32_t tok = 0;
        if (last_topk_graphed) {
            last_topk_graphed = false;
            HIP_CHECK(hipMemcpyAsync(&tok, d_topk_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            return tok;
        }
        k_argmax_batch<<<1, 256, 0, stream>>>(d_logits, (vn > 0) ? vn : n_vocab, d_argmax_i);
        HIP_CHECK(hipMemcpyAsync(&tok, d_argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return tok;
    }

    // Speculative decode loop (MTP depth-2 + Prompt-Lookup dual drafting, bit-identical to greedy!)
    struct SpecStats {
        int tokens_generated = 0;
        int verify_steps = 0;
        int total_drafted = 0;
        int total_accepted = 0;
        int lookup_drafted = 0;
        int lookup_accepted = 0;
        double seconds = 0.0;
    };

    SpecStats generate_speculative(int32_t first_tok, int n_tokens, int mtp_depth, bool use_lookup, std::vector<int32_t>& out_toks) {
        SpecStats st{};
        out_toks.clear();
        out_toks.push_back(first_tok);
        int32_t cur_tok = first_tok;
        auto t0 = std::chrono::steady_clock::now();

        while (int(out_toks.size()) < n_tokens) {
            int32_t batch[MAX_VERIFY];
            batch[0] = cur_tok;
            int n_draft = 0;
            bool from_lookup = false;

            int saved_mtp_len = mtp_kv_len;
            if (use_lookup) {
                n_draft = prompt_lookup_draft(cur_tok, batch + 1, std::min(4, n_tokens - int(out_toks.size()) - 1));
                if (n_draft > 0) from_lookup = true;
            }
            if (n_draft == 0 && mtp_depth > 0 && has_mtp) {
                int d_lim = std::min(mtp_depth, n_tokens - int(out_toks.size()) - 1);
                if (d_lim >= 2 && d_lim <= 4 && d_draft_tok_emb) {
                    static std::mt19937_64 dummy_rng(0);
                    float dummy_qp[4][32]; int32_t dummy_qi[4][32]; int dummy_qk[4]; float dummy_cf[4];
                    mtp_draft_chain_slot(cur_tok, d_lim, 0.0f, 0, 1.0f, 0.0f, dummy_rng, 0,
                                         batch + 1, dummy_qp, dummy_qi, dummy_qk, dummy_cf);
                    n_draft = d_lim;
                } else {
                    int32_t dt = cur_tok;
                    for (int d = 0; d < d_lim; ++d) {
                        dt = mtp_draft_one(dt, cur_pos + d);
                        batch[1 + d] = dt;
                        n_draft++;
                    }
                }
            }

            int pos0 = cur_pos;
            int T = 1 + n_draft;
            forward_chunk(batch, T, true, true);
            k_argmax_batch<<<T, 256, 0, stream>>>(d_logits, n_vocab, d_argmax_i);
            HIP_CHECK(hipMemcpyAsync(h_argmax_i, d_argmax_i, T * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));

            int acc = 0;
            while (acc < n_draft && h_argmax_i[acc] == batch[1 + acc]) {
                out_toks.push_back(batch[1 + acc]);
                acc++;
            }
            int32_t bonus_tok = h_argmax_i[acc];
            // Populate missed MTP KV slot BEFORE commit_snapshot overwrites d_mtp_h!
            if (has_mtp) {
                if (!from_lookup) {
                    if (acc == n_draft && n_draft > 0) {
                        mtp_kv_catchup_one(batch[n_draft], d_res_hc + size_t(n_draft - 1) * hc_dim, saved_mtp_len + n_draft);
                    }
                    mtp_kv_len = saved_mtp_len + acc + 1;
                } else {
                    for (int c = 0; c <= acc; ++c) {
                        const float* hp = (c == 0) ? d_mtp_h : (d_res_hc + size_t(c - 1) * hc_dim);
                        mtp_kv_catchup_one(batch[c], hp, saved_mtp_len + c);
                    }
                    mtp_kv_len = saved_mtp_len + acc + 1;
                }
            }
            commit_snapshot(pos0, acc);

            st.verify_steps++;
            st.total_drafted  += n_draft;
            st.total_accepted += acc;
            if (from_lookup) { st.lookup_drafted += n_draft; st.lookup_accepted += acc; }

            if (int(out_toks.size()) < n_tokens) {
                out_toks.push_back(bonus_tok);
                cur_tok = bonus_tok;
            }
        }
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        st.tokens_generated = int(out_toks.size()) - 1;
        return st;
    }

    SpecStats generate_dflash(int32_t first_tok, int n_tokens, std::vector<int32_t>& out_toks) {
        SpecStats st{};
        out_toks.clear();
        out_toks.push_back(first_tok);
        int32_t cur_tok = first_tok;
        std::mt19937_64 dummy_rng(0);
        auto t0 = std::chrono::steady_clock::now();

        while (int(out_toks.size()) < n_tokens) {
            int32_t batch[MAX_VERIFY];
            batch[0] = cur_tok;
            int d_lim = std::min(dflash_ckpt.cfg.num_predict(), n_tokens - int(out_toks.size()) - 1);
            int n_draft = 0;
            if (d_lim > 0 && dflash_kv_pos[0] == cur_pos) {
                n_draft = dflash_draft_block(cur_tok, d_lim, 0.0f, dummy_rng, 0, batch + 1, nullptr, nullptr, nullptr);
            }

            int pos0 = cur_pos;
            int T = 1 + n_draft;
            forward_chunk(batch, T, true, true);
            k_argmax_batch<<<T, 256, 0, stream>>>(d_logits, n_vocab, d_argmax_i);
            HIP_CHECK(hipMemcpyAsync(h_argmax_i, d_argmax_i, T * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));

            int acc = 0;
            while (acc < n_draft && h_argmax_i[acc] == batch[1 + acc]) {
                out_toks.push_back(batch[1 + acc]);
                acc++;
            }
            int32_t bonus_tok = h_argmax_i[acc];
            commit_snapshot(pos0, acc);

            st.verify_steps++;
            st.total_drafted  += n_draft;
            st.total_accepted += acc;

            if (int(out_toks.size()) < n_tokens) {
                out_toks.push_back(bonus_tok);
                cur_tok = bonus_tok;
            }
        }
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        st.tokens_generated = int(out_toks.size()) - 1;
        return st;
    }

    // Save / restore prompt prefix cache for slot 0 or slot 1 (PLE + 30 GDN states; QSA KV/idx caches remain intact!)
    void save_prefix_cache(int sid = 0) {
        if (sid < 0 || sid > 1 || !d_cache_mtp_h[sid]) return;
        const auto& hist = (sid == 0) ? token_history : s1_token_history;
        const auto& slots_cur = (sid == 0) ? h_state_slots_cur : s1_state_slots_cur;
        float* src_mtp_h = (sid == 0) ? d_mtp_h : s1_mtp_h;
        cached_prefix_tokens[sid] = hist;
        cached_mtp_kv_len[sid] = (sid == 0) ? mtp_kv_len : s1_mtp_kv_len;
        HIP_CHECK(hipMemcpyAsync(d_cache_mtp_h[sid], src_mtp_h, size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_cache_ple_conv[sid], slots_cur[0].cur, size_t(9) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
        for (int il = 0; il < n_layer; ++il) {
            if (layers[il].is_recr) {
                int gi = gdn_slot_idx[il];
                HIP_CHECK(hipMemcpyAsync(d_cache_gdn_conv[sid][il], slots_cur[1 + gi].cur, size_t(3) * gdn_qkv_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_cache_gdn_ssm[sid][il],  slots_cur[1 + n_recr + gi].cur, size_t(128) * 128 * gdn_n_vh * sizeof(float), hipMemcpyDeviceToDevice, stream));
            }
        }
        if (dflash_enabled && !d_df_cache_k[sid].empty()) {
            cached_dflash_kv_pos[sid] = dflash_kv_pos[sid];
            size_t kv_bytes = size_t(dflash_ckpt.cfg.sliding_window) * dflash_ckpt.cfg.num_key_value_heads * dflash_ckpt.cfg.head_dim * sizeof(uint16_t);
            for (int l = 0; l < dflash_ckpt.cfg.num_hidden_layers; ++l) {
                HIP_CHECK(hipMemcpyAsync(d_df_cache_k[sid][l], d_df_k_cache[sid][l], kv_bytes, hipMemcpyDeviceToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_df_cache_v[sid][l], d_df_v_cache[sid][l], kv_bytes, hipMemcpyDeviceToDevice, stream));
            }
        }
    }

    void restore_prefix_cache(int sid = 0) {
        if (sid < 0 || sid > 1 || !d_cache_mtp_h[sid]) return;
        invalidate_q8();
        if (sid == 0) {
            cur_pos = int(cached_prefix_tokens[0].size());
            mtp_kv_len = cached_mtp_kv_len[0];
            token_history = cached_prefix_tokens[0];
            HIP_CHECK(hipMemcpyAsync(d_mtp_h, d_cache_mtp_h[0], size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, stream));
            h_state_slots_cur = h_state_slots_init;
            HIP_CHECK(hipMemcpyAsync(d_state_slots, h_state_slots_init.data(),
                                     h_state_slots_init.size() * sizeof(StateSlot), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_ple_conv_state, d_cache_ple_conv[0], size_t(9) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
            for (int il = 0; il < n_layer; ++il) {
                if (layers[il].is_recr) {
                    HIP_CHECK(hipMemcpyAsync(d_gdn_conv_states[il], d_cache_gdn_conv[0][il], size_t(3) * gdn_qkv_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    HIP_CHECK(hipMemcpyAsync(d_gdn_ssm_states[il],  d_cache_gdn_ssm[0][il],  size_t(128) * 128 * gdn_n_vh * sizeof(float), hipMemcpyDeviceToDevice, stream));
                }
            }
        } else {
            s1_cur_pos = int(cached_prefix_tokens[1].size());
            s1_mtp_kv_len = cached_mtp_kv_len[1];
            s1_token_history = cached_prefix_tokens[1];
            HIP_CHECK(hipMemcpyAsync(s1_mtp_h, d_cache_mtp_h[1], size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, stream));
            s1_state_slots_cur = s1_state_slots_init;
            HIP_CHECK(hipMemcpyAsync(s1_state_slots, s1_state_slots_init.data(),
                                     s1_state_slots_init.size() * sizeof(StateSlot), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(s1_ple_conv_state, d_cache_ple_conv[1], size_t(9) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
            for (int il = 0; il < n_layer; ++il) {
                if (layers[il].is_recr) {
                    HIP_CHECK(hipMemcpyAsync(s1_gdn_conv_states[il], d_cache_gdn_conv[1][il], size_t(3) * gdn_qkv_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    HIP_CHECK(hipMemcpyAsync(s1_gdn_ssm_states[il],  d_cache_gdn_ssm[1][il],  size_t(128) * 128 * gdn_n_vh * sizeof(float), hipMemcpyDeviceToDevice, stream));
                }
            }
        }
        if (dflash_enabled && !d_df_cache_k[sid].empty()) {
            dflash_kv_pos[sid] = cached_dflash_kv_pos[sid];
            size_t kv_bytes = size_t(dflash_ckpt.cfg.sliding_window) * dflash_ckpt.cfg.num_key_value_heads * dflash_ckpt.cfg.head_dim * sizeof(uint16_t);
            for (int l = 0; l < dflash_ckpt.cfg.num_hidden_layers; ++l) {
                HIP_CHECK(hipMemcpyAsync(d_df_k_cache[sid][l], d_df_cache_k[sid][l], kv_bytes, hipMemcpyDeviceToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_df_v_cache[sid][l], d_df_cache_v[sid][l], kv_bytes, hipMemcpyDeviceToDevice, stream));
            }
        }
    }

    // Clone saved prefix state + QSA KV/indexer blocks directly GPU-to-GPU from peer slot `src_sid` -> `dst_sid`.
    bool clone_prefix_cache_from_peer(int dst_sid, int src_sid) {
        if (!has_slot1 || dst_sid == src_sid || dst_sid < 0 || dst_sid > 1 || src_sid < 0 || src_sid > 1) return false;
        if (cached_prefix_tokens[src_sid].empty() || !d_cache_mtp_h[src_sid] || !d_cache_mtp_h[dst_sid]) return false;
        const size_t n_tok = cached_prefix_tokens[src_sid].size();
        if (n_tok == 0 || int(n_tok) >= max_ctx) return false;
        cached_prefix_tokens[dst_sid] = cached_prefix_tokens[src_sid];
        cached_mtp_kv_len[dst_sid]    = cached_mtp_kv_len[src_sid];
        HIP_CHECK(hipMemcpyAsync(d_cache_mtp_h[dst_sid], d_cache_mtp_h[src_sid], size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_cache_ple_conv[dst_sid], d_cache_ple_conv[src_sid], size_t(9) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
        for (int il = 0; il < n_layer; ++il) {
            if (layers[il].is_recr) {
                HIP_CHECK(hipMemcpyAsync(d_cache_gdn_conv[dst_sid][il], d_cache_gdn_conv[src_sid][il], size_t(3) * gdn_qkv_dim * sizeof(float), hipMemcpyDeviceToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_cache_gdn_ssm[dst_sid][il],  d_cache_gdn_ssm[src_sid][il],  size_t(128) * 128 * gdn_n_vh * sizeof(float), hipMemcpyDeviceToDevice, stream));
            } else {
                if (kv_q8) {
                    auto* dk = (dst_sid == 0) ? d_k_q8_caches[il] : s1_k_q8_caches[il];
                    auto* sk = (src_sid == 0) ? d_k_q8_caches[il] : s1_k_q8_caches[il];
                    auto* dv = (dst_sid == 0) ? d_v_q8_caches[il] : s1_v_q8_caches[il];
                    auto* sv = (src_sid == 0) ? d_v_q8_caches[il] : s1_v_q8_caches[il];
                    auto* dks = (dst_sid == 0) ? d_k_q8_scales[il] : s1_k_q8_scales[il];
                    auto* sks = (src_sid == 0) ? d_k_q8_scales[il] : s1_k_q8_scales[il];
                    auto* dvs = (dst_sid == 0) ? d_v_q8_scales[il] : s1_v_q8_scales[il];
                    auto* svs = (src_sid == 0) ? d_v_q8_scales[il] : s1_v_q8_scales[il];
                    HIP_CHECK(hipMemcpyAsync(dk, sk, n_tok * size_t(qsa_n_kv) * 256, hipMemcpyDeviceToDevice, stream));
                    HIP_CHECK(hipMemcpyAsync(dv, sv, n_tok * size_t(qsa_n_kv) * 256, hipMemcpyDeviceToDevice, stream));
                    HIP_CHECK(hipMemcpyAsync(dks, sks, n_tok * size_t(qsa_n_kv) * 8 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                    HIP_CHECK(hipMemcpyAsync(dvs, svs, n_tok * size_t(qsa_n_kv) * 8 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                } else {
                    auto* dk = (dst_sid == 0) ? d_k_caches[il] : s1_k_caches[il];
                    auto* sk = (src_sid == 0) ? d_k_caches[il] : s1_k_caches[il];
                    auto* dv = (dst_sid == 0) ? d_v_caches[il] : s1_v_caches[il];
                    auto* sv = (src_sid == 0) ? d_v_caches[il] : s1_v_caches[il];
                    HIP_CHECK(hipMemcpyAsync(dk, sk, n_tok * size_t(qsa_n_kv) * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                    HIP_CHECK(hipMemcpyAsync(dv, sv, n_tok * size_t(qsa_n_kv) * 256 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                }
                auto* dir = (dst_sid == 0) ? d_idx_raw_caches[il]  : s1_idx_raw_caches[il];
                auto* sir = (src_sid == 0) ? d_idx_raw_caches[il]  : s1_idx_raw_caches[il];
                auto* dip = (dst_sid == 0) ? d_idx_pool_caches[il] : s1_idx_pool_caches[il];
                auto* sip = (src_sid == 0) ? d_idx_pool_caches[il] : s1_idx_pool_caches[il];
                HIP_CHECK(hipMemcpyAsync(dir, sir, n_tok * 128 * sizeof(float), hipMemcpyDeviceToDevice, stream));
                size_t n_pool = (n_tok + 3) / 4;
                if (n_pool > 0) HIP_CHECK(hipMemcpyAsync(dip, sip, n_pool * 128 * sizeof(float), hipMemcpyDeviceToDevice, stream));
            }
        }
        if (dflash_enabled && !d_df_cache_k[dst_sid].empty() && !d_df_cache_k[src_sid].empty()) {
            cached_dflash_kv_pos[dst_sid] = cached_dflash_kv_pos[src_sid];
            size_t kv_bytes = size_t(dflash_ckpt.cfg.sliding_window) * dflash_ckpt.cfg.num_key_value_heads * dflash_ckpt.cfg.head_dim * sizeof(uint16_t);
            for (int l = 0; l < dflash_ckpt.cfg.num_hidden_layers; ++l) {
                HIP_CHECK(hipMemcpyAsync(d_df_cache_k[dst_sid][l], d_df_cache_k[src_sid][l], kv_bytes, hipMemcpyDeviceToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_df_cache_v[dst_sid][l], d_df_cache_v[src_sid][l], kv_bytes, hipMemcpyDeviceToDevice, stream));
            }
        }
        restore_prefix_cache(dst_sid);
        return true;
    }

    // Snapshot slot `sid` current state into a contiguous shared payload buffer (FP16 or Q8_0 KV).
    std::shared_ptr<std::vector<uint8_t>> snapshot_slot_payload(int sid, uint32_t& out_recr, uint32_t& out_attn) {
        const auto& hist = (sid == 0) ? token_history : s1_token_history;
        if (hist.empty()) return nullptr;
        HIP_CHECK(hipStreamSynchronize(stream));
        const uint32_t n_tok = uint32_t(hist.size());
        const uint32_t mlen  = uint32_t((sid == 0) ? mtp_kv_len : s1_mtp_kv_len);
        const auto& slots_cur = (sid == 0) ? h_state_slots_cur : s1_state_slots_cur;
        const float* src_mtp_h = (sid == 0) ? d_mtp_h : s1_mtp_h;
        const auto& kc = (sid == 0) ? d_k_caches : s1_k_caches;
        const auto& vc = (sid == 0) ? d_v_caches : s1_v_caches;
        const auto& kq = (sid == 0) ? d_k_q8_caches : s1_k_q8_caches;
        const auto& vq = (sid == 0) ? d_v_q8_caches : s1_v_q8_caches;
        const auto& ks = (sid == 0) ? d_k_q8_scales : s1_k_q8_scales;
        const auto& vs = (sid == 0) ? d_v_q8_scales : s1_v_q8_scales;
        const auto& ir = (sid == 0) ? d_idx_raw_caches : s1_idx_raw_caches;
        const auto& ip = (sid == 0) ? d_idx_pool_caches : s1_idx_pool_caches;

        uint32_t n_recr_cnt = 0, n_attn_cnt = 0;
        size_t total_bytes = size_t(hc_dim) * sizeof(float) + size_t(9) * hc_dim * sizeof(float);
        for (int il = 0; il < n_layer; ++il) {
            if (layers[il].is_recr) {
                n_recr_cnt++;
                total_bytes += (size_t(3) * gdn_qkv_dim + size_t(128) * 128 * gdn_n_vh) * sizeof(float);
            }
        }
        size_t kv_row_elems = size_t(qsa_n_kv) * 256;
        size_t kv_sc_elems  = size_t(qsa_n_kv) * 8;
        for (int il = 0; il < n_layer_all; ++il) {
            if (!layers[il].is_recr) {
                n_attn_cnt++;
                size_t len = (il >= n_layer) ? size_t(mlen) : size_t(n_tok);
                size_t plen = (len + 3) / 4;
                size_t kv_bytes = kv_q8
                    ? (len * kv_row_elems * 2 + len * kv_sc_elems * sizeof(__half) * 2)
                    : (len * kv_row_elems * sizeof(__half) * 2);
                total_bytes += kv_bytes
                             + len * 128 * sizeof(float)
                             + plen * 128 * sizeof(float);
            }
        }
        out_recr = n_recr_cnt;
        out_attn = n_attn_cnt;

        auto payload = std::make_shared<std::vector<uint8_t>>(total_bytes);
        size_t off = 0;
        auto copy_d2h = [&](const void* src, size_t nbytes) {
            if (nbytes == 0) return;
            HIP_CHECK(hipMemcpyAsync(payload->data() + off, src, nbytes, hipMemcpyDeviceToHost, stream));
            off += nbytes;
        };
        copy_d2h(src_mtp_h, size_t(hc_dim) * sizeof(float));
        copy_d2h(slots_cur[0].cur, size_t(9) * hc_dim * sizeof(float));
        for (int il = 0; il < n_layer; ++il) {
            if (layers[il].is_recr) {
                int gi = gdn_slot_idx[il];
                copy_d2h(slots_cur[1 + gi].cur,          size_t(3) * gdn_qkv_dim * sizeof(float));
                copy_d2h(slots_cur[1 + n_recr + gi].cur, size_t(128) * 128 * gdn_n_vh * sizeof(float));
            }
        }
        for (int il = 0; il < n_layer_all; ++il) {
            if (!layers[il].is_recr) {
                size_t len = (il >= n_layer) ? size_t(mlen) : size_t(n_tok);
                size_t plen = (len + 3) / 4;
                if (kv_q8) {
                    copy_d2h(kq[il], len * kv_row_elems);
                    copy_d2h(ks[il], len * kv_sc_elems * sizeof(__half));
                    copy_d2h(vq[il], len * kv_row_elems);
                    copy_d2h(vs[il], len * kv_sc_elems * sizeof(__half));
                } else {
                    copy_d2h(kc[il], len * kv_row_elems * sizeof(__half));
                    copy_d2h(vc[il], len * kv_row_elems * sizeof(__half));
                }
                copy_d2h(ir[il], len * 128 * sizeof(float));
                copy_d2h(ip[il], plen * 128 * sizeof(float));
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        return payload;
    }

    bool save_prefix_checkpoint(int sid, bool allow_disk) {
        if (sid < 0 || sid > 1) return false;
        const auto& hist = (sid == 0) ? token_history : s1_token_history;
        if (hist.empty()) return false;
        bool want_ram  = ram_cache.enabled && !ram_cache.has_exact_prefix(hist);
        bool want_disk = allow_disk && disk_cache.enabled && !disk_cache.has_exact_prefix(hist);
        if (!want_ram && !want_disk) return false;

        uint32_t n_recr = 0, n_attn = 0;
        auto payload = snapshot_slot_payload(sid, n_recr, n_attn);
        if (!payload) return false;
        const uint32_t mlen = uint32_t((sid == 0) ? mtp_kv_len : s1_mtp_kv_len);
        bool saved = false;
        if (want_ram) {
            saved |= ram_cache.put(hist, mlen, payload);
        }
        if (want_disk) {
            saved |= disk_cache.enqueue_save_shared(hist, mlen, n_recr, n_attn, std::move(payload));
        }
        return saved;
    }

    bool enqueue_disk_checkpoint(int sid) {
        return save_prefix_checkpoint(sid, true);
    }

    bool restore_slot_payload(int sid, const std::vector<int32_t>& tokens, uint32_t mlen,
                              const uint8_t* data, size_t size) {
        if (sid < 0 || sid > 1 || !data || size == 0) return false;
        invalidate_q8();
        dflash_kv_pos[sid] = -1; // disk/RAM snapshot doesn't store DFlash2 KV; cleanly fall back to MTP for this request
        const uint32_t n_tok = uint32_t(tokens.size());
        if (sid == 0) {
            cur_pos = int(n_tok);
            mtp_kv_len = int(mlen);
            token_history = tokens;
            h_state_slots_cur = h_state_slots_init;
            HIP_CHECK(hipMemcpyAsync(d_state_slots, h_state_slots_init.data(),
                                     h_state_slots_init.size() * sizeof(StateSlot), hipMemcpyHostToDevice, stream));
        } else {
            s1_cur_pos = int(n_tok);
            s1_mtp_kv_len = int(mlen);
            s1_token_history = tokens;
            s1_state_slots_cur = s1_state_slots_init;
            HIP_CHECK(hipMemcpyAsync(s1_state_slots, s1_state_slots_init.data(),
                                     s1_state_slots_init.size() * sizeof(StateSlot), hipMemcpyHostToDevice, stream));
        }

        float* dst_mtp_h = (sid == 0) ? d_mtp_h : s1_mtp_h;
        float* dst_ple   = (sid == 0) ? d_ple_conv_state : s1_ple_conv_state;
        auto& gdn_c = (sid == 0) ? d_gdn_conv_states : s1_gdn_conv_states;
        auto& gdn_s = (sid == 0) ? d_gdn_ssm_states  : s1_gdn_ssm_states;
        auto& kc    = (sid == 0) ? d_k_caches : s1_k_caches;
        auto& vc    = (sid == 0) ? d_v_caches : s1_v_caches;
        auto& kq    = (sid == 0) ? d_k_q8_caches : s1_k_q8_caches;
        auto& vq    = (sid == 0) ? d_v_q8_caches : s1_v_q8_caches;
        auto& ks    = (sid == 0) ? d_k_q8_scales : s1_k_q8_scales;
        auto& vs    = (sid == 0) ? d_v_q8_scales : s1_v_q8_scales;
        auto& ir    = (sid == 0) ? d_idx_raw_caches : s1_idx_raw_caches;
        auto& ip    = (sid == 0) ? d_idx_pool_caches : s1_idx_pool_caches;

        size_t off = 0;
        auto copy_h2d = [&](void* dst, size_t nbytes) -> bool {
            if (off + nbytes > size) return false;
            if (nbytes > 0) {
                HIP_CHECK(hipMemcpyAsync(dst, data + off, nbytes, hipMemcpyHostToDevice, stream));
                off += nbytes;
            }
            return true;
        };
        bool ok = copy_h2d(dst_mtp_h, size_t(hc_dim) * sizeof(float)) &&
                  copy_h2d(dst_ple,   size_t(9) * hc_dim * sizeof(float));
        for (int il = 0; ok && il < n_layer; ++il) {
            if (layers[il].is_recr) {
                ok = copy_h2d(gdn_c[il], size_t(3) * gdn_qkv_dim * sizeof(float)) &&
                     copy_h2d(gdn_s[il], size_t(128) * 128 * gdn_n_vh * sizeof(float));
            }
        }
        size_t kv_row_elems = size_t(qsa_n_kv) * 256;
        size_t kv_sc_elems  = size_t(qsa_n_kv) * 8;
        for (int il = 0; ok && il < n_layer_all; ++il) {
            if (!layers[il].is_recr) {
                size_t len = (il >= n_layer) ? size_t(mlen) : size_t(n_tok);
                size_t plen = (len + 3) / 4;
                if (kv_q8) {
                    ok = copy_h2d(kq[il], len * kv_row_elems) &&
                         copy_h2d(ks[il], len * kv_sc_elems * sizeof(__half)) &&
                         copy_h2d(vq[il], len * kv_row_elems) &&
                         copy_h2d(vs[il], len * kv_sc_elems * sizeof(__half));
                } else {
                    ok = copy_h2d(kc[il], len * kv_row_elems * sizeof(__half)) &&
                         copy_h2d(vc[il], len * kv_row_elems * sizeof(__half));
                }
                ok = ok &&
                     copy_h2d(ir[il], len * 128 * sizeof(float)) &&
                     copy_h2d(ip[il], plen * 128 * sizeof(float));
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        if (!ok || off != size) {
            reset_slot(sid);
            return false;
        }
        save_prefix_cache(sid);
        return true;
    }

    bool restore_ram_checkpoint(int sid, const PrefixRamCache::Entry& entry) {
        if (!ram_cache.enabled || !entry.payload) return false;
        auto t0 = std::chrono::steady_clock::now();
        if (!restore_slot_payload(sid, entry.tokens, entry.mtp_kv_len, entry.payload->data(), entry.payload->size())) {
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ram_cache.record_restore(entry.n_tokens, ms);
        fprintf(stderr, "[helios-cache] Restored %u tok (%.1f MiB) from Tier-1.5 RAM -> s%d in %.1f ms\n",
                entry.n_tokens, entry.payload->size() / (1024.0 * 1024.0), sid, ms);
        return true;
    }

    // Restore a matched NVMe DiskStore checkpoint directly into slot `sid` (and promote to Tier-1.5 RAM!).
    bool restore_disk_checkpoint(int sid, const PrefixDiskCache::Entry& entry) {
        if (!disk_cache.enabled || sid < 0 || sid > 1) return false;
        auto t0 = std::chrono::steady_clock::now();
        auto payload = std::make_shared<std::vector<uint8_t>>();
        if (!disk_cache.load_payload(entry, *payload)) return false;
        if (!restore_slot_payload(sid, entry.tokens, entry.mtp_kv_len, payload->data(), payload->size())) {
            return false;
        }
        if (ram_cache.enabled) {
            ram_cache.put(entry.tokens, entry.mtp_kv_len, payload);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-cache] Restored %u tok (%.1f MiB) from NVMe DiskStore -> s%d in %.1f ms\n",
                entry.n_tokens, entry.file_bytes / (1024.0 * 1024.0), sid, ms);
        return true;
    }

    // Top-32 softmax + top_k + min_p + top_p probability builder on CPU (takes ~1 us!)
    static int build_probs_topK(const float* vals, const int32_t* ids, int n_cand, float temp, int top_k, float top_p, float probs[32], float min_p = 0.0f) {
        return build_probs_topK_filtered(vals, ids, n_cand, temp, top_k, top_p, min_p, probs);
    }

    static int build_probs_top32(const float* vals, const int32_t* ids, float temp, int top_k, float top_p, float probs[32], float min_p = 0.0f) {
        return build_probs_topK_filtered(vals, ids, 32, temp, top_k, top_p, min_p, probs);
    }

    static int32_t sample_from_probs(const float probs[32], const int32_t* ids, int K, std::mt19937_64& rng) {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float u = dist(rng), cum = 0.0f;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (u <= cum) return ids[i];
        }
        return ids[std::max(0, K - 1)];
    }

    // Run 1 step of MTP head on slot sid (BOTH sid==0 and sid==1 use captured HIP Graphs with embedded topk32!)
    void mtp_draft_logits_slot(int32_t tok_in, int sid) {
        const auto& L = layers[n_layer];
        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(&tok_in, 1, 0);
        HIP_CHECK(hipMemcpyAsync(d_tok_emb, h_tok_emb, size_t(n_embd) * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;

        int slot = (sid == 0) ? mtp_kv_len++ : s1_mtp_kv_len++;
        int32_t* d_sl = (sid == 0) ? d_mtp_slot : d_mtp_slot1;
        HIP_CHECK(hipMemcpyAsync(d_sl, &slot, sizeof(int32_t), hipMemcpyHostToDevice, stream));

        int sp_m = (slot >= 512) ? 1 : 0;
        hipGraphExec_t& gx = (sid == 0) ? mtp_graph[sp_m] : mtp_s1_graph[sp_m];
        if (!gx) {
            last_step_captured_graph = true;
            float*  mh = (sid == 0) ? d_mtp_h : s1_mtp_h;
            HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            invalidate_q8();
            k_rmsnorm_1d<<<1, 256, 0, stream>>>(d_tok_emb, L.nextn_enorm, d_mtp_enorm, n_embd, eps);
            k_grouped_rmsnorm_q8<<<dim3(hc, 1), 256, 0, stream>>>(mh, L.nextn_hnorm, d_mtp_hnorm, nullptr, nullptr, n_embd, hc, eps);
            k_mtp_concat<<<dim3(n_embd / 256, hc, 1), 256, 0, stream>>>(d_mtp_enorm, d_mtp_hnorm, d_mtp_ehcat, n_embd, hc, 1);
            linear(L.nextn_eh_proj, d_mtp_ehcat, d_mtp_res, 4, 1.0f);

            hc_mix(d_mtp_res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, 1);
            linear(L.wq, d_cur, d_q_full, 1);
            linear(L.wk, d_cur, d_k, 1);
            linear(L.wv, d_cur, d_v, 1);
            qsa_store_kv(n_layer, sid, d_q_full, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                         d_q, d_attn_gate, d_sl, 0, 1);
            if (sp_m) {
                qsa_attend_gqa8_split<16>(n_layer, sid, d_q, nullptr, d_sl, 0, false, 1);
                k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, 1), 256, 0, stream>>>(
                    d_qsa_part_o, d_qsa_part_ml, d_attn_gate, d_attn_out, nullptr, qsa_n_qh);
            } else {
                qsa_attend_gqa8(n_layer, sid, d_q, d_attn_gate, nullptr, d_attn_out, nullptr, d_sl, 0, false, 1);
            }
            invalidate_q8();
            linear(L.wo, d_attn_out, d_block_out, 1);

            hc_combine_and_mix(d_mtp_res, d_block_out, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, true, 1);
            linear(L.ffn_gate_inp, d_cur, d_rtr_logits, 1);
            launch_moe_top_softmax<float>(d_rtr_logits, d_cur, L.ffn_gate_inp_shexp, 1);
            auto dummy_tp = std::chrono::steady_clock::now();
            run_moe_decode(L, 1, dummy_tp);
            k_hc_combine_from_loinj<<<dim3(n_embd / 32, 1), 32, 0, stream>>>(d_mtp_res, d_block_out, d_lo_inj, n_embd, hc, hc_lr, 1);

            k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_mtp_res, mh, hc_dim);
            hc_mix(d_mtp_res, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up, d_cur, false, 1);
            linear(lm_head_draft, d_cur, d_logits, 1, 1.0f);
            k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, draft_n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<1, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamEndCapture(stream, &g));
            HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
        }
        HIP_CHECK(hipGraphLaunch(gx, stream));
        invalidate_q8();
        last_topk_graphed = true;
    }

    // GPU-Chained K-Step MTP Draft (K in 2..4): runs all K steps of blk.40 + topk32 + pick +
    // bit-exact draft token embedding lookup inside ONE captured graph with ONE host sync!
    void mtp_draft_chain_slot(
        int32_t tok_in, int K,
        float temp, int top_k, float top_p, float min_p,
        std::mt19937_64& rng, int sid,
        int32_t* out_toks,
        float (*out_q_probs)[32], int32_t (*out_q_ids)[32], int* out_q_K,
        float* out_confs)
    {
        int& mlen = (sid == 0) ? mtp_kv_len : s1_mtp_kv_len;
        int base_slot = mlen;
        if (K <= 1 || K >= MAX_VERIFY || !d_draft_tok_emb || (base_slot < 512 && base_slot + K - 1 >= 512)) {
            int32_t dt = tok_in;
            for (int d = 0; d < K; ++d) {
                float c = 1.0f;
                dt = mtp_draft_sampled(dt, temp, top_k, top_p, rng, out_q_probs[d], out_q_ids[d], out_q_K[d], sid, &c, min_p);
                out_toks[d] = dt;
                if (out_confs) out_confs[d] = c;
            }
            return;
        }

        const auto& L = layers[n_layer];
        if (ev_tok_pending) { HIP_CHECK(hipEventSynchronize(ev_tok_copied)); ev_tok_pending = false; }
        prepare_tok_host(&tok_in, 1, 0);
        HIP_CHECK(hipMemcpyAsync(d_tok_emb, h_tok_emb, size_t(n_embd) * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_tok_copied, stream));
        ev_tok_pending = true;

        int32_t slots_h[MAX_VERIFY] = {};
        for (int d = 0; d < K; ++d) slots_h[d] = base_slot + d;
        mlen += K;
        int32_t* d_sl_arr = (sid == 0) ? d_mtp_slots : d_mtp_slots1;
        HIP_CHECK(hipMemcpyAsync(d_sl_arr, slots_h, size_t(K) * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        MtpChainParams p{};
        p.temp = temp; p.top_p = top_p; p.min_p = min_p; p.top_k = top_k;
        if (temp > 0.0f) {
            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
            for (int d = 0; d < K; ++d) p.u[d] = udist(rng);
        }
        HIP_CHECK(hipMemcpyAsync(d_mtp_params, &p, sizeof(MtpChainParams), hipMemcpyHostToDevice, stream));

        int sp_m = (base_slot >= 512) ? 1 : 0;
        hipGraphExec_t& gx = mtp_chain_graph[sid][K][sp_m];
        if (!gx) {
            last_step_captured_graph = true;
            float*  mh = (sid == 0) ? d_mtp_h : s1_mtp_h;
            HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            for (int step = 0; step < K; ++step) {
                const int32_t* d_sl = d_sl_arr + step;
                float*   tv_dst = d_topk_val + size_t(step) * 32;
                int32_t* ti_dst = d_topk_idx + size_t(step) * 32;
                invalidate_q8();
                k_rmsnorm_1d<<<1, 256, 0, stream>>>(d_tok_emb, L.nextn_enorm, d_mtp_enorm, n_embd, eps);
                k_grouped_rmsnorm_q8<<<dim3(hc, 1), 256, 0, stream>>>(mh, L.nextn_hnorm, d_mtp_hnorm, nullptr, nullptr, n_embd, hc, eps);
                k_mtp_concat<<<dim3(n_embd / 256, hc, 1), 256, 0, stream>>>(d_mtp_enorm, d_mtp_hnorm, d_mtp_ehcat, n_embd, hc, 1);
                linear(L.nextn_eh_proj, d_mtp_ehcat, d_mtp_res, 4, 1.0f);

                hc_mix(d_mtp_res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur, true, 1);
                linear(L.wq, d_cur, d_q_full, 1);
                linear(L.wk, d_cur, d_k, 1);
                linear(L.wv, d_cur, d_v, 1);
                qsa_store_kv(n_layer, sid, d_q_full, d_k, d_v, L.attn_q_norm, L.attn_k_norm,
                             d_q, d_attn_gate, d_sl, 0, 1);
                if (sp_m) {
                    qsa_attend_gqa8_split<16>(n_layer, sid, d_q, nullptr, d_sl, 0, false, 1);
                    k_qsa_gqa8_reduce<16><<<dim3(qsa_n_qh, 1), 256, 0, stream>>>(
                        d_qsa_part_o, d_qsa_part_ml, d_attn_gate, d_attn_out, nullptr, qsa_n_qh);
                } else {
                    qsa_attend_gqa8(n_layer, sid, d_q, d_attn_gate, nullptr, d_attn_out, nullptr, d_sl, 0, false, 1);
                }
                invalidate_q8();
                linear(L.wo, d_attn_out, d_block_out, 1);

                hc_combine_and_mix(d_mtp_res, d_block_out, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur, true, 1);
                linear(L.ffn_gate_inp, d_cur, d_rtr_logits, 1);
                launch_moe_top_softmax<float>(d_rtr_logits, d_cur, L.ffn_gate_inp_shexp, 1);
                auto dummy_tp = std::chrono::steady_clock::now();
                run_moe_decode(L, 1, dummy_tp);
                k_hc_combine_from_loinj<<<dim3(n_embd / 32, 1), 32, 0, stream>>>(d_mtp_res, d_block_out, d_lo_inj, n_embd, hc, hc_lr, 1);

                k_copy_f32<<<hc_dim / 256, 256, 0, stream>>>(d_mtp_res, mh, hc_dim);
                hc_mix(d_mtp_res, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up, d_cur, false, 1);
                linear(lm_head_draft, d_cur, d_logits, 1, 1.0f);
                k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, draft_n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
                k_topk32_stage2<<<1, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, tv_dst, ti_dst);
                k_mtp_pick_and_embed<<<1, 256, 0, stream>>>(
                    tv_dst, ti_dst, d_mtp_params, step,
                    d_mtp_picked + step,
                    d_draft_tok_emb, tok_embd_tv.type, draft_tok_rb,
                    (step + 1 < K) ? d_tok_emb : nullptr, n_embd);
            }
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamEndCapture(stream, &g));
            HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
        }
        HIP_CHECK(hipGraphLaunch(gx, stream));
        invalidate_q8();
        HIP_CHECK(hipMemcpyAsync(h_topk_val,   d_topk_val,   size_t(K) * 32 * sizeof(float),   hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk_idx,   d_topk_idx,   size_t(K) * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_mtp_picked, d_mtp_picked, size_t(K) * sizeof(int32_t),      hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        last_topk_graphed = false;

        for (int d = 0; d < K; ++d) {
            const float*   vd = h_topk_val + size_t(d) * 32;
            const int32_t* id = h_topk_idx + size_t(d) * 32;
            for (int i = 0; i < 32; ++i) out_q_ids[d][i] = h_draft_to_full[id[i]];
            int32_t tok = h_draft_to_full[h_mtp_picked[d]];
            out_toks[d] = tok;
            if (temp <= 0.0f) {
                if (out_confs) {
                    float cp[32];
                    build_probs_top32(vd, out_q_ids[d], 0.7f, 32, 1.0f, cp);
                    out_confs[d] = cp[0];
                }
                out_q_ids[d][0] = tok;
                out_q_probs[d][0] = 1.0f;
                out_q_K[d] = 1;
            } else {
                out_q_K[d] = build_probs_top32(vd, out_q_ids[d], temp, top_k, top_p, out_q_probs[d], min_p);
                if (out_confs) {
                    float c = 0.0f;
                    for (int j = 0; j < out_q_K[d]; ++j) if (out_q_ids[d][j] == tok) { c = out_q_probs[d][j]; break; }
                    out_confs[d] = c;
                }
            }
        }
    }

    // Run 1 step of MTP head with temperature/top_k/top_p/min_p sampling (returns sampled token + saves q distribution + confidence!)
    int32_t mtp_draft_sampled(int32_t tok_in, float temp, int top_k, float top_p,
                              std::mt19937_64& rng, float q_probs[32], int32_t q_ids[32], int& q_K, int sid = 0, float* conf_out = nullptr, float min_p = 0.0f)
    {
        mtp_draft_logits_slot(tok_in, sid);
        extract_topk32(draft_n_vocab, 1);
        for (int i = 0; i < 32; ++i) q_ids[i] = h_draft_to_full[h_topk_idx[i]];
        if (temp <= 0.0f) {
            int32_t p = q_ids[0];
            if (conf_out) {
                float cp[32];
                build_probs_top32(h_topk_val, q_ids, 0.7f, 32, 1.0f, cp);
                *conf_out = cp[0];
            }
            q_ids[0] = p; q_probs[0] = 1.0f; q_K = 1;
            return p;
        }
        q_K = build_probs_top32(h_topk_val, q_ids, temp, top_k, top_p, q_probs, min_p);
        int32_t tok = sample_from_probs(q_probs, q_ids, q_K, rng);
        if (conf_out) {
            float c = 0.0f;
            for (int j = 0; j < q_K; ++j) if (q_ids[j] == tok) { c = q_probs[j]; break; }
            *conf_out = c;
        }
        return tok;
    }

    // Full OpenAI chat completion handler with Prefix Cache + Smart 2K/4K Prefill + Lossless Speculative Decode!
    GenStats run_chat_completion(
        const GenRequest& req,
        std::function<void(const std::string&, const std::string&)> on_delta)
    {
        GenStats st{};
        std::string prompt_str = format_qwen4_prompt(
            req.messages, req.enable_thinking, req.tools, req.tool_choice, req.tool_choice_name, req.reasoning_effort, true);
        std::vector<int32_t> prompt_ids = tokenizer.encode(prompt_str, true);
        if (prompt_ids.empty()) prompt_ids.push_back(tokenizer.id_im_start);
        if (int(prompt_ids.size()) >= max_ctx - 16) {
            prompt_ids.resize(max_ctx - 16);
        }
        st.prompt_n = int(prompt_ids.size());

        // Check prefix cache match (strict prefix: leave at least 1 token to compute fresh logits!)
        int start_pos = 0;
        if (!cached_prefix_tokens[0].empty() &&
            prompt_ids.size() > cached_prefix_tokens[0].size() &&
            std::equal(cached_prefix_tokens[0].begin(), cached_prefix_tokens[0].end(), prompt_ids.begin()))
        {
            restore_prefix_cache(0);
            start_pos = int(cached_prefix_tokens[0].size());
            st.cached_n = start_pos;
        } else {
            cached_prefix_tokens[0].clear();
            reset_state();
        }

        auto tp0 = std::chrono::steady_clock::now();
        int total_p = int(prompt_ids.size());
        int off = start_pos;
        while (off < total_p) {
            int rem = total_p - off;
            int chunk = rem;
            if (cur_pos == 0 && rem >= 2048) {
                chunk = 2048; // dense Tensor-Core QSA on first 2048 tokens!
            } else if (rem > 2048) {
                chunk = 2048; // MALL-hot 2K chunks (~1170 t/s vs 4K DRAM spill!)
            } else if (rem > 64 && (rem % 64 != 0)) {
                chunk = (rem / 64) * 64; // align to C=64 so Chunkwise WY GDN runs!
            }
            bool is_last = (off + chunk == total_p);
            forward_chunk(prompt_ids.data() + off, chunk, is_last, false);
            off += chunk;
        }

        // Sample first token
        std::mt19937_64 rng(req.seed);
        int32_t first_tok = 0;
        if (req.temperature <= 0.0f) {
            first_tok = sample_greedy();
        } else {
            k_topk32_batch<<<1, 256, 0, stream>>>(d_logits, n_vocab, d_topk_val, d_topk_idx);
            HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            float probs[32];
            int K = build_probs_top32(h_topk_val, h_topk_idx, req.temperature, req.top_k, req.top_p, probs);
            first_tok = sample_from_probs(probs, h_topk_idx, K, rng);
        }
        st.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        // Save prefix cache snapshot right after prefilling the prompt!
        if (total_p >= 64) save_prefix_cache();

        // Decode loop with MTP-d2 + 4-gram Prompt Lookup (lossless for both greedy and temp>0!)
        bool in_think = req.enable_thinking;
        std::string utf8_buf;
        auto emit_token = [&](int32_t tid) -> bool {
            if (tokenizer.is_stop(tid)) { st.finish_reason = "stop"; return false; }
            st.pred_n++;
            if (tid == tokenizer.id_think_e) { in_think = false; return true; }
            if (tid == tokenizer.id_think_s) { in_think = true;  return true; }
            if (tid >= 248044 && tid != tokenizer.id_tool_call_s && tid != tokenizer.id_tool_call_e) return true; // skip other control tokens
            std::string piece = tokenizer.decode_token(tid);
            if (in_think) {
                st.reasoning += piece;
                if (on_delta && !piece.empty()) on_delta("", piece);
            } else {
                st.content += piece;
                if (on_delta && !piece.empty()) on_delta(piece, "");
            }
            return true;
        };

        auto tg0 = std::chrono::steady_clock::now();
        int max_new = std::max(1, std::min(req.max_tokens, max_ctx - cur_pos - 8));
        if (!emit_token(first_tok)) {
            st.pred_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            return st;
        }

        int32_t cur_tok = first_tok;
        std::uniform_real_distribution<float> udist(0.0f, 1.0f);
        while (st.pred_n < max_new) {
            int rem = max_new - st.pred_n;
            int32_t batch[MAX_VERIFY];
            batch[0] = cur_tok;
            int n_draft = 0;
            bool from_lookup = false;
            float   q_probs[4][32];
            int32_t q_ids[4][32];
            int     q_K[4] = {};

            int saved_mtp_len = mtp_kv_len;
            // Pure MTP with Confidence-Gated Adaptive Depth (no noisy 4-gram lookup hurt on code/temp>0!):
            // d=1 if q(dt0) < 0.45 (saves ~6ms on uncertain tokens), d=2 normally, d=3 if q(dt0)>=0.88 & q(dt1)>=0.88!
            int max_d = has_mtp ? std::min((req.temperature > 0.0f) ? 3 : 2, rem - 1) : 0;
            int32_t dt = cur_tok;
            float prev_p = 1.0f;
            for (int d = 0; d < max_d; ++d) {
                dt = mtp_draft_sampled(dt, req.temperature, req.top_k, req.top_p, rng, q_probs[d], q_ids[d], q_K[d]);
                batch[1 + d] = dt;
                n_draft++;
                if (req.temperature > 0.0f) {
                    float q_sel = 0.0f;
                    for (int j = 0; j < q_K[d]; ++j) if (q_ids[d][j] == dt) { q_sel = q_probs[d][j]; break; }
                    if (d == 0 && q_sel < 0.45f) break;
                    if (d == 1 && !(prev_p >= 0.88f && q_sel >= 0.88f)) break;
                    prev_p = q_sel;
                }
            }

            int pos0 = cur_pos;
            int T = 1 + n_draft;
            forward_chunk(batch, T, true, true);

            int acc = 0;
            int32_t bonus_tok = 0;
            if (req.temperature <= 0.0f) {
                k_argmax_batch<<<T, 256, 0, stream>>>(d_logits, n_vocab, d_argmax_i);
                HIP_CHECK(hipMemcpyAsync(h_argmax_i, d_argmax_i, T * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                while (acc < n_draft && h_argmax_i[acc] == batch[1 + acc]) acc++;
                bonus_tok = h_argmax_i[acc];
            } else {
                k_topk32_batch<<<T, 256, 0, stream>>>(d_logits, n_vocab, d_topk_val, d_topk_idx);
                HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, T * 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, T * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                bool rejected = false;
                for (int d = 0; d < n_draft; ++d) {
                    float p_probs[32];
                    int p_K = build_probs_top32(h_topk_val + d * 32, h_topk_idx + d * 32, req.temperature, req.top_k, req.top_p, p_probs);
                    int32_t cand = batch[1 + d];
                    float p_cand = 0.0f;
                    for (int j = 0; j < p_K; ++j) if (h_topk_idx[d * 32 + j] == cand) { p_cand = p_probs[j]; break; }
                    float q_cand = 1.0f;
                    if (!from_lookup) {
                        q_cand = 0.0f;
                        for (int j = 0; j < q_K[d]; ++j) if (q_ids[d][j] == cand) { q_cand = q_probs[d][j]; break; }
                    }
                    float alpha_acc = (q_cand > 0.0f) ? std::min(1.0f, p_cand / q_cand) : (p_cand > 0.0f ? 1.0f : 0.0f);
                    if (udist(rng) < alpha_acc) {
                        acc++;
                    } else {
                        // Residual sampling: norm(max(0, p - q))
                        float res_p[32], rsum = 0.0f;
                        for (int j = 0; j < p_K; ++j) {
                            int32_t id = h_topk_idx[d * 32 + j];
                            float qv = 0.0f;
                            if (!from_lookup) {
                                for (int m = 0; m < q_K[d]; ++m) if (q_ids[d][m] == id) { qv = q_probs[d][m]; break; }
                            } else if (id == cand) {
                                qv = 1.0f;
                            }
                            res_p[j] = std::max(0.0f, p_probs[j] - qv);
                            rsum += res_p[j];
                        }
                        if (rsum > 1e-8f) {
                            for (int j = 0; j < p_K; ++j) res_p[j] /= rsum;
                            bonus_tok = sample_from_probs(res_p, h_topk_idx + d * 32, p_K, rng);
                        } else {
                            bonus_tok = sample_from_probs(p_probs, h_topk_idx + d * 32, p_K, rng);
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    float p_probs[32];
                    int p_K = build_probs_top32(h_topk_val + n_draft * 32, h_topk_idx + n_draft * 32, req.temperature, req.top_k, req.top_p, p_probs);
                    bonus_tok = sample_from_probs(p_probs, h_topk_idx + n_draft * 32, p_K, rng);
                }
            }

            st.draft_n += n_draft;
            st.draft_accepted += acc;

            // Update MTP KV cache + commit snapshot
            if (has_mtp) {
                if (!from_lookup) {
                    if (acc == n_draft && n_draft > 0) {
                        mtp_kv_catchup_one(batch[n_draft], d_res_hc + size_t(n_draft - 1) * hc_dim, saved_mtp_len + n_draft);
                    }
                    mtp_kv_len = saved_mtp_len + acc + 1;
                } else {
                    for (int c = 0; c <= acc; ++c) {
                        const float* hp = (c == 0) ? d_mtp_h : (d_res_hc + size_t(c - 1) * hc_dim);
                        mtp_kv_catchup_one(batch[c], hp, saved_mtp_len + c);
                    }
                    mtp_kv_len = saved_mtp_len + acc + 1;
                }
            }
            commit_snapshot(pos0, acc);

            // Emit accepted drafts + bonus token!
            bool stopped = false;
            for (int d = 0; d < acc; ++d) {
                if (!emit_token(batch[1 + d])) { stopped = true; break; }
            }
            if (stopped) break;
            if (st.pred_n < max_new) {
                if (!emit_token(bonus_tok)) break;
                cur_tok = bonus_tok;
            }
        }
        if (st.finish_reason.empty()) st.finish_reason = (st.pred_n >= max_new) ? "length" : "stop";
        st.pred_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        int eval_n = std::max(0, st.prompt_n - st.cached_n);
        fprintf(stderr, "[serve] prompt=%d (cached=%d, eval=%d) %.1f t/s (%.0fms) | gen=%d %.1f t/s (%.0fms) | draft %d/%d (%.1f%%) | %s\n",
                st.prompt_n, st.cached_n, eval_n, st.prompt_ms > 0 ? eval_n * 1000.0 / st.prompt_ms : 0.0, st.prompt_ms,
                st.pred_n, st.pred_ms > 0 ? st.pred_n * 1000.0 / st.pred_ms : 0.0, st.pred_ms,
                st.draft_accepted, st.draft_n, st.draft_n ? 100.0 * st.draft_accepted / st.draft_n : 0.0,
                st.finish_reason.c_str());
        return st;
    }

    void print_top5() {
        std::vector<float> logits(n_vocab);
        HIP_CHECK(hipMemcpyAsync(logits.data(), d_logits, size_t(n_vocab) * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        float mx = *std::max_element(logits.begin(), logits.end());
        double lse = 0.0;
        for (float v : logits) lse += std::exp(double(v - mx));
        double log_z = mx + std::log(lse);
        std::vector<int> idx(n_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        fprintf(stderr, "  top-5:");
        for (int k = 0; k < 5; ++k) {
            int id = idx[k];
            const char* s = (id < int(gguf_main.vocab.size())) ? gguf_main.vocab[id].c_str() : "?";
            fprintf(stderr, " [%d '%s' lp=%.4f]", id, s, logits[id] - log_z);
        }
        fprintf(stderr, "\n");
    }
};

// ============================================================================
// 2-Slot Continuous Batching Scheduler (shares 100% of dense weights + MoE!)
// ============================================================================
struct ServerScheduler {
    using DeltaCb = std::function<void(const std::string&, const std::string&)>;
    struct PendingJob {
        GenRequest req;
        DeltaCb on_delta;
        std::promise<GenStats> prom;
    };
    struct ActiveSlot {
        bool active = false;
        std::shared_ptr<PendingJob> job;
        GenStats st{};
        std::mt19937_64 rng;
        bool in_think = true;
        int max_new = 1;
        int32_t cur_tok = 0;
        std::chrono::steady_clock::time_point tg0;
        int    n_steps = 0, n_t_sum = 0;
        double t_draft_ms = 0, t_fwd_ms = 0, t_topk_ms = 0, t_post_ms = 0;
        ResumePromptLookup lookup;
        AdaptiveDraftController draft_ctrl;
        JsonSchemaState json_constraint;
        std::unordered_map<int32_t, int> gen_counts;
        StopSequenceFilter stop_filter;
        int   lora_idx = -1;
        float lora_scale = 0.0f;

        // Resumable chunked prefill state (enables prefill-decode interleaving across slots!)
        bool prefilling = false;
        std::vector<int32_t> pf_prompt_ids;
        std::vector<std::vector<float>> pf_img_storage;
        std::unordered_map<int, const float*> pf_img_map;
        bool pf_has_images = false;
        int  pf_start_pos = 0;
        int  pf_off = 0;
        int  pf_last_ckpt_pos = 0;
        int  pf_sys_boundary = 0;
        bool pf_want_sys_ckpt = false;
        int  pf_next_mid_ckpt = 0;
        std::chrono::steady_clock::time_point pf_tp0;

        bool constraint_enabled() const { return json_constraint.active() && !in_think; }
        bool is_cancelled() const { return job && job->req.is_cancelled && job->req.is_cancelled(); }

        bool emit_token(const Qwen4Tokenizer& tok, int32_t tid, const TokenLogprobInfo* lp = nullptr) {
            if (tok.is_stop(tid)) { st.finish_reason = "stop"; return false; }
            st.pred_n++;
            if (tid == tok.id_think_e) { in_think = false; return true; }
            if (tid == tok.id_think_s) { in_think = true;  return true; }
            if (tid >= 248044 && tid != tok.id_tool_call_s && tid != tok.id_tool_call_e) return true;
            if (!in_think && job->req.has_penalties()) {
                gen_counts[tid]++;
            }
            std::string piece = tok.decode_token(tid);
            if (in_think) {
                st.reasoning += piece;
                if (job->on_delta && !piece.empty()) job->on_delta("", piece);
            } else if (stop_filter.active()) {
                auto sr = stop_filter.push(piece);
                if (sr.stopped) {
                    if (!sr.emit.empty()) {
                        st.content += sr.emit;
                        if (job->on_delta) job->on_delta(sr.emit, "");
                        if (job->req.logprobs && lp) st.logprobs.push_back(*lp);
                    }
                    st.finish_reason = "stop";
                    return false;
                }
                if (json_constraint.active() && !piece.empty()) {
                    json_constraint.advance(piece);
                }
                if (job->req.logprobs && lp) st.logprobs.push_back(*lp);
                if (!sr.emit.empty()) {
                    st.content += sr.emit;
                    if (job->on_delta) job->on_delta(sr.emit, "");
                }
            } else {
                if (json_constraint.active() && !piece.empty()) {
                    json_constraint.advance(piece);
                }
                if (job->req.logprobs && lp) st.logprobs.push_back(*lp);
                st.content += piece;
                if (job->on_delta && !piece.empty()) job->on_delta(piece, "");
            }
            return true;
        }
    };

    Qwen4Engine& eng;
    std::mutex q_mu;
    std::condition_variable q_cv;
    PriorityRequestQueue<std::shared_ptr<PendingJob>> queue;
    ActiveSlot slots[2];
    DraftCostModel draft_cost_model;
    ServerMetrics metrics;
    CompiledGrammarMaskCache grammar_mask_cache;
    PagedKvBlockPool paged_kv;
    int interleave_chunk = 1024;
    int interleave_decode_steps = 2;
    std::vector<float> h_full_logits; // lazily allocated only when constrained top-32 misses
    std::atomic<bool> stop_flag{false};
    std::thread worker;

    explicit ServerScheduler(Qwen4Engine& e) : eng(e), paged_kv(std::max<int32_t>(128, (e.max_ctx * 4) / 64), 64) {
        if (const char* v = std::getenv("HELIOS_PREFILL_CHUNK")) {
            int c = std::atoi(v);
            if (c >= 128 && c <= 4096) interleave_chunk = (c / 64) * 64;
        }
        if (const char* v = std::getenv("HELIOS_INTERLEAVE_CHUNK")) {
            int c = std::atoi(v);
            if (c >= 128 && c <= 4096) interleave_chunk = (c / 64) * 64;
        }
        if (const char* v = std::getenv("HELIOS_INTERLEAVE_DECODE_STEPS")) {
            int d = std::atoi(v);
            if (d >= 1 && d <= 8) interleave_decode_steps = d;
        }
        if (const char* v = std::getenv("HELIOS_MAX_QUEUE_SIZE")) {
            int q = std::atoi(v);
            if (q >= 1 && q <= 4096) queue.max_size = size_t(q);
        }
        slots[0].draft_ctrl.set_cost_model(&draft_cost_model);
        slots[1].draft_ctrl.set_cost_model(&draft_cost_model);
        worker = std::thread([this]() { loop(); });
    }
    ~ServerScheduler() {
        stop_flag = true;
        q_cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    GenStats submit(const GenRequest& req, DeltaCb cb) {
        auto j = std::make_shared<PendingJob>();
        j->req = req;
        j->on_delta = std::move(cb);
        auto fut = j->prom.get_future();
        metrics.requests_total.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(q_mu);
            if (!queue.try_push(req.priority, j)) {
                metrics.requests_overloaded.fetch_add(1, std::memory_order_relaxed);
                GenStats ov{};
                ov.cancelled = true;
                ov.overloaded = true;
                ov.finish_reason = "overloaded";
                return ov;
            }
            metrics.queued_requests.fetch_add(1, std::memory_order_relaxed);
        }
        q_cv.notify_one();
        return fut.get();
    }

    void finish_slot(int sid) {
        auto& s = slots[sid];
        if (!s.st.cancelled) {
            if (!s.stop_filter.pending().empty()) {
                std::string rem = s.stop_filter.flush();
                if (!rem.empty()) {
                    s.st.content += rem;
                    if (s.job && s.job->on_delta) s.job->on_delta(rem, "");
                }
            }
            if (s.st.finish_reason.empty()) {
                s.st.finish_reason = (s.st.pred_n >= s.max_new) ? "length" : "stop";
            }
        } else {
            s.st.finish_reason = "cancelled";
        }
        if (s.tg0.time_since_epoch().count() > 0) {
            s.st.pred_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s.tg0).count();
        }
        int eval_n = std::max(0, s.st.prompt_n - s.st.cached_n);
        fprintf(stderr, "[serve s%d] prompt=%d (cached=%d, eval=%d) %.1f t/s (%.0fms) | gen=%d %.1f t/s (%.0fms) | draft %d/%d (%.1f%%) | steps=%d avgT=%.2f [dr=%.1f fw=%.1f tk=%.1f po=%.1f ms/st] | %s\n",
                sid, s.st.prompt_n, s.st.cached_n, eval_n,
                s.st.prompt_ms > 0 ? eval_n * 1000.0 / s.st.prompt_ms : 0.0, s.st.prompt_ms,
                s.st.pred_n, s.st.pred_ms > 0 ? s.st.pred_n * 1000.0 / s.st.pred_ms : 0.0, s.st.pred_ms,
                s.st.draft_accepted, s.st.draft_n, s.st.draft_n ? 100.0 * s.st.draft_accepted / s.st.draft_n : 0.0,
                s.n_steps, s.n_steps ? double(s.n_t_sum) / s.n_steps : 0.0,
                s.n_steps ? s.t_draft_ms / s.n_steps : 0.0,
                s.n_steps ? s.t_fwd_ms / s.n_steps : 0.0,
                s.n_steps ? s.t_topk_ms / s.n_steps : 0.0,
                s.n_steps ? s.t_post_ms / s.n_steps : 0.0,
                s.st.finish_reason.c_str());
        if (draft_cost_model.total_observations(false) > 0) {
            float sc[DraftCostModel::kMaxSingleDepth + 1];
            draft_cost_model.get_costs(false, sc);
            fprintf(stderr, "[draft-cal] single ms: d0=%.1f", sc[0]);
            for (int d = 1; d <= DraftCostModel::kMaxSingleDepth; ++d) {
                fprintf(stderr, " d%d=%.1f(n=%d)", d, sc[d], draft_cost_model.observations(false, d));
            }
            if (draft_cost_model.total_observations(true) > 0) {
                float dc[DraftCostModel::kMaxDualDepth + 1];
                draft_cost_model.get_costs(true, dc);
                fprintf(stderr, " | dual ms: d0=%.1f d1=%.1f(n=%d) d2=%.1f(n=%d)",
                        dc[0], dc[1], draft_cost_model.observations(true, 1),
                        dc[2], draft_cost_model.observations(true, 2));
            }
            fprintf(stderr, "\n");
        }
        metrics.active_slots.fetch_sub(1, std::memory_order_relaxed);
        metrics.record_completion(s.st);
        s.job->prom.set_value(std::move(s.st));
        s.job.reset();
        s.json_constraint = JsonSchemaState{};
        s.gen_counts.clear();
        s.stop_filter.reset({});
        s.prefilling = false;
        s.pf_prompt_ids.clear();
        s.pf_img_storage.clear();
        s.pf_img_map.clear();
        s.active = false;
        paged_kv.release_slot(sid);
    }

    void cancel_slot(int sid) {
        auto& s = slots[sid];
        s.st.cancelled = true;
        s.st.finish_reason = "cancelled";
        finish_slot(sid);
    }

    // Extract filtered valid top-K candidates for `cst` at `batch_pos` in eng.d_logits (falls back to full-vocab scan only if top-32 has 0 valid tokens!).
    int get_constrained_candidates(const JsonSchemaState& cst, const float* top_val, const int32_t* top_idx,
                                   int batch_pos, bool greedy_only, float out_val[32], int32_t out_idx[32]) {
        int k = TokenConstraintSampler::filter_top32(cst, eng.tokenizer, top_val, top_idx, out_val, out_idx);
        if (k > 0) return k;
        if (int(h_full_logits.size()) < eng.n_vocab) h_full_logits.resize(eng.n_vocab);
        HIP_CHECK(hipMemcpyAsync(h_full_logits.data(), eng.d_logits + size_t(batch_pos) * size_t(eng.n_vocab),
                                 size_t(eng.n_vocab) * sizeof(float), hipMemcpyDeviceToHost, eng.stream));
        HIP_CHECK(hipStreamSynchronize(eng.stream));
        return TokenConstraintSampler::scan_full_vocab_top32_cached(
            grammar_mask_cache, cst, eng.tokenizer, h_full_logits.data(), eng.n_vocab, greedy_only, out_val, out_idx);
    }

    TokenLogprobInfo make_logprob(const float* vals, const int32_t* ids, int n, int32_t chosen_id, int top_n) const {
        return compute_token_logprob_from_topK(vals, ids, n, chosen_id, top_n,
            [this](int32_t tid) { return eng.tokenizer.decode_token(tid); });
    }

    int32_t sample_constrained_pos(ActiveSlot& s, const JsonSchemaState& cst,
                                   const float* top_val, const int32_t* top_idx, int batch_pos,
                                   const std::unordered_map<int32_t, int>* pen_counts = nullptr,
                                   TokenLogprobInfo* lp_out = nullptr) {
        const auto& req = s.job->req;
        float p_val[32]; int32_t p_idx[32];
        const float* pv = top_val;
        const int32_t* pi = top_idx;
        int nk = 32;
        if (req.has_penalties() && pen_counts && !pen_counts->empty()) {
            apply_penalties_topK(pv, pi, nk, req.presence_penalty, req.frequency_penalty, req.repetition_penalty,
                                 *pen_counts, p_val, p_idx);
            pv = p_val; pi = p_idx;
        }
        float c_val[32]; int32_t c_idx[32];
        if (cst.active()) {
            bool greedy = (req.temperature <= 0.0f);
            nk = get_constrained_candidates(cst, pv, pi, batch_pos, greedy, c_val, c_idx);
            if (nk <= 0) {
                int32_t chosen = eng.tokenizer.id_im_end;
                if (lp_out) *lp_out = make_logprob(pv, pi, 32, chosen, req.top_logprobs);
                return chosen;
            }
            pv = c_val; pi = c_idx;
        }
        int32_t chosen = pi[0];
        if (req.temperature > 0.0f) {
            float probs[32];
            int K = Qwen4Engine::build_probs_topK(pv, pi, nk, req.temperature, req.top_k, req.top_p, probs, req.min_p);
            chosen = Qwen4Engine::sample_from_probs(probs, pi, K, s.rng);
        }
        if (lp_out) {
            *lp_out = make_logprob(pv, pi, nk, chosen, req.top_logprobs);
        }
        return chosen;
    }

    void start_job_on_slot(int sid, std::shared_ptr<PendingJob> job,
                           std::vector<int32_t> pre_raw_ids = {}, int sys_boundary_tok = 0) {
        auto& s = slots[sid];
        s.active = true;
        metrics.active_slots.fetch_add(1, std::memory_order_relaxed);
        s.job = std::move(job);
        s.st = GenStats{};
        s.tg0 = std::chrono::steady_clock::time_point{};
        s.rng.seed(s.job->req.seed);
        s.in_think = s.job->req.raw_prompt_mode ? false : s.job->req.enable_thinking;
        s.n_steps = 0; s.n_t_sum = 0; s.t_draft_ms = s.t_fwd_ms = s.t_topk_ms = s.t_post_ms = 0;
        s.draft_ctrl.reset();
        s.gen_counts.clear();
        s.stop_filter.reset(s.job->req.stop);
        eng.resolve_lora(s.job->req, s.lora_idx, s.lora_scale);
        eng.active_lora_idx = s.lora_idx;
        eng.active_lora_scale = s.lora_scale;
        if (s.job->req.response_format_type == "json_object") {
            s.json_constraint = JsonSchemaState(JsonSchemaCompiled::compile_json_object());
        } else if (s.job->req.response_format_type == "json_schema") {
            s.json_constraint = JsonSchemaState(JsonSchemaCompiled::compile_schema(s.job->req.response_format_schema));
        } else if (s.job->req.response_format_type == "regex" && !s.job->req.response_format_regex.empty()) {
            s.json_constraint = JsonSchemaState::from_regex(s.job->req.response_format_regex);
        } else if (!s.job->req.tools.empty() &&
                   (s.job->req.tool_choice == "required" || s.job->req.tool_choice == "function")) {
            s.json_constraint = JsonSchemaState::for_tool_choice(
                s.job->req.tools, s.job->req.tool_choice, s.job->req.tool_choice_name);
        } else {
            s.json_constraint = JsonSchemaState{};
        }

        if (s.is_cancelled()) {
            cancel_slot(sid);
            return;
        }

        std::vector<int32_t> raw_ids = std::move(pre_raw_ids);
        if (raw_ids.empty()) {
            if (s.job->req.raw_prompt_mode) {
                raw_ids = eng.tokenizer.encode(s.job->req.raw_prompt, true);
            } else {
                size_t sys_b = 0;
                std::string prompt_str = format_qwen4_prompt(
                    s.job->req.messages, s.job->req.enable_thinking,
                    s.job->req.tools, s.job->req.tool_choice, s.job->req.tool_choice_name,
                    s.job->req.reasoning_effort, true, &sys_b);
                raw_ids = eng.tokenizer.encode(prompt_str, true);
                if (sys_b > 0 && sys_b < prompt_str.size()) {
                    auto sys_ids = eng.tokenizer.encode(prompt_str.substr(0, sys_b), true);
                    if (sys_ids.size() >= 256 && sys_ids.size() + 4 <= raw_ids.size() &&
                        std::equal(sys_ids.begin(), sys_ids.end(), raw_ids.begin())) {
                        sys_boundary_tok = int(sys_ids.size());
                    }
                }
            }
        }

        // Collect all image URLs in message order and splice ViT embeddings at <|vision_pad|> (248055)!
        std::vector<std::string> all_imgs;
        for (const auto& m : s.job->req.messages) {
            for (const auto& u : m.image_urls) all_imgs.push_back(u);
        }
        std::vector<std::vector<float>> img_emb_storage;
        std::unordered_map<int, const float*> img_emb_map;
        std::vector<int32_t> prompt_ids;
        bool has_images = !all_imgs.empty() && eng.vision.loaded;

        auto tp0 = std::chrono::steady_clock::now();
        if (has_images) {
            size_t img_i = 0;
            prompt_ids.reserve(raw_ids.size() + all_imgs.size() * 260);
            for (int32_t tid : raw_ids) {
                if (tid == 248055 && img_i < all_imgs.size()) {
                    const std::string& url = all_imgs[img_i++];
                    size_t b64_pos = url.find("base64,");
                    if (b64_pos != std::string::npos) {
                        auto raw_bytes = base64_decode(url.substr(b64_pos + 7));
                        std::vector<float> embs;
                        int n_vis = 0;
                        if (eng.vision.encode_image_bytes(raw_bytes, eng.blas, eng.stream, embs, n_vis) && n_vis > 0) {
                            img_emb_storage.push_back(std::move(embs));
                            const float* base_ptr = img_emb_storage.back().data();
                            prompt_ids.push_back(248053); // <|vision_start|>
                            int p0 = int(prompt_ids.size());
                            for (int v = 0; v < n_vis; ++v) {
                                img_emb_map[p0 + v] = base_ptr + size_t(v) * eng.n_embd;
                                prompt_ids.push_back(248056); // <|image_pad|>
                            }
                            prompt_ids.push_back(248054); // <|vision_end|>
                        }
                    }
                } else {
                    prompt_ids.push_back(tid);
                }
            }
        } else {
            prompt_ids = std::move(raw_ids);
        }

        if (prompt_ids.empty()) prompt_ids.push_back(eng.tokenizer.id_im_start);
        if (int(prompt_ids.size()) >= eng.max_ctx - 16) prompt_ids.resize(eng.max_ctx - 16);
        s.st.prompt_n = int(prompt_ids.size());

        int start_pos = 0;
        const bool use_cache = (s.lora_idx < 0) && s.job->req.cache_prompt && !has_images;
        (void)paged_kv.bind_slot_prompt(sid, prompt_ids);
        if (use_cache && !eng.cached_prefix_tokens[sid].empty() &&
            prompt_ids.size() > eng.cached_prefix_tokens[sid].size() &&
            std::equal(eng.cached_prefix_tokens[sid].begin(), eng.cached_prefix_tokens[sid].end(), prompt_ids.begin()))
        {
            eng.restore_prefix_cache(sid);
            start_pos = int(eng.cached_prefix_tokens[sid].size());
            s.st.cached_n = start_pos;
        } else if (use_cache && eng.has_slot1 &&
                   !eng.cached_prefix_tokens[1 - sid].empty() &&
                   prompt_ids.size() > eng.cached_prefix_tokens[1 - sid].size() &&
                   std::equal(eng.cached_prefix_tokens[1 - sid].begin(), eng.cached_prefix_tokens[1 - sid].end(), prompt_ids.begin()) &&
                   eng.clone_prefix_cache_from_peer(sid, 1 - sid))
        {
            start_pos = int(eng.cached_prefix_tokens[sid].size());
            s.st.cached_n = start_pos;
        } else {
            eng.cached_prefix_tokens[sid].clear();
            eng.reset_slot(sid);
        }

        // Tier 1.5: Check in-RAM multi-session snapshot cache before falling back to NVMe DiskStore!
        if (use_cache && eng.ram_cache.enabled) {
            PrefixRamCache::Entry ram_entry;
            if (eng.ram_cache.find_best_prefix(prompt_ids, size_t(start_pos), ram_entry)) {
                if (eng.restore_ram_checkpoint(sid, ram_entry)) {
                    start_pos = int(ram_entry.n_tokens);
                    s.st.cached_n = start_pos;
                }
            }
        }

        // Tier 2: Check persistent NVMe DiskStore for an even longer exact prefix checkpoint!
        if (use_cache && eng.disk_cache.enabled) {
            PrefixDiskCache::Entry disk_entry;
            if (eng.disk_cache.find_best_prefix(prompt_ids, size_t(start_pos), disk_entry)) {
                if (eng.restore_disk_checkpoint(sid, disk_entry)) {
                    start_pos = int(disk_entry.n_tokens);
                    s.st.cached_n = start_pos;
                }
            }
        }

        int total_p = int(prompt_ids.size());
        // Mid-prefill system+tools boundary checkpoint (so fresh sessions sharing system/tools hit cache on turn 1!)
        bool any_ckpt_tier = eng.ram_cache.enabled || (s.job->req.cache_persist && eng.disk_cache.enabled);
        bool want_sys_ckpt = (s.lora_idx < 0 && !has_images && s.job->req.cache_prompt && any_ckpt_tier &&
                              sys_boundary_tok >= 256 && sys_boundary_tok + 4 <= total_p &&
                              start_pos < sys_boundary_tok);
        if (want_sys_ckpt) {
            std::vector<int32_t> sys_slice(prompt_ids.begin(), prompt_ids.begin() + sys_boundary_tok);
            bool in_ram  = !eng.ram_cache.enabled || eng.ram_cache.has_exact_prefix(sys_slice);
            bool in_disk = !(s.job->req.cache_persist && eng.disk_cache.enabled) || eng.disk_cache.has_exact_prefix(sys_slice);
            if (in_ram && in_disk) want_sys_ckpt = false;
        }
        s.pf_prompt_ids    = std::move(prompt_ids);
        s.pf_img_storage   = std::move(img_emb_storage);
        s.pf_img_map       = std::move(img_emb_map);
        s.pf_has_images    = has_images;
        s.pf_start_pos     = start_pos;
        s.pf_off           = start_pos;
        s.pf_last_ckpt_pos = start_pos;
        s.pf_sys_boundary  = sys_boundary_tok;
        s.pf_want_sys_ckpt = want_sys_ckpt;
        s.pf_next_mid_ckpt = (start_pos == 0 && total_p >= 12288) ? 4096 : (start_pos + 16384);
        s.pf_tp0           = tp0;
        s.prefilling       = true;
    }

    // Advance one prefill chunk on slot sid. When other_decoding is true, cap chunk size to
    // interleave_chunk (default 512) so an active streaming decode slot never stalls for seconds!
    void step_prefill_chunk(int sid, bool other_decoding) {
        auto& s = slots[sid];
        eng.active_lora_idx = s.lora_idx;
        eng.active_lora_scale = s.lora_scale;
        int total_p = int(s.pf_prompt_ids.size());

        if (s.is_cancelled()) {
            s.st.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s.pf_tp0).count();
            if (!s.pf_has_images && s.pf_off >= 64) {
                eng.save_prefix_cache(sid);
                if (s.job->req.cache_prompt && (eng.ram_cache.enabled || (s.job->req.cache_persist && eng.disk_cache.enabled)) &&
                    s.pf_off >= 256 && (s.pf_off - s.pf_last_ckpt_pos) >= 256) {
                    eng.save_prefix_checkpoint(sid, s.job->req.cache_persist);
                }
            }
            cancel_slot(sid);
            return;
        }

        if (s.pf_off < total_p) {
            int rem = total_p - s.pf_off;
            int chunk;
            if (other_decoding) {
                int cap = interleave_chunk;
                if (s.pf_off < 2048) {
                    chunk = std::min(rem, std::min(cap, 2048 - s.pf_off));
                } else {
                    chunk = std::min(rem, cap);
                }
                if (rem > chunk && (rem - chunk) < 64 && (s.pf_off >= 2048 || s.pf_off + rem <= 2048)) {
                    chunk = rem;
                }
            } else if (s.pf_off < 2048) {
                chunk = std::min(rem, 2048 - s.pf_off);
            } else {
                // Balanced 128-aligned sparse chunks <= 4096 (4 total chunks for 12.7K, 13 for 50.8K, zero orphan tails!)
                int n_sp = (rem + 4095) / 4096;
                chunk = (n_sp <= 1) ? rem : (((rem + n_sp - 1) / n_sp + 127) / 128) * 128;
                if (chunk > 4096) chunk = 4096;
                if (chunk > rem) chunk = rem;
            }
            // Align chunk end to system+tools boundary so we capture an exact reusable checkpoint!
            if (s.pf_want_sys_ckpt && s.pf_off < s.pf_sys_boundary && s.pf_off + chunk > s.pf_sys_boundary) {
                chunk = s.pf_sys_boundary - s.pf_off;
            }
            bool is_last = (s.pf_off + chunk == total_p);
            bool skip_mtp = (total_p > 4096 && !is_last);
            eng.forward_chunk(s.pf_prompt_ids.data() + s.pf_off, chunk, is_last, false, sid,
                              skip_mtp, s.pf_has_images ? &s.pf_img_map : nullptr, s.pf_off);
            s.pf_off += chunk;
            if (s.pf_want_sys_ckpt && s.pf_off == s.pf_sys_boundary) {
                s.pf_want_sys_ckpt = false;
                if (eng.save_prefix_checkpoint(sid, s.job->req.cache_persist))
                    s.pf_last_ckpt_pos = s.pf_off;
            } else if (s.job->req.cache_prompt && !s.pf_has_images &&
                       (eng.ram_cache.enabled || (s.job->req.cache_persist && eng.disk_cache.enabled)) &&
                       !is_last && s.pf_off >= s.pf_next_mid_ckpt && (total_p - s.pf_off) >= 4096) {
                if (eng.save_prefix_checkpoint(sid, s.job->req.cache_persist))
                    s.pf_last_ckpt_pos = s.pf_off;
                s.pf_next_mid_ckpt = s.pf_off + 16384;
            }
            if (!is_last) return;
        }

        if (s.is_cancelled()) {
            s.st.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s.pf_tp0).count();
            if (!s.pf_has_images && total_p >= 64) {
                eng.save_prefix_cache(sid);
                if (s.job->req.cache_prompt && (eng.ram_cache.enabled || (s.job->req.cache_persist && eng.disk_cache.enabled)) &&
                    total_p >= 256 && (total_p - s.pf_last_ckpt_pos) >= 256) {
                    eng.save_prefix_checkpoint(sid, s.job->req.cache_persist);
                }
            }
            cancel_slot(sid);
            return;
        }

        int32_t first_tok = 0;
        TokenLogprobInfo first_lp;
        const TokenLogprobInfo* first_lp_ptr = nullptr;
        if (!s.constraint_enabled() && !s.job->req.logprobs && !s.job->req.has_penalties() && s.job->req.temperature <= 0.0f) {
            first_tok = eng.sample_greedy();
        } else {
            eng.extract_topk32(eng.n_vocab, 1);
            first_tok = sample_constrained_pos(
                s, s.constraint_enabled() ? s.json_constraint : JsonSchemaState{},
                eng.h_topk_val, eng.h_topk_idx, 0,
                &s.gen_counts,
                s.job->req.logprobs ? &first_lp : nullptr);
            if (s.job->req.logprobs) first_lp_ptr = &first_lp;
        }
        s.st.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s.pf_tp0).count();
        if (s.lora_idx < 0 && !s.pf_has_images && total_p >= 64) {
            eng.save_prefix_cache(sid);
            if (s.job->req.cache_prompt && (eng.ram_cache.enabled || (s.job->req.cache_persist && eng.disk_cache.enabled)) &&
                total_p >= 256 && (total_p - s.pf_last_ckpt_pos) >= 256) {
                eng.save_prefix_checkpoint(sid, s.job->req.cache_persist);
            }
        }

        s.lookup.begin_request(s.pf_prompt_ids.size());
        s.lookup.sync((sid == 0) ? eng.token_history : eng.s1_token_history);

        // Prefill done -> transition slot to DECODING
        s.prefilling = false;
        s.pf_prompt_ids.clear();
        s.pf_img_storage.clear();
        s.pf_img_map.clear();

        int cpos = (sid == 0) ? eng.cur_pos : eng.s1_cur_pos;
        s.max_new = std::max(1, std::min(s.job->req.max_tokens, eng.max_ctx - cpos - 8));
        s.tg0 = std::chrono::steady_clock::now();
        s.cur_tok = first_tok;
        if (!s.emit_token(eng.tokenizer, first_tok, first_lp_ptr) || s.st.pred_n >= s.max_new) {
            finish_slot(sid);
        }
    }

    void verify_slot_logits(
        ActiveSlot& s, const int32_t* batch, int n_draft,
        const float q_probs[Qwen4Engine::MAX_VERIFY][32], const int32_t q_ids[Qwen4Engine::MAX_VERIFY][32], const int q_K[Qwen4Engine::MAX_VERIFY],
        const float* topk_val, const int32_t* topk_idx, int batch_pos_off,
        int& acc_out, int32_t& bonus_out,
        TokenLogprobInfo* lp_out = nullptr)
    {
        const auto& req = s.job->req;
        const bool has_pen = req.has_penalties();
        acc_out = 0;
        // Fast unconstrained + unpenalized path (zero overhead when no response_format constraint or penalties!)
        if (!s.json_constraint.active() && !has_pen) {
            if (req.temperature <= 0.0f) {
                while (acc_out < n_draft && topk_idx[acc_out * 32] == batch[1 + acc_out]) acc_out++;
                bonus_out = topk_idx[acc_out * 32];
            } else {
                std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                bool rejected = false;
                for (int d = 0; d < n_draft; ++d) {
                    float p_probs[32];
                    int p_K = Qwen4Engine::build_probs_top32(topk_val + d * 32, topk_idx + d * 32,
                                                             req.temperature, req.top_k, req.top_p, p_probs, req.min_p);
                    int32_t cand = batch[1 + d];
                    float p_cand = 0.0f, q_cand = 0.0f;
                    for (int j = 0; j < p_K; ++j) if (topk_idx[d * 32 + j] == cand) { p_cand = p_probs[j]; break; }
                    for (int j = 0; j < q_K[d]; ++j) if (q_ids[d][j] == cand) { q_cand = q_probs[d][j]; break; }
                    float alpha_acc = (q_cand > 0.0f) ? std::min(1.0f, p_cand / q_cand) : (p_cand > 0.0f ? 1.0f : 0.0f);
                    if (udist(s.rng) < alpha_acc) {
                        acc_out++;
                    } else {
                        float res_p[32], rsum = 0.0f;
                        for (int j = 0; j < p_K; ++j) {
                            int32_t id = topk_idx[d * 32 + j];
                            float qv = 0.0f;
                            for (int m = 0; m < q_K[d]; ++m) if (q_ids[d][m] == id) { qv = q_probs[d][m]; break; }
                            res_p[j] = std::max(0.0f, p_probs[j] - qv);
                            rsum += res_p[j];
                        }
                        if (rsum > 1e-8f) {
                            for (int j = 0; j < p_K; ++j) res_p[j] /= rsum;
                            bonus_out = Qwen4Engine::sample_from_probs(res_p, topk_idx + d * 32, p_K, s.rng);
                        } else {
                            bonus_out = Qwen4Engine::sample_from_probs(p_probs, topk_idx + d * 32, p_K, s.rng);
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    float p_probs[32];
                    int p_K = Qwen4Engine::build_probs_top32(topk_val + n_draft * 32, topk_idx + n_draft * 32,
                                                             req.temperature, req.top_k, req.top_p, p_probs, req.min_p);
                    bonus_out = Qwen4Engine::sample_from_probs(p_probs, topk_idx + n_draft * 32, p_K, s.rng);
                }
            }
            if (lp_out) {
                for (int d = 0; d < acc_out; ++d) {
                    lp_out[d] = make_logprob(topk_val + d * 32, topk_idx + d * 32, 32, batch[1 + d], req.top_logprobs);
                }
                lp_out[acc_out] = make_logprob(topk_val + acc_out * 32, topk_idx + acc_out * 32, 32, bonus_out, req.top_logprobs);
            }
            return;
        }

        // General path: handles JSON Schema constraints and/or presence/frequency/repetition penalties cleanly inside speculative steps!
        bool sim_think = s.in_think;
        JsonSchemaState sim_cst = s.json_constraint;
        std::unordered_map<int32_t, int> sim_counts;
        if (has_pen) sim_counts = s.gen_counts;
        std::uniform_real_distribution<float> udist(0.0f, 1.0f);
        bool rejected = false;
        bool hit_stop = false;
        const bool greedy = (req.temperature <= 0.0f);

        auto advance_sim = [&](int32_t tid) {
            if (eng.tokenizer.is_stop(tid)) { hit_stop = true; return; }
            if (tid == eng.tokenizer.id_think_e) { sim_think = false; return; }
            if (tid == eng.tokenizer.id_think_s) { sim_think = true; return; }
            if (!sim_think && tid < 248044) {
                if (has_pen) sim_counts[tid]++;
                if (sim_cst.active()) {
                    std::string piece = eng.tokenizer.decode_token(tid);
                    if (!piece.empty()) sim_cst.advance(piece);
                }
            }
        };

        for (int d = 0; d < n_draft; ++d) {
            int32_t cand = batch[1 + d];
            bool use_cst = sim_cst.active() && !sim_think;
            float p_val[32]; int32_t p_idx[32];
            float c_val[32]; int32_t c_idx[32];
            int nk = 32;
            const float* pv = topk_val + d * 32;
            const int32_t* pi = topk_idx + d * 32;
            if (has_pen && !sim_counts.empty()) {
                apply_penalties_topK(pv, pi, nk, req.presence_penalty, req.frequency_penalty, req.repetition_penalty,
                                     sim_counts, p_val, p_idx);
                pv = p_val; pi = p_idx;
            }
            if (use_cst) {
                nk = get_constrained_candidates(sim_cst, pv, pi, batch_pos_off + d, greedy, c_val, c_idx);
                if (nk <= 0) {
                    bonus_out = eng.tokenizer.id_im_end;
                    if (lp_out) lp_out[acc_out] = make_logprob(pv, pi, 32, bonus_out, req.top_logprobs);
                    rejected = true;
                    break;
                }
                pv = c_val; pi = c_idx;
            }
            if (greedy) {
                if (pi[0] == cand) {
                    if (lp_out) lp_out[acc_out] = make_logprob(pv, pi, nk, cand, req.top_logprobs);
                    acc_out++;
                    advance_sim(cand);
                    if (hit_stop) {
                        bonus_out = eng.tokenizer.id_im_end;
                        if (lp_out) lp_out[acc_out] = make_logprob(pv, pi, nk, bonus_out, req.top_logprobs);
                        rejected = true;
                        break;
                    }
                } else {
                    bonus_out = pi[0];
                    if (lp_out) lp_out[acc_out] = make_logprob(pv, pi, nk, bonus_out, req.top_logprobs);
                    rejected = true;
                    break;
                }
            } else {
                float p_probs[32];
                int p_K = Qwen4Engine::build_probs_topK(pv, pi, nk, req.temperature, req.top_k, req.top_p, p_probs, req.min_p);
                float p_cand = 0.0f, q_cand = 0.0f;
                for (int j = 0; j < p_K; ++j) if (pi[j] == cand) { p_cand = p_probs[j]; break; }
                for (int j = 0; j < q_K[d]; ++j) if (q_ids[d][j] == cand) { q_cand = q_probs[d][j]; break; }
                float alpha_acc = (q_cand > 0.0f) ? std::min(1.0f, p_cand / q_cand) : (p_cand > 0.0f ? 1.0f : 0.0f);
                if (udist(s.rng) < alpha_acc) {
                    if (lp_out) lp_out[acc_out] = make_logprob(pv, pi, nk, cand, req.top_logprobs);
                    acc_out++;
                    advance_sim(cand);
                    if (hit_stop) {
                        bonus_out = eng.tokenizer.id_im_end;
                        if (lp_out) lp_out[acc_out] = make_logprob(pv, pi, nk, bonus_out, req.top_logprobs);
                        rejected = true;
                        break;
                    }
                } else {
                    float res_p[32], rsum = 0.0f;
                    for (int j = 0; j < p_K; ++j) {
                        int32_t id = pi[j];
                        float qv = 0.0f;
                        for (int m = 0; m < q_K[d]; ++m) if (q_ids[d][m] == id) { qv = q_probs[d][m]; break; }
                        res_p[j] = std::max(0.0f, p_probs[j] - qv);
                        rsum += res_p[j];
                    }
                    if (rsum > 1e-8f) {
                        for (int j = 0; j < p_K; ++j) res_p[j] /= rsum;
                        bonus_out = Qwen4Engine::sample_from_probs(res_p, pi, p_K, s.rng);
                    } else {
                        bonus_out = Qwen4Engine::sample_from_probs(p_probs, pi, p_K, s.rng);
                    }
                    if (lp_out) lp_out[acc_out] = make_logprob(pv, pi, nk, bonus_out, req.top_logprobs);
                    rejected = true;
                    break;
                }
            }
        }
        if (!rejected) {
            bonus_out = sample_constrained_pos(
                s, sim_think ? JsonSchemaState{} : sim_cst,
                topk_val + n_draft * 32, topk_idx + n_draft * 32, batch_pos_off + n_draft,
                has_pen ? &sim_counts : nullptr,
                lp_out ? &lp_out[acc_out] : nullptr);
        }
    }

    void step_single(int sid) {
        auto& s = slots[sid];
        if (s.is_cancelled()) { cancel_slot(sid); return; }
        eng.active_lora_idx = s.lora_idx;
        eng.active_lora_scale = s.lora_scale;
        eng.last_step_captured_graph = false;
        auto ts0 = std::chrono::steady_clock::now();
        int rem = s.max_new - s.st.pred_n;
        int32_t batch[Qwen4Engine::MAX_VERIFY];
        batch[0] = s.cur_tok;
        float q_probs[Qwen4Engine::MAX_VERIFY][32];
        int32_t q_ids[Qwen4Engine::MAX_VERIFY][32];
        int q_K[Qwen4Engine::MAX_VERIFY] = {};
        int& mlen = (sid == 0) ? eng.mtp_kv_len : eng.s1_mtp_kv_len;
        int saved_mtp = mlen;
        int n_draft = 0;
        bool from_lookup = false;
        bool from_dflash = false;
        int suffix_catchup_from = -1;
        size_t matched_start = ResumePromptLookup::kNoResume;

        const auto& hist = (sid == 0) ? eng.token_history : eng.s1_token_history;
        const bool is_greedy = (s.job->req.temperature <= 0.0f);
        const int cur_slot_pos = (sid == 0) ? eng.cur_pos : eng.s1_cur_pos;

        // 0. Native DFlash2 parallel block-diffusion drafter (7 drafts in 1 parallel pass!)
        if (eng.dflash_enabled && eng.dflash_kv_pos[sid] == cur_slot_pos && rem >= 2 && !s.constraint_enabled()) {
            float td = (s.job->req.temperature > 0.0f) ? (s.job->req.temperature * eng.draft_temp_scale) : 0.0f;
            int max_d = std::min(eng.dflash_ckpt.cfg.num_predict(), rem - 1);
            n_draft = eng.dflash_draft_block(s.cur_tok, max_d, td, s.rng, sid, batch + 1, q_probs, q_ids, q_K);
            from_dflash = (n_draft > 0);
        }

        // 1. Zero-GPU-cost O(1) 3-gram history lookup with resume window (greedy + long-match sampled!)
        int lk = (!from_dflash && !s.constraint_enabled())
               ? s.lookup.propose(hist, s.cur_tok, is_greedy, std::min(Qwen4Engine::MAX_VERIFY - 1, rem - 1), batch + 1, matched_start)
               : 0;
        if (from_dflash) {
            // already proposed by DFlash2
        } else if (lk >= 2) {
            from_lookup = true;
            n_draft = lk;
            for (int d = 0; d < n_draft; ++d) {
                q_ids[d][0] = batch[1 + d];
                q_probs[d][0] = 1.0f;
                q_K[d] = 1;
            }
        } else if (rem >= 2 && eng.has_mtp) {
            // 2. Adaptive-depth lossless-calibrated MTP (GPU-chained single graph for target_d in 2..7!)
            float td = (s.job->req.temperature > 0.0f) ? (s.job->req.temperature * eng.draft_temp_scale) : 0.0f;
            int max_d = std::min(s.constraint_enabled() ? 2 : (Qwen4Engine::MAX_VERIFY - 1), rem - 1);
            int target_d = s.draft_ctrl.choose_depth(max_d, false);

            if (target_d >= 2 && !s.constraint_enabled() && eng.d_draft_tok_emb) {
                int32_t chain_toks[Qwen4Engine::MAX_VERIFY] = {};
                float   chain_confs[Qwen4Engine::MAX_VERIFY] = {};
                eng.mtp_draft_chain_slot(s.cur_tok, target_d, td, s.job->req.top_k, s.job->req.top_p, s.job->req.min_p,
                                         s.rng, sid, chain_toks, q_probs, q_ids, q_K, chain_confs);
                float cum_conf = 1.0f;
                const float step_floor = is_greedy ? 0.25f : 0.34f;
                const float cum_floor  = is_greedy ? 0.10f : 0.18f;
                for (int d = 0; d < target_d; ++d) {
                    int32_t dt = chain_toks[d];
                    float conf = chain_confs[d];
                    batch[1 + d] = dt;
                    n_draft = d + 1;

                    // O(1) MTP-confirmed 4-gram suffix extension after d=0 (0 ms extra draft cost when history & blk.40 agree!)
                    if (d == 0 && conf >= 0.72f && rem >= 4) {
                        int ext_max = std::min(Qwen4Engine::MAX_VERIFY - 2, rem - 2);
                        int ext = s.lookup.propose_after_pair(hist, s.cur_tok, dt, is_greedy, ext_max, batch + 2);
                        if (ext >= 2) {
                            suffix_catchup_from = 1;
                            for (int e = 0; e < ext; ++e) {
                                q_ids[1 + e][0] = batch[2 + e];
                                q_probs[1 + e][0] = 1.0f;
                                q_K[1 + e] = 1;
                            }
                            n_draft = 1 + ext;
                            break;
                        }
                    }

                    // Principled cumulative-survival truncation: keep deep high-confidence code chains up to d=7,
                    // while trimming genuinely uncertain trailing drafts so we never overpay trunk verification.
                    cum_conf *= conf;
                    if (conf < step_floor || (d >= 1 && cum_conf < cum_floor)) break;
                }
            } else {
                int32_t prev_dt = s.cur_tok;
                JsonSchemaState draft_cst = s.constraint_enabled() ? s.json_constraint : JsonSchemaState{};
                float cum_conf = 1.0f;
                const float step_floor = is_greedy ? 0.25f : 0.34f;
                const float cum_floor  = is_greedy ? 0.10f : 0.18f;
                for (int d = 0; d < target_d; ++d) {
                    float conf = 1.0f;
                    int32_t dt = eng.mtp_draft_sampled(prev_dt, td, s.job->req.top_k, s.job->req.top_p,
                                                       s.rng, q_probs[d], q_ids[d], q_K[d], sid, &conf, s.job->req.min_p);
                    batch[1 + d] = dt;
                    n_draft = d + 1;
                    prev_dt = dt;

                    // Stop drafting further if constrained and MTP strayed outside grammar
                    if (draft_cst.active()) {
                        if (!TokenConstraintSampler::token_allowed(draft_cst, eng.tokenizer, dt) || eng.tokenizer.is_stop(dt)) {
                            break;
                        }
                        if (dt < 248044) draft_cst.advance(eng.tokenizer.decode_token(dt));
                    }

                    // O(1) MTP-confirmed 4-gram suffix extension after d=0 (0 ms extra draft cost when history & blk.40 agree!)
                    if (d == 0 && !s.constraint_enabled() && conf >= 0.72f && rem >= 4) {
                        int ext_max = std::min(Qwen4Engine::MAX_VERIFY - 2, rem - 2);
                        int ext = s.lookup.propose_after_pair(hist, s.cur_tok, dt, is_greedy, ext_max, batch + 2);
                        if (ext >= 2) {
                            suffix_catchup_from = 1;
                            for (int e = 0; e < ext; ++e) {
                                q_ids[1 + e][0] = batch[2 + e];
                                q_probs[1 + e][0] = 1.0f;
                                q_K[1 + e] = 1;
                            }
                            n_draft = 1 + ext;
                            break;
                        }
                    }

                    cum_conf *= conf;
                    if (conf < step_floor || (d >= 1 && cum_conf < cum_floor)) break;
                }
            }
        }
        int pos0 = (sid == 0) ? eng.cur_pos : eng.s1_cur_pos;
        int T = 1 + n_draft;
        auto ts1 = std::chrono::steady_clock::now();
        eng.forward_chunk(batch, T, true, true, sid);
        auto ts2 = std::chrono::steady_clock::now();
        eng.extract_topk32(eng.n_vocab, T);
        auto ts3 = std::chrono::steady_clock::now();
        int acc = 0; int32_t bonus = 0;
        TokenLogprobInfo lps[Qwen4Engine::MAX_VERIFY];
        TokenLogprobInfo* lp_ptr = s.job->req.logprobs ? lps : nullptr;
        verify_slot_logits(s, batch, n_draft, q_probs, q_ids, q_K, eng.h_topk_val, eng.h_topk_idx, 0, acc, bonus, lp_ptr);

        s.st.draft_n += n_draft;
        s.st.draft_accepted += acc;
        if (from_dflash) {
            // DFlash2 context KV is updated inside commit_snapshot; keep MTP KV len aligned only if needed
        } else if (from_lookup) {
            s.lookup.observe(matched_start, n_draft, acc);
            if (eng.has_mtp) {
                for (int c = 0; c <= acc; ++c) {
                    eng.mtp_kv_catchup_graphed(c, saved_mtp + c, sid, c == 0);
                }
            }
        } else if (eng.has_mtp) {
            s.draft_ctrl.observe(n_draft, acc);
            if (suffix_catchup_from >= 0) {
                for (int c = suffix_catchup_from; c <= acc; ++c) {
                    eng.mtp_kv_catchup_graphed(c, saved_mtp + c, sid, false);
                }
            } else if (acc == n_draft && n_draft > 0) {
                eng.mtp_kv_catchup_graphed(n_draft, saved_mtp + n_draft, sid, false);
            }
        }
        if (eng.has_mtp) mlen = saved_mtp + acc + 1;
        eng.commit_snapshot(pos0, acc, sid, 0);
        auto ts4 = std::chrono::steady_clock::now();
        double step_ms = std::chrono::duration<double, std::milli>(ts4 - ts0).count();
        if (!eng.last_step_captured_graph && !from_dflash && !from_lookup && suffix_catchup_from < 0 && n_draft >= 0 && n_draft <= DraftCostModel::kMaxSingleDepth) {
            draft_cost_model.observe_step(false, n_draft, float(step_ms));
        }
        s.n_steps++; s.n_t_sum += T;
        s.t_draft_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        s.t_fwd_ms   += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        s.t_topk_ms  += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
        s.t_post_ms  += std::chrono::duration<double, std::milli>(ts4 - ts3).count();

        for (int d = 0; d < acc; ++d) {
            if (!s.emit_token(eng.tokenizer, batch[1 + d], lp_ptr ? &lps[d] : nullptr)) { finish_slot(sid); return; }
        }
        if (s.st.pred_n < s.max_new) {
            if (!s.emit_token(eng.tokenizer, bonus, lp_ptr ? &lps[acc] : nullptr)) { finish_slot(sid); return; }
            s.cur_tok = bonus;
        }
        if (s.st.pred_n >= s.max_new) finish_slot(sid);
    }

    void step_dual() {
        auto& s0 = slots[0]; auto& s1 = slots[1];
        bool c0_cancel = s0.is_cancelled();
        bool c1_cancel = s1.is_cancelled();
        if (c0_cancel || c1_cancel) {
            if (c0_cancel) cancel_slot(0);
            if (c1_cancel) cancel_slot(1);
            if (slots[0].active) step_single(0);
            else if (slots[1].active) step_single(1);
            return;
        }
        int rem0 = s0.max_new - s0.st.pred_n, rem1 = s1.max_new - s1.st.pred_n;
        eng.last_step_captured_graph = false;
        auto ts0 = std::chrono::steady_clock::now();
        int d0_lim = eng.has_mtp ? s0.draft_ctrl.choose_depth(std::min(2, rem0 - 1), true) : 0;
        int d1_lim = eng.has_mtp ? s1.draft_ctrl.choose_depth(std::min(2, rem1 - 1), true) : 0;

        int32_t b0[Qwen4Engine::MAX_VERIFY] = {s0.cur_tok}, b1[Qwen4Engine::MAX_VERIFY] = {s1.cur_tok};
        float qp0[Qwen4Engine::MAX_VERIFY][32], qp1[Qwen4Engine::MAX_VERIFY][32];
        int32_t qi0[Qwen4Engine::MAX_VERIFY][32], qi1[Qwen4Engine::MAX_VERIFY][32];
        int qk0[Qwen4Engine::MAX_VERIFY] = {}, qk1[Qwen4Engine::MAX_VERIFY] = {};
        int saved_m0 = eng.mtp_kv_len, saved_m1 = eng.s1_mtp_kv_len;
        int nd0 = 0, nd1 = 0;
        bool lk0_hit = false, lk1_hit = false;
        size_t ms0 = ResumePromptLookup::kNoResume, ms1 = ResumePromptLookup::kNoResume;

        int lk0 = (!s0.constraint_enabled())
                ? s0.lookup.propose(eng.token_history, s0.cur_tok, s0.job->req.temperature <= 0.0f, std::min(2, rem0 - 1), b0 + 1, ms0) : 0;
        int lk1 = (!s1.constraint_enabled())
                ? s1.lookup.propose(eng.s1_token_history, s1.cur_tok, s1.job->req.temperature <= 0.0f, std::min(2, rem1 - 1), b1 + 1, ms1) : 0;
        if (lk0 >= 2) {
            lk0_hit = true; nd0 = lk0;
            for (int d = 0; d < nd0; ++d) { qi0[d][0] = b0[1 + d]; qp0[d][0] = 1.0f; qk0[d] = 1; }
        }
        if (lk1 >= 2) {
            lk1_hit = true; nd1 = lk1;
            for (int d = 0; d < nd1; ++d) { qi1[d][0] = b1[1 + d]; qp1[d][0] = 1.0f; qk1[d] = 1; }
        }

        if (!lk0_hit && !lk1_hit) {
            int d_both = std::min(d0_lim, d1_lim);
            int32_t dt0 = s0.cur_tok, dt1 = s1.cur_tok;
            if (d_both == 2 && eng.d_draft_tok_emb) {
                int32_t ct0[2], ct1[2];
                float cf0[2], cf1[2];
                eng.mtp_draft_2slot_chain2(
                    dt0, dt1,
                    s0.job->req.temperature, s0.job->req.top_k, s0.job->req.top_p, s0.job->req.min_p, s0.rng,
                    s1.job->req.temperature, s1.job->req.top_k, s1.job->req.top_p, s1.job->req.min_p, s1.rng,
                    ct0, ct1, qp0, qi0, qk0, cf0, qp1, qi1, qk1, cf1);
                b0[1] = ct0[0]; b1[1] = ct1[0];
                dt0 = ct0[0]; dt1 = ct1[0];
                nd0 = 1; nd1 = 1;
                if ((cf0[0] + cf1[0]) >= 0.70f) {
                    b0[2] = ct0[1]; b1[2] = ct1[1];
                    dt0 = ct0[1]; dt1 = ct1[1];
                    nd0 = 2; nd1 = 2;
                }
            } else {
                for (int d = 0; d < d_both; ++d) {
                    eng.mtp_draft_2slot_logits(dt0, dt1);
                    eng.extract_topk32(eng.draft_n_vocab, 2);
                    for (int i = 0; i < 32; ++i) qi0[d][i] = eng.h_draft_to_full[eng.h_topk_idx[i]];
                    for (int i = 0; i < 32; ++i) qi1[d][i] = eng.h_draft_to_full[eng.h_topk_idx[32 + i]];
                    qk0[d] = Qwen4Engine::build_probs_top32(eng.h_topk_val,      qi0[d], s0.job->req.temperature, s0.job->req.top_k, s0.job->req.top_p, qp0[d]);
                    qk1[d] = Qwen4Engine::build_probs_top32(eng.h_topk_val + 32, qi1[d], s1.job->req.temperature, s1.job->req.top_k, s1.job->req.top_p, qp1[d]);
                    dt0 = (s0.job->req.temperature <= 0.0f) ? qi0[d][0] : Qwen4Engine::sample_from_probs(qp0[d], qi0[d], qk0[d], s0.rng);
                    dt1 = (s1.job->req.temperature <= 0.0f) ? qi1[d][0] : Qwen4Engine::sample_from_probs(qp1[d], qi1[d], qk1[d], s1.rng);
                    b0[1 + d] = dt0; b1[1 + d] = dt1;
                    nd0++; nd1++;
                    float c0 = 0.0f, c1 = 0.0f;
                    if (s0.job->req.temperature <= 0.0f) { float cp[32]; Qwen4Engine::build_probs_top32(eng.h_topk_val, qi0[d], 0.7f, 32, 1.0f, cp); c0 = cp[0]; }
                    else { for (int j = 0; j < qk0[d]; ++j) if (qi0[d][j] == dt0) { c0 = qp0[d][j]; break; } }
                    if (s1.job->req.temperature <= 0.0f) { float cp[32]; Qwen4Engine::build_probs_top32(eng.h_topk_val + 32, qi1[d], 0.7f, 32, 1.0f, cp); c1 = cp[0]; }
                    else { for (int j = 0; j < qk1[d]; ++j) if (qi1[d][j] == dt1) { c1 = qp1[d][j]; break; } }
                    if (d == 0 && (c0 + c1) < 0.70f) break;
                }
            }
            if (nd0 == d_both && nd1 == d_both) {
                for (int d = d_both; d < d0_lim; ++d) {
                    dt0 = eng.mtp_draft_sampled(dt0, s0.job->req.temperature, s0.job->req.top_k, s0.job->req.top_p, s0.rng, qp0[d], qi0[d], qk0[d], 0);
                    b0[1 + d] = dt0; nd0++;
                }
                for (int d = d_both; d < d1_lim; ++d) {
                    dt1 = eng.mtp_draft_sampled(dt1, s1.job->req.temperature, s1.job->req.top_k, s1.job->req.top_p, s1.rng, qp1[d], qi1[d], qk1[d], 1);
                    b1[1 + d] = dt1; nd1++;
                }
            }
        } else {
            if (!lk0_hit) {
                int32_t dt0 = s0.cur_tok;
                for (int d = 0; d < d0_lim; ++d) {
                    float c0 = 1.0f;
                    dt0 = eng.mtp_draft_sampled(dt0, s0.job->req.temperature, s0.job->req.top_k, s0.job->req.top_p, s0.rng, qp0[d], qi0[d], qk0[d], 0, &c0);
                    b0[1 + d] = dt0; nd0++;
                    if (d == 0 && c0 < 0.42f) break;
                }
            }
            if (!lk1_hit) {
                int32_t dt1 = s1.cur_tok;
                for (int d = 0; d < d1_lim; ++d) {
                    float c1 = 1.0f;
                    dt1 = eng.mtp_draft_sampled(dt1, s1.job->req.temperature, s1.job->req.top_k, s1.job->req.top_p, s1.rng, qp1[d], qi1[d], qk1[d], 1, &c1);
                    b1[1 + d] = dt1; nd1++;
                    if (d == 0 && c1 < 0.42f) break;
                }
            }
        }

        int pos0 = eng.cur_pos, pos1 = eng.s1_cur_pos;
        int T0 = 1 + nd0, T1 = 1 + nd1, T = T0 + T1;
        auto ts1 = std::chrono::steady_clock::now();
        eng.forward_2slot(b0, T0, b1, T1);
        auto ts2 = std::chrono::steady_clock::now();

        eng.extract_topk32(eng.n_vocab, T);
        auto ts3 = std::chrono::steady_clock::now();

        int acc0 = 0, acc1 = 0; int32_t bon0 = 0, bon1 = 0;
        TokenLogprobInfo lps0[Qwen4Engine::MAX_VERIFY], lps1[Qwen4Engine::MAX_VERIFY];
        TokenLogprobInfo* lp0 = s0.job->req.logprobs ? lps0 : nullptr;
        TokenLogprobInfo* lp1 = s1.job->req.logprobs ? lps1 : nullptr;
        verify_slot_logits(s0, b0, nd0, qp0, qi0, qk0, eng.h_topk_val,           eng.h_topk_idx,           0,  acc0, bon0, lp0);
        verify_slot_logits(s1, b1, nd1, qp1, qi1, qk1, eng.h_topk_val + T0 * 32, eng.h_topk_idx + T0 * 32, T0, acc1, bon1, lp1);

        s0.st.draft_n += nd0; s0.st.draft_accepted += acc0;
        s1.st.draft_n += nd1; s1.st.draft_accepted += acc1;

        if (lk0_hit) {
            s0.lookup.observe(ms0, nd0, acc0);
            if (eng.has_mtp) for (int c = 0; c <= acc0; ++c) eng.mtp_kv_catchup_graphed(c, saved_m0 + c, 0, c == 0);
        } else if (eng.has_mtp) {
            s0.draft_ctrl.observe(nd0, acc0);
            if (acc0 == nd0 && nd0 > 0) eng.mtp_kv_catchup_graphed(nd0, saved_m0 + nd0, 0, false);
        }
        if (lk1_hit) {
            s1.lookup.observe(ms1, nd1, acc1);
            if (eng.has_mtp) {
                for (int c = 0; c <= acc1; ++c) {
                    if (c == 0) eng.mtp_kv_catchup_from_dev(eng.d_tok_emb + size_t(T0) * eng.n_embd, eng.s1_mtp_h, saved_m1, 1);
                    else eng.mtp_kv_catchup_graphed(T0 + c, saved_m1 + c, 1, false);
                }
            }
        } else if (eng.has_mtp) {
            s1.draft_ctrl.observe(nd1, acc1);
            if (acc1 == nd1 && nd1 > 0) eng.mtp_kv_catchup_graphed(T0 + nd1, saved_m1 + nd1, 1, false);
        }
        if (eng.has_mtp) {
            eng.mtp_kv_len    = saved_m0 + acc0 + 1;
            eng.s1_mtp_kv_len = saved_m1 + acc1 + 1;
        }
        eng.commit_snapshot(pos0, acc0, 0, 0);
        eng.commit_snapshot(pos1, acc1, 1, T0);
        auto ts4 = std::chrono::steady_clock::now();
        double dual_step_ms = std::chrono::duration<double, std::milli>(ts4 - ts0).count();
        if (!eng.last_step_captured_graph && !lk0_hit && !lk1_hit && nd0 == nd1 && nd0 >= 0 && nd0 <= DraftCostModel::kMaxDualDepth) {
            draft_cost_model.observe_step(true, nd0, float(dual_step_ms));
        }
        double d_dr = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        double d_fw = std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        double d_tk = std::chrono::duration<double, std::milli>(ts3 - ts2).count();
        double d_po = std::chrono::duration<double, std::milli>(ts4 - ts3).count();
        s0.n_steps++; s0.n_t_sum += T0; s0.t_draft_ms += d_dr; s0.t_fwd_ms += d_fw; s0.t_topk_ms += d_tk; s0.t_post_ms += d_po;
        s1.n_steps++; s1.n_t_sum += T1; s1.t_draft_ms += d_dr; s1.t_fwd_ms += d_fw; s1.t_topk_ms += d_tk; s1.t_post_ms += d_po;

        auto emit_both = [&](int sid, const int32_t* b, int acc, int32_t bon, const TokenLogprobInfo* lp) {
            auto& s = slots[sid];
            for (int d = 0; d < acc; ++d) {
                if (!s.emit_token(eng.tokenizer, b[1 + d], lp ? &lp[d] : nullptr)) { finish_slot(sid); return; }
            }
            if (s.st.pred_n < s.max_new) {
                if (!s.emit_token(eng.tokenizer, bon, lp ? &lp[acc] : nullptr)) { finish_slot(sid); return; }
                s.cur_tok = bon;
            }
            if (s.st.pred_n >= s.max_new) finish_slot(sid);
        };
        emit_both(0, b0, acc0, bon0, lp0);
        emit_both(1, b1, acc1, bon1, lp1);
    }

    void loop() {
        const int n_slots = eng.has_slot1 ? 2 : 1;
        while (!stop_flag) {
            // Pull waiting jobs into optimal free slot(s) using prefix-aware routing!
            // Matching prefixes always hit their cached slot; misses land on the slot with the
            // smallest cached prefix so short unrelated calls never evict a 100K+ Hermes session.
            while (true) {
                bool active_arr[2] = {slots[0].active, slots[1].active};
                bool any_free = (!active_arr[0]) || (n_slots > 1 && !active_arr[1]);
                if (!any_free) break;
                std::shared_ptr<PendingJob> j;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    if (queue.pop_highest(j)) {
                        metrics.queued_requests.fetch_sub(1, std::memory_order_relaxed);
                    }
                }
                if (!j) break;
                if (j->req.is_cancelled && j->req.is_cancelled()) {
                    GenStats cst{};
                    cst.cancelled = true;
                    cst.finish_reason = "cancelled";
                    metrics.record_completion(cst);
                    j->prom.set_value(std::move(cst));
                    continue;
                }
                bool has_imgs = false;
                if (!j->req.raw_prompt_mode && eng.vision.loaded) {
                    for (const auto& m : j->req.messages) {
                        if (!m.image_urls.empty()) { has_imgs = true; break; }
                    }
                }
                std::vector<int32_t> raw_ids;
                int sys_tok = 0;
                if (j->req.raw_prompt_mode) {
                    raw_ids = eng.tokenizer.encode(j->req.raw_prompt, true);
                } else {
                    size_t sys_b = 0;
                    std::string prompt_str = format_qwen4_prompt(
                        j->req.messages, j->req.enable_thinking,
                        j->req.tools, j->req.tool_choice, j->req.tool_choice_name,
                        j->req.reasoning_effort, true, &sys_b);
                    raw_ids = eng.tokenizer.encode(prompt_str, true);
                    if (!has_imgs && sys_b > 0 && sys_b < prompt_str.size()) {
                        auto sys_ids = eng.tokenizer.encode(prompt_str.substr(0, sys_b), true);
                        if (sys_ids.size() >= 256 && sys_ids.size() + 4 <= raw_ids.size() &&
                            std::equal(sys_ids.begin(), sys_ids.end(), raw_ids.begin())) {
                            sys_tok = int(sys_ids.size());
                        }
                    }
                }
                int sid = select_best_free_slot(raw_ids, has_imgs, active_arr, eng.cached_prefix_tokens, n_slots);
                if (sid < 0) sid = active_arr[0] ? 1 : 0;
                start_job_on_slot(sid, std::move(j), std::move(raw_ids), sys_tok);
            }
            if (!slots[0].active && !slots[1].active) {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&]() { return stop_flag || !queue.empty(); });
                continue;
            }
            if (slots[0].active && slots[1].active) {
                bool p0 = slots[0].prefilling, p1 = slots[1].prefilling;
                if (!p0 && !p1) {
                    if (slots[0].lora_idx == slots[1].lora_idx &&
                        std::fabs(slots[0].lora_scale - slots[1].lora_scale) < 1e-6f) {
                        eng.active_lora_idx = slots[0].lora_idx;
                        eng.active_lora_scale = slots[0].lora_scale;
                        step_dual();
                    } else {
                        step_single(0);
                        if (slots[1].active && !slots[1].prefilling) step_single(1);
                    }
                } else if (p0 && p1) {
                    // Both slots prefilling: advance slot 0 at full chunk size so decode starts ASAP
                    step_prefill_chunk(0, false);
                } else {
                    // Interleave 1 capped prefill chunk with N decode steps on the live streaming slot!
                    int pf_sid  = p0 ? 0 : 1;
                    int dec_sid = p0 ? 1 : 0;
                    step_prefill_chunk(pf_sid, true);
                    if (slots[pf_sid].prefilling) {
                        // Drain async prefill chunk so decode step timers & DraftCostModel stay clean
                        HIP_CHECK(hipStreamSynchronize(eng.stream));
                        for (int d = 0; d < interleave_decode_steps && slots[dec_sid].active && !slots[dec_sid].prefilling; ++d) {
                            step_single(dec_sid);
                        }
                    }
                }
            } else {
                int sid = slots[0].active ? 0 : 1;
                if (slots[sid].prefilling) step_prefill_chunk(sid, false);
                else step_single(sid);
            }
        }
    }
};

} // namespace halo

int main(int argc, char** argv) {
    std::string main_gguf   = "/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    std::string ple_gguf    = "/models/unsloth/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file";
    std::string mmproj_gguf = "/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf";
    std::string mtp_gguf;
    bool do_verify = true, do_bench = false, do_decode_bench = false, do_serve = false, do_microprof = false;
    std::string host = "0.0.0.0";
    std::string model_alias = "helios";
    std::string default_reasoning_effort = "low";
    int port = 8096;
    int max_ctx_len = 262144;
    int dense_q4_mode = 1; // 0=none, 1=HALO_Q4_1 (gs=32 asym, verified 95% GSM8K!), 2=HALO_Q4_0, 3=HALO_Q4_1_64
    uint32_t dense_mask = 0xFDu; // GDN(q4_1_64) + QSA/MoE_sh/PLE/HC_up(q4_1) + F16 rtr + blk.40 (HC w_down_inj lossless Q8_0!)
    int draft_vocab_n = 65536;
    int moe_q4_mode = 3; // 0=none (UD-Q4_K_XL / Q8_0), 1=HALO_Q4_1, 2=HALO_Q4_0, 3=HALO_Q4_1_64 (4.50 bpw asym)
    int lm_q4_mode = 3;  // 0=none (Q6_K / Q8_0), 1=HALO_Q4_1, 2=HALO_Q4_0, 3=HALO_Q4_1_64
    std::string quant_profile = "q4";
    bool quant_profile_explicit = false;
    int dory_loops_override = 0;
    std::string dory_kv_mode_override;
    std::string ple_mode_str = "ram";
    size_t ple_cache_mb = 512;
    bool ple_use_uring = true;
    bool moe_offload_enabled = false;
    double moe_cache_gb = 10.0;
    std::string moe_cache_file;
    bool moe_prefetch = true;
    size_t cache_ram_mb = 1024;
    bool kv_q8 = false;
    std::string cache_disk_dir;
    double cache_disk_gb = 32.0;
    std::vector<halo::LoraCliSpec> lora_specs;
    auto apply_quant_profile = [&](const std::string& p) {
        quant_profile = p;
        quant_profile_explicit = true;
        if (p == "q4") {
            dense_q4_mode = 1; moe_q4_mode = 3; lm_q4_mode = 3;
        } else if (p == "q4-fast") {
            dense_q4_mode = 1; moe_q4_mode = 4; lm_q4_mode = 3;
        } else if (p == "hybrid") {
            dense_q4_mode = 0; moe_q4_mode = 3; lm_q4_mode = 0;
        } else if (p == "q8") {
            dense_q4_mode = 0; moe_q4_mode = 0; lm_q4_mode = 0;
        }
    };
    auto getenv_helios = [](const char* primary, const char* legacy) -> const char* {
        if (const char* v = std::getenv(primary)) return v;
        return std::getenv(legacy);
    };
    if (const char* env_ctx = getenv_helios("HELIOS_CTX", "HALO_CTX")) max_ctx_len = std::max(2048, std::atoi(env_ctx));
    if (const char* env_re = getenv_helios("HELIOS_REASONING_EFFORT", "HALO_REASONING_EFFORT")) {
        std::string norm = halo::normalize_qwen4_reasoning_effort(env_re);
        if (!norm.empty()) default_reasoning_effort = norm;
    }
    if (const char* env_qp = getenv_helios("HELIOS_QUANT_PROFILE", "HALO_QUANT_PROFILE")) apply_quant_profile(env_qp);
    if (const char* env_pm = getenv_helios("HELIOS_PLE_MODE", "HALO_PLE_MODE")) ple_mode_str = env_pm;
    if (const char* env_pc = getenv_helios("HELIOS_PLE_CACHE_MB", "HALO_PLE_CACHE_MB")) ple_cache_mb = size_t(std::max(0, std::atoi(env_pc)));
    if (const char* env_pb = getenv_helios("HELIOS_PLE_IO_BACKEND", "HALO_PLE_IO_BACKEND")) ple_use_uring = (std::string(env_pb) != "pread");
    if (const char* env_mo = getenv_helios("HELIOS_MOE_OFFLOAD", "HALO_MOE_OFFLOAD")) moe_offload_enabled = (std::string(env_mo) == "nvme" || std::string(env_mo) == "1" || std::string(env_mo) == "on");
    if (const char* env_mg = getenv_helios("HELIOS_MOE_CACHE_GB", "HALO_MOE_CACHE_GB")) moe_cache_gb = std::atof(env_mg);
    if (const char* env_mf = getenv_helios("HELIOS_MOE_CACHE_FILE", "HALO_MOE_CACHE_FILE")) moe_cache_file = env_mf;
    if (const char* env_mp = getenv_helios("HELIOS_MOE_PREFETCH", "HALO_MOE_PREFETCH")) moe_prefetch = (std::atoi(env_mp) != 0);
    if (const char* env_crm = getenv_helios("HELIOS_CACHE_RAM_MB", "HALO_CACHE_RAM_MB")) cache_ram_mb = size_t(std::max(0, std::atoi(env_crm)));
    if (const char* env_kvq = getenv_helios("HELIOS_KV_QUANT", "HALO_KV_QUANT")) kv_q8 = (std::string(env_kvq) == "q8_0" || std::string(env_kvq) == "q8");
    if (const char* env_cd = getenv_helios("HELIOS_CACHE_DISK", "HALO_CACHE_DISK")) cache_disk_dir = env_cd;
    if (const char* env_cb = getenv_helios("HELIOS_CACHE_DISK_GB", "HALO_CACHE_DISK_GB")) cache_disk_gb = std::atof(env_cb);
    if (const char* env_lr = getenv_helios("HELIOS_LORA", "HALO_LORA")) {
        std::stringstream ss(env_lr);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) lora_specs.push_back(halo::parse_lora_cli_spec(item));
        }
    }
    float draft_t_scale = 0.88f;
    // Configurable embedded XDNA2 NPU supporting models (CLI flags or HELIOS_NPU_* / legacy HALO_NPU_* env vars)
    halo::npu::NpuConfig npu_cfg;
    std::string npu_models_csv;
    std::string npu_ttl_csv;
    if (const char* env_m = getenv_helios("HELIOS_NPU_MODELS", "HALO_NPU_MODELS")) npu_models_csv = env_m;
    if (const char* env_t = getenv_helios("HELIOS_NPU_TTL", "HALO_NPU_TTL")) npu_ttl_csv = env_t;
    if (const char* env_d = getenv_helios("HELIOS_NPU_DIR", "HALO_NPU_DIR")) npu_cfg.models_dir = env_d;
    if (const char* env_k = getenv_helios("HELIOS_NPU_KERNELS_DIR", "HALO_NPU_KERNELS_DIR")) npu_cfg.kernels_dir = env_k;
    if (const char* env_p = getenv_helios("HELIOS_NPU_PIN_FCLK", "HALO_NPU_PIN_FCLK")) npu_cfg.pin_fclk = (std::atoi(env_p) != 0);
    bool npu_isolated = false;
    if (const char* env_i = getenv_helios("HELIOS_NPU_ISOLATED", "HALO_NPU_ISOLATED")) npu_isolated = (std::atoi(env_i) != 0);
    bool npu_worker_mode = false;
    std::string npu_sock_path;
    int npu_soak_iters = 0;
    bool npu_embed_verify = false;
    bool npu_rerank_verify = false;
    bool npu_phase2_verify = false;
    std::string mirage_weights_path;
    if (const char* env_mw = getenv_helios("HELIOS_MIRAGE_WEIGHTS", "HALO_MIRAGE_WEIGHTS")) mirage_weights_path = env_mw;
    std::string dflash_dir;
    if (const char* env_df = getenv_helios("HELIOS_DFLASH_DIR", "HALO_DFLASH_DIR")) dflash_dir = env_df;
    if (const char* env_mtp = getenv_helios("HELIOS_MTP_PATH", "HALO_MTP_PATH")) mtp_gguf = env_mtp;
    std::string hub_config_path;
    if (const char* env_hc = getenv_helios("HELIOS_CONFIG", "HALO_CONFIG")) hub_config_path = env_hc;
    std::string ui_dir_path;
    if (const char* env_ui = getenv_helios("HELIOS_UI_DIR", "HALO_UI_DIR")) ui_dir_path = env_ui;
    int dflash_quant_opt = 2; // default: q4 (HALO_Q4_1 gs=32) for ~4x faster draft!
    float dflash_conf_opt = 0.45f;
    std::string mirage_describe_img;
    std::string mirage_bench_img;
    bool mirage_masks_opt = true;
    bool mirage_ocr_opt = true;
    int mirage_bench_frames = 10;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) main_gguf = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_gguf = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_gguf = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_gguf = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
        else if (a == "--dflash-quant" && i + 1 < argc) {
            std::string q = argv[++i];
            if (q == "bf16" || q == "f16") dflash_quant_opt = 0;
            else if (q == "q8" || q == "q8_0") dflash_quant_opt = 1;
            else dflash_quant_opt = 2;
        }
        else if (a == "--dflash-conf" && i + 1 < argc) dflash_conf_opt = std::atof(argv[++i]);
        else if (a == "--dory-loops" && i + 1 < argc) dory_loops_override = std::atoi(argv[++i]);
        else if (a == "--dory-kv-mode" && i + 1 < argc) dory_kv_mode_override = argv[++i];
        else if (a == "--bench") do_bench = true;
        else if (a == "--microprof") { do_microprof = true; do_verify = false; }
        else if (a == "--decode-bench") do_decode_bench = true;
        else if (a == "--no-verify") do_verify = false;
        else if (a == "--serve") { do_serve = true; do_verify = false; }
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if ((a == "--ctx" || a == "--ctx-size") && i + 1 < argc) max_ctx_len = std::max(2048, std::atoi(argv[++i]));
        else if (a == "--reasoning-effort" && i + 1 < argc) {
            std::string norm = halo::normalize_qwen4_reasoning_effort(argv[++i]);
            if (!norm.empty()) default_reasoning_effort = norm;
        }
        else if (a == "--alias" && i + 1 < argc) model_alias = argv[++i];
        else if (a == "--npu-models" && i + 1 < argc) npu_models_csv = argv[++i];
        else if (a == "--npu-ttl" && i + 1 < argc) npu_ttl_csv = argv[++i];
        else if (a == "--npu-dir" && i + 1 < argc) npu_cfg.models_dir = argv[++i];
        else if (a == "--npu-kernels-dir" && i + 1 < argc) npu_cfg.kernels_dir = argv[++i];
        else if (a == "--npu-device" && i + 1 < argc) npu_cfg.device_path = argv[++i];
        else if (a == "--npu-pin-fclk") npu_cfg.pin_fclk = true;
        else if (a == "--npu-isolated") npu_isolated = true;
        else if (a == "--npu-worker") { npu_worker_mode = true; do_verify = false; }
        else if (a == "--npu-sock" && i + 1 < argc) npu_sock_path = argv[++i];
        else if (a == "--npu-soak" && i + 1 < argc) { npu_soak_iters = std::atoi(argv[++i]); do_verify = false; }
        else if (a == "--npu-embed-verify") { npu_embed_verify = true; do_verify = false; }
        else if (a == "--npu-rerank-verify") { npu_rerank_verify = true; do_verify = false; }
        else if (a == "--npu-phase2-verify") { npu_phase2_verify = true; do_verify = false; }
        else if (a == "--quant-profile" && i + 1 < argc) {
            apply_quant_profile(argv[++i]);
        }
        else if (a == "--ple-mode" && i + 1 < argc) {
            ple_mode_str = argv[++i];
        }
        else if (a == "--ple-cache-mb" && i + 1 < argc) {
            ple_cache_mb = size_t(std::max(0, std::atoi(argv[++i])));
        }
        else if (a == "--ple-io-backend" && i + 1 < argc) {
            std::string b = argv[++i];
            ple_use_uring = (b != "pread");
        }
        else if (a == "--moe-offload" && i + 1 < argc) {
            std::string m = argv[++i];
            moe_offload_enabled = (m == "nvme" || m == "1" || m == "on" || m == "true");
        }
        else if (a == "--moe-cache-gb" && i + 1 < argc) {
            moe_cache_gb = std::atof(argv[++i]);
        }
        else if (a == "--moe-cache-file" && i + 1 < argc) {
            moe_cache_file = argv[++i];
        }
        else if (a == "--moe-prefetch" && i + 1 < argc) {
            moe_prefetch = (std::atoi(argv[++i]) != 0);
        }
        else if (a == "--cache-ram-mb" && i + 1 < argc) {
            cache_ram_mb = size_t(std::max(0, std::atoi(argv[++i])));
        }
        else if (a == "--kv-quant" && i + 1 < argc) {
            std::string m = argv[++i];
            kv_q8 = (m == "q8_0" || m == "q8");
        }
        else if (a == "--cache-disk" && i + 1 < argc) {
            cache_disk_dir = argv[++i];
        }
        else if (a == "--cache-disk-gb" && i + 1 < argc) {
            cache_disk_gb = std::atof(argv[++i]);
        }
        else if (a == "--lora" && i + 1 < argc) {
            lora_specs.push_back(halo::parse_lora_cli_spec(argv[++i]));
        }
        else if (a == "--dense-quant" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "none" || m == "q8_0") dense_q4_mode = 0;
            else if (m == "q4_1") dense_q4_mode = 1;
            else if (m == "q4_0") dense_q4_mode = 2;
            else if (m == "q4_1_64") dense_q4_mode = 3;
            else if (m == "q4_0_64") dense_q4_mode = 4;
        }
        else if (a == "--dense-mask" && i + 1 < argc) {
            dense_mask = uint32_t(std::strtoul(argv[++i], nullptr, 0));
        }
        else if (a == "--draft-vocab" && i + 1 < argc) {
            draft_vocab_n = std::atoi(argv[++i]);
        }
        else if (a == "--draft-temp-scale" && i + 1 < argc) {
            draft_t_scale = float(std::atof(argv[++i]));
        }
        else if (a == "--moe-quant" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "none") moe_q4_mode = 0;
            else if (m == "q4_1") moe_q4_mode = 1;
            else if (m == "q4_0") moe_q4_mode = 2;
            else if (m == "q4_1_64") moe_q4_mode = 3;
            else if (m == "q4_0_64") moe_q4_mode = 4;
        }
        else if (a == "--lm-quant" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "none") lm_q4_mode = 0;
            else if (m == "q4_1") lm_q4_mode = 1;
            else if (m == "q4_0") lm_q4_mode = 2;
            else if (m == "q4_1_64") lm_q4_mode = 3;
            else if (m == "q4_0_64") lm_q4_mode = 4;
        }
        else if (a == "--moe-q8" && i + 1 < argc) {
            ++i;
        }
        else if (a == "--mirage-weights" && i + 1 < argc) mirage_weights_path = argv[++i];
        else if (a == "--mirage-describe" && i + 1 < argc) { mirage_describe_img = argv[++i]; do_verify = false; }
        else if (a == "--mirage-bench" && i + 1 < argc) { mirage_bench_img = argv[++i]; do_verify = false; }
        else if (a == "--mirage-masks" && i + 1 < argc) mirage_masks_opt = (std::atoi(argv[++i]) != 0);
        else if (a == "--mirage-ocr" && i + 1 < argc) mirage_ocr_opt = (std::atoi(argv[++i]) != 0);
        else if (a == "--mirage-frames" && i + 1 < argc) mirage_bench_frames = std::max(1, std::atoi(argv[++i]));
        else if (a == "--config" && i + 1 < argc) hub_config_path = argv[++i];
        else if (a == "--ui-dir" && i + 1 < argc) ui_dir_path = argv[++i];
    }

    // Standalone Mirage GPU CLI modes (--mirage-describe / --mirage-bench) skip loading 35B Qwen4!
    if (!mirage_describe_img.empty() || !mirage_bench_img.empty()) {
        if (mirage_weights_path.empty()) {
            fprintf(stderr, "[helios-mirage-hip] ERROR: --mirage-weights <dir> is required\n");
            return 1;
        }
        halo::mirage::MirageHipEngine meng;
        if (!meng.load(mirage_weights_path)) return 2;
        if (!mirage_describe_img.empty()) {
            halo::mirage::MirageRgbImage img;
            if (!halo::mirage::load_image_file(mirage_describe_img, img)) {
                fprintf(stderr, "[helios-mirage-hip] ERROR: failed to load image %s\n", mirage_describe_img.c_str());
                return 3;
            }
            halo::mirage::MirageDescribeOptions opts;
            opts.include_masks = mirage_masks_opt;
            opts.include_ocr = mirage_ocr_opt;
            auto rec = meng.process_image(img, opts);
            printf("%s\n", halo::mirage::serialize_vision_record_json(rec).c_str());
            return 0;
        }
        if (!mirage_bench_img.empty()) {
            halo::mirage::MirageRgbImage img;
            if (!halo::mirage::load_image_file(mirage_bench_img, img)) {
                fprintf(stderr, "[helios-mirage-hip] ERROR: failed to load image %s\n", mirage_bench_img.c_str());
                return 3;
            }
            meng.run_benchmark(img, mirage_bench_frames);
            return 0;
        }
    }

    // Mirage-only HTTP server mode (--serve --mirage-weights <dir> --model none)
    if (do_serve && !mirage_weights_path.empty() && main_gguf == "none") {
        halo::mirage::MirageHipEngine meng;
        if (!meng.load(mirage_weights_path)) return 2;
        halo::OpenAIServer srv;
        srv.model_name = "none";
        srv.mirage_enabled = true;
        srv.mirage_vision_handler = [&](const std::string& p, const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return halo::mirage::handle_mirage_http_request(meng, p, hdrs, b);
        };
        srv.serve(host, port);
        return 0;
    }

    halo::npu::NpuManager npu_mgr;
    halo::npu::NpuSupervisor npu_sup;
    npu_cfg.requested_models = halo::npu::NpuManager::parse_model_list(npu_models_csv);
    if (!npu_ttl_csv.empty()) {
        bool ttl_ok = true;
        npu_cfg.model_ttls = halo::npu::NpuManager::parse_ttl_spec(npu_ttl_csv, &ttl_ok);
        if (!ttl_ok) {
            fprintf(stderr, "[helios] WARNING: some entries in --npu-ttl '%s' were invalid and ignored\n", npu_ttl_csv.c_str());
        }
    }

    // Isolated supervised child worker mode: skips ALL GPU/ROCm init, owns only /dev/accel/accel0!
    if (npu_worker_mode) {
        if (npu_sock_path.empty()) npu_sock_path = halo::npu::NpuSupervisor::default_socket_path();
        if (!npu_mgr.init(npu_cfg)) {
            fprintf(stderr, "[helios-npu-worker] FATAL: NPU worker initialization failed\n");
            return 2;
        }
        static halo::npu::NpuWorkerServer* g_worker = nullptr;
        halo::npu::NpuWorkerServer worker;
        g_worker = &worker;
        std::signal(SIGTERM, [](int) { if (g_worker) g_worker->stop_flag.store(true); });
        std::signal(SIGINT,  [](int) { if (g_worker) g_worker->stop_flag.store(true); });
        int rc = worker.serve(npu_sock_path, [&](const std::string& m, const std::string& p, const std::string& b) {
            return halo::OpenAIServer::handle_npu_request(npu_mgr, m, p, b);
        });
        npu_mgr.shutdown();
        return rc;
    }

    if (!npu_cfg.requested_models.empty()) {
        if (npu_isolated && do_serve && npu_soak_iters == 0) {
            std::string sock = npu_sock_path.empty() ? halo::npu::NpuSupervisor::default_socket_path() : npu_sock_path;
            std::vector<std::string> child_args = {
                argv[0], "--npu-worker", "--npu-sock", sock,
                "--npu-models", npu_models_csv,
                "--npu-dir", npu_cfg.models_dir,
                "--npu-kernels-dir", npu_cfg.kernels_dir,
                "--npu-device", npu_cfg.device_path
            };
            if (npu_cfg.pin_fclk) child_args.push_back("--npu-pin-fclk");
            if (!npu_ttl_csv.empty()) {
                child_args.push_back("--npu-ttl");
                child_args.push_back(npu_ttl_csv);
            }
            if (!npu_sup.start(child_args, npu_cfg.requested_models, sock)) {
                fprintf(stderr, "[helios] FATAL: failed to start isolated NPU worker\n");
                return 2;
            }
        } else if (!npu_mgr.init(npu_cfg)) {
            fprintf(stderr, "[helios] FATAL: embedded NPU initialization failed\n");
            return 2;
        }
    }

    if (npu_soak_iters > 0) {
        std::string xcl = npu_cfg.kernels_dir + "/gemm_bf16_512x1024x1024.xclbin";
        std::string ins = npu_cfg.kernels_dir + "/gemm_bf16_512x1024x1024.insts.bin";
        auto sr = npu_mgr.device.run_gemm_soak(xcl, ins, "MLIR_AIE", 512, 1024, 1024, npu_soak_iters);
        fprintf(stderr, "[helios-npu soak] ok=%s iters=%d avg=%.3f ms throughput=%.1f GOPS max_err=%.5f (%s)\n",
                sr.ok ? "YES" : "NO", sr.iters, sr.avg_ms, sr.gops, sr.max_abs_err, sr.message.c_str());
        npu_mgr.shutdown();
        return sr.ok ? 0 : 1;
    }

    if (npu_embed_verify) {
        if (!npu_mgr.embed_model || !npu_mgr.embed_model->loaded) {
            fprintf(stderr, "[helios-npu embed-verify] ERROR: qwen3-embedding-0.6b GGUF not loaded\n");
            npu_mgr.shutdown();
            return 1;
        }
        auto& em = *npu_mgr.embed_model;
        std::vector<std::string> texts = {
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What is the AMD Strix Halo XDNA2 NPU architecture?",
            "AMD Strix Halo integrates a 40-CU RDNA 3.5 GPU alongside an XDNA 2 AIE-ML v2 neural processing unit with 50 TOPS compute.",
            "Fresh sourdough bread requires flour, water, salt, and an active wild yeast starter fermented overnight."
        };
        std::vector<std::vector<float>> cpu_vecs, npu_vecs;
        em.xdna->prefer_npu = false;
        em.xdna->npu_dispatches = 0; em.xdna->cpu_dispatches = 0;
        auto t0 = std::chrono::steady_clock::now();
        int total_toks = 0;
        cpu_vecs = em.embed_batch(texts, 1024, total_toks);
        double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        em.xdna->prefer_npu = true;
        { int nt = 0; (void)em.embed_batch(texts, 1024, nt); }
        em.xdna->npu_dispatches = 0; em.xdna->cpu_dispatches = 0;
        auto t1 = std::chrono::steady_clock::now();
        npu_vecs = em.embed_batch(texts, 1024, total_toks);
        double npu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

        auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
            double d = 0.0;
            for (size_t i = 0; i < a.size(); ++i) d += double(a[i]) * double(b[i]);
            return d;
        };
        double min_parity = 1.0;
        for (size_t i = 0; i < texts.size(); ++i) {
            double p = cos_sim(cpu_vecs[i], npu_vecs[i]);
            min_parity = std::min(min_parity, p);
            fprintf(stderr, "[helios-npu embed-verify] text[%zu] NPU vs CPU cosine_sim = %.6f\n", i, p);
        }
        fprintf(stderr, "[helios-npu embed-verify] semantic query->relevant=%.4f vs query->unrelated=%.4f\n",
                cos_sim(npu_vecs[0], npu_vecs[1]), cos_sim(npu_vecs[0], npu_vecs[2]));
        fprintf(stderr, "[helios-npu embed-verify] tokens=%d cpu=%.1f ms npu=%.1f ms (%.2fx speedup, npu_dispatches=%llu cpu_dispatches=%llu)\n",
                total_toks, cpu_ms, npu_ms, cpu_ms / std::max(0.01, npu_ms),
                (unsigned long long)em.xdna->npu_dispatches, (unsigned long long)em.xdna->cpu_dispatches);
        npu_mgr.shutdown();
        return (min_parity >= 0.995 && em.xdna->npu_dispatches > 0) ? 0 : 1;
    }

    if (npu_rerank_verify) {
        if (!npu_mgr.rerank_model || !npu_mgr.rerank_model->loaded) {
            fprintf(stderr, "[helios-npu rerank-verify] ERROR: qwen3-reranker-0.6b GGUF not loaded\n");
            npu_mgr.shutdown();
            return 1;
        }
        auto& rm = *npu_mgr.rerank_model;
        std::string query = "How does AMD Strix Halo prevent GPU and NPU hangs?";
        std::vector<std::string> docs = {
            "Pinning the Strix Halo GPU fabric clock (pp_dpm_fclk) to 2000 MHz prevents Data Fabric MC28_STATUS hangs during concurrent GPU and XDNA2 NPU execution.",
            "Strix Halo integrates 40 RDNA 3.5 compute units with up to 128 GB of LPDDR5X unified memory.",
            "Sourdough starter needs daily feeding with equal weights of flour and water at room temperature."
        };
        int total_toks = 0;
        rm.xdna->prefer_npu = false;
        auto cpu_sc = rm.rerank_batch(query, docs, "", total_toks);

        rm.xdna->prefer_npu = true;
        (void)rm.rerank_batch(query, docs, "", total_toks); // warmup
        rm.xdna->npu_dispatches = 0; rm.xdna->cpu_dispatches = 0;
        auto t0 = std::chrono::steady_clock::now();
        auto npu_sc = rm.rerank_batch(query, docs, "", total_toks);
        double npu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        float max_diff = 0.0f;
        for (size_t i = 0; i < docs.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(cpu_sc[i] - npu_sc[i]));
            fprintf(stderr, "[helios-npu rerank-verify] doc[%zu] cpu=%.5f npu=%.5f (diff=%.5f)\n",
                    i, cpu_sc[i], npu_sc[i], std::fabs(cpu_sc[i] - npu_sc[i]));
        }
        bool rank_ok = (npu_sc[0] > npu_sc[1] && npu_sc[1] > npu_sc[2] && npu_sc[0] > 0.8f && npu_sc[2] < 0.2f);
        fprintf(stderr, "[helios-npu rerank-verify] tokens=%d npu=%.1f ms (%.1f ms/doc, max_diff=%.5f, rank=%s, npu_disp=%llu cpu_disp=%llu)\n",
                total_toks, npu_ms, npu_ms / docs.size(), max_diff, rank_ok ? "EXACT" : "FAIL",
                (unsigned long long)rm.xdna->npu_dispatches, (unsigned long long)rm.xdna->cpu_dispatches);
        npu_mgr.shutdown();
        return (rank_ok && max_diff < 0.05f && rm.xdna->npu_dispatches > 0) ? 0 : 1;
    }

    if (npu_phase2_verify) {
        bool all_ok = true;
        if (npu_mgr.decider_model && npu_mgr.decider_model->loaded) {
            auto& dm = *npu_mgr.decider_model;
            std::string req_json =
                "{\"model\":\"decider-0.8b\","
                "\"state\":\"I was charged twice for order A-104 on my credit card. Please refund the duplicate charge immediately!\","
                "\"questions\":{"
                "\"team\":{\"type\":\"choice\",\"instructions\":\"Which department should handle this ticket?\","
                "\"criteria\":{\"billing\":\"Charges, invoices, refunds\",\"technical\":\"Bugs, outages\",\"sales\":\"New subscriptions\"}},"
                "\"refund\":{\"type\":\"noul\",\"instructions\":\"Does the customer ask for a refund?\"},"
                "\"frustration\":{\"type\":\"score\",\"instructions\":\"How frustrated is the customer?\","
                "\"criteria\":[\"calm\",\"annoyed\",\"very frustrated\"]}}}";
            (void)halo::OpenAIServer::handle_npu_request(npu_mgr, "POST", "/v1/systemone", req_json);
            dm.xdna->npu_dispatches = 0; dm.xdna->cpu_dispatches = 0;
            auto t0 = std::chrono::steady_clock::now();
            auto r_npu = halo::OpenAIServer::handle_npu_request(npu_mgr, "POST", "/v1/systemone", req_json);
            double npu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "[helios-npu decider-verify] NPU (%.1f ms, npu_disp=%llu, cpu_disp=%llu): %s\n",
                    npu_ms, (unsigned long long)dm.xdna->npu_dispatches,
                    (unsigned long long)dm.xdna->cpu_dispatches, r_npu.body.c_str());
            if (r_npu.status != 200 || r_npu.body.find("\"choice\":\"billing\"") == std::string::npos) all_ok = false;
        }
        if (npu_mgr.chat2b_model && npu_mgr.chat2b_model->loaded) {
            auto& cm = *npu_mgr.chat2b_model;
            std::string chat_json =
                "{\"model\":\"qwen3.5-2b\",\"messages\":[{\"role\":\"user\",\"content\":\"In two short sentences, explain what an NPU does in a laptop.\"}],"
                "\"max_tokens\":64,\"temperature\":0.0}";
            cm.xdna->npu_dispatches = 0; cm.xdna->cpu_dispatches = 0;
            auto r_chat = halo::OpenAIServer::handle_npu_request(npu_mgr, "POST", "/v1/chat/completions", chat_json);
            fprintf(stderr, "[helios-npu qwen35-2b-verify] (npu_disp=%llu, cpu_disp=%llu): %s\n",
                    (unsigned long long)cm.xdna->npu_dispatches,
                    (unsigned long long)cm.xdna->cpu_dispatches, r_chat.body.c_str());
            if (r_chat.status != 200) all_ok = false;
        }
        npu_mgr.shutdown();
        return all_ok ? 0 : 1;
    }

    // =========================================================================
    // Native Multi-Model Hub Mode (--serve --config <helios.json>)
    // Coordinator stays tiny (0 GiB LLM RAM), spawns isolated worker processes,
    // keeps NPU + Mirage always-on, and serves the embedded Control Plane UI.
    // =========================================================================
    if (do_serve && !hub_config_path.empty()) {
        halo::HubConfig hub_cfg;
        std::string cfg_err;
        if (std::filesystem::exists(hub_config_path)) {
            if (!halo::load_hub_config_file(hub_config_path, hub_cfg, cfg_err)) {
                fprintf(stderr, "[helios-hub] FATAL: failed to load config '%s': %s\n", hub_config_path.c_str(), cfg_err.c_str());
                npu_sup.stop();
                npu_mgr.shutdown();
                return 2;
            }
        } else {
            fprintf(stderr, "[helios-hub] Note: config '%s' does not exist yet — starting with empty registry (configure via Web UI)\n", hub_config_path.c_str());
        }

        char exe_buf[4096] = {};
        ssize_t elen = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        std::string self_exe = (elen > 0) ? std::string(exe_buf, size_t(elen)) : std::string(argv[0]);

        halo::mirage::MirageHipEngine hub_mirage;
        if (!mirage_weights_path.empty() && mirage_weights_path != "none") {
            hub_mirage.load(mirage_weights_path);
        }

        halo::ModelOrchestrator orch;
        orch.init(self_exe, hub_config_path, hub_cfg);

        halo::HeliosAdminController admin("hip");
        admin.ui_dir = ui_dir_path;
        {
            std::string auth_dir = std::getenv("HELIOS_DATA_DIR") ? std::string(std::getenv("HELIOS_DATA_DIR")) : "";
            if (auth_dir.empty()) {
                std::filesystem::path cp(hub_config_path);
                auth_dir = cp.has_parent_path() ? cp.parent_path().string() : ".";
            }
            admin.init_auth_audit(auth_dir);
        }
        admin.attach_orchestrator(&orch);
        admin.mirage_enabled_provider = [&]() { return hub_mirage.loaded; };
        admin.npu_health_fragment = [&]() -> std::string {
            if (npu_isolated && !npu_cfg.requested_models.empty()) {
                auto hr = npu_sup.forward("GET", "/health", "", 1500);
                return (hr.status == 200) ? hr.body : "{\"enabled\":true,\"worker_ready\":false}";
            }
            return npu_mgr.enabled() ? npu_mgr.health_json_fragment() : "";
        };
        admin.npu_model_ids_provider = [&]() -> std::vector<std::string> {
            if (npu_isolated && !npu_cfg.requested_models.empty()) return npu_sup.configured_models;
            return npu_mgr.model_ids();
        };

        halo::OpenAIServer srv;
        srv.model_name = "none";
        srv.default_reasoning_effort = default_reasoning_effort;
        if (npu_isolated && !npu_cfg.requested_models.empty()) srv.npu_sup = &npu_sup;
        else srv.npu = &npu_mgr;
        if (hub_mirage.loaded) {
            srv.mirage_enabled = true;
            srv.mirage_vision_handler = [&](const std::string& p, const std::map<std::string, std::string>& hdrs, const std::string& b) {
                return halo::mirage::handle_mirage_http_request(hub_mirage, p, hdrs, b);
            };
        }
        srv.hub_models_provider = [&]() { return orch.list_advertised_names(); };
        srv.hub_model_entries_provider = [&]() {
            std::vector<halo::OpenAIServer::ModelListEntry> out;
            for (const auto& info : orch.list_advertised_entries()) {
                halo::OpenAIServer::ModelListEntry e;
                e.id = info.id;
                e.backend = "hub";
                e.kind = info.kind;
                e.context_window = info.context_window;
                e.max_tokens = info.max_tokens;
                e.has_reasoning = true;
                e.reasoning = info.reasoning;
                e.reasoning_efforts = info.reasoning_efforts;
                e.input_modalities = info.input_modalities;
                e.has_loaded = true;
                e.loaded = info.loaded;
                e.state = info.state;
                out.push_back(std::move(e));
            }
            return out;
        };
        srv.metrics_provider = [&]() { return admin.metrics.render_prometheus(); };
        srv.admin_http_handler = [&](int cfd, const std::string& m, const std::string& p, const std::string& q,
                                     const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return admin.handle_admin_http(cfd, m, p, q, hdrs, b);
        };
        srv.hub_proxy_handler = [&](int cfd, const std::string& m, const std::string& p,
                                    const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return admin.maybe_proxy_v1(cfd, m, p, hdrs, b);
        };
        srv.v1_auth_gate = [&](int cfd, const std::string& m, const std::string& p,
                               const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return admin.check_v1_auth(cfd, m, p, hdrs, b);
        };
        srv.v1_local_audit = [&](const std::map<std::string, std::string>& hdrs,
                                 const halo::OpenAIServer::LocalAuditRecord& rec) {
            admin.record_local_v1_audit(hdrs, rec);
        };
        srv.ui_asset_handler = [&](int cfd, const std::string& m, const std::string& p,
                                   const std::map<std::string, std::string>& hdrs) {
            return admin.serve_ui(cfd, m, p, hdrs);
        };
        admin.batches.local_port = port;
        admin.bench.local_port = port;
        srv.realtime_ws_handler = [&](int cfd, const std::string& q,
                                      const std::map<std::string, std::string>& hdrs) {
            return admin.handle_realtime_ws(srv, cfd, q, hdrs);
        };
        srv.v1_files_batches_handler = [&](int cfd, const std::string& m, const std::string& p, const std::string& q,
                                           const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return admin.handle_v1_files_batches(cfd, m, p, q, hdrs, b);
        };

        static halo::OpenAIServer* g_hub_srv = nullptr;
        g_hub_srv = &srv;
        std::signal(SIGTERM, [](int) { if (g_hub_srv) g_hub_srv->stop_flag.store(true); });
        std::signal(SIGINT,  [](int) { if (g_hub_srv) g_hub_srv->stop_flag.store(true); });

        fprintf(stderr, "[helios-hub] Starting Helios Hub (HIP) on http://%s:%d (config=%s, models=%zu)\n",
                host.c_str(), port, hub_config_path.c_str(), hub_cfg.models.size());
        srv.serve(host, port);
        orch.shutdown();
        npu_sup.stop();
        npu_mgr.shutdown();
        return 0;
    }

    // =========================================================================
    // Multi-Architecture Auto-Dispatch: Muse Glimmer 1.5, Mistral 5 Nano, Dory 2.0
    // =========================================================================
    const std::string detected_arch = halo::GGUFFile::peek_architecture(main_gguf);
    if (detected_arch == "muse-glimmer" || detected_arch == "nemochonk" || detected_arch == "dory2") {
        auto run_native_serve = [&](auto& arch_eng, halo::ChatFormat cfmt, const char* arch_label) -> int {
            if (!do_serve) {
                halo::GenRequest r;
                r.model = model_alias;
                r.max_tokens = 256;
                r.temperature = 0.0f;
                r.reasoning_effort = "low";
                halo::ChatMessage um;
                um.role = "user";
                um.content = "In one concise sentence, what is 17 * 23?";
                r.messages.push_back(std::move(um));
                auto st = arch_eng.generate(r, nullptr);
                fprintf(stderr, "[%s verify] reasoning=(%zu chars) content=%s\n",
                        arch_label, st.reasoning.size(), st.content.c_str());
                return 0;
            }
            // Quick warmup (captures HIP graphs before serving first request)
            {
                halo::GenRequest wr;
                wr.model = model_alias;
                wr.raw_prompt_mode = true;
                wr.raw_prompt = "Hello";
                wr.max_tokens = 4;
                wr.temperature = 0.0f;
                (void)arch_eng.generate(wr, nullptr);
                arch_eng.reset_state();
            }

            halo::OpenAIServer srv;
            srv.model_name = model_alias;
            srv.chat_format = cfmt;
            srv.default_reasoning_effort = default_reasoning_effort;
            srv.memory_json_provider = [&]() { return arch_eng.memory_json(); };
            srv.metrics_provider     = [&]() { return arch_eng.metrics_prometheus(); };
            if (npu_isolated && !npu_cfg.requested_models.empty()) srv.npu_sup = &npu_sup;
            else srv.npu = &npu_mgr;
            srv.handler = [&](const halo::GenRequest& req, std::function<void(const std::string&, const std::string&)> cb) {
                return arch_eng.generate(req, std::move(cb));
            };
            srv.count_tokens_fn = [&](const std::string& text) {
                return int(arch_eng.tokenizer.encode(text, true).size());
            };
            srv.tokenize_fn = [&](const std::string& text, bool add_special) {
                return arch_eng.tokenizer.encode(text, add_special);
            };
            srv.detokenize_fn = [&](const std::vector<int32_t>& ids) {
                std::string out;
                for (int32_t id : ids) out += arch_eng.tokenizer.decode_token(id);
                return out;
            };

            static halo::OpenAIServer* g_arch_srv = nullptr;
            g_arch_srv = &srv;
            std::signal(SIGTERM, [](int) { if (g_arch_srv) g_arch_srv->stop_flag.store(true); });
            std::signal(SIGINT,  [](int) { if (g_arch_srv) g_arch_srv->stop_flag.store(true); });

            fprintf(stderr, "[%s] Serving native HIP engine on http://%s:%d (alias=%s, ctx=%d)\n",
                    arch_label, host.c_str(), port, model_alias.c_str(), max_ctx_len);
            srv.serve(host, port);
            npu_sup.stop();
            npu_mgr.shutdown();
            return 0;
        };

        if (detected_arch == "muse-glimmer") {
            halo::MuseGlimmerHipEngine meng;
            meng.load(main_gguf, max_ctx_len, dflash_dir);
            return run_native_serve(meng, halo::ChatFormat::MUSE_GLIMMER, "helios-muse");
        } else if (detected_arch == "dory2") {
            halo::Dory2HipEngine deng;
            std::string qp = quant_profile_explicit ? quant_profile : std::string();
            deng.load(main_gguf, max_ctx_len, qp, dory_loops_override, dory_kv_mode_override);
            if (do_microprof) {
                deng.run_microprof();
                if (!do_bench && !do_serve) return 0;
            }
            if (do_bench) {
                deng.run_verify_and_bench();
                if (!do_serve) return 0;
            }
            return run_native_serve(deng, halo::ChatFormat::DORY2, "helios-dory2");
        } else {
            halo::NemoChonkHipEngine neng;
            bool q4_dense = (quant_profile == "q4" || quant_profile == "q4-fast");
            if (draft_vocab_n >= 0) neng.draft_n_vocab = draft_vocab_n;
            neng.load(main_gguf, max_ctx_len, mtp_gguf, q4_dense);
            if (do_microprof) { neng.run_microprof(); return 0; }
            return run_native_serve(neng, halo::ChatFormat::NEMOCHONK, "helios-nemochonk");
        }
    }

    halo::Qwen4Engine eng;
    eng.draft_temp_scale     = draft_t_scale;
    eng.active_quant_profile = quant_profile;
    eng.ple_cache_mb         = ple_cache_mb;
    eng.ple_use_uring        = ple_use_uring;
    eng.cache_ram_mb         = cache_ram_mb;
    eng.kv_q8                = kv_q8;
    eng.cache_disk_dir       = cache_disk_dir;
    eng.cache_disk_gb        = cache_disk_gb;
    if (ple_mode_str == "nvme") eng.ple_mode = halo::Qwen4Engine::PLE_NVME;
    else if (ple_mode_str == "lazy") eng.ple_mode = halo::Qwen4Engine::PLE_LAZY;
    else eng.ple_mode = halo::Qwen4Engine::PLE_RAM;
    eng.moe_offload_enabled  = moe_offload_enabled;
    eng.moe_cache_gb         = moe_cache_gb;
    eng.moe_cache_file       = moe_cache_file;
    eng.moe_prefetch         = moe_prefetch;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--moe-q8") eng.use_moe_q8 = (std::atoi(argv[i + 1]) != 0);
    }
    eng.load(main_gguf, ple_gguf, max_ctx_len, do_serve ? 4096 : 2048, (do_serve || do_microprof) ? 2 : 1, dense_q4_mode, dense_mask, draft_vocab_n, moe_q4_mode, lm_q4_mode, mtp_gguf);
    if (!dflash_dir.empty() && dflash_dir != "none") {
        eng.dflash_quant_mode = dflash_quant_opt;
        eng.dflash_conf_thresh = dflash_conf_opt;
        eng.load_dflash(dflash_dir);
    }
    for (const auto& ls : lora_specs) {
        eng.load_lora_adapter(ls.path, ls.scale, ls.name);
    }
    if (do_serve && !mmproj_gguf.empty() && mmproj_gguf != "none") {
        eng.vision.load(mmproj_gguf, eng.stream);
    }
    halo::mirage::MirageHipEngine mirage_eng;
    if (do_serve && !mirage_weights_path.empty() && mirage_weights_path != "none") {
        mirage_eng.load(mirage_weights_path);
    }

    if (do_serve) {
        // Quick warmup to capture HIP Graphs (T=1,2,3) and pre-load rocBLAS Tensile kernels (eliminates 58ms chunk0 cold load!)
        eng.gemm_fp16(eng.d_w_fp16, eng.d_x_fp16, eng.d_ba, eng.gdn_ba_dim, 2048, eng.n_embd, 1.0f);
        eng.gemm_fp16(eng.d_w_fp16, eng.d_x_fp16, eng.d_ba, eng.gdn_ba_dim, 3584, eng.n_embd, 1.0f);
        HIP_CHECK(hipStreamSynchronize(eng.stream));
        std::vector<int32_t> wp = {760, 6511, 314, 9338, 369};
        eng.reset_state();
        eng.forward_chunk(wp.data(), int(wp.size()), true);
        int32_t wt = eng.sample_greedy();
        std::vector<int32_t> wout;
        eng.generate_speculative(wt, 6, eng.has_mtp ? 2 : 0, false, wout);
        eng.reset_state();

        halo::ServerScheduler sched(eng);
        halo::OpenAIServer srv;
        srv.model_name = model_alias;
        srv.default_reasoning_effort = default_reasoning_effort;
        srv.memory_json_provider = [&]() {
            std::string base = eng.memory_json();
            if (!base.empty() && base.back() == '}') {
                base.pop_back();
                base += ",\"paged_kv\":" + sched.paged_kv.stats_json() +
                        ",\"grammar_cache\":{\"entries\":" + std::to_string(sched.grammar_mask_cache.size()) +
                        ",\"hits\":" + std::to_string(sched.grammar_mask_cache.hits()) +
                        ",\"misses\":" + std::to_string(sched.grammar_mask_cache.misses()) + "}}";
            }
            return base;
        };
        srv.loras_json_provider  = [&]() { return eng.loras_json(); };
        srv.metrics_provider = [&]() {
            std::ostringstream extra;
            long long vm_rss_kb = 0;
            if (FILE* f = std::fopen("/proc/self/status", "r")) {
                char line[256];
                while (std::fgets(line, sizeof(line), f)) {
                    long long v = 0;
                    if (std::sscanf(line, "VmRSS: %lld kB", &v) == 1) { vm_rss_kb = v; break; }
                }
                std::fclose(f);
            }
            extra << "# HELP helios_process_rss_bytes Resident set size of the Helios server process in bytes.\n"
                  << "# TYPE helios_process_rss_bytes gauge\n"
                  << "helios_process_rss_bytes " << (uint64_t(std::max(0LL, vm_rss_kb)) * 1024ULL) << "\n";
            if (eng.disk_cache.enabled) {
                size_t n_ent = 0;
                uint64_t bytes = 0, hits = 0, saves = 0, evicts = 0, restored = 0;
                {
                    std::lock_guard<std::mutex> lk(eng.disk_cache.mu);
                    n_ent = eng.disk_cache.entries.size();
                    bytes = eng.disk_cache.total_bytes;
                    hits = eng.disk_cache.total_hits;
                    saves = eng.disk_cache.total_saves;
                    evicts = eng.disk_cache.total_evictions;
                    restored = eng.disk_cache.total_tokens_restored;
                }
                extra << "# HELP helios_disk_cache_entries Number of checkpoints in NVMe prefix DiskStore.\n"
                      << "# TYPE helios_disk_cache_entries gauge\n"
                      << "helios_disk_cache_entries " << n_ent << "\n"
                      << "# HELP helios_disk_cache_bytes Total bytes stored in NVMe prefix DiskStore.\n"
                      << "# TYPE helios_disk_cache_bytes gauge\n"
                      << "helios_disk_cache_bytes " << bytes << "\n"
                      << "# HELP helios_disk_cache_hits_total Total NVMe prefix DiskStore restore hits.\n"
                      << "# TYPE helios_disk_cache_hits_total counter\n"
                      << "helios_disk_cache_hits_total " << hits << "\n"
                      << "# HELP helios_disk_cache_saves_total Total NVMe prefix DiskStore checkpoints saved.\n"
                      << "# TYPE helios_disk_cache_saves_total counter\n"
                      << "helios_disk_cache_saves_total " << saves << "\n"
                      << "# HELP helios_disk_cache_evictions_total Total NVMe prefix DiskStore checkpoints evicted.\n"
                      << "# TYPE helios_disk_cache_evictions_total counter\n"
                      << "helios_disk_cache_evictions_total " << evicts << "\n"
                      << "# HELP helios_disk_cache_tokens_restored_total Total prompt tokens restored from NVMe DiskStore.\n"
                      << "# TYPE helios_disk_cache_tokens_restored_total counter\n"
                      << "helios_disk_cache_tokens_restored_total " << restored << "\n";
            }
            extra << sched.paged_kv.render_prometheus();
            extra << "# HELP helios_grammar_cache_hits_total CompiledGrammarMaskCache hit count.\n"
                  << "# TYPE helios_grammar_cache_hits_total counter\n"
                  << "helios_grammar_cache_hits_total " << sched.grammar_mask_cache.hits() << "\n"
                  << "# HELP helios_grammar_cache_misses_total CompiledGrammarMaskCache miss count.\n"
                  << "# TYPE helios_grammar_cache_misses_total counter\n"
                  << "helios_grammar_cache_misses_total " << sched.grammar_mask_cache.misses() << "\n";
            return sched.metrics.render_prometheus(extra.str());
        };
        if (npu_isolated && !npu_cfg.requested_models.empty()) srv.npu_sup = &npu_sup;
        else srv.npu = &npu_mgr;
        if (mirage_eng.loaded) {
            srv.mirage_enabled = true;
            srv.mirage_vision_handler = [&](const std::string& p, const std::map<std::string, std::string>& hdrs, const std::string& b) {
                return halo::mirage::handle_mirage_http_request(mirage_eng, p, hdrs, b);
            };
        }
        srv.handler = [&](const halo::GenRequest& req, std::function<void(const std::string&, const std::string&)> cb) {
            return sched.submit(req, std::move(cb));
        };

        // Also expose Admin Telemetry API + Embedded Web UI in single-model --serve mode!
        halo::HeliosAdminController standalone_admin("hip");
        standalone_admin.ui_dir = ui_dir_path;
        standalone_admin.standalone_model_id = model_alias;
        standalone_admin.standalone_quant_profile = quant_profile;
        standalone_admin.standalone_kv_quant = kv_q8 ? "q8_0" : "fp16";
        standalone_admin.standalone_ple_mode = ple_mode_str;
        standalone_admin.standalone_ctx = max_ctx_len;
        standalone_admin.standalone_vision = eng.vision.loaded;
        standalone_admin.standalone_memory_json = [&]() { return srv.build_memory_json(); };
        standalone_admin.mirage_enabled_provider = [&]() { return mirage_eng.loaded; };
        standalone_admin.npu_health_fragment = [&]() -> std::string {
            if (npu_isolated && !npu_cfg.requested_models.empty()) {
                auto hr = npu_sup.forward("GET", "/health", "", 1500);
                return (hr.status == 200) ? hr.body : "{\"enabled\":true,\"worker_ready\":false}";
            }
            return npu_mgr.enabled() ? npu_mgr.health_json_fragment() : "";
        };
        standalone_admin.npu_model_ids_provider = [&]() -> std::vector<std::string> {
            if (npu_isolated && !npu_cfg.requested_models.empty()) return npu_sup.configured_models;
            return npu_mgr.model_ids();
        };
        standalone_admin.local_logs.push("helios", "Standalone Helios (HIP) serving model='" + model_alias + "' ctx=" + std::to_string(max_ctx_len));
        srv.count_tokens_fn = [&](const std::string& text) {
            return int(eng.tokenizer.encode(text, true).size());
        };
        srv.tokenize_fn = [&](const std::string& text, bool add_special) {
            return eng.tokenizer.encode(text, add_special);
        };
        srv.detokenize_fn = [&](const std::vector<int32_t>& ids) {
            std::string out;
            for (int32_t id : ids) out += eng.tokenizer.decode_token(id);
            return out;
        };
        const bool is_hub_worker = (std::getenv("HELIOS_HUB_WORKER") != nullptr);
        if (!is_hub_worker) {
            std::string auth_dir = std::getenv("HELIOS_DATA_DIR") ? std::string(std::getenv("HELIOS_DATA_DIR")) : "./.helios";
            standalone_admin.init_auth_audit(auth_dir);
            srv.v1_auth_gate = [&](int cfd, const std::string& m, const std::string& p,
                                   const std::map<std::string, std::string>& hdrs, const std::string& b) {
                return standalone_admin.check_v1_auth(cfd, m, p, hdrs, b);
            };
            srv.v1_local_audit = [&](const std::map<std::string, std::string>& hdrs,
                                     const halo::OpenAIServer::LocalAuditRecord& rec) {
                standalone_admin.record_local_v1_audit(hdrs, rec);
            };
        }
        srv.admin_http_handler = [&](int cfd, const std::string& m, const std::string& p, const std::string& q,
                                     const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return standalone_admin.handle_admin_http(cfd, m, p, q, hdrs, b);
        };
        srv.ui_asset_handler = [&](int cfd, const std::string& m, const std::string& p,
                                   const std::map<std::string, std::string>& hdrs) {
            return standalone_admin.serve_ui(cfd, m, p, hdrs);
        };
        standalone_admin.batches.local_port = port;
        standalone_admin.bench.local_port = port;
        srv.realtime_ws_handler = [&](int cfd, const std::string& q,
                                      const std::map<std::string, std::string>& hdrs) {
            return standalone_admin.handle_realtime_ws(srv, cfd, q, hdrs);
        };
        srv.v1_files_batches_handler = [&](int cfd, const std::string& m, const std::string& p, const std::string& q,
                                           const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return standalone_admin.handle_v1_files_batches(cfd, m, p, q, hdrs, b);
        };

        srv.serve(host, port);
        npu_sup.stop();
        npu_mgr.shutdown();
        return 0;
    }

    if (do_verify) {
        std::vector<int32_t> prompt = {760, 6511, 314, 9338, 369};
        auto enc = eng.tokenizer.encode("The capital of France is", false);
        fprintf(stderr, "[verify tokenizer] encode('The capital of France is') -> [");
        for (size_t i = 0; i < enc.size(); ++i) fprintf(stderr, "%s%d", i ? ", " : "", enc[i]);
        fprintf(stderr, "] match=%s\n", (enc == prompt) ? "EXACT" : "DIFF");
        // 1. Greedy baseline (no speculation)
        eng.reset_state();
        eng.forward_chunk(prompt.data(), int(prompt.size()), true);
        fprintf(stderr, "[verify] Step 0 (after prompt):\n");
        eng.print_top5();
        int32_t tok = eng.sample_greedy();
        std::vector<int32_t> gen_serial = {tok};
        auto t0 = std::chrono::steady_clock::now();
        for (int step = 1; step < 32; ++step) {
            eng.forward_chunk(&tok, 1, true);
            tok = eng.sample_greedy();
            gen_serial.push_back(tok);
        }
        double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[verify serial] 31 tok in %.3fs -> %.2f tok/s\n", dt_s, 31.0 / dt_s);

        // 2. MTP-only depth 2 (verify bit-for-bit token parity with serial!)
        if (eng.has_mtp) {
            eng.reset_state();
            eng.forward_chunk(prompt.data(), int(prompt.size()), true);
            int32_t tok0 = eng.sample_greedy();
            std::vector<int32_t> gen_mtp;
            auto st_mtp = eng.generate_speculative(tok0, 32, 2, false, gen_mtp);
            bool match_mtp = (gen_mtp == gen_serial);
            fprintf(stderr, "[verify MTP-d2] 31 tok in %.3fs -> %.2f tok/s (accept %d/%d = %.1f%%, parity=%s)\n",
                    st_mtp.seconds, st_mtp.tokens_generated / st_mtp.seconds,
                    st_mtp.total_accepted, st_mtp.total_drafted,
                    st_mtp.total_drafted ? 100.0 * st_mtp.total_accepted / st_mtp.total_drafted : 0.0,
                    match_mtp ? "EXACT" : "DIFF");
            if (!match_mtp) {
                for (size_t i = 0; i < gen_serial.size(); ++i) {
                    if (gen_serial[i] != gen_mtp[i]) {
                        fprintf(stderr, "  first diff at %zu: ser=%d mtp=%d\n", i, gen_serial[i], gen_mtp[i]);
                        break;
                    }
                }
            }

            // 3. Dual MTP-d2 + Prompt-Lookup!
            eng.reset_state();
            eng.forward_chunk(prompt.data(), int(prompt.size()), true);
            tok0 = eng.sample_greedy();
            std::vector<int32_t> gen_dual;
            auto st_dual = eng.generate_speculative(tok0, 32, 2, true, gen_dual);
            bool match_dual = (gen_dual == gen_serial);
            fprintf(stderr, "[verify DUAL]   31 tok in %.3fs -> %.2f tok/s (accept %d/%d = %.1f%%, lookup %d/%d, parity=%s)\n",
                    st_dual.seconds, st_dual.tokens_generated / st_dual.seconds,
                    st_dual.total_accepted, st_dual.total_drafted,
                    st_dual.total_drafted ? 100.0 * st_dual.total_accepted / st_dual.total_drafted : 0.0,
                    st_dual.lookup_accepted, st_dual.lookup_drafted,
                    match_dual ? "EXACT" : "DIFF");
        }

        if (eng.dflash_enabled) {
            eng.reset_state();
            eng.forward_chunk(prompt.data(), int(prompt.size()), true);
            int32_t tok0 = eng.sample_greedy();
            std::vector<int32_t> gen_df;
            auto st_df = eng.generate_dflash(tok0, 32, gen_df);
            bool match_df = (gen_df == gen_serial);
            fprintf(stderr, "[verify DFlash2] 31 tok in %.3fs -> %.2f tok/s (accept %d/%d = %.1f%%, %.2f tok/step, parity=%s)\n",
                    st_df.seconds, st_df.tokens_generated / st_df.seconds,
                    st_df.total_accepted, st_df.total_drafted,
                    st_df.total_drafted ? 100.0 * st_df.total_accepted / st_df.total_drafted : 0.0,
                    double(st_df.tokens_generated) / std::max(1, st_df.verify_steps),
                    match_df ? "EXACT" : "DIFF");
            if (!match_df) {
                for (size_t i = 0; i < gen_serial.size(); ++i) {
                    if (gen_serial[i] != gen_df[i]) {
                        fprintf(stderr, "  first diff at %zu: ser=%d ('%s') dflash=%d ('%s')\n",
                                i, gen_serial[i], eng.tokenizer.decode_token(gen_serial[i]).c_str(),
                                gen_df[i], eng.tokenizer.decode_token(gen_df[i]).c_str());
                        break;
                    }
                }
            }
        }

        // 4. Verify T=64 prefill path (Chunkwise WY GDN + Dense QSA + Batched MoE + FP16 HC) vs 64x(T=1) serial!
        std::vector<int32_t> p64(64);
        for (int i = 0; i < 64; ++i) p64[i] = (i < 5) ? prompt[i] : gen_serial[(i - 5) % gen_serial.size()];
        eng.reset_state();
        for (int i = 0; i < 64; ++i) eng.forward_chunk(&p64[i], 1, i == 63);
        int32_t tok_ser64 = eng.sample_greedy();
        std::vector<float> l_ser64(eng.n_vocab);
        HIP_CHECK(hipMemcpy(l_ser64.data(), eng.d_logits, eng.n_vocab * 4, hipMemcpyDeviceToHost));
        eng.reset_state();
        eng.forward_chunk(p64.data(), 64, true, false);
        int32_t tok_pf64 = eng.sample_greedy();
        std::vector<float> l_pf64(eng.n_vocab);
        HIP_CHECK(hipMemcpy(l_pf64.data(), eng.d_logits, eng.n_vocab * 4, hipMemcpyDeviceToHost));
        float max_ld = 0.0f;
        for (int v = 0; v < eng.n_vocab; ++v) max_ld = std::max(max_ld, std::fabs(l_ser64[v] - l_pf64[v]));
        fprintf(stderr, "[verify prefill64] ser_tok=%d pf64_tok=%d match=%s max_logit_diff=%.4f\n",
                tok_ser64, tok_pf64, (tok_ser64 == tok_pf64) ? "EXACT" : "DIFF", max_ld);
    }

    if (do_bench || do_decode_bench) {
        // 1. Raw serial decode 128 tok (short ctx)
        eng.reset_state();
        std::vector<int32_t> p = {760, 6511, 314, 9338, 369};
        eng.forward_chunk(p.data(), int(p.size()), true);
        int32_t tok = eng.sample_greedy();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 128; ++i) { eng.forward_chunk(&tok, 1, true); tok = eng.sample_greedy(); }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[bench] tg128 serial (no MTP): %.2f tok/s (%.2f ms/tok)\n", 128.0 / dt, 1000.0 * dt / 128.0);

        eng.profiling = true; eng.reset_prof();
        for (int i = 0; i < 10; ++i) { eng.forward_chunk(&tok, 1, true); tok = eng.sample_greedy(); }
        eng.print_prof("decode T=1", 10);
        int32_t t3[3] = {11751, 3750, 369};
        eng.reset_prof();
        for (int i = 0; i < 10; ++i) { eng.forward_chunk(t3, 3, true, true); eng.commit_snapshot(eng.cur_pos - 3, 2); }
        eng.print_prof("decode T=3 (10 steps)", 30);
        eng.profiling = false;

        // 2. MTP depth 2, 3, 4 + DUAL speculative decode 128 tok!
        std::vector<int32_t> out_spec;
        if (eng.has_mtp) {
            for (int d : {2, 3, 4}) {
                eng.reset_state();
                eng.forward_chunk(p.data(), int(p.size()), true);
                tok = eng.sample_greedy();
                auto st = eng.generate_speculative(tok, 129, d, false, out_spec);
                fprintf(stderr, "[bench] tg128 MTP-d%d: %.2f tok/s (accept %d/%d = %.1f%%, %.2f tok/step)\n",
                        d, st.tokens_generated / st.seconds, st.total_accepted, st.total_drafted,
                        st.total_drafted ? 100.0 * st.total_accepted / st.total_drafted : 0.0,
                        double(st.tokens_generated) / st.verify_steps);
            }
            for (int d : {2, 3, 4}) {
                eng.reset_state();
                eng.forward_chunk(p.data(), int(p.size()), true);
                tok = eng.sample_greedy();
                auto st = eng.generate_speculative(tok, 129, d, true, out_spec);
                fprintf(stderr, "[bench] tg128 DUAL-d%d: %.2f tok/s (accept %d/%d = %.1f%%, lookup %d/%d, %.2f tok/step)\n",
                        d, st.tokens_generated / st.seconds, st.total_accepted, st.total_drafted,
                        st.total_drafted ? 100.0 * st.total_accepted / st.total_drafted : 0.0,
                        st.lookup_accepted, st.lookup_drafted,
                        double(st.tokens_generated) / st.verify_steps);
            }
        }
        if (eng.dflash_enabled) {
            // Warmup HIP graph for T=8 once before timing
            eng.reset_state();
            eng.forward_chunk(p.data(), int(p.size()), true);
            tok = eng.sample_greedy();
            eng.generate_dflash(tok, 17, out_spec);

            eng.reset_state();
            eng.forward_chunk(p.data(), int(p.size()), true);
            tok = eng.sample_greedy();
            auto st = eng.generate_dflash(tok, 129, out_spec);
            fprintf(stderr, "[bench] tg128 DFlash2: %.2f tok/s (accept %d/%d = %.1f%%, %.2f tok/step)\n",
                    st.tokens_generated / st.seconds, st.total_accepted, st.total_drafted,
                    st.total_drafted ? 100.0 * st.total_accepted / st.total_drafted : 0.0,
                    double(st.tokens_generated) / std::max(1, st.verify_steps));
        }
    }
    if (do_microprof) {
        std::vector<int32_t> p(2048);
        for (int i = 0; i < 2048; ++i) p[i] = 100 + (i % 500); // realistic repeating vocab (warm PLE!)
        auto time_it = [&](const char* name, int reps, auto fn) {
            fn(); HIP_CHECK(hipStreamSynchronize(eng.stream)); // warmup + capture graph!
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) fn();
            HIP_CHECK(hipStreamSynchronize(eng.stream));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            fprintf(stderr, "[microprof] %-24s: %6.2f ms\n", name, ms);
        };
        int32_t b[8] = {11751, 3750, 369, 314, 760, 6511, 264, 1259};
        eng.reset_state(); eng.forward_chunk(b, 5, true); HIP_CHECK(hipStreamSynchronize(eng.stream));
        if (eng.has_mtp) {
            time_it("mtp_graph (1 draft)",    30, [&]() { eng.mtp_draft_logits_slot(11751, 0); eng.mtp_kv_len = 5; });
            time_it("catchup_graph (1 slot)", 30, [&]() { eng.mtp_kv_catchup_graphed(1, 5, 0, false); });
        }
        time_it("decode_graph T=1",       20, [&]() { eng.cur_pos = 10; eng.token_history.resize(10); eng.forward_chunk(b, 1, true, false, 0); });
        time_it("decode_graph T=2 snap",  20, [&]() { eng.cur_pos = 10; eng.token_history.resize(10); eng.forward_chunk(b, 2, true, true, 0); });
        time_it("decode_graph T=3 snap",  20, [&]() { eng.cur_pos = 10; eng.token_history.resize(10); eng.forward_chunk(b, 3, true, true, 0); });
        time_it("decode_graph T=4 snap",  20, [&]() { eng.cur_pos = 10; eng.token_history.resize(10); eng.forward_chunk(b, 4, true, true, 0); });
        time_it("decode_graph T=5 snap",  20, [&]() { eng.cur_pos = 10; eng.token_history.resize(10); eng.forward_chunk(b, 5, true, true, 0); });
        time_it("decode_graph T=8 snap",  20, [&]() { eng.cur_pos = 10; eng.token_history.resize(10); eng.forward_chunk(b, 8, true, true, 0); });
        if (eng.dflash_enabled) {
            std::mt19937_64 mrng(0);
            int32_t df_out[8];
            eng.reset_state(); eng.forward_chunk(b, 8, true); HIP_CHECK(hipStreamSynchronize(eng.stream));
            time_it("dflash_draft_block (7)", 20, [&]() { eng.dflash_draft_block(11751, 7, 0.0f, mrng, 0, df_out, nullptr, nullptr, nullptr); });
            time_it("dflash_ctx_kv (T=5)",    20, [&]() { eng.dflash_kv_pos[0] = 8; eng.dflash_append_ctx_kv(8, 5, 0, 0); });
            time_it("dflash_lm_head (T=7)",   20, [&]() { eng.invalidate_q8(); eng.linear(eng.lm_head, eng.d_df_h + eng.n_embd, eng.d_logits, 7, 1.0f); });
            time_it("dflash_ctx_kv (T=2048)",  5, [&]() { eng.dflash_kv_pos[0] = 0; eng.dflash_append_ctx_kv(0, 2048, 0, 0); });
        }
        if (eng.has_slot1) {
            eng.reset_slot(1); eng.forward_chunk(b, 5, true, false, 1); HIP_CHECK(hipStreamSynchronize(eng.stream));
            if (eng.has_mtp) time_it("mtp_2slot_graph (2)",   30, [&]() { eng.mtp_draft_2slot_logits(11751, 3750); eng.mtp_kv_len = 5; eng.s1_mtp_kv_len = 5; });
            time_it("dual_graph T=2+2 (4)",  20, [&]() { eng.cur_pos = 10; eng.s1_cur_pos = 10; eng.token_history.resize(10); eng.s1_token_history.resize(10); eng.forward_2slot(b, 2, b, 2); });
            time_it("dual_graph T=3+3 (6)",  20, [&]() { eng.cur_pos = 10; eng.s1_cur_pos = 10; eng.token_history.resize(10); eng.s1_token_history.resize(10); eng.forward_2slot(b, 3, b, 3); });
        }
        eng.reset_state();
        eng.profiling = true;
        eng.reset_prof(); eng.forward_chunk(p.data(), 2048, false); eng.print_prof("prefill chunk0 (0..2K dense)", 2048);
        eng.reset_prof(); eng.forward_chunk(p.data(), 2048, false); eng.print_prof("prefill chunk1 (2K..4K sparse)", 2048);
        eng.profiling = false;
        for (int c = 2; c < 5; ++c) eng.forward_chunk(p.data(), 2048, false);
        HIP_CHECK(hipStreamSynchronize(eng.stream));
        eng.profiling = true;
        eng.reset_prof(); eng.forward_chunk(p.data(), 2048, false); eng.print_prof("prefill chunk5 (10K..12K sparse)", 2048);
        eng.profiling = false;
        return 0;
    }
    if (do_bench) {
        std::vector<int32_t> out_spec;
        int32_t tok = 0;

        // 3. Realistic diverse-token prefill: pp2048 (chunk=2048) and pp12288!
        std::vector<int32_t> p12k(12288);
        for (int i = 0; i < 12288; ++i) p12k[i] = 100 + ((i * 7919 + 13) % 50000);

        eng.reset_state();
        auto tp2 = std::chrono::steady_clock::now();
        eng.forward_chunk(p12k.data(), 2048, true);
        HIP_CHECK(hipStreamSynchronize(eng.stream));
        double dtp2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp2).count();
        fprintf(stderr, "[bench] pp2048 (diverse, chunk=2048): %.1f tok/s (%.2f s)\n", 2048.0 / dtp2, dtp2);

        eng.reset_state();
        eng.profiling = true; eng.reset_prof();
        eng.forward_chunk(p12k.data(), 2048, false);
        eng.print_prof("prefill T=2048", 2048);
        eng.profiling = false;

        eng.reset_state();
        auto tp12 = std::chrono::steady_clock::now();
        // 6x 2048 MALL-hot chunks (matches --serve!)
        for (int c = 0; c < 6; ++c) eng.forward_chunk(p12k.data() + c * 2048, 2048, c == 5);
        HIP_CHECK(hipStreamSynchronize(eng.stream));
        double dtp12 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp12).count();
        fprintf(stderr, "[bench] pp12288 (diverse, 6x2K MALL-hot): %.1f tok/s (%.2f s)\n", 12288.0 / dtp12, dtp12);
        if (eng.has_mtp) {
            tok = eng.sample_greedy();
            auto st12 = eng.generate_speculative(tok, 65, 2, true, out_spec);
            fprintf(stderr, "[bench] tg64 @ 12.3K ctx (DUAL MTP+Lookup): %.2f tok/s (accept %d/%d = %.1f%%)\n",
                    st12.tokens_generated / st12.seconds, st12.total_accepted, st12.total_drafted,
                    st12.total_drafted ? 100.0 * st12.total_accepted / st12.total_drafted : 0.0);
        }
        if (eng.dflash_enabled) {
            eng.reset_state();
            for (int c = 0; c < 6; ++c) eng.forward_chunk(p12k.data() + c * 2048, 2048, c == 5);
            tok = eng.sample_greedy();
            auto st12_df = eng.generate_dflash(tok, 65, out_spec);
            fprintf(stderr, "[bench] tg64 @ 12.3K ctx (DFlash2): %.2f tok/s (accept %d/%d = %.1f%%, %.2f tok/step)\n",
                    st12_df.tokens_generated / st12_df.seconds, st12_df.total_accepted, st12_df.total_drafted,
                    st12_df.total_drafted ? 100.0 * st12_df.total_accepted / st12_df.total_drafted : 0.0,
                    double(st12_df.tokens_generated) / std::max(1, st12_df.verify_steps));
        }
    }
    return 0;
}
