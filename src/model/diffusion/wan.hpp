#ifndef __SD_MODEL_DIFFUSION_WAN_HPP__
#define __SD_MODEL_DIFFUSION_WAN_HPP__

#include <map>
#include <memory>
#include <utility>

#include "model/audio/wav2vec2.hpp"
#include "model/common/block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/flux.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

namespace WAN {

    constexpr int WAN_GRAPH_SIZE = 10240;

    struct WanConfig {
        std::string model_type                 = "t2v";
        std::tuple<int, int, int> patch_size   = {1, 2, 2};
        int64_t text_len                       = 512;
        int64_t in_dim                         = 16;
        int64_t dim                            = 2048;
        int64_t ffn_dim                        = 8192;
        int freq_dim                           = 256;
        int64_t text_dim                       = 4096;
        int64_t out_dim                        = 16;
        int64_t num_heads                      = 16;
        int num_layers                         = 32;
        int vace_layers                        = 0;
        int64_t vace_in_dim                    = 96;
        std::map<int, int> vace_layers_mapping = {};
        bool qk_norm                           = true;
        bool cross_attn_norm                   = true;
        float eps                              = 1e-6f;
        // S2V (speech-to-video) extras, from Wan2.2-S2V-14B config.json
        int64_t audio_dim                    = 1024;
        int64_t num_audio_token              = 4;
        int64_t cond_dim                     = 16;
        std::vector<int> audio_inject_layers = {0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39};
        int64_t flf_pos_embed_token_number   = 0;
        int theta                            = 10000;
        // wan2.1 1.3B: 1536/12, wan2.1/2.2 14B: 5120/40, wan2.2 5B: 3074/24
        std::vector<int> axes_dim = {44, 42, 42};
        int64_t axes_dim_sum      = 128;

        static WanConfig detect_from_weights(const String2TensorStorage& tensor_storage_map, const std::string& prefix) {
            WanConfig config;
            config.num_layers = 0;
            for (const auto& [name, _] : tensor_storage_map) {
                if (!starts_with(name, prefix)) {
                    continue;
                }
                size_t pos = name.find("vace_blocks.");
                if (pos != std::string::npos) {
                    auto items = split_string(name.substr(pos), '.');
                    if (items.size() > 1) {
                        int block_index = atoi(items[1].c_str());
                        if (block_index + 1 > config.vace_layers) {
                            config.vace_layers = block_index + 1;
                        }
                    }
                    continue;
                }
                pos = name.find("blocks.");
                if (pos != std::string::npos) {
                    auto items = split_string(name.substr(pos), '.');
                    if (items.size() > 1) {
                        int block_index = atoi(items[1].c_str());
                        if (block_index + 1 > config.num_layers) {
                            config.num_layers = block_index + 1;
                        }
                    }
                    continue;
                }
                if (name.find("img_emb") != std::string::npos) {
                    config.model_type = "i2v";
                }
                // "casual" (sic) matches the Wan2.2-S2V-14B checkpoint spelling.
                if (name.find("casual_audio_encoder") != std::string::npos) {
                    config.model_type = "s2v";
                }
                if (name.find("img_emb.emb_pos") != std::string::npos) {
                    config.flf_pos_embed_token_number = 514;
                }
            }
            LOG_DEBUG("wan: model_type = %s, num_layers = %d, vace_layers = %d, dim = %" PRId64 ", ffn_dim = %" PRId64 ", num_heads = %" PRId64,
                      config.model_type.c_str(),
                      config.num_layers,
                      config.vace_layers,
                      config.dim,
                      config.ffn_dim,
                      config.num_heads);
            return config;
        }
    };

    // Linear with f16 (or any) storage but f32 compute: the CPU mul_mat
    // converts activations to the weight type, and that per-layer f16
    // activation rounding accumulates past the S2V verification budget over
    // 40 blocks (measured: ~4x the f32-compute error at the mid blocks).
    // With cast_f32 = false it behaves exactly like Linear (T2V path).
    class WanLinear : public Linear {
        bool cast_f32;

    public:
        WanLinear(int64_t in_features, int64_t out_features, bool bias = true, bool cast_f32 = false)
            : Linear(in_features, out_features, bias), cast_f32(cast_f32) {}

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto w = params["weight"];
            if (!cast_f32 || w->type == GGML_TYPE_F32) {
                return Linear::forward(ctx, x);
            }
            w      = ggml_cast(ctx->ggml_ctx, w, GGML_TYPE_F32);
            auto b = bias ? params["bias"] : nullptr;
            return ggml_ext_linear(ctx->ggml_ctx, x, w, b, false, 1.f);
        }
    };

    // Conv3d with f32 compute: the stock path materializes the im2col in the
    // weight's type (f16), and the patch embedding sits at the root of the
    // S2V verification pipeline — its f16 noise is what the 40 blocks amplify.
    // With cast_f32 = false it behaves exactly like Conv3d.
    class WanConv3d : public Conv3d {
        bool cast_f32;

    public:
        WanConv3d(int64_t in_channels,
                  int64_t out_channels,
                  std::tuple<int, int, int> kernel_size,
                  std::tuple<int, int, int> stride = {1, 1, 1},
                  bool cast_f32                    = false)
            : Conv3d(in_channels, out_channels, kernel_size, stride), cast_f32(cast_f32) {}

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto w = params["weight"];
            if (!cast_f32 || w->type == GGML_TYPE_F32) {
                return Conv3d::forward(ctx, x);
            }
            w = ggml_cast(ctx->ggml_ctx, w, GGML_TYPE_F32);
            return ggml_ext_conv_3d(ctx->ggml_ctx, ctx->backend, x, w, params["bias"], in_channels,
                                    std::get<2>(stride), std::get<1>(stride), std::get<0>(stride),
                                    0, 0, 0, 1, 1, 1, true);
        }
    };

    class WanSelfAttention : public GGMLBlock {
    public:
        int64_t num_heads;
        int64_t head_dim;

    public:
        WanSelfAttention(int64_t dim,
                         int64_t num_heads,
                         bool qk_norm   = true,
                         float eps      = 1e-6,
                         bool high_prec = false)
            : num_heads(num_heads) {
            head_dim    = dim / num_heads;
            blocks["q"] = std::shared_ptr<GGMLBlock>(new WanLinear(dim, dim, true, high_prec));
            blocks["k"] = std::shared_ptr<GGMLBlock>(new WanLinear(dim, dim, true, high_prec));
            blocks["v"] = std::shared_ptr<GGMLBlock>(new WanLinear(dim, dim, true, high_prec));
            blocks["o"] = std::shared_ptr<GGMLBlock>(new WanLinear(dim, dim, true, high_prec));

            if (qk_norm) {
                blocks["norm_q"] = std::shared_ptr<GGMLBlock>(new RMSNorm(dim, eps));
                blocks["norm_k"] = std::shared_ptr<GGMLBlock>(new RMSNorm(dim, eps));
            } else {
                blocks["norm_q"] = std::shared_ptr<GGMLBlock>(new Identity());
                blocks["norm_k"] = std::shared_ptr<GGMLBlock>(new Identity());
            }
        }

        virtual ggml_tensor* forward(GGMLRunnerContext* ctx,
                                     ggml_tensor* x,
                                     ggml_tensor* pe,
                                     ggml_tensor* mask = nullptr) {
            // x: [N, n_token, dim]
            // pe: [n_token, d_head/2, 2, 2]
            // return [N, n_token, dim]
            int64_t N       = x->ne[2];
            int64_t n_token = x->ne[1];

            auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["q"]);
            auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["k"]);
            auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["v"]);
            auto o_proj = std::dynamic_pointer_cast<Linear>(blocks["o"]);
            auto norm_q = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_q"]);
            auto norm_k = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_k"]);

            auto q = q_proj->forward(ctx, x);
            q      = norm_q->forward(ctx, q);
            auto k = k_proj->forward(ctx, x);
            k      = norm_k->forward(ctx, k);
            auto v = v_proj->forward(ctx, x);  // [N, n_token, n_head*d_head]

            q = ggml_reshape_4d(ctx->ggml_ctx, q, head_dim, num_heads, n_token, N);  // [N, n_token, n_head, d_head]
            k = ggml_reshape_4d(ctx->ggml_ctx, k, head_dim, num_heads, n_token, N);  // [N, n_token, n_head, d_head]
            v = ggml_reshape_4d(ctx->ggml_ctx, v, head_dim, num_heads, n_token, N);  // [N, n_token, n_head, d_head]

            x = Rope::attention(ctx, q, k, v, pe, mask);  // [N, n_token, dim]

            x = o_proj->forward(ctx, x);  // [N, n_token, dim]
            return x;
        }
    };

    class WanCrossAttention : public WanSelfAttention {
    public:
        WanCrossAttention(int64_t dim,
                          int64_t num_heads,
                          bool qk_norm   = true,
                          float eps      = 1e-6,
                          bool high_prec = false)
            : WanSelfAttention(dim, num_heads, qk_norm, eps, high_prec) {}
        virtual ggml_tensor* forward(GGMLRunnerContext* ctx,
                                     ggml_tensor* x,
                                     ggml_tensor* context,
                                     int64_t context_img_len) = 0;
    };

    class WanT2VCrossAttention : public WanCrossAttention {
    public:
        WanT2VCrossAttention(int64_t dim,
                             int64_t num_heads,
                             bool qk_norm   = true,
                             float eps      = 1e-6,
                             bool high_prec = false)
            : WanCrossAttention(dim, num_heads, qk_norm, eps, high_prec) {}
        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* context,
                             int64_t context_img_len) override {
            // x: [N, n_token, dim]
            // context: [N, n_context, dim]
            // context_img_len: unused
            // return [N, n_token, dim]
            int64_t N       = x->ne[2];
            int64_t n_token = x->ne[1];

            auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["q"]);
            auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["k"]);
            auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["v"]);
            auto o_proj = std::dynamic_pointer_cast<Linear>(blocks["o"]);
            auto norm_q = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_q"]);
            auto norm_k = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_k"]);

            auto q = q_proj->forward(ctx, x);
            q      = norm_q->forward(ctx, q);
            auto k = k_proj->forward(ctx, context);  // [N, n_context, dim]
            k      = norm_k->forward(ctx, k);
            auto v = v_proj->forward(ctx, context);  // [N, n_context, dim]

            x = ggml_ext_attention_ext(ctx->ggml_ctx, ctx->backend, q, k, v, num_heads, nullptr, false, ctx->flash_attn_enabled);  // [N, n_token, dim]

            x = o_proj->forward(ctx, x);  // [N, n_token, dim]
            return x;
        }
    };

    class WanI2VCrossAttention : public WanCrossAttention {
    public:
        WanI2VCrossAttention(int64_t dim,
                             int64_t num_heads,
                             bool qk_norm = true,
                             float eps    = 1e-6)
            : WanCrossAttention(dim, num_heads, qk_norm, eps) {
            blocks["k_img"] = std::shared_ptr<GGMLBlock>(new Linear(dim, dim));
            blocks["v_img"] = std::shared_ptr<GGMLBlock>(new Linear(dim, dim));

            if (qk_norm) {
                blocks["norm_k_img"] = std::shared_ptr<GGMLBlock>(new RMSNorm(dim, eps));
            } else {
                blocks["norm_k_img"] = std::shared_ptr<GGMLBlock>(new Identity());
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* context,
                             int64_t context_img_len) override {
            // x: [N, n_token, dim]
            // context: [N, context_img_len + context_txt_len, dim]
            // return [N, n_token, dim]

            auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["q"]);
            auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["k"]);
            auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["v"]);
            auto o_proj = std::dynamic_pointer_cast<Linear>(blocks["o"]);

            auto k_img_proj = std::dynamic_pointer_cast<Linear>(blocks["k_img"]);
            auto v_img_proj = std::dynamic_pointer_cast<Linear>(blocks["v_img"]);

            auto norm_q     = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_q"]);
            auto norm_k     = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_k"]);
            auto norm_k_img = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_k_img"]);

            int64_t N               = x->ne[2];
            int64_t n_token         = x->ne[1];
            int64_t dim             = x->ne[0];
            int64_t context_txt_len = context->ne[1] - context_img_len;

            auto context_img = ggml_view_3d(ctx->ggml_ctx, context, dim, context_img_len, N, context->nb[1], context->nb[2], 0);                                 // [N, context_img_len, dim]
            auto context_txt = ggml_view_3d(ctx->ggml_ctx, context, dim, context_txt_len, N, context->nb[1], context->nb[2], context_img_len * context->nb[1]);  // [N, context_txt_len, dim]

            auto q = q_proj->forward(ctx, x);
            q      = norm_q->forward(ctx, q);
            auto k = k_proj->forward(ctx, context_txt);  // [N, context_txt_len, dim]
            k      = norm_k->forward(ctx, k);
            auto v = v_proj->forward(ctx, context_txt);  // [N, context_txt_len, dim]

            auto k_img = k_img_proj->forward(ctx, context_img);  // [N, context_img_len, dim]
            k_img      = norm_k_img->forward(ctx, k_img);
            auto v_img = v_img_proj->forward(ctx, context_img);  // [N, context_img_len, dim]

            auto img_x = ggml_ext_attention_ext(ctx->ggml_ctx, ctx->backend, q, k_img, v_img, num_heads, nullptr, false, ctx->flash_attn_enabled);  // [N, n_token, dim]
            x          = ggml_ext_attention_ext(ctx->ggml_ctx, ctx->backend, q, k, v, num_heads, nullptr, false, ctx->flash_attn_enabled);          // [N, n_token, dim]

            x = ggml_add(ctx->ggml_ctx, x, img_x);

            x = o_proj->forward(ctx, x);  // [N, n_token, dim]
            return x;
        }
    };

    // Exact tanh-GELU. ggml_gelu quantizes its input to f16 through a lookup
    // table (GGML_GELU_FP16); that ~5e-4 relative error, applied to every FFN
    // of 40 blocks, accumulates past the S2V verification budget. Composed
    // from exact primitives instead; the T2V path keeps the fast LUT version.
    static ggml_tensor* gelu_tanh_exact(ggml_context* ctx, ggml_tensor* x) {
        auto t  = ggml_add(ctx, x, ggml_scale(ctx, ggml_mul(ctx, ggml_mul(ctx, x, x), x), 0.044715f));
        t       = ggml_tanh(ctx, ggml_scale(ctx, t, 0.7978845608028654f));  // sqrt(2/pi)
        auto hx = ggml_scale(ctx, x, 0.5f);
        return ggml_add(ctx, hx, ggml_mul(ctx, hx, t));  // 0.5*x*(1 + tanh(...))
    }

    static ggml_tensor* modulate_add(ggml_context* ctx, ggml_tensor* x, ggml_tensor* e) {
        // x: [N, n_token, dim]
        // e: [N, 1, dim] or [N, T, 1, dim]
        if (ggml_n_dims(e) == 3) {
            int64_t T = e->ne[2];
            x         = ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1] / T, T, x->ne[2]);  // [N, T, n_token/T, dim]
            x         = ggml_add(ctx, x, e);
            x         = ggml_reshape_3d(ctx, x, x->ne[0], x->ne[1] * x->ne[2], x->ne[3]);  // [N, n_token, dim]
        } else {
            x = ggml_add(ctx, x, e);
        }
        return x;
    }

    static ggml_tensor* modulate_mul(ggml_context* ctx, ggml_tensor* x, ggml_tensor* e) {
        // x: [N, n_token, dim]
        // e: [N, 1, dim] or [N, T, 1, dim]
        if (ggml_n_dims(e) == 3) {
            int64_t T = e->ne[2];
            x         = ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1] / T, T, x->ne[2]);  // [N, T, n_token/T, dim]
            x         = ggml_mul(ctx, x, e);
            x         = ggml_reshape_3d(ctx, x, x->ne[0], x->ne[1] * x->ne[2], x->ne[3]);  // [N, n_token, dim]
        } else {
            x = ggml_mul(ctx, x, e);
        }
        return x;
    }

    class WanAttentionBlock : public GGMLBlock {
    protected:
        int64_t dim;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            enum ggml_type wtype = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F32);
            params["modulation"] = ggml_new_tensor_3d(ctx, wtype, dim, 6, 1);
        }

    public:
        WanAttentionBlock(bool t2v_cross_attn,
                          int64_t dim,
                          int64_t ffn_dim,
                          int64_t num_heads,
                          bool qk_norm         = true,
                          bool cross_attn_norm = false,
                          float eps            = 1e-6,
                          bool high_prec       = false)
            : dim(dim) {
            blocks["norm1"]     = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, eps, false));
            blocks["self_attn"] = std::shared_ptr<GGMLBlock>(new WanSelfAttention(dim, num_heads, qk_norm, eps, high_prec));
            if (cross_attn_norm) {
                blocks["norm3"] = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, eps, true));
            } else {
                blocks["norm3"] = std::shared_ptr<GGMLBlock>(new Identity());
            }
            if (t2v_cross_attn) {
                blocks["cross_attn"] = std::shared_ptr<GGMLBlock>(new WanT2VCrossAttention(dim, num_heads, qk_norm, eps, high_prec));
            } else {
                blocks["cross_attn"] = std::shared_ptr<GGMLBlock>(new WanI2VCrossAttention(dim, num_heads, qk_norm, eps));
            }

            blocks["norm2"] = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, eps, false));

            blocks["ffn.0"] = std::shared_ptr<GGMLBlock>(new WanLinear(dim, ffn_dim, true, high_prec));
            // ffn.1 is nn.GELU(approximate='tanh')
            blocks["ffn.2"] = std::shared_ptr<GGMLBlock>(new WanLinear(ffn_dim, dim, true, high_prec));
        }

        virtual ggml_tensor* forward(GGMLRunnerContext* ctx,
                                     ggml_tensor* x,
                                     ggml_tensor* e,
                                     ggml_tensor* pe,
                                     ggml_tensor* context,
                                     int64_t context_img_len = 257) {
            // x: [N, n_token, dim]
            // e: [N, 6, dim] or [N, T, 6, dim]
            // context: [N, context_img_len + context_txt_len, dim]
            // return [N, n_token, dim]

            auto modulation = params["modulation"];
            e               = ggml_add(ctx->ggml_ctx, e, modulation);  // [N, 6, dim] or [N, T, 6, dim]
            auto es         = ggml_ext_chunk(ctx->ggml_ctx, e, 6, 1);  // ([N, 1, dim], ...) or [N, T, 1, dim]

            auto norm1      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
            auto self_attn  = std::dynamic_pointer_cast<WanSelfAttention>(blocks["self_attn"]);
            auto norm3      = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm3"]);
            auto cross_attn = std::dynamic_pointer_cast<WanCrossAttention>(blocks["cross_attn"]);
            auto norm2      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
            auto ffn_0      = std::dynamic_pointer_cast<Linear>(blocks["ffn.0"]);
            auto ffn_2      = std::dynamic_pointer_cast<Linear>(blocks["ffn.2"]);

            // self-attention
            auto y = norm1->forward(ctx, x);
            y      = ggml_add(ctx->ggml_ctx, y, modulate_mul(ctx->ggml_ctx, y, es[1]));
            y      = modulate_add(ctx->ggml_ctx, y, es[0]);
            y      = self_attn->forward(ctx, y, pe);

            x = ggml_add(ctx->ggml_ctx, x, modulate_mul(ctx->ggml_ctx, y, es[2]));

            // cross-attention
            x = ggml_add(ctx->ggml_ctx,
                         x,
                         cross_attn->forward(ctx, norm3->forward(ctx, x), context, context_img_len));

            // ffn
            y = norm2->forward(ctx, x);
            y = ggml_add(ctx->ggml_ctx, y, modulate_mul(ctx->ggml_ctx, y, es[4]));
            y = modulate_add(ctx->ggml_ctx, y, es[3]);

            y = ffn_0->forward(ctx, y);
            y = ggml_ext_gelu(ctx->ggml_ctx, y, true);
            y = ffn_2->forward(ctx, y);

            x = ggml_add(ctx->ggml_ctx, x, modulate_mul(ctx->ggml_ctx, y, es[5]));

            return x;
        }

        // WanS2VAttentionBlock: same weights, but the adaLN modulation is applied
        // per segment: tokens [0, seg_idx) (the noisy video) get the timestep-t
        // terms, tokens [seg_idx, L) (ref/motion, zero_timestep=True) the t=0 ones.
        // e_video / e_zero: ne [dim, 6, 1].
        ggml_tensor* forward_s2v(GGMLRunnerContext* ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* e_video,
                                 ggml_tensor* e_zero,
                                 int64_t seg_idx,
                                 ggml_tensor* pe,
                                 ggml_tensor* context) {
            auto gg         = ctx->ggml_ctx;
            auto modulation = params["modulation"];  // ne [dim, 6, 1]
            auto ea         = ggml_ext_chunk(gg, ggml_add(gg, e_video, modulation), 6, 1);  // 6 x [dim, 1, 1]
            auto eb         = ggml_ext_chunk(gg, ggml_add(gg, e_zero, modulation), 6, 1);
            int64_t L       = x->ne[1];

            auto seg_scale_shift = [&](ggml_tensor* t, ggml_tensor* sa, ggml_tensor* ba, ggml_tensor* sb, ggml_tensor* bb) {
                auto p0 = ggml_ext_slice(gg, t, 1, 0, seg_idx);
                auto p1 = ggml_ext_slice(gg, t, 1, seg_idx, L);
                p0      = ggml_add(gg, ggml_add(gg, p0, ggml_mul(gg, p0, sa)), ba);  // p0 * (1 + s) + b
                p1      = ggml_add(gg, ggml_add(gg, p1, ggml_mul(gg, p1, sb)), bb);
                return ggml_concat(gg, p0, p1, 1);
            };
            auto seg_gate = [&](ggml_tensor* t, ggml_tensor* ga, ggml_tensor* gb) {
                auto p0 = ggml_ext_slice(gg, t, 1, 0, seg_idx);
                auto p1 = ggml_ext_slice(gg, t, 1, seg_idx, L);
                return ggml_concat(gg, ggml_mul(gg, p0, ga), ggml_mul(gg, p1, gb), 1);
            };

            auto norm1      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
            auto self_attn  = std::dynamic_pointer_cast<WanSelfAttention>(blocks["self_attn"]);
            auto norm3      = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm3"]);
            auto cross_attn = std::dynamic_pointer_cast<WanCrossAttention>(blocks["cross_attn"]);
            auto norm2      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
            auto ffn_0      = std::dynamic_pointer_cast<Linear>(blocks["ffn.0"]);
            auto ffn_2      = std::dynamic_pointer_cast<Linear>(blocks["ffn.2"]);

            // self-attention
            auto y = norm1->forward(ctx, x);
            y      = seg_scale_shift(y, ea[1], ea[0], eb[1], eb[0]);
            y      = self_attn->forward(ctx, y, pe);
            x      = ggml_add(gg, x, seg_gate(y, ea[2], eb[2]));

            // cross-attention (text)
            x = ggml_add(gg, x, cross_attn->forward(ctx, norm3->forward(ctx, x), context, 0));

            // ffn
            y = norm2->forward(ctx, x);
            y = seg_scale_shift(y, ea[4], ea[3], eb[4], eb[3]);
            y = ffn_0->forward(ctx, y);
            y = gelu_tanh_exact(gg, y);
            y = ffn_2->forward(ctx, y);
            x = ggml_add(gg, x, seg_gate(y, ea[5], eb[5]));

            return x;
        }
    };

    class VaceWanAttentionBlock : public WanAttentionBlock {
    protected:
        int block_id;
        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            enum ggml_type wtype = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F32);
            params["modulation"] = ggml_new_tensor_3d(ctx, wtype, dim, 6, 1);
        }

    public:
        VaceWanAttentionBlock(bool t2v_cross_attn,
                              int64_t dim,
                              int64_t ffn_dim,
                              int64_t num_heads,
                              bool qk_norm         = true,
                              bool cross_attn_norm = false,
                              float eps            = 1e-6,
                              int block_id         = 0)
            : WanAttentionBlock(t2v_cross_attn, dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps), block_id(block_id) {
            if (block_id == 0) {
                blocks["before_proj"] = std::shared_ptr<GGMLBlock>(new Linear(dim, dim));
            }
            blocks["after_proj"] = std::shared_ptr<GGMLBlock>(new Linear(dim, dim));
        }

        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                                      ggml_tensor* c,
                                                      ggml_tensor* x,
                                                      ggml_tensor* e,
                                                      ggml_tensor* pe,
                                                      ggml_tensor* context,
                                                      int64_t context_img_len = 257) {
            // x: [N, n_token, dim]
            // e: [N, 6, dim] or [N, T, 6, dim]
            // context: [N, context_img_len + context_txt_len, dim]
            // return [N, n_token, dim]
            if (block_id == 0) {
                auto before_proj = std::dynamic_pointer_cast<Linear>(blocks["before_proj"]);

                c = before_proj->forward(ctx, c);
                c = ggml_add(ctx->ggml_ctx, c, x);
            }

            auto after_proj = std::dynamic_pointer_cast<Linear>(blocks["after_proj"]);

            c           = WanAttentionBlock::forward(ctx, c, e, pe, context, context_img_len);
            auto c_skip = after_proj->forward(ctx, c);

            return {c_skip, c};
        }
    };

    class Head : public GGMLBlock {
    protected:
        int64_t dim;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            enum ggml_type wtype = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F32);
            params["modulation"] = ggml_new_tensor_3d(ctx, wtype, dim, 2, 1);
        }

    public:
        Head(int64_t dim,
             int64_t out_dim,
             std::tuple<int, int, int> patch_size,
             float eps      = 1e-6,
             bool high_prec = false)
            : dim(dim) {
            out_dim = out_dim * std::get<0>(patch_size) * std::get<1>(patch_size) * std::get<2>(patch_size);

            blocks["norm"] = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, eps, false));
            blocks["head"] = std::shared_ptr<GGMLBlock>(new WanLinear(dim, out_dim, true, high_prec));
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* e) {
            // x: [N, n_token, dim]
            // e: [N, dim] or [N, T, dim]
            // return [N, n_token, out_dim]

            auto modulation = params["modulation"];
            e               = ggml_reshape_4d(ctx->ggml_ctx, e, e->ne[0], 1, e->ne[1], e->ne[2]);  // [N, 1, dim] or [N, T, 1, dim]
            e               = ggml_repeat_4d(ctx->ggml_ctx, e, e->ne[0], 2, e->ne[2], e->ne[3]);   // [N, 2, dim] or [N, T, 2, dim]

            e       = ggml_add(ctx->ggml_ctx, e, modulation);  // [N, 2, dim] or [N, T, 2, dim]
            auto es = ggml_ext_chunk(ctx->ggml_ctx, e, 2, 1);  // ([N, 1, dim], ...) or ([N, T, 1, dim], ...)

            auto norm = std::dynamic_pointer_cast<LayerNorm>(blocks["norm"]);
            auto head = std::dynamic_pointer_cast<Linear>(blocks["head"]);

            x = norm->forward(ctx, x);
            x = ggml_add(ctx->ggml_ctx, x, modulate_mul(ctx->ggml_ctx, x, es[1]));
            x = modulate_add(ctx->ggml_ctx, x, es[0]);
            x = head->forward(ctx, x);
            return x;
        }
    };

    class MLPProj : public GGMLBlock {
    protected:
        int64_t in_dim;
        int64_t flf_pos_embed_token_number;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            if (flf_pos_embed_token_number > 0) {
                params["emb_pos"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in_dim, flf_pos_embed_token_number, 1);
            }
        }

    public:
        MLPProj(int64_t in_dim,
                int64_t out_dim,
                int64_t flf_pos_embed_token_number = 0)
            : in_dim(in_dim), flf_pos_embed_token_number(flf_pos_embed_token_number) {
            blocks["proj.0"] = std::shared_ptr<GGMLBlock>(new LayerNorm(in_dim));
            blocks["proj.1"] = std::shared_ptr<GGMLBlock>(new Linear(in_dim, in_dim));
            // proj.2 is nn.GELU()
            blocks["proj.3"] = std::shared_ptr<GGMLBlock>(new Linear(in_dim, out_dim));
            blocks["proj.4"] = std::shared_ptr<GGMLBlock>(new LayerNorm(out_dim));
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* image_embeds) {
            if (flf_pos_embed_token_number > 0) {
                auto emb_pos = params["emb_pos"];

                auto a = ggml_ext_slice(ctx->ggml_ctx, image_embeds, 1, 0, emb_pos->ne[1]);
                auto b = ggml_ext_slice(ctx->ggml_ctx, emb_pos, 1, 0, image_embeds->ne[1]);

                image_embeds = ggml_add(ctx->ggml_ctx, a, b);
            }

            auto proj_0 = std::dynamic_pointer_cast<LayerNorm>(blocks["proj.0"]);
            auto proj_1 = std::dynamic_pointer_cast<Linear>(blocks["proj.1"]);
            auto proj_3 = std::dynamic_pointer_cast<Linear>(blocks["proj.3"]);
            auto proj_4 = std::dynamic_pointer_cast<LayerNorm>(blocks["proj.4"]);

            auto x = proj_0->forward(ctx, image_embeds);
            x      = proj_1->forward(ctx, x);
            x      = ggml_ext_gelu(ctx->ggml_ctx, x, true);
            x      = proj_3->forward(ctx, x);
            x      = proj_4->forward(ctx, x);

            return x;  // clip_extra_context_tokens
        }
    };

    // Causal Conv1d of casual_audio_encoder (MotionEncoder_tc in the
    // reference): replicate padding of (kernel_size - 1) on the left only,
    // then a strided valid conv. Weights are stored f16 but the conv computes
    // in f32 (wav2vec2 lesson: the stock f16 im2col path alone costs ~5e-3
    // NRMSE at the root of a deep pipeline).
    class WanS2VCausalConv1d : public UnaryBlock {
    protected:
        int64_t in_channels;
        int64_t out_channels;
        int kernel_size;
        int stride;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            ggml_type wtype = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F32);
            // torch [OC, IC, K] -> ne [K, IC, OC]
            params["weight"] = ggml_new_tensor_3d(ctx, wtype, kernel_size, in_channels, out_channels);
            params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
        }

    public:
        WanS2VCausalConv1d(int64_t in_channels, int64_t out_channels, int kernel_size, int stride = 1)
            : in_channels(in_channels), out_channels(out_channels), kernel_size(kernel_size), stride(stride) {}

        // x: ne [T, IC, N] -> ne [T_out, OC, N], T_out = floor((T + k - 1 - k)/s) + 1
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto gg = ctx->ggml_ctx;
            auto w  = params["weight"];
            if (w->type != GGML_TYPE_F32) {
                w = ggml_cast(gg, w, GGML_TYPE_F32);
            }
            auto first = ggml_ext_slice(gg, x, 0, 0, 1);  // [1, IC, N]
            for (int i = 0; i < kernel_size - 1; i++) {
                x = ggml_concat(gg, first, x, 0);
            }
            x      = Wav2Vec2::ggml_ext_conv_1d_f32(gg, w, x, stride, 0);
            auto b = ggml_reshape_3d(gg, params["bias"], 1, out_channels, 1);
            return ggml_add(gg, x, b);
        }
    };

    // casual_audio_encoder (sic): learned weighted sum over the 25 wav2vec2
    // hidden states + MotionEncoder_tc projection 1024 -> 5120 with a local
    // (num_token heads) and a global (AdaIN) branch.
    class WanS2VCausalAudioEncoder : public GGMLBlock {
    protected:
        int64_t num_wav2vec_layers;
        int64_t dim;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            ggml_type wtype = get_type(prefix + "weights", tensor_storage_map, GGML_TYPE_F32);
            // torch [1, 25, 1, 1] -> ne [1, 1, 25, 1]
            params["weights"] = ggml_new_tensor_4d(ctx, wtype, 1, 1, num_wav2vec_layers, 1);
            ggml_type ptype   = get_type(prefix + "encoder.padding_tokens", tensor_storage_map, GGML_TYPE_F32);
            // torch [1, 1, 1, dim] -> ne [dim, 1, 1, 1]
            params["encoder.padding_tokens"] = ggml_new_tensor_1d(ctx, ptype, dim);
        }

    public:
        int64_t num_token;

        WanS2VCausalAudioEncoder(int64_t audio_dim,
                                 int64_t dim,
                                 int64_t num_token,
                                 int64_t num_wav2vec_layers = 25)
            : num_wav2vec_layers(num_wav2vec_layers), dim(dim), num_token(num_token) {
            blocks["encoder.conv1_local.conv"]  = std::shared_ptr<GGMLBlock>(new WanS2VCausalConv1d(audio_dim, dim / 4 * num_token, 3, 1));
            blocks["encoder.conv1_global.conv"] = std::shared_ptr<GGMLBlock>(new WanS2VCausalConv1d(audio_dim, dim / 4, 3, 1));
            blocks["encoder.conv2.conv"]        = std::shared_ptr<GGMLBlock>(new WanS2VCausalConv1d(dim / 4, dim / 2, 3, 2));
            blocks["encoder.conv3.conv"]        = std::shared_ptr<GGMLBlock>(new WanS2VCausalConv1d(dim / 2, dim, 3, 2));
            blocks["encoder.final_linear"]      = std::shared_ptr<GGMLBlock>(new WanLinear(dim, dim, true, true));
        }

        // audio_input: ne [T, audio_dim, num_layers, 1], already prefixed with
        // the repeated first column for the motion frames.
        // Returns {global ne [dim, 1, T_lat], local ne [dim, num_token + 1, T_lat]}
        // with T_lat = T downsampled x4 by the two strided convs.
        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                                      ggml_tensor* x,
                                                      const std::function<void(const std::string&, ggml_tensor*)>& observer = nullptr) {
            auto gg = ctx->ggml_ctx;

            auto conv1_local  = std::dynamic_pointer_cast<WanS2VCausalConv1d>(blocks["encoder.conv1_local.conv"]);
            auto conv1_global = std::dynamic_pointer_cast<WanS2VCausalConv1d>(blocks["encoder.conv1_global.conv"]);
            auto conv2        = std::dynamic_pointer_cast<WanS2VCausalConv1d>(blocks["encoder.conv2.conv"]);
            auto conv3        = std::dynamic_pointer_cast<WanS2VCausalConv1d>(blocks["encoder.conv3.conv"]);
            auto final_linear = std::dynamic_pointer_cast<Linear>(blocks["encoder.final_linear"]);

            // learned weighted mean over the wav2vec2 hidden states
            auto w = params["weights"];  // ne [1, 1, num_layers, 1]
            if (w->type != GGML_TYPE_F32) {
                w = ggml_cast(gg, w, GGML_TYPE_F32);
            }
            w         = ggml_silu(gg, w);
            auto wsum = ggml_sum(gg, w);
            if (observer) {
                observer("audio_in", x);
            }
            x         = ggml_mul(gg, x, w);                                 // [T, audio_dim, num_layers]
            if (observer) {
                observer("audio_mul", x);
            }
            x         = ggml_ext_cont(gg, ggml_permute(gg, x, 1, 2, 0, 3));  // [num_layers, T, audio_dim]
            if (observer) {
                observer("audio_perm", x);
            }
            x         = ggml_sum_rows(gg, x);                                // [1, T, audio_dim]
            if (observer) {
                observer("audio_sumrows", x);
            }
            x         = ggml_div(gg, x, wsum);
            x         = ggml_reshape_3d(gg, x, x->ne[1], x->ne[2], 1);  // [T, audio_dim, 1]

            // norm(over channels) + SiLU + conv2 + norm + SiLU + conv3 + norm + SiLU
            auto chain = [&](ggml_tensor* h) {  // h: [T, dim/4, B] -> [dim, T/4, B]
                h = ggml_ext_cont(gg, ggml_permute(gg, h, 1, 0, 2, 3));  // [C, T, B]
                h = ggml_ext_layer_norm(gg, h, nullptr, nullptr, 1e-6f);
                h = ggml_silu_inplace(gg, h);
                h = ggml_ext_cont(gg, ggml_permute(gg, h, 1, 0, 2, 3));  // [T, C, B]
                h = conv2->forward(ctx, h);
                h = ggml_ext_cont(gg, ggml_permute(gg, h, 1, 0, 2, 3));
                h = ggml_ext_layer_norm(gg, h, nullptr, nullptr, 1e-6f);
                h = ggml_silu_inplace(gg, h);
                h = ggml_ext_cont(gg, ggml_permute(gg, h, 1, 0, 2, 3));
                h = conv3->forward(ctx, h);
                h = ggml_ext_cont(gg, ggml_permute(gg, h, 1, 0, 2, 3));  // [dim, T_out, B]
                h = ggml_ext_layer_norm(gg, h, nullptr, nullptr, 1e-6f);
                h = ggml_silu_inplace(gg, h);
                return h;
            };

            if (observer) {
                observer("audio_weighted", x);
            }

            // local branch: the num_token conv heads become the ggml batch dim
            auto local = conv1_local->forward(ctx, x);                          // [T, dim/4*num_token, 1]
            if (observer) {
                observer("audio_conv1_local_raw", local);
            }
            local      = ggml_reshape_3d(gg, local, local->ne[0], dim / 4, num_token);
            local      = chain(local);                                           // [dim, T_lat, num_token]
            if (observer) {
                observer("audio_local_stage3", local);
            }
            local      = ggml_ext_cont(gg, ggml_permute(gg, local, 0, 2, 1, 3));  // [dim, num_token, T_lat]
            auto pad   = params["encoder.padding_tokens"];                       // ne [dim]
            if (pad->type != GGML_TYPE_F32) {
                pad = ggml_cast(gg, pad, GGML_TYPE_F32);
            }
            pad   = ggml_reshape_3d(gg, pad, dim, 1, 1);
            pad   = ggml_repeat_4d(gg, pad, dim, 1, local->ne[2], 1);
            local = ggml_concat(gg, local, pad, 1);  // [dim, num_token + 1, T_lat]

            // global branch (AdaIN vector), shares conv2/conv3 with the local one
            auto global = conv1_global->forward(ctx, x);  // [T, dim/4, 1]
            global      = chain(global);                  // [dim, T_lat, 1]
            global      = final_linear->forward(ctx, global);
            global      = ggml_reshape_3d(gg, global, global->ne[0], 1, global->ne[1]);  // [dim, 1, T_lat]

            return {global, local};
        }
    };

    // AudioInjector_WAN: one standard Wan cross-attention (audio tokens as
    // context) plus one AdaLayerNorm linear per injected layer. The layer ->
    // injector index mapping comes from config.audio_inject_layers.
    class WanS2VAudioInjector : public GGMLBlock {
    public:
        int64_t dim;

        WanS2VAudioInjector(int64_t num_injectors,
                            int64_t dim,
                            int64_t num_heads,
                            bool enable_adain = true,
                            bool qk_norm      = true,
                            float eps         = 1e-6)
            : dim(dim) {
            for (int64_t i = 0; i < num_injectors; i++) {
                blocks["injector." + std::to_string(i)] = std::shared_ptr<GGMLBlock>(new WanT2VCrossAttention(dim, num_heads, qk_norm, eps, true));
                if (enable_adain) {
                    // diffusers AdaLayerNorm: SiLU -> Linear(dim -> 2*dim), norm has no affine params
                    blocks["injector_adain_layers." + std::to_string(i) + ".linear"] = std::shared_ptr<GGMLBlock>(new WanLinear(dim, dim * 2, true, true));
                }
            }
        }

        // video:  ne [dim, n_tok_per_frame, T]   (the noisy-video tokens, one batch row per latent frame)
        // merged: ne [dim, num_token + 1, T]      (per-frame audio tokens, cross-attn context)
        // global: ne [dim, 1, T]                  (per-frame AdaIN vector)
        // Returns the residual to add to the video tokens, ne [dim, n_tok_per_frame, T].
        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             int id,
                             ggml_tensor* video,
                             ggml_tensor* merged,
                             ggml_tensor* global) {
            auto gg     = ctx->ggml_ctx;
            auto linear = std::dynamic_pointer_cast<Linear>(blocks["injector_adain_layers." + std::to_string(id) + ".linear"]);
            auto attn   = std::dynamic_pointer_cast<WanT2VCrossAttention>(blocks["injector." + std::to_string(id)]);

            // diffusers AdaLayerNorm with chunk_dim=1: shift first, scale second, norm eps 1e-5
            auto temb  = ggml_reshape_2d(gg, ggml_ext_cont(gg, global), global->ne[0], global->ne[2]);  // [dim, T]
            temb       = ggml_silu(gg, temb);
            temb       = linear->forward(ctx, temb);       // [2*dim, T]
            auto shift = ggml_ext_slice(gg, temb, 0, 0, dim);
            auto scale = ggml_ext_slice(gg, temb, 0, dim, 2 * dim);
            shift      = ggml_reshape_3d(gg, shift, dim, 1, shift->ne[1]);
            scale      = ggml_reshape_3d(gg, scale, dim, 1, scale->ne[1]);

            auto h = ggml_ext_layer_norm(gg, video, nullptr, nullptr, 1e-5f);
            h      = ggml_add(gg, ggml_add(gg, h, ggml_mul(gg, h, scale)), shift);
            return attn->forward(ctx, h, merged, 0);
        }
    };

    class Wan : public GGMLBlock {
    protected:
        WanConfig config;

    public:
        Wan() {}
        Wan(WanConfig config)
            : config(config) {
            // S2V verification demands f32 compute on f16-stored weights
            // (wav2vec2 lesson); the other variants keep the fast f16 path.
            bool high_prec = config.model_type == "s2v";

            // patch_embedding
            blocks["patch_embedding"] = std::shared_ptr<GGMLBlock>(new WanConv3d(config.in_dim, config.dim, config.patch_size, config.patch_size, high_prec));

            // text_embedding
            blocks["text_embedding.0"] = std::shared_ptr<GGMLBlock>(new WanLinear(config.text_dim, config.dim, true, high_prec));
            // text_embedding.1 is nn.GELU()
            blocks["text_embedding.2"] = std::shared_ptr<GGMLBlock>(new WanLinear(config.dim, config.dim, true, high_prec));

            // time_embedding
            blocks["time_embedding.0"] = std::shared_ptr<GGMLBlock>(new WanLinear(config.freq_dim, config.dim, true, high_prec));
            // time_embedding.1 is nn.SiLU()
            blocks["time_embedding.2"] = std::shared_ptr<GGMLBlock>(new WanLinear(config.dim, config.dim, true, high_prec));

            // time_projection.0 is nn.SiLU()
            blocks["time_projection.1"] = std::shared_ptr<GGMLBlock>(new WanLinear(config.dim, config.dim * 6, true, high_prec));

            // blocks (S2V keeps the standard t2v text cross-attention)
            bool t2v_cross_attn = config.model_type == "t2v" || config.model_type == "s2v";
            for (int i = 0; i < config.num_layers; i++) {
                auto block                            = std::shared_ptr<GGMLBlock>(new WanAttentionBlock(t2v_cross_attn,
                                                                                                         config.dim,
                                                                                                         config.ffn_dim,
                                                                                                         config.num_heads,
                                                                                                         config.qk_norm,
                                                                                                         config.cross_attn_norm,
                                                                                                         config.eps,
                                                                                                         high_prec));
                blocks["blocks." + std::to_string(i)] = block;
            }

            // head
            blocks["head"] = std::shared_ptr<GGMLBlock>(new Head(config.dim, config.out_dim, config.patch_size, config.eps, high_prec));

            // img_emb
            if (config.model_type == "i2v") {
                blocks["img_emb"] = std::shared_ptr<GGMLBlock>(new MLPProj(1280, config.dim, config.flf_pos_embed_token_number));
            }

            // s2v extras (Wan2.2-S2V-14B)
            if (config.model_type == "s2v") {
                blocks["casual_audio_encoder"] = std::shared_ptr<GGMLBlock>(new WanS2VCausalAudioEncoder(config.audio_dim,
                                                                                                         config.dim,
                                                                                                         config.num_audio_token));
                blocks["audio_injector"]       = std::shared_ptr<GGMLBlock>(new WanS2VAudioInjector((int64_t)config.audio_inject_layers.size(),
                                                                                                    config.dim,
                                                                                                    config.num_heads,
                                                                                                    true,
                                                                                                    config.qk_norm,
                                                                                                    config.eps));
                // FramePack motion tokenizers: finest to coarsest reference frames
                blocks["frame_packer.proj"]    = std::shared_ptr<GGMLBlock>(new WanConv3d(16, config.dim, {1, 2, 2}, {1, 2, 2}, true));
                blocks["frame_packer.proj_2x"] = std::shared_ptr<GGMLBlock>(new WanConv3d(16, config.dim, {2, 4, 4}, {2, 4, 4}, true));
                blocks["frame_packer.proj_4x"] = std::shared_ptr<GGMLBlock>(new WanConv3d(16, config.dim, {4, 8, 8}, {4, 8, 8}, true));
                // pose conditioning patch embedding (added to patch_embedding output)
                blocks["cond_encoder"] = std::shared_ptr<GGMLBlock>(new WanConv3d(config.cond_dim, config.dim, config.patch_size, config.patch_size, true));
                // token role embedding: 0 = noised video, 1 = reference, 2 = motion
                blocks["trainable_cond_mask"] = std::shared_ptr<GGMLBlock>(new Embedding(3, config.dim));
            }

            // vace
            if (config.vace_layers > 0) {
                for (int i = 0; i < config.vace_layers; i++) {
                    auto block                                 = std::shared_ptr<GGMLBlock>(new VaceWanAttentionBlock(config.model_type == "t2v",
                                                                                                                      config.dim,
                                                                                                                      config.ffn_dim,
                                                                                                                      config.num_heads,
                                                                                                                      config.qk_norm,
                                                                                                                      config.cross_attn_norm,
                                                                                                                      config.eps,
                                                                                                                      i));
                    blocks["vace_blocks." + std::to_string(i)] = block;
                }

                int step = config.num_layers / config.vace_layers;
                int n    = 0;
                for (int i = 0; i < config.num_layers; i += step) {
                    this->config.vace_layers_mapping[i] = n;
                    n++;
                }

                blocks["vace_patch_embedding"] = std::shared_ptr<GGMLBlock>(new Conv3d(config.vace_in_dim, config.dim, config.patch_size, config.patch_size));
            }
        }

        ggml_tensor* pad_to_patch_size(GGMLRunnerContext* ctx,
                                       ggml_tensor* x) {
            int64_t W = x->ne[0];
            int64_t H = x->ne[1];
            int64_t T = x->ne[2];

            int pad_t = (std::get<0>(config.patch_size) - T % std::get<0>(config.patch_size)) % std::get<0>(config.patch_size);
            int pad_h = (std::get<1>(config.patch_size) - H % std::get<1>(config.patch_size)) % std::get<1>(config.patch_size);
            int pad_w = (std::get<2>(config.patch_size) - W % std::get<2>(config.patch_size)) % std::get<2>(config.patch_size);
            ggml_ext_pad(ctx->ggml_ctx, x, pad_w, pad_h, pad_t, 0, ctx->circular_x_enabled, ctx->circular_y_enabled);
            return x;
        }

        ggml_tensor* unpatchify(ggml_context* ctx,
                                ggml_tensor* x,
                                int64_t t_len,
                                int64_t h_len,
                                int64_t w_len) {
            // x: [N, t_len*h_len*w_len, pt*ph*pw*C]
            // return: [N*C, t_len*pt, h_len*ph, w_len*pw]
            int64_t N  = x->ne[3];
            int64_t pt = std::get<0>(config.patch_size);
            int64_t ph = std::get<1>(config.patch_size);
            int64_t pw = std::get<2>(config.patch_size);
            int64_t C  = x->ne[0] / pt / ph / pw;

            GGML_ASSERT(C * pt * ph * pw == x->ne[0]);

            x = ggml_reshape_4d(ctx, x, C, pw * ph * pt, w_len * h_len * t_len, N);  // [N, t_len*h_len*w_len, pt*ph*pw, C]
            x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 1, 2, 0, 3));      // [N, C, t_len*h_len*w_len, pt*ph*pw]
            x = ggml_reshape_4d(ctx, x, pw, ph * pt, w_len, h_len * t_len * C * N);  // [N*C*t_len*h_len, w_len, pt*ph, pw]
            x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 2, 1, 3));      // [N*C*t_len*h_len, pt*ph, w_len, pw]
            x = ggml_reshape_4d(ctx, x, pw * w_len, ph, pt, h_len * t_len * C * N);  // [N*C*t_len*h_len, pt, ph, w_len*pw]
            x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 2, 1, 3));      // [N*C*t_len*h_len, ph, pt, w_len*pw]
            x = ggml_reshape_4d(ctx, x, pw * w_len, pt, ph * h_len, t_len * C * N);  // [N*C*t_len, h_len*ph, pt, w_len*pw]
            x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 0, 2, 1, 3));      // [N*C*t_len, pt, h_len*ph, w_len*pw]
            x = ggml_reshape_4d(ctx, x, pw * w_len, ph * h_len, pt * t_len, C * N);  // [N*C, t_len*pt, h_len*ph, w_len*pw]
            return x;
        }

        ggml_tensor* forward_orig(GGMLRunnerContext* ctx,
                                  ggml_tensor* x,
                                  ggml_tensor* timestep,
                                  ggml_tensor* context,
                                  ggml_tensor* pe,
                                  ggml_tensor* clip_fea     = nullptr,
                                  ggml_tensor* vace_context = nullptr,
                                  float vace_strength       = 1.f,
                                  int64_t N                 = 1) {
            // x: [N*C, T, H, W], C => in_dim
            // vace_context: [N*vace_in_dim, T, H, W]
            // timestep: [N,] or [T]
            // context: [N, L, text_dim]
            // return: [N, t_len*h_len*w_len, out_dim*pt*ph*pw]

            GGML_ASSERT(N == 1);

            auto patch_embedding = std::dynamic_pointer_cast<Conv3d>(blocks["patch_embedding"]);

            auto text_embedding_0 = std::dynamic_pointer_cast<Linear>(blocks["text_embedding.0"]);
            auto text_embedding_2 = std::dynamic_pointer_cast<Linear>(blocks["text_embedding.2"]);

            auto time_embedding_0  = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.0"]);
            auto time_embedding_2  = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.2"]);
            auto time_projection_1 = std::dynamic_pointer_cast<Linear>(blocks["time_projection.1"]);

            auto head = std::dynamic_pointer_cast<Head>(blocks["head"]);

            // patch_embedding
            x = patch_embedding->forward(ctx, x);                                                    // [N*dim, t_len, h_len, w_len]
            x = ggml_reshape_3d(ctx->ggml_ctx, x, x->ne[0] * x->ne[1] * x->ne[2], x->ne[3] / N, N);  // [N, dim, t_len*h_len*w_len]
            x = ggml_ext_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));  // [N, t_len*h_len*w_len, dim]

            // time_embedding
            auto e = ggml_ext_timestep_embedding(ctx->ggml_ctx, timestep, config.freq_dim);
            e      = time_embedding_0->forward(ctx, e);
            e      = ggml_silu_inplace(ctx->ggml_ctx, e);
            e      = time_embedding_2->forward(ctx, e);  // [N, dim] or [N, T, dim]

            // time_projection
            auto e0 = ggml_silu(ctx->ggml_ctx, e);
            e0      = time_projection_1->forward(ctx, e0);
            e0      = ggml_reshape_4d(ctx->ggml_ctx, e0, e0->ne[0] / 6, 6, e0->ne[1], e0->ne[2]);  //  [N, 6, dim] or [N, T, 6, dim]

            context = text_embedding_0->forward(ctx, context);
            context = ggml_ext_gelu(ctx->ggml_ctx, context);
            context = text_embedding_2->forward(ctx, context);  // [N, context_txt_len, dim]

            int64_t context_img_len = 0;
            if (clip_fea != nullptr) {
                if (config.model_type == "i2v") {
                    auto img_emb     = std::dynamic_pointer_cast<MLPProj>(blocks["img_emb"]);
                    auto context_img = img_emb->forward(ctx, clip_fea);                      // [N, context_img_len, dim]
                    context          = ggml_concat(ctx->ggml_ctx, context_img, context, 1);  // [N, context_img_len + context_txt_len, dim]
                }
                context_img_len = clip_fea->ne[1];  // 257
            }

            // vace_patch_embedding
            ggml_tensor* c = nullptr;
            if (config.vace_layers > 0) {
                auto vace_patch_embedding = std::dynamic_pointer_cast<Conv3d>(blocks["vace_patch_embedding"]);

                c = vace_patch_embedding->forward(ctx, vace_context);                                    // [N*dim, t_len, h_len, w_len]
                c = ggml_reshape_3d(ctx->ggml_ctx, c, c->ne[0] * c->ne[1] * c->ne[2], c->ne[3] / N, N);  // [N, dim, t_len*h_len*w_len]
                c = ggml_ext_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx->ggml_ctx, c, 1, 0, 2, 3));  // [N, t_len*h_len*w_len, dim]
            }
            sd::ggml_graph_cut::mark_graph_cut(x, "wan.prelude", "x");
            // sd::ggml_graph_cut::mark_graph_cut(e, "wan.prelude", "e");
            // sd::ggml_graph_cut::mark_graph_cut(e0, "wan.prelude", "e0");
            // sd::ggml_graph_cut::mark_graph_cut(context, "wan.prelude", "context");
            if (c != nullptr) {
                sd::ggml_graph_cut::mark_graph_cut(c, "wan.prelude", "c");
            }

            auto x_orig = x;

            for (int i = 0; i < config.num_layers; i++) {
                auto block = std::dynamic_pointer_cast<WanAttentionBlock>(blocks["blocks." + std::to_string(i)]);

                x = block->forward(ctx, x, e0, pe, context, context_img_len);

                auto iter = config.vace_layers_mapping.find(i);
                if (iter != config.vace_layers_mapping.end()) {
                    int n = iter->second;

                    auto vace_block = std::dynamic_pointer_cast<VaceWanAttentionBlock>(blocks["vace_blocks." + std::to_string(n)]);

                    auto result = vace_block->forward(ctx, c, x_orig, e0, pe, context, context_img_len);
                    auto c_skip = result.first;
                    c           = result.second;
                    c_skip      = ggml_ext_scale(ctx->ggml_ctx, c_skip, vace_strength);
                    x           = ggml_add(ctx->ggml_ctx, x, c_skip);
                }
                sd::ggml_graph_cut::mark_graph_cut(x, "wan.blocks." + std::to_string(i), "x");
                if (c != nullptr) {
                    sd::ggml_graph_cut::mark_graph_cut(c, "wan.blocks." + std::to_string(i), "c");
                }
            }

            x = head->forward(ctx, x, e);  // [N, t_len*h_len*w_len, pt*ph*pw*out_dim]

            return x;
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* timestep,
                             ggml_tensor* context,
                             ggml_tensor* pe,
                             ggml_tensor* clip_fea        = nullptr,
                             ggml_tensor* time_dim_concat = nullptr,
                             ggml_tensor* vace_context    = nullptr,
                             float vace_strength          = 1.f,
                             int64_t N                    = 1) {
            // Forward pass of DiT.
            // x: [N*C, T, H, W]
            // timestep: [N,]
            // context: [N, L, D]
            // pe: [L, d_head/2, 2, 2]
            // time_dim_concat: [N*C, T2, H, W]
            // return: [N*C, T, H, W]

            GGML_ASSERT(N == 1);

            int64_t W = x->ne[0];
            int64_t H = x->ne[1];
            int64_t T = x->ne[2];
            int64_t C = x->ne[3];

            x = pad_to_patch_size(ctx, x);

            int64_t t_len = ((T + (std::get<0>(config.patch_size) / 2)) / std::get<0>(config.patch_size));
            int64_t h_len = ((H + (std::get<1>(config.patch_size) / 2)) / std::get<1>(config.patch_size));
            int64_t w_len = ((W + (std::get<2>(config.patch_size) / 2)) / std::get<2>(config.patch_size));

            if (time_dim_concat != nullptr) {
                time_dim_concat = pad_to_patch_size(ctx, time_dim_concat);
                x               = ggml_concat(ctx->ggml_ctx, x, time_dim_concat, 2);  // [N*C, (T+pad_t) + (T2+pad_t2), H + pad_h, W + pad_w]
                t_len           = ((x->ne[2] + (std::get<0>(config.patch_size) / 2)) / std::get<0>(config.patch_size));
            }

            auto out = forward_orig(ctx, x, timestep, context, pe, clip_fea, vace_context, vace_strength, N);  // [N, t_len*h_len*w_len, pt*ph*pw*C]

            out = unpatchify(ctx->ggml_ctx, out, t_len, h_len, w_len);  // [N*C, (T+pad_t) + (T2+pad_t2), H + pad_h, W + pad_w]

            // slice

            out = ggml_ext_slice(ctx->ggml_ctx, out, 2, 0, T);  // [N*C, T, H + pad_h, W + pad_w]
            out = ggml_ext_slice(ctx->ggml_ctx, out, 1, 0, H);  // [N*C, T, H, W + pad_w]
            out = ggml_ext_slice(ctx->ggml_ctx, out, 0, 0, W);  // [N*C, T, H, W]

            return out;
        }

        // FramePack (S2V): compress the motion history (end-aligned, zero left
        // padding, drop_mode='padd') into tokens: buckets {1, 2, 16} latent
        // frames from most recent to oldest, projected by proj / proj_2x /
        // proj_4x. Token order matches the reference: post, 2x, 4x.
        ggml_tensor* frame_pack_motion_tokens(GGMLRunnerContext* ctx, ggml_tensor* m) {
            // m: ne [W, H, T_m, 16]
            auto gg             = ctx->ggml_ctx;
            const int64_t total = 19;  // sum of zip_frame_buckets {1, 2, 16}
            int64_t T_m         = m->ne[2];
            if (T_m > total) {
                m = ggml_ext_slice(gg, m, 2, T_m - total, T_m);
            } else if (T_m < total) {
                auto zero = ggml_ext_slice(gg, m, 2, 0, 1);
                zero      = ggml_scale(gg, zero, 0.0f);
                zero      = ggml_repeat_4d(gg, zero, m->ne[0], m->ne[1], total - T_m, m->ne[3]);
                m         = ggml_concat(gg, zero, m, 2);
            }
            auto proj    = std::dynamic_pointer_cast<Conv3d>(blocks["frame_packer.proj"]);
            auto proj_2x = std::dynamic_pointer_cast<Conv3d>(blocks["frame_packer.proj_2x"]);
            auto proj_4x = std::dynamic_pointer_cast<Conv3d>(blocks["frame_packer.proj_4x"]);

            auto lat_4x   = ggml_ext_slice(gg, m, 2, 0, 16);
            auto lat_2x   = ggml_ext_slice(gg, m, 2, 16, 18);
            auto lat_post = ggml_ext_slice(gg, m, 2, 18, 19);

            auto tok = [&](std::shared_ptr<Conv3d> p, ggml_tensor* v) {
                v = p->forward(ctx, v);  // [w', h', t', dim]
                v = ggml_reshape_3d(gg, v, v->ne[0] * v->ne[1] * v->ne[2], v->ne[3], 1);
                return ggml_ext_cont(gg, ggml_ext_torch_permute(gg, v, 1, 0, 2, 3));  // [dim, L, 1]
            };
            auto out = ggml_concat(gg, tok(proj, lat_post), tok(proj_2x, lat_2x), 1);
            return ggml_concat(gg, out, tok(proj_4x, lat_4x), 1);
        }

        // S2V forward (WanModel_S2V.forward in the reference). Token sequence:
        // [noisy video | reference image | FramePack motion (unless dropped)].
        // timestep holds {t, 0} (zero_timestep=True: ref/motion tokens are
        // modulated with the t=0 embedding). The observer sees the output of
        // every block BEFORE the audio injection at that layer, matching the
        // reference forward hooks used to build the Phase 2 gate corpus.
        ggml_tensor* forward_s2v(GGMLRunnerContext* ctx,
                                 ggml_tensor* x,               // [W, H, T, C]
                                 ggml_tensor* timestep,        // [2] = {t, 0}
                                 ggml_tensor* context,         // [text_dim, text_len, 1]
                                 ggml_tensor* ref_latents,     // [W, H, 1, C]
                                 ggml_tensor* motion_latents,  // [W, H, T_m, C] or nullptr
                                 ggml_tensor* cond_states,     // [W, H, T, C] or nullptr (pose)
                                 ggml_tensor* audio_input,     // [T_a, audio_dim, 25, 1]
                                 ggml_tensor* pe,
                                 ggml_tensor* cond_mask_ids,  // I32 [L_total]
                                 int motion_frames_pix,       // pixel-space motion frames (73)
                                 int motion_lat_frames,       // latent motion frames (19)
                                 bool drop_motion,
                                 const std::function<void(const std::string&, ggml_tensor*)>& observer = nullptr) {
            auto gg = ctx->ggml_ctx;

            auto patch_embedding   = std::dynamic_pointer_cast<Conv3d>(blocks["patch_embedding"]);
            auto text_embedding_0  = std::dynamic_pointer_cast<Linear>(blocks["text_embedding.0"]);
            auto text_embedding_2  = std::dynamic_pointer_cast<Linear>(blocks["text_embedding.2"]);
            auto time_embedding_0  = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.0"]);
            auto time_embedding_2  = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.2"]);
            auto time_projection_1 = std::dynamic_pointer_cast<Linear>(blocks["time_projection.1"]);
            auto head              = std::dynamic_pointer_cast<Head>(blocks["head"]);
            auto audio_encoder     = std::dynamic_pointer_cast<WanS2VCausalAudioEncoder>(blocks["casual_audio_encoder"]);
            auto injector          = std::dynamic_pointer_cast<WanS2VAudioInjector>(blocks["audio_injector"]);
            auto cond_mask         = std::dynamic_pointer_cast<Embedding>(blocks["trainable_cond_mask"]);

            // audio: prefix the first column repeated for the motion frames,
            // encode, then keep only the frames of the denoised clip.
            // The slice view must be made contiguous: the Metal repeat kernel
            // reads the source as if densely packed and returns garbage/NaN on
            // the strided view (CPU handles it; caught at render size T=17).
            auto first_col = ggml_ext_cont(gg, ggml_ext_slice(gg, audio_input, 0, 0, 1));
            auto prefix    = ggml_repeat_4d(gg, first_col, motion_frames_pix, audio_input->ne[1], audio_input->ne[2], audio_input->ne[3]);
            auto audio     = ggml_concat(gg, prefix, audio_input, 0);
            auto audio_res = audio_encoder->forward(ctx, audio, observer);
            int64_t t_aud  = audio_res.second->ne[2];
            auto merged    = ggml_ext_slice(gg, audio_res.second, 2, motion_lat_frames, t_aud);  // [dim, n_tok+1, T_lat]
            auto global    = ggml_ext_slice(gg, audio_res.first, 2, motion_lat_frames, t_aud);   // [dim, 1, T_lat]
            if (observer) {
                observer("merged_audio_emb", merged);
                observer("audio_emb_global", global);
            }

            auto tokens = [&](ggml_tensor* v) {  // conv3d output [w', h', t', dim] -> [dim, L, 1]
                v = ggml_reshape_3d(gg, v, v->ne[0] * v->ne[1] * v->ne[2], v->ne[3], 1);
                return ggml_ext_cont(gg, ggml_ext_torch_permute(gg, v, 1, 0, 2, 3));
            };

            // noisy video (+ pose cond added on the patch embedding)
            x             = patch_embedding->forward(ctx, x);  // [w_len, h_len, t_len, dim]
            int64_t w_len = x->ne[0], h_len = x->ne[1], t_len = x->ne[2];
            if (cond_states != nullptr) {
                auto cond_encoder = std::dynamic_pointer_cast<Conv3d>(blocks["cond_encoder"]);
                x                 = ggml_add(gg, x, cond_encoder->forward(ctx, cond_states));
            }
            x               = tokens(x);  // [dim, L_vid, 1]
            int64_t seg_idx = t_len * h_len * w_len;

            // reference image tokens
            auto ref = tokens(patch_embedding->forward(ctx, ref_latents));
            x        = ggml_concat(gg, x, ref, 1);

            // motion tokens (FramePack)
            if (!drop_motion && motion_latents != nullptr) {
                x = ggml_concat(gg, x, frame_pack_motion_tokens(ctx, motion_latents), 1);
            }

            // token role embedding: 0 = noisy video, 1 = reference, 2 = motion
            x = ggml_add(gg, x, cond_mask->forward(ctx, cond_mask_ids));

            // time embeddings for {t, 0}
            auto e_full = ggml_ext_timestep_embedding(gg, timestep, config.freq_dim);  // [freq_dim, 2]
            e_full      = time_embedding_0->forward(ctx, e_full);
            e_full      = ggml_silu_inplace(gg, e_full);
            e_full      = time_embedding_2->forward(ctx, e_full);  // [dim, 2]
            auto e0     = ggml_silu(gg, e_full);
            e0          = time_projection_1->forward(ctx, e0);                  // [dim*6, 2]
            e0          = ggml_reshape_3d(gg, e0, config.dim, 6, 2);            // [dim, 6, 2]
            auto e0_vid = ggml_ext_slice(gg, e0, 2, 0, 1);                      // [dim, 6, 1]
            auto e0_zero = ggml_ext_slice(gg, e0, 2, 1, 2);                     // [dim, 6, 1]
            auto e_vid  = ggml_ext_slice(gg, e_full, 1, 0, 1);                  // [dim, 1]

            // text context
            context = text_embedding_0->forward(ctx, context);
            context = gelu_tanh_exact(gg, context);
            context = text_embedding_2->forward(ctx, context);  // [dim, text_len, 1]

            int64_t audio_frames = merged->ne[2];
            // The injection reshapes the video tokens to one batch row per
            // latent frame; a length mismatch would corrupt them silently
            // (integer division below). The reference guarantees t == frames.
            GGML_ASSERT(audio_frames == t_len && seg_idx % audio_frames == 0);
            for (int i = 0; i < config.num_layers; i++) {
                auto block = std::dynamic_pointer_cast<WanAttentionBlock>(blocks["blocks." + std::to_string(i)]);
                x          = block->forward_s2v(ctx, x, e0_vid, e0_zero, seg_idx, pe, context);
                if (observer) {
                    char name[32];
                    snprintf(name, sizeof(name), "block_%02d", i);
                    observer(name, x);
                }
                int inj_id = -1;
                for (size_t j = 0; j < config.audio_inject_layers.size(); j++) {
                    if (config.audio_inject_layers[j] == i) {
                        inj_id = static_cast<int>(j);
                        break;
                    }
                }
                if (inj_id >= 0) {
                    auto video = ggml_ext_slice(gg, x, 1, 0, seg_idx);
                    video      = ggml_reshape_3d(gg, video, config.dim, seg_idx / audio_frames, audio_frames);
                    video      = ggml_add(gg, video, injector->forward(ctx, inj_id, video, merged, global));
                    video      = ggml_reshape_3d(gg, video, config.dim, seg_idx, 1);
                    auto rest  = ggml_ext_slice(gg, x, 1, seg_idx, x->ne[1]);
                    x          = ggml_concat(gg, video, rest, 1);
                    if (observer) {
                        char name[32];
                        snprintf(name, sizeof(name), "inject_%02d", inj_id);
                        observer(name, x);
                    }
                }
            }

            // only the noisy-video tokens reach the head (Head_S2V semantics
            // match the base Head with e = the timestep-t embedding)
            x = ggml_ext_slice(gg, x, 1, 0, seg_idx);
            x = head->forward(ctx, x, e_vid);
            x = unpatchify(gg, x, t_len, h_len, w_len);  // [W, H, T, C]
            return x;
        }
    };

    struct WanRunner : public DiffusionModelRunner {
    public:
        std::string desc = "wan";
        WanConfig config;
        Wan wan;
        std::vector<float> pe_vec;
        SDVersion version;

        WanRunner(ggml_backend_t backend,
                  const String2TensorStorage& tensor_storage_map      = {},
                  const std::string prefix                            = "",
                  SDVersion version                                   = VERSION_WAN2,
                  std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(WanConfig::detect_from_weights(tensor_storage_map, prefix)) {
            if (config.num_layers == 30) {
                if (version == VERSION_WAN2_2_TI2V) {
                    desc             = "Wan2.2-TI2V-5B";
                    config.dim       = 3072;
                    config.eps       = 1e-06f;
                    config.ffn_dim   = 14336;
                    config.freq_dim  = 256;
                    config.in_dim    = 48;
                    config.num_heads = 24;
                    config.out_dim   = 48;
                    config.text_len  = 512;
                } else {
                    if (config.vace_layers > 0) {
                        desc          = "Wan2.1-VACE-1.3B";
                        config.in_dim = 16;
                    } else if (config.model_type == "i2v") {
                        desc          = "Wan2.1-I2V-1.3B";
                        config.in_dim = 36;
                    } else {
                        desc          = "Wan2.1-T2V-1.3B";
                        config.in_dim = 16;
                    }
                    config.dim       = 1536;
                    config.eps       = 1e-06f;
                    config.ffn_dim   = 8960;
                    config.freq_dim  = 256;
                    config.num_heads = 12;
                    config.out_dim   = 16;
                    config.text_len  = 512;
                }
            } else if (config.num_layers == 40) {
                if (config.model_type == "t2v") {
                    if (version == VERSION_WAN2_2_I2V) {
                        desc          = "Wan2.2-I2V-14B";
                        config.in_dim = 36;
                    } else {
                        if (config.vace_layers > 0) {
                            desc = "Wan2.x-VACE-14B";
                        } else {
                            desc = "Wan2.x-T2V-14B";
                        }
                        config.in_dim = 16;
                    }
                } else if (config.model_type == "s2v") {
                    desc          = "Wan2.2-S2V-14B";
                    config.in_dim = 16;
                } else {
                    config.in_dim = 36;
                    if (config.flf_pos_embed_token_number > 0) {
                        desc = "Wan2.1-FLF2V-14B";
                    } else {
                        desc = "Wan2.1-I2V-14B";
                    }
                }
                config.dim       = 5120;
                config.eps       = 1e-06f;
                config.ffn_dim   = 13824;
                config.freq_dim  = 256;
                config.num_heads = 40;
                config.out_dim   = 16;
                config.text_len  = 512;
            } else {
                GGML_ABORT("invalid num_layers(%d) of wan", config.num_layers);
            }

            LOG_INFO("%s", desc.c_str());

            wan = Wan(config);
            wan.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return desc;
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            wan.get_param_tensors(tensors, prefix);
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                                 const sd::Tensor<float>& timesteps_tensor,
                                 const sd::Tensor<float>& context_tensor         = {},
                                 const sd::Tensor<float>& clip_fea_tensor        = {},
                                 const sd::Tensor<float>& c_concat_tensor        = {},
                                 const sd::Tensor<float>& time_dim_concat_tensor = {},
                                 const sd::Tensor<float>& vace_context_tensor    = {},
                                 float vace_strength                             = 1.f) {
            ggml_cgraph* gf = new_graph_custom(WAN_GRAPH_SIZE);

            ggml_tensor* x               = make_input(x_tensor);
            ggml_tensor* timesteps       = make_input(timesteps_tensor);
            ggml_tensor* context         = make_optional_input(context_tensor);
            ggml_tensor* clip_fea        = make_optional_input(clip_fea_tensor);
            ggml_tensor* c_concat        = make_optional_input(c_concat_tensor);
            ggml_tensor* time_dim_concat = make_optional_input(time_dim_concat_tensor);
            ggml_tensor* vace_context    = make_optional_input(vace_context_tensor);

            pe_vec      = Rope::gen_wan_pe(static_cast<int>(x->ne[2]),
                                           static_cast<int>(x->ne[1]),
                                           static_cast<int>(x->ne[0]),
                                           std::get<0>(config.patch_size),
                                           std::get<1>(config.patch_size),
                                           std::get<2>(config.patch_size),
                                           1,
                                           config.theta,
                                           config.axes_dim);
            int pos_len = static_cast<int>(pe_vec.size() / config.axes_dim_sum / 2);
            // LOG_DEBUG("pos_len %d", pos_len);
            auto pe = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, 2, 2, config.axes_dim_sum / 2, pos_len);
            // pe->data = pe_vec.data();
            // print_ggml_tensor(pe);
            // pe->data = nullptr;
            set_backend_tensor_data(pe, pe_vec.data());

            if (c_concat != nullptr) {
                x = ggml_concat(compute_ctx, x, c_concat, 3);
            }

            auto runner_ctx = get_context();

            ggml_tensor* out = wan.forward(&runner_ctx,
                                           x,
                                           timesteps,
                                           context,
                                           pe,
                                           clip_fea,
                                           time_dim_concat,
                                           vace_context,
                                           vace_strength);

            ggml_build_forward_expand(gf, out);

            return gf;
        }

        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timesteps,
                                  const sd::Tensor<float>& context         = {},
                                  const sd::Tensor<float>& clip_fea        = {},
                                  const sd::Tensor<float>& c_concat        = {},
                                  const sd::Tensor<float>& time_dim_concat = {},
                                  const sd::Tensor<float>& vace_context    = {},
                                  float vace_strength                      = 1.f) {
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(x, timesteps, context, clip_fea, c_concat, time_dim_concat, vace_context, vace_strength);
            };

            return restore_trailing_singleton_dims(GGMLRunner::compute<float>(get_graph, n_threads, false, false, false), x.dim());
        }

        // ---- S2V (speech-to-video) forward ----

        std::vector<float> s2v_pe_vec;
        std::vector<int32_t> s2v_mask_vec;
        // Verification control points of the last compute_s2v(capture=...).
        std::vector<std::pair<std::string, ggml_tensor*>> control_points;

        // np.linspace(a, b, n).astype(int) (rope_precompute spatial/temporal sampling)
        static std::vector<int> s2v_linspace_int(double a, double b, int n) {
            std::vector<int> out(n);
            if (n == 1) {
                out[0] = static_cast<int>(a);
                return out;
            }
            for (int i = 0; i < n; i++) {
                out[i] = static_cast<int>(a + (b - a) * i / (n - 1));
            }
            return out;
        }

        static void s2v_append_grid_ids(std::vector<std::vector<float>>& ids,
                                        const std::vector<int>& f_pos,
                                        const std::vector<int>& h_pos,
                                        const std::vector<int>& w_pos) {
            for (int f : f_pos) {
                for (int h : h_pos) {
                    for (int w : w_pos) {
                        ids.push_back({static_cast<float>(f), static_cast<float>(h), static_cast<float>(w)});
                    }
                }
            }
        }

        // Positional ids of the S2V sequence. The noisy video sits at t = 0..t_len-1,
        // the reference image at t = 30, the FramePack motion tokens at negative
        // times (past); rope_precompute's conj() on negative starts is equivalent
        // to a negative position (cos is even, sin is odd).
        std::vector<std::vector<float>> gen_s2v_ids(int64_t t_len, int64_t h_len, int64_t w_len, bool with_motion) {
            std::vector<std::vector<float>> ids;
            std::vector<int> full_h = s2v_linspace_int(0, (double)h_len - 1, (int)h_len);
            std::vector<int> full_w = s2v_linspace_int(0, (double)w_len - 1, (int)w_len);
            std::vector<int> full_t((size_t)t_len);
            for (int i = 0; i < t_len; i++) {
                full_t[i] = i;
            }
            s2v_append_grid_ids(ids, full_t, full_h, full_w);  // noisy video
            s2v_append_grid_ids(ids, {30}, full_h, full_w);    // reference image
            if (with_motion) {
                // buckets {1, 2, 16}: post at t=-1 full res, 2x at t=-3 half res,
                // 4x quarter res: rope_precompute stretches its 4 token-frames
                // over the whole covered range [start=-19, t_f=16), i.e.
                // f_sam = np.linspace(19, 4, 4).astype(int) = {19, 14, 9, 4}
                // conjugated (negative time), NOT 4 consecutive positions.
                // Spatial indices are stretched over the full grid the same way.
                s2v_append_grid_ids(ids, {-1}, full_h, full_w);
                s2v_append_grid_ids(ids, {-3},
                                    s2v_linspace_int(0, (double)h_len - 1, (int)h_len / 2),
                                    s2v_linspace_int(0, (double)w_len - 1, (int)w_len / 2));
                s2v_append_grid_ids(ids, {-19, -14, -9, -4},
                                    s2v_linspace_int(0, (double)h_len - 1, (int)h_len / 4),
                                    s2v_linspace_int(0, (double)w_len - 1, (int)w_len / 4));
            }
            return ids;
        }

        // One S2V denoising forward. x: {W, H, T, C}; context must already be
        // zero-padded to config.text_len rows. capture_blocks lists the block
        // indices to snapshot (kept readable until release_control_points()).
        sd::Tensor<float> compute_s2v(int n_threads,
                                      const sd::Tensor<float>& x,
                                      float timestep,
                                      const sd::Tensor<float>& context,
                                      const sd::Tensor<float>& ref_latents,
                                      const sd::Tensor<float>& motion_latents,
                                      const sd::Tensor<float>& cond_states,
                                      const sd::Tensor<float>& audio_input,
                                      bool drop_motion,
                                      int motion_frames_pix                 = 73,
                                      int motion_lat_frames                 = 19,
                                      const std::vector<int>& capture_blocks = {}) {
            control_points.clear();
            std::vector<float> ts_vec   = {timestep, 0.f};
            sd::Tensor<float> timesteps = sd::Tensor<float>::from_vector(ts_vec);

            auto get_graph = [&]() -> ggml_cgraph* {
                ggml_cgraph* gf = new_graph_custom(WAN_GRAPH_SIZE * 2);
                auto runner_ctx = get_context();

                ggml_tensor* x_in      = make_input(x);
                ggml_tensor* ts_in     = make_input(timesteps);
                ggml_tensor* ctx_in    = make_input(context);
                ggml_tensor* ref_in    = make_input(ref_latents);
                ggml_tensor* motion_in = make_optional_input(motion_latents);
                ggml_tensor* cond_in   = make_optional_input(cond_states);
                ggml_tensor* audio_in  = make_input(audio_input);

                int64_t pt = std::get<0>(config.patch_size), ph = std::get<1>(config.patch_size), pw = std::get<2>(config.patch_size);
                GGML_ASSERT(x_in->ne[0] % pw == 0 && x_in->ne[1] % ph == 0 && x_in->ne[2] % pt == 0);
                int64_t w_len = x_in->ne[0] / pw, h_len = x_in->ne[1] / ph, t_len = x_in->ne[2] / pt;
                int64_t vid_len = t_len * h_len * w_len;
                int64_t ref_len = h_len * w_len;  // 1 latent frame
                bool with_motion = !drop_motion && !motion_latents.empty();
                int64_t mot_len  = 0;
                if (with_motion) {
                    mot_len = ref_len + (h_len / 2) * (w_len / 2) + 4 * (h_len / 4) * (w_len / 4);
                }
                int64_t total_len = vid_len + ref_len + mot_len;

                auto ids  = gen_s2v_ids(t_len, h_len, w_len, with_motion);
                s2v_pe_vec = Rope::embed_nd(ids, 1, static_cast<float>(config.theta), config.axes_dim);
                auto pe    = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, 2, 2, config.axes_dim_sum / 2, total_len);
                set_backend_tensor_data(pe, s2v_pe_vec.data());

                s2v_mask_vec.assign(total_len, 0);
                for (int64_t i = vid_len; i < vid_len + ref_len; i++) {
                    s2v_mask_vec[i] = 1;
                }
                for (int64_t i = vid_len + ref_len; i < total_len; i++) {
                    s2v_mask_vec[i] = 2;
                }
                auto mask_ids = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_I32, total_len);
                set_backend_tensor_data(mask_ids, s2v_mask_vec.data());

                std::function<void(const std::string&, ggml_tensor*)> observer = nullptr;
                std::vector<std::string> wanted;
                if (!capture_blocks.empty()) {
                    for (int idx : capture_blocks) {
                        char name[32];
                        snprintf(name, sizeof(name), "block_%02d", idx);
                        wanted.push_back(name);
                    }
                    for (int j = 0; j < 12; j++) {
                        char name[32];
                        snprintf(name, sizeof(name), "inject_%02d", j);
                        wanted.push_back(name);
                    }
                    wanted.push_back("merged_audio_emb");
                    wanted.push_back("audio_emb_global");
                    wanted.push_back("audio_weighted");
                    wanted.push_back("audio_in");
                    wanted.push_back("audio_mul");
                    wanted.push_back("audio_perm");
                    wanted.push_back("audio_sumrows");
                    wanted.push_back("audio_conv1_local_raw");
                    wanted.push_back("audio_local_stage3");
                    observer = [this, &runner_ctx, wanted](const std::string& name, ggml_tensor* t) {
                        for (const auto& w : wanted) {
                            if (name == w) {
                                auto snapshot = ggml_cpy(runner_ctx.ggml_ctx, t, ggml_dup_tensor(runner_ctx.ggml_ctx, t));
                                ggml_set_output(snapshot);
                                control_points.push_back({name, snapshot});
                                return;
                            }
                        }
                    };
                }

                ggml_tensor* out = wan.forward_s2v(&runner_ctx,
                                                   x_in,
                                                   ts_in,
                                                   ctx_in,
                                                   ref_in,
                                                   motion_in,
                                                   cond_in,
                                                   audio_in,
                                                   pe,
                                                   mask_ids,
                                                   motion_frames_pix,
                                                   motion_lat_frames,
                                                   drop_motion,
                                                   observer);

                for (auto& cp : control_points) {
                    ggml_build_forward_expand(gf, cp.second);
                }
                ggml_build_forward_expand(gf, out);
                return gf;
            };

            // Keep the compute buffer across calls: the sampling loop invokes
            // this every step (twice with CFG) and freeing the ~10 GB buffer
            // per forward causes re-allocation churn. The sampler's
            // RunnerDoneOnExit (or release_control_points for the capture
            // path) performs the final runner_done().
            return take_or_empty(GGMLRunner::compute<float>(get_graph, n_threads, false, false, false));
        }

        sd::Tensor<float> get_control_point(const std::string& name) {
            for (auto& cp : control_points) {
                if (cp.first == name) {
                    return sd::make_sd_tensor_from_ggml<float>(cp.second);
                }
            }
            return {};
        }

        void release_control_points() {
            control_points.clear();
            runner_done();
        }

        // One denoising step of the S2V sampling loop, driven by the generic
        // sampler through DiffusionParams. Without motion latents this is the
        // reference first-clip semantics (drop_motion); segments after the
        // first pass the previous segment's 19 latent frames of history. Pose
        // conditioning is zero (the reference passes zeros when no pose video).
        sd::Tensor<float> compute_s2v_step(int n_threads,
                                           const DiffusionParams& diffusion_params,
                                           const WanDiffusionExtra* extra) {
            GGML_ASSERT(extra->s2v_ref_latent != nullptr && !extra->s2v_ref_latent->empty());
            GGML_ASSERT(extra->s2v_audio_input != nullptr && !extra->s2v_audio_input->empty());
            GGML_ASSERT(diffusion_params.context != nullptr && !diffusion_params.context->empty());
            const auto& x  = *diffusion_params.x;
            const auto& ts = *diffusion_params.timesteps;
            GGML_ASSERT(ts.numel() >= 1);
            float timestep = ts.data()[0];

            // zero-pad the text embeddings to text_len rows (reference contract)
            const auto& raw_context   = *diffusion_params.context;
            int64_t text_dim          = raw_context.shape()[0];
            int64_t n_rows            = raw_context.numel() / text_dim;
            sd::Tensor<float> context = raw_context;
            // An all-zero context means the text encoder never ran - a Wan
            // invocation without --t5xxl loads, renders, and silently ignores
            // the prompt (the output collapses onto the reference image).
            // Diagnosed at the cost of a long bisection; say it out loud.
            {
                bool all_zero = true;
                for (int64_t i = 0; i < raw_context.numel(); ++i) {
                    if (raw_context[i] != 0.0f) {
                        all_zero = false;
                        break;
                    }
                }
                if (all_zero) {
                    LOG_WARN(
                        "S2V text context is all zeros: the prompt is not "
                        "reaching the model. Is --t5xxl (umt5-xxl encoder) "
                        "missing from the invocation?");
                }
            }
            if (n_rows < config.text_len) {
                context = sd::zeros<float>({text_dim, config.text_len, 1});
                std::copy_n(raw_context.data(), static_cast<size_t>(n_rows * text_dim), context.data());
            }

            sd::Tensor<float> cond_states = sd::zeros<float>({x.shape()[0], x.shape()[1], x.shape()[2], config.cond_dim});

            bool has_motion = extra->s2v_motion_latents != nullptr &&
                              !extra->s2v_motion_latents->empty();
            auto out = compute_s2v(n_threads,
                                   x,
                                   timestep,
                                   context,
                                   *extra->s2v_ref_latent,
                                   has_motion ? *extra->s2v_motion_latents : sd::Tensor<float>(),
                                   cond_states,
                                   *extra->s2v_audio_input,
                                   /*drop_motion=*/!has_motion);
            return restore_trailing_singleton_dims(std::move(out), x.dim());
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            const auto* extra = diffusion_extra_as<WanDiffusionExtra>(diffusion_params);
            if (config.model_type == "s2v") {
                return compute_s2v_step(n_threads, diffusion_params, extra);
            }
            return compute(n_threads,
                           *diffusion_params.x,
                           *diffusion_params.timesteps,
                           tensor_or_empty(diffusion_params.context),
                           tensor_or_empty(diffusion_params.y),
                           tensor_or_empty(diffusion_params.c_concat),
                           sd::Tensor<float>(),
                           tensor_or_empty(extra->vace_context),
                           extra->vace_strength);
        }

        void test() {
            ggml_init_params params;
            params.mem_size   = static_cast<size_t>(200 * 1024 * 1024);  // 200 MB
            params.mem_buffer = nullptr;
            params.no_alloc   = false;

            ggml_context* ctx = ggml_init(params);
            GGML_ASSERT(ctx != nullptr);

            {
                // cpu f16: pass
                // cuda f16: pass
                // cpu q8_0: pass
                // auto x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 104, 60, 1, 16);
                // ggml_set_f32(x, 0.01f);
                auto x = sd::load_tensor_from_file_as_tensor<float>("wan_dit_x.bin");
                print_sd_tensor(x);

                std::vector<float> timesteps_vec(3, 1000.f);
                timesteps_vec[0] = 0.f;
                auto timesteps   = sd::Tensor<float>::from_vector(timesteps_vec);

                // auto context = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4096, 512, 1);
                // ggml_set_f32(context, 0.01f);
                auto context = sd::load_tensor_from_file_as_tensor<float>("wan_dit_context.bin");
                print_sd_tensor(context);
                // auto clip_fea = load_tensor_from_file(ctx, "wan_dit_clip_fea.bin");
                // print_ggml_tensor(clip_fea);

                sd::Tensor<float> out;

                int64_t t0   = ggml_time_ms();
                auto out_opt = compute(8, x, timesteps, context, {}, {}, {}, {}, 1.f);
                int64_t t1   = ggml_time_ms();

                GGML_ASSERT(!out_opt.empty());
                out = std::move(out_opt);
                print_sd_tensor(out);
                LOG_DEBUG("wan test done in %lldms", t1 - t0);
            }
        }

        static void load_from_file_and_test(const std::string& file_path) {
            // ggml_backend_t backend = ggml_backend_cuda_init(0);
            ggml_backend_t backend    = sd_backend_cpu_init();
            ggml_type model_data_type = GGML_TYPE_F16;
            LOG_INFO("loading from '%s'", file_path.c_str());

            auto model_manager        = std::make_shared<ModelManager>();
            ModelLoader& model_loader = model_manager->loader();
            if (!model_loader.init_from_file_and_convert_name(file_path, "model.diffusion_model.")) {
                LOG_ERROR("init model loader from file failed: '%s'", file_path.c_str());
                return;
            }

            auto& tensor_storage_map = model_loader.get_tensor_storage_map();
            for (auto& [name, tensor_storage] : tensor_storage_map) {
                if (ends_with(name, "weight")) {
                    tensor_storage.expected_type = model_data_type;
                }
            }

            std::shared_ptr<WanRunner> wan = std::make_shared<WanRunner>(backend,
                                                                         tensor_storage_map,
                                                                         "model.diffusion_model",
                                                                         VERSION_WAN2_2_TI2V,
                                                                         model_manager);

            if (!model_manager->register_runner_params("Wan test",
                                                       *wan,
                                                       "model.diffusion_model",
                                                       ModelManager::ResidencyMode::ParamBackend,
                                                       backend,
                                                       backend) ||
                !model_manager->validate_registered_tensors()) {
                LOG_ERROR("register wan tensors with model manager failed");
                return;
            }

            LOG_INFO("wan model loaded");

            wan->test();
        }
    };

}  // namespace WAN

#endif  // __SD_MODEL_DIFFUSION_WAN_HPP__
