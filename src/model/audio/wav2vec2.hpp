#ifndef __SD_MODEL_AUDIO_WAV2VEC2_HPP__
#define __SD_MODEL_AUDIO_WAV2VEC2_HPP__

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "core/ggml_extend.hpp"

#define WAV2VEC2_GRAPH_SIZE 8192

// ggml port of wav2vec2-large-xlsr-53 (HF Wav2Vec2Model, do_stable_layer_norm=true,
// feat_extract_norm="layer"), the audio encoder of Wan2.2 S2V. GGUF canonical
// tensor prefix: audio_encoders.wav2vec2. with unchanged HF suffixes.
namespace Wav2Vec2 {

    // Called at each verification control point with the graph tensor holding it.
    typedef std::function<void(const std::string&, ggml_tensor*)> ObserverCallback;

    struct Wav2Vec2Config {
        int64_t hidden_size       = 1024;
        int num_hidden_layers     = 24;
        int num_attention_heads   = 16;  // head_dim = 64
        int64_t intermediate_size = 4096;
        float layer_norm_eps      = 1e-5f;

        // Feature extractor: 7 valid (padding 0) conv layers, conv_bias=true.
        // Cumulative stride 320, receptive field 400 samples: 16 kHz -> ~50 Hz.
        int64_t conv_dim                             = 512;
        static constexpr int num_conv_layers         = 7;
        std::array<int, num_conv_layers> conv_kernel = {10, 3, 3, 3, 3, 2, 2};
        std::array<int, num_conv_layers> conv_stride = {5, 2, 2, 2, 2, 2, 2};

        // Positional conv embedding: kernel 128, padding 64, groups=16
        // (16 groups of 64 in-channels -> 64 out-channels each; NOT depthwise).
        // weight_norm is fused into a single kernel tensor at GGUF conversion.
        int pos_conv_kernel = 128;
        int pos_conv_groups = 16;

        // Smallest input for which every conv layer still outputs >= 1 frame
        // (the receptive field, 400 samples = 25 ms). Below it the graph would
        // reach a zero-length im2col and abort inside ggml.
        int64_t min_input_samples() const {
            int64_t n = 1;
            for (int i = num_conv_layers - 1; i >= 0; i--) {
                n = (n - 1) * conv_stride[i] + conv_kernel[i];
            }
            return n;
        }

        // The S2V DiT consumes ALL hidden states: post-pos_conv embedding +
        // block outputs 0..22 + final LayerNorm output.
        static constexpr int num_hidden_states = 25;
    };

    // The vendored ggml_conv_1d materializes the im2col activations in F16 even
    // with f32 weights, which alone exceeds the level-A verification budget
    // (NRMSE <= 1e-5 per control point). Same graph as ggml_conv_1d but with an
    // f32 im2col destination, and the reduction axis split into chunks summed
    // as separate graph ops: the CPU f32 dot accumulates near-sequentially, and
    // on the 8192-long pos_conv reductions its rounding noise alone (~1e-5
    // relative) would consume the whole level-A budget. Chunking restores a
    // blocked summation order comparable to the reference sgemm.
    __STATIC_INLINE__ ggml_tensor* ggml_ext_conv_1d_f32(ggml_context* ctx,
                                                        ggml_tensor* w,  // ne [K, IC, OC]
                                                        ggml_tensor* x,  // ne [L, IC, N]
                                                        int stride,
                                                        int padding) {
        auto im2col = ggml_im2col(ctx, w, x, stride, 0, padding, 0, 1, 0, false, GGML_TYPE_F32);  // ne [IC*K, OL, N]
        int64_t R   = im2col->ne[0];                                                              // reduction length, IC*K
        int64_t M   = im2col->ne[2] * im2col->ne[1];
        auto lhs    = ggml_reshape_2d(ctx, im2col, R, M);
        auto rhs    = ggml_reshape_2d(ctx, w, R, w->ne[2]);

        const int64_t chunk = 512;
        ggml_tensor* result = nullptr;
        if (R <= chunk) {
            result = ggml_mul_mat(ctx, lhs, rhs);
        } else {
            for (int64_t r0 = 0; r0 < R; r0 += chunk) {
                int64_t r1 = std::min(R, r0 + chunk);
                auto part  = ggml_mul_mat(ctx,
                                          ggml_ext_slice(ctx, lhs, 0, r0, r1),
                                          ggml_ext_slice(ctx, rhs, 0, r0, r1));
                result     = (result == nullptr) ? part : ggml_add(ctx, result, part);
            }
        }
        // result is [M = OL*N, OC]: the flat order is (ol, n, oc), so a plain
        // reshape to [OL, OC, N] would interleave batch and channels for N > 1.
        int64_t OL = im2col->ne[1], N = im2col->ne[2];
        if (N == 1) {
            return ggml_reshape_3d(ctx, result, OL, w->ne[2], 1);  // ne [OL, OC, 1]
        }
        result = ggml_reshape_3d(ctx, result, OL, N, w->ne[2]);
        return ggml_ext_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));  // ne [OL, OC, N]
    }

    struct Conv1d : public UnaryBlock {
        int64_t in_channels;
        int64_t out_channels;
        int kernel_size;
        int stride;
        int padding;

        Conv1d(int64_t in_channels,
               int64_t out_channels,
               int kernel_size,
               int stride  = 1,
               int padding = 0)
            : in_channels(in_channels),
              out_channels(out_channels),
              kernel_size(kernel_size),
              stride(stride),
              padding(padding) {}

        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensor_storage_map = {},
                         const std::string prefix                       = "") override {
            // torch [OC, IC, K] lands as ne [K, IC, OC] at GGUF write time.
            ggml_type wtype  = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F32);
            params["weight"] = ggml_new_tensor_3d(ctx, wtype, kernel_size, in_channels, out_channels);
            params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
        }

        // x: ne [L, IC, N] -> ne [OL, OC, N]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto w = params["weight"];
            // Conv weights are *stored* f16 in the production GGUF (spec §5) but the
            // conv must *compute* in f32: the stock ggml_conv_1d path (f16 im2col +
            // f16-accumulated dots) costs ~5e-3 NRMSE at the root of the pipeline,
            // over the 2e-3 level-B per-point budget (spec §6). Cast and reuse the
            // f32 im2col path; the extractor is ~4.2 M params, the cast is free.
            if (w->type != GGML_TYPE_F32) {
                w = ggml_cast(ctx->ggml_ctx, w, GGML_TYPE_F32);
            }
            x      = ggml_ext_conv_1d_f32(ctx->ggml_ctx, w, x, stride, padding);
            auto b = ggml_reshape_3d(ctx->ggml_ctx, params["bias"], 1, out_channels, 1);
            return ggml_add(ctx->ggml_ctx, x, b);
        }
    };

    // HF Wav2Vec2LayerNormConvLayer (feat_extract_norm="layer", no GroupNorm in
    // this checkpoint): conv1d(valid) -> LayerNorm(512) over the channel axis
    // -> GELU(erf).
    struct ConvLayerNormBlock : public GGMLBlock {
        ConvLayerNormBlock(int64_t in_channels,
                           int64_t out_channels,
                           int kernel_size,
                           int stride,
                           float eps = 1e-5f) {
            blocks["conv"]       = std::make_shared<Conv1d>(in_channels, out_channels, kernel_size, stride);
            blocks["layer_norm"] = std::make_shared<LayerNorm>(out_channels, eps);
        }

        // x: ne [T_in, IC, N] -> ne [T_out, OC, N], T_out = floor((T_in - k)/s) + 1.
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto conv = std::dynamic_pointer_cast<Conv1d>(blocks["conv"]);
            auto ln   = std::dynamic_pointer_cast<LayerNorm>(blocks["layer_norm"]);
            x         = conv->forward(ctx, x);
            // LayerNorm normalizes ne[0]: swing to channel-first, back after.
            x = ggml_ext_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));  // [OC, T, N]
            x = ln->forward(ctx, x);
            // erf-exact GELU: ggml_ext_gelu / ggml_gelu are tanh approximations
            // and would burn the whole verification tolerance across the stack.
            x = ggml_gelu_erf(ctx->ggml_ctx, x);
            return ggml_ext_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));  // [T, OC, N]
        }
    };

    // HF Wav2Vec2FeatureEncoder: the 7-layer conv stack (~4.2 M params).
    struct FeatureExtractor : public GGMLBlock {
        FeatureExtractor(const Wav2Vec2Config& config) {
            for (int i = 0; i < Wav2Vec2Config::num_conv_layers; i++) {
                int64_t in_ch = (i == 0) ? 1 : config.conv_dim;
                blocks["conv_layers." + std::to_string(i)] =
                    std::make_shared<ConvLayerNormBlock>(in_ch,
                                                         config.conv_dim,
                                                         config.conv_kernel[i],
                                                         config.conv_stride[i],
                                                         config.layer_norm_eps);
            }
        }

        // waveform: ne [T_samples, 1, N] (16 kHz mono, per-utterance normalized
        // app-side) -> ne [T_frames, 512, N].
        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* waveform,
                             const ObserverCallback& observer = nullptr) {
            ggml_tensor* x = waveform;
            for (int i = 0; i < Wav2Vec2Config::num_conv_layers; i++) {
                auto layer = std::dynamic_pointer_cast<ConvLayerNormBlock>(blocks["conv_layers." + std::to_string(i)]);
                x          = layer->forward(ctx, x);
                if (observer) {
                    observer("conv_" + std::to_string(i), x);
                }
            }
            return x;
        }
    };

    // HF Wav2Vec2FeatureProjection: LayerNorm(512) -> Linear(512 -> 1024).
    struct FeatureProjection : public GGMLBlock {
        FeatureProjection(const Wav2Vec2Config& config) {
            blocks["layer_norm"] = std::make_shared<LayerNorm>(config.conv_dim, config.layer_norm_eps);
            blocks["projection"] = std::make_shared<Linear>(config.conv_dim, config.hidden_size, true);
        }

        // x: ne [512, T, N] (token layout) -> ne [1024, T, N].
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto ln   = std::dynamic_pointer_cast<LayerNorm>(blocks["layer_norm"]);
            auto proj = std::dynamic_pointer_cast<Linear>(blocks["projection"]);
            return proj->forward(ctx, ln->forward(ctx, x));
        }
    };

    // HF Wav2Vec2PositionalConvEmbedding:
    //   Conv1d(1024 -> 1024, k=128, s=1, p=64, groups=16), SamePadLayer (even
    //   kernel: drop the LAST time step), GELU(erf). weight_norm is fused at
    //   GGUF conversion, so a single kernel tensor at runtime.
    // ggml has no grouped conv1d: composed as 16 conv branches over 64-channel
    // slices (torch group g maps input channels [64g, 64(g+1)) to output
    // channels [64g, 64(g+1))).
    struct PosConvEmbed : public GGMLBlock {
        int64_t channels;  // 1024
        int kernel_size;   // 128
        int groups;        // 16

        PosConvEmbed(int64_t channels, int kernel_size, int groups)
            : channels(channels), kernel_size(kernel_size), groups(groups) {}

        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensor_storage_map = {},
                         const std::string prefix                       = "") override {
            // Fused kernel: torch [1024, 64, 128] -> ne [128, 64, 1024].
            ggml_type wtype       = get_type(prefix + "conv.weight", tensor_storage_map, GGML_TYPE_F32);
            params["conv.weight"] = ggml_new_tensor_3d(ctx, wtype, kernel_size, channels / groups, channels);
            params["conv.bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        }

        // x: ne [T, 1024, N] (conv layout) -> ne [T, 1024, N].
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto w = params["conv.weight"];
            // Same f32-compute rule as Conv1d::forward: pos_conv is the only source
            // of positional information (spec §5) and its 8192-long reductions are
            // the worst case for the stock f16 conv path.
            if (w->type != GGML_TYPE_F32) {
                w = ggml_cast(ctx->ggml_ctx, w, GGML_TYPE_F32);
            }
            int64_t T        = x->ne[0];
            int64_t group_ch = channels / groups;
            ggml_tensor* out = nullptr;
            for (int g = 0; g < groups; g++) {
                auto xg = ggml_ext_slice(ctx->ggml_ctx, x, 1, g * group_ch, (g + 1) * group_ch);
                auto wg = ggml_ext_slice(ctx->ggml_ctx, w, 2, g * group_ch, (g + 1) * group_ch);
                auto yg = ggml_ext_conv_1d_f32(ctx->ggml_ctx, wg, xg, 1, kernel_size / 2);
                out     = (out == nullptr) ? yg : ggml_concat(ctx->ggml_ctx, out, yg, 1);
            }
            // SamePad: even kernel + p=64 yields T+1 frames, drop the last one.
            out    = ggml_ext_slice(ctx->ggml_ctx, out, 0, 0, T);
            auto b = ggml_reshape_3d(ctx->ggml_ctx, params["conv.bias"], 1, channels, 1);
            out    = ggml_add(ctx->ggml_ctx, out, b);
            return ggml_gelu_erf(ctx->ggml_ctx, out);
        }
    };

    // One pre-LN transformer block (HF Wav2Vec2EncoderLayerStableLayerNorm):
    //   h = h + Attention( LN_1(h) )     "layer_norm"
    //   h = h + FFN( LN_2(h) )           "final_layer_norm"
    // Bidirectional MHA, 16 heads x 64, q/k/v/out with bias, no RoPE, no mask.
    struct EncoderLayer : public GGMLBlock {
        EncoderLayer(const Wav2Vec2Config& config) {
            blocks["attention"]                       = std::make_shared<MultiheadAttention>(config.hidden_size,
                                                                                             config.num_attention_heads,
                                                                                             true,   // qkv_proj_bias
                                                                                             true);  // out_proj_bias
            blocks["layer_norm"]                      = std::make_shared<LayerNorm>(config.hidden_size, config.layer_norm_eps);
            blocks["final_layer_norm"]                = std::make_shared<LayerNorm>(config.hidden_size, config.layer_norm_eps);
            blocks["feed_forward.intermediate_dense"] = std::make_shared<Linear>(config.hidden_size, config.intermediate_size, true);
            blocks["feed_forward.output_dense"]       = std::make_shared<Linear>(config.intermediate_size, config.hidden_size, true);
        }

        // x: ne [1024, T, N] -> ne [1024, T, N].
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto attn    = std::dynamic_pointer_cast<MultiheadAttention>(blocks["attention"]);
            auto ln1     = std::dynamic_pointer_cast<LayerNorm>(blocks["layer_norm"]);
            auto ln2     = std::dynamic_pointer_cast<LayerNorm>(blocks["final_layer_norm"]);
            auto ffn_up  = std::dynamic_pointer_cast<Linear>(blocks["feed_forward.intermediate_dense"]);
            auto ffn_out = std::dynamic_pointer_cast<Linear>(blocks["feed_forward.output_dense"]);

            auto residual = x;
            x             = ln1->forward(ctx, x);
            x             = attn->forward(ctx, x, nullptr);
            x             = ggml_add(ctx->ggml_ctx, x, residual);

            residual = x;
            auto h   = ln2->forward(ctx, x);
            h        = ffn_up->forward(ctx, h);
            h        = ggml_gelu_erf(ctx->ggml_ctx, h);
            h        = ffn_out->forward(ctx, h);
            return ggml_add(ctx->ggml_ctx, h, residual);
        }
    };

    // Full model (~315.4 M params). Head tensors of the source checkpoint
    // (quantizer.*, project_q.*, project_hid.*, masked_spec_embed, lm_head.*)
    // are excluded at GGUF conversion.
    struct Wav2Vec2Model : public GGMLBlock {
        Wav2Vec2Config config;

        Wav2Vec2Model(const Wav2Vec2Config& config = {})
            : config(config) {
            blocks["feature_extractor"]      = std::make_shared<FeatureExtractor>(config);
            blocks["feature_projection"]     = std::make_shared<FeatureProjection>(config);
            blocks["encoder.pos_conv_embed"] = std::make_shared<PosConvEmbed>(config.hidden_size,
                                                                              config.pos_conv_kernel,
                                                                              config.pos_conv_groups);
            for (int i = 0; i < config.num_hidden_layers; i++) {
                blocks["encoder.layers." + std::to_string(i)] = std::make_shared<EncoderLayer>(config);
            }
            // Final LN, unique to do_stable_layer_norm=true.
            blocks["encoder.layer_norm"] = std::make_shared<LayerNorm>(config.hidden_size, config.layer_norm_eps);
        }

        // waveform: ne [T_samples, 1, N].
        // Returns the 25 hidden states the S2V DiT consumes, each ne [1024, T, N],
        // matching transformers' output_hidden_states convention for the
        // stable-layer-norm encoder:
        //   [0]     post-pos_conv embedding (input of block 0)
        //   [1..23] outputs of encoder blocks 0..22
        //   [24]    final LayerNorm applied to the output of block 23
        std::vector<ggml_tensor*> forward_hidden_states(GGMLRunnerContext* ctx,
                                                        ggml_tensor* waveform,
                                                        const ObserverCallback& observer = nullptr) {
            auto extractor  = std::dynamic_pointer_cast<FeatureExtractor>(blocks["feature_extractor"]);
            auto projection = std::dynamic_pointer_cast<FeatureProjection>(blocks["feature_projection"]);
            auto pos_conv   = std::dynamic_pointer_cast<PosConvEmbed>(blocks["encoder.pos_conv_embed"]);
            auto final_ln   = std::dynamic_pointer_cast<LayerNorm>(blocks["encoder.layer_norm"]);

            auto observe = [&](const std::string& name, ggml_tensor* t) {
                if (observer) {
                    observer(name, t);
                }
            };
            auto hidden_state_name = [](int i) {
                char buf[32];
                snprintf(buf, sizeof(buf), "hidden_state_%02d", i);
                return std::string(buf);
            };

            auto x = extractor->forward(ctx, waveform, observer);                               // [T, 512, N]
            x      = ggml_ext_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));  // [512, T, N]
            x      = projection->forward(ctx, x);                                               // [1024, T, N]
            observe("feature_projection", x);

            auto pos_in  = ggml_ext_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));  // [T, 1024, N]
            auto pos_out = pos_conv->forward(ctx, pos_in);                                            // [T, 1024, N]
            pos_out      = ggml_ext_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, pos_out, 1, 0, 2, 3));
            auto h       = ggml_add(ctx->ggml_ctx, x, pos_out);  // [1024, T, N]
            observe(hidden_state_name(0), h);

            std::vector<ggml_tensor*> hidden_states;
            hidden_states.reserve(Wav2Vec2Config::num_hidden_states);
            hidden_states.push_back(h);
            for (int i = 0; i < config.num_hidden_layers; i++) {
                auto layer = std::dynamic_pointer_cast<EncoderLayer>(blocks["encoder.layers." + std::to_string(i)]);
                h          = layer->forward(ctx, h);
                if (i < config.num_hidden_layers - 1) {
                    observe(hidden_state_name(i + 1), h);
                    hidden_states.push_back(h);
                }
            }
            h = final_ln->forward(ctx, h);
            observe(hidden_state_name(config.num_hidden_layers), h);
            hidden_states.push_back(h);
            return hidden_states;
        }
    };

    struct Wav2Vec2Runner : public GGMLRunner {
        Wav2Vec2Config config;
        Wav2Vec2Model model;
        std::string weight_prefix;

        // Control points of the last encode(..., capture=true). Graph tensors
        // stay readable until the next compute or release_control_points().
        std::vector<std::pair<std::string, ggml_tensor*>> control_points;

        Wav2Vec2Runner(ggml_backend_t backend,
                       const String2TensorStorage& tensor_storage_map,
                       const std::string& prefix                           = "audio_encoders.wav2vec2",
                       std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : GGMLRunner(backend, weight_manager),
              weight_prefix(prefix) {
            model.init(params_ctx, tensor_storage_map, prefix);
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            model.get_param_tensors(tensors, weight_prefix);
        }

        size_t get_params_mem_size() {
            return model.get_params_mem_size();
        }

        std::string get_desc() override {
            return "wav2vec2";
        }

        // Fixed input contract: 16 kHz mono, per-utterance normalized
        // (zero mean, unit variance, f32) app-side before this runner.
        int input_sample_rate() const {
            return 16000;
        }

        // waveform: sd::Tensor shape {T_samples} (normalized f32 mono).
        // Returns the stacked hidden states, sd::Tensor shape {1024, T_frames, 25}.
        // With capture_control_points, every verification control point is
        // snapshotted and kept readable via get_control_point().
        sd::Tensor<float> encode(int n_threads,
                                 const sd::Tensor<float>& waveform,
                                 bool capture_control_points = false) {
            control_points.clear();
            if (waveform.numel() < config.min_input_samples()) {
                LOG_ERROR("wav2vec2 input too short: %lld samples, need >= %lld (%.0f ms at 16 kHz)",
                          (long long)waveform.numel(),
                          (long long)config.min_input_samples(),
                          1000.0 * config.min_input_samples() / input_sample_rate());
                return {};
            }
            auto get_graph = [&]() -> ggml_cgraph* {
                auto runner_ctx = get_context();
                auto input      = make_input(waveform);  // ne [T, 1, 1]

                ObserverCallback observer = nullptr;
                if (capture_control_points) {
                    observer = [this, &runner_ctx](const std::string& name, ggml_tensor* t) {
                        // Snapshot into an output-flagged copy so the graph
                        // allocator cannot reuse its memory.
                        auto snapshot = ggml_cpy(runner_ctx.ggml_ctx, t, ggml_dup_tensor(runner_ctx.ggml_ctx, t));
                        ggml_set_output(snapshot);
                        control_points.push_back({name, snapshot});
                    };
                }

                auto states = model.forward_hidden_states(&runner_ctx, input, observer);

                ggml_tensor* stacked = states[0];
                for (size_t i = 1; i < states.size(); i++) {
                    stacked = ggml_concat(runner_ctx.ggml_ctx, stacked, states[i], 2);
                }

                auto graph = new_graph_custom(WAV2VEC2_GRAPH_SIZE);
                for (auto& cp : control_points) {
                    ggml_build_forward_expand(graph, cp.second);
                }
                ggml_build_forward_expand(graph, stacked);
                return graph;
            };
            bool keep = capture_control_points;
            return take_or_empty(GGMLRunner::compute<float>(get_graph, n_threads, !keep, !keep, !keep));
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
    };

}  // namespace Wav2Vec2

#endif  // __SD_MODEL_AUDIO_WAV2VEC2_HPP__
