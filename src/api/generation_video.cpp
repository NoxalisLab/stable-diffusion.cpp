#include "api/generation_program.h"

#include <algorithm>
#include <cmath>

#include "core/util.h"
#include "dgl/ops/audio.h"
#include "model/diffusion/wan_s2v_plan.hpp"
#include "model/vae/audio_geometry.hpp"
#include "runtime/audio_processing.h"

namespace sd::api {
    static void predictor_option(GenerationTemplate& request, const std::string& option) {
        request.fields["predictor_options"] += option;
        request.fields["negative_predictor_options"] += option;
    }

    static bool keyframe(GenerationTemplate& request, const char* key, const char* name) {
        const auto* tensor = bound_tensor(request.options, key);
        if (!tensor)
            return false;
        bind_tensor(request.program, name, tensor);
        return true;
    }

    static void driving_audio(GenerationTemplate& request) {
        const auto tracks = bound_audios(request.options, "ref_audios");
        if (tracks.size() > 1)
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "Wan S2V accepts one driving audio track");
        request.flags["driving_audio"] = !tracks.empty();
        if (tracks.empty())
            return;
        const auto& config = request.context.model.config.context;
        if (!config.audio_encoder_path || !*config.audio_encoder_path)
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "Wan S2V audio requires audio_encoder_path");
        bind_tensor(request.program, "driving_audio", tracks[0].data);
        request.values["audio_encoder_path"]    = config.audio_encoder_path;
        request.values["sample_rate"]           = tracks[0].sample_rate;
        request.fields["audio_encoder_options"] = arguments(loader_options(config, SDBackendModule::TE, request.definition));
        request.fields["audio"]                 = "{samples = driving_audio[:, :math::floor(sample_rate * frames / fps)], sample_rate = sample_rate}";
        predictor_option(request, ", audio_embedding = audio_embedding");
    }

    // wav2vec2 feature-extractor output length (50 Hz frames) for a 16 kHz
    // waveform: seven valid convolutions, kernels {10,3,3,3,3,2,2}, strides
    // {5,2,2,2,2,2,2}.
    static int64_t wav2vec2_frames(int64_t samples) {
        static const int kernels[] = {10, 3, 3, 3, 3, 2, 2};
        static const int strides[] = {5, 2, 2, 2, 2, 2, 2};
        for (int i = 0; i < 7; ++i) {
            if (samples < kernels[i])
                return 0;
            samples = (samples - kernels[i]) / strides[i] + 1;
        }
        return samples;
    }

    // Wan2.2-S2V reference pipeline (wan/speech2video.py generate): the audio
    // drives num_segments autoregressive clips of --video-frames frames. The
    // DGL segment code is generated here because the segment count depends on
    // the audio length and DGL has no runtime-dependent control flow.
    static void s2v_segments(GenerationTemplate& request) {
        const auto tracks = bound_audios(request.options, "ref_audios");
        const auto audio  = sd::dgl::ops::audio_view(*tracks[0].data, tracks[0].sample_rate);
        auto mono = sd::audio::downmix_to_mono(audio.data, audio.sample_count, audio.channels);
        mono      = sd::audio::resample_audio(mono.data(), mono.size(), audio.sample_rate, 16000);
        const int64_t t30 = wan_s2v::audio_frames_at_30hz(wav2vec2_frames(static_cast<int64_t>(mono.size())));
        if (t30 < 1)
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "Wan S2V driving audio is too short");
        const int frames = request.video->video_frames;
        const int fps    = request.values.at("fps").get<int>();
        const auto plan  = wan_s2v::plan_segments(t30, frames, fps);
        if (plan.t_len < 1)
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "Wan2.2 S2V needs at least 5 video frames per segment");
        if (plan.num_segments > 1)
            LOG_INFO("Wan2.2-S2V: audio spans %d autoregressive segments of %d frames (%d output frames total)",
                     plan.num_segments, frames, plan.total_frames);
        request.values["seg_frames"]        = frames;
        request.values["seg_latent_frames"] = plan.t_len;

        const auto n     = [](const char* name, int r) { return std::string(name) + "_" + std::to_string(r); };
        const auto& sopt = request.fields.at("sample_options");
        const auto& gopt = request.fields.at("guidance_options");
        const auto& vopt = request.vae_options;
        const auto& gfn  = request.fields.at("guidance_function");
        std::string code;
        for (const auto& seg : plan.segments) {
            const int r = seg.index;
            const std::string motion = seg.drop_motion ? "" : ", motion_latents = " + n("motion", r);
            code += "    " + n("audio", r) + " = wan::s2v_segment_audio(speech, segment = " + std::to_string(r) + ", frames = seg_frames, fps = fps)\n";
            code += "    " + n("pos", r) + " = predictor(model, positive, ref_latents = [reference_latent], s2v_audio = " + n("audio", r) + motion + ")\n";
            // reference arg_null: "audio_input": 0.0 * audio_input; ref/motion kept
            code += "    " + n("neg", r) + " = predictor(model, negative, ref_latents = [reference_latent], s2v_audio = tensor::zeros_like(" + n("audio", r) + ")" + motion + ")\n";
            code += "    " + n("guided", r) + " = " + gfn + "(" + n("pos", r) + ", " + n("neg", r) + ", scale = cfg_scale" + gopt + ")\n";
            if (r == 0) {
                if (request.values.contains("custom_sigmas"))
                    code += "    sigmas = tensor::vector(custom_sigmas, dtype = \"f32\")\n";
                else
                    code += "    sigmas = make_sigmas(guided_0, latent = base, steps = steps, scheduler = scheduler" + request.fields.at("schedule_options") + ")\n";
            }
            code += "    " + n("start", r) + " = add_noise(" + n("guided", r) + ", base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])\n";
            code += "    " + n("latent", r) + " = sample(" + n("start", r) + ", sigmas, predict = " + n("guided", r) + ", method = method, rng = sampler_rng, eta = eta" + sopt + ")\n";
            // causal-VAE warm-up prefix: reference latent on the first clip, motion latents afterwards
            const std::string prefix = seg.drop_motion ? "reference_video" : n("motion", r);
            code += "    " + n("decoded", r) + " = vae_decode(vae, dit_to_vae_latents(vae, tensor::concat([" + prefix + ", " + n("latent", r) + "], axis = 2))" + vopt + ", dtype = \"f32\")\n";
            // image[:, :, -infer_frames:], then image[:, :, 3:] on the first clip
            const int keep_lo = std::max(0, seg.decoded_frames - frames) + (seg.drop_motion ? 3 : 0);
            code += "    " + n("emit", r) + " = " + n("decoded", r) + "[:, :, " + std::to_string(keep_lo) + ":" + std::to_string(seg.decoded_frames) + "]\n";
            code += "    " + n("video", r) + " = " + (r == 0 ? n("emit", r) : "tensor::concat([" + n("video", r - 1) + ", " + n("emit", r) + "], axis = 2)") + "\n";
            if (r + 1 < plan.num_segments) {
                // rolling 73-frame motion buffer: mid-gray padding + the trailing generated frames
                const auto& next = plan.segments[r + 1];
                std::string tail = n("video", r) + "[:, :, " + std::to_string(next.motion_src_lo) + ":" + std::to_string(next.motion_src_hi) + "]";
                std::string buffer = next.motion_gray_pad > 0
                                         ? "tensor::concat([tensor::full([width, height, " + std::to_string(next.motion_gray_pad) + ", 3, 1], 0.5), " + tail + "], axis = 2)"
                                         : tail;
                code += "    " + n("motion", r + 1) + " = vae_to_dit_latents(vae, vae_encode(vae, " + buffer + ", rng = encode_rng" + vopt + "))\n";
            }
        }
        request.fields["s2v_segments"] = code;
        request.fields["s2v_video"]    = "image::to_u8(" + n("video", plan.num_segments - 1) + ")";
        request.fields["s2v_latent"]   = n("latent", plan.num_segments - 1);
        request.fields["entry"]        = "video_wan_s2v";
    }

    static void audiovisual(GenerationTemplate& request) {
        const bool h3        = sd_version_is_minimax_h3(request.definition.version);
        const auto& settings = request.context.model.config.context;
        auto path            = text(settings.audio_vae_path);
        if (path.empty())
            path = request.context.model.embedded_audio_vae;
        request.flags["decode_audio"] = !path.empty();
        if (!path.empty())
            request.values["audio_vae_path"] = path;
        else
            request.values["empty_audio_shape"] = sd::vae::audio_latent_shape(request.definition.version, request.values.at("frames").get<int>(), request.values.at("fps").get<int>());
        const auto video_shift = std::isfinite(request.image.sample_params.flow_shift) ? request.image.sample_params.flow_shift : request.definition.sampling.default_flow_shift;
        if (h3 && video_shift <= 0)
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "MiniMax-H3 flow shift must be positive");
        request.values["audio_scale"]       = h3 ? video_shift / 3.f : 1.f;
        request.fields["audio_vae_options"] = arguments(loader_options(settings, SDBackendModule::VAE, request.definition));
        predictor_option(request, h3 ? ", audio_length = audio_shape[0], fps = fps" : ", audio_length = audio_shape[1], fps = fps");
        if (h3)
            predictor_option(request, ", video_sigma_shift = " + literal(video_shift));
    }

    static void dual_expert(GenerationTemplate& request) {
        const auto& settings  = request.context.model.config.context;
        request.flags["dual"] = !text(settings.high_noise_diffusion_model_path).empty();
        if (!request.flags.at("dual").get<bool>())
            return;
        if (!sd_version_is_wan(request.definition.version) && !sd_version_is_lingbot_video(request.definition.version))
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "two-model sampling requires Wan or LingBot; use DGL for other compositions");
        request.values["high_model_path"] = settings.high_noise_diffusion_model_path;
        request.values["moe_boundary"]    = request.video->moe_boundary;
        request.flags["fixed_high_steps"] = request.video->high_noise_steps >= 0;
        if (request.video->high_noise_steps >= 0) {
            const int64_t high_steps  = request.video->high_noise_steps;
            const int64_t total_steps = request.image.sample_params.sample_steps + high_steps;
            if (!request.image.sample_params.custom_sigmas_count && total_steps > 10000)
                throw dgl::Error(SD_STATUS_OUT_OF_RANGE, "combined low/high-noise steps exceed 10000");
            request.values["steps"]            = total_steps;
            request.values["high_noise_steps"] = high_steps;
            if (request.image.sample_params.custom_sigmas_count) {
                request.values["steps"] = request.image.sample_params.custom_sigmas_count - 1;
                if (high_steps > 0)
                    request.values["high_noise_steps"] = std::max<int64_t>(0, request.image.sample_params.custom_sigmas_count - 1 - request.image.sample_params.sample_steps);
            }
        }
        std::string high = "high_base", patches;
        for (uint32_t i = 0; i < request.video->lora_count; ++i) {
            const auto& lora = request.video->loras[i];
            if (!lora.is_high_noise)
                continue;
            patches += request.render("lora", {{"name", "high_lora_" + std::to_string(i)}, {"path", text(lora.path)}, {"diffusion", true}, {"conditioning", false}, {"model_result", "high_model_" + std::to_string(i)}, {"model_source", high}, {"weight", lora.multiplier}, {"mode", sd_lora_apply_mode_name(settings.lora_apply_mode)}});
            high = "high_model_" + std::to_string(i);
        }
        request.fields["high_loras"] = patches;
        request.fields["high_model"] = high;
    }

    void prepare_video_program(GenerationTemplate& request) {
        const auto version   = request.definition.version;
        const auto& settings = request.context.model.config.context;
        const bool first     = keyframe(request, "init_image", "first_frame");
        const bool last      = keyframe(request, "end_image", "last_frame");
        const bool vace      = request.context.model.wan_vace;
        const bool s2v       = version == VERSION_WAN2_2_S2V;
        const bool frozen    = (version == VERSION_WAN2_2_TI2V || sd_version_is_lingbot_video(version)) && (first || last);
        const bool ltx       = sd_version_is_ltxav(version);
        const bool h3        = version == VERSION_MINIMAX_H3;
        if (!h3 && !bound_videos(request.options, "ref_videos").empty())
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "reference videos require MiniMax-H3");
        if (!h3 && !s2v && !bound_audios(request.options, "ref_audios").empty())
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "reference audio requires MiniMax-H3 or Wan2.2 S2V");
        if (s2v && last)
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "Wan2.2 S2V does not support an end image");
        const bool image_condition = !vace && !s2v && request.context.model.wan_image_condition;
        request.flags              = {{"first", first}, {"last", last}, {"conditioned", first || last}, {"vace", vace}, {"vace_reference", vace && first}, {"s2v_reference", s2v && first}, {"driving_audio", false}, {"image_condition", image_condition}, {"vision", image_condition && request.context.model.wan_vision_condition}, {"end_vision", request.context.model.wan_end_vision}, {"frozen", frozen}, {"hunyuan", sd_version_is_hunyuan_video(version) && (first || last)}, {"controls", false}, {"dual", false}, {"custom_sigmas", request.image.sample_params.custom_sigmas_count > 0}};
        request.fields["entry"]    = ltx ? "video_ltx" : h3 ? "video_h3"
                                                            : "video_wan";
        if (image_condition || request.flags.at("hunyuan").get<bool>())
            predictor_option(request, ", concat = video_concat");
        if (frozen)
            request.fields["sample_options"] += ", base = base, denoise_mask = video_mask, mask_input = true";
        if (vace) {
            const auto* frames = bound_tensor(request.options, "control_frames");
            if (frames) {
                bind_tensor(request.program, "control_video", frames);
                request.values["control_count"] = std::min(sd_tensor_dim(frames, 3), request.values.at("frames").get<int64_t>());
            }
            request.flags["controls"] = frames != nullptr;
            predictor_option(request, ", vace_context = vace_context, vace_strength = " + literal(request.video->vace_strength));
        } else if (bound_tensor(request.options, "control_frames")) {
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "control frames require a VACE model or an explicit DGL workflow");
        }
        if (s2v) {
            if (first)
                predictor_option(request, ", ref_latents = [reference_latent]");
            driving_audio(request);
            if (first && request.flags.at("driving_audio").get<bool>())
                s2v_segments(request);
        }
        if (request.flags.at("vision").get<bool>()) {
            if (!settings.clip_vision_path || !*settings.clip_vision_path)
                throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "Wan image conditioning requires clip_vision_path");
            request.values["vision_path"]    = settings.clip_vision_path;
            request.fields["vision_options"] = arguments(loader_options(settings, SDBackendModule::TE, request.definition));
        }
        if (ltx || h3) {
            audiovisual(request);
            if (ltx && (first || last)) {
                request.values["strength"] = request.image.strength;
                request.fields["sample_options"] += ", base = base, denoise_mask = packed_mask, mask_input = true";
                if (last)
                    predictor_option(request, ", video_positions = positions");
            }
            if (h3)
                prepare_h3_references(request, first ? "first_frame_pixels" : "", last ? "last_frame_pixels" : "");
        }
        dual_expert(request);
    }
}
