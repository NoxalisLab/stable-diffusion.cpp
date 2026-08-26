// wav2vec2-test: run the Wav2Vec2 ggml runner on a WAV file and dump every
// verification control point as raw f32 .bin + shapes.json, in the layout the
// Phase 1 arbiter (docs/specs/s2v-port/prototype/compare_wav2vec2.py) expects:
//   conv_0..conv_6        [1, 512, T]   GELU output of each extractor conv
//   feature_projection    [1, T, 1024]
//   hidden_state_00..24   [1, T, 1024]

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "core/ggml_extend.hpp"
#include "model/audio/wav2vec2.hpp"
#include "model/diffusion/wan_s2v_plan.hpp"
#include "model_manager.h"
#include "stable-diffusion.h"

namespace {

    void log_callback(sd_log_level_t level, const char* text, void* /*data*/) {
        const char* tag = "INFO ";
        switch (level) {
            case SD_LOG_DEBUG:
                return;  // keep the tool quiet
            case SD_LOG_INFO:
                tag = "INFO ";
                break;
            case SD_LOG_WARN:
                tag = "WARN ";
                break;
            case SD_LOG_ERROR:
                tag = "ERROR";
                break;
            default:
                break;
        }
        fprintf(stderr, "[%s] %s", tag, text);
    }

    // Minimal RIFF/WAVE reader for the only supported case: 16-bit PCM mono 16 kHz.
    bool read_wav_pcm16_mono_16k(const std::string& path, std::vector<float>& samples) {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) {
            fprintf(stderr, "error: cannot open wav file '%s'\n", path.c_str());
            return false;
        }
        char riff[4], wave[4];
        uint32_t riff_size = 0;
        file.read(riff, 4);
        file.read(reinterpret_cast<char*>(&riff_size), 4);
        file.read(wave, 4);
        if (!file.good() || memcmp(riff, "RIFF", 4) != 0 || memcmp(wave, "WAVE", 4) != 0) {
            fprintf(stderr, "error: '%s' is not a RIFF/WAVE file\n", path.c_str());
            return false;
        }
        uint16_t audio_format = 0, channels = 0, bits = 0;
        uint32_t sample_rate = 0;
        bool got_fmt         = false;
        while (file.good()) {
            char chunk_id[4];
            uint32_t chunk_size = 0;
            file.read(chunk_id, 4);
            file.read(reinterpret_cast<char*>(&chunk_size), 4);
            if (!file.good()) {
                break;
            }
            if (memcmp(chunk_id, "fmt ", 4) == 0) {
                std::vector<char> fmt(chunk_size);
                file.read(fmt.data(), chunk_size);
                if (chunk_size < 16) {
                    fprintf(stderr, "error: malformed fmt chunk\n");
                    return false;
                }
                memcpy(&audio_format, fmt.data() + 0, 2);
                memcpy(&channels, fmt.data() + 2, 2);
                memcpy(&sample_rate, fmt.data() + 4, 4);
                memcpy(&bits, fmt.data() + 14, 2);
                got_fmt = true;
            } else if (memcmp(chunk_id, "data", 4) == 0) {
                if (!got_fmt) {
                    fprintf(stderr, "error: data chunk before fmt chunk\n");
                    return false;
                }
                if (audio_format != 1 || channels != 1 || sample_rate != 16000 || bits != 16) {
                    fprintf(stderr,
                            "error: expected 16-bit PCM mono 16 kHz, got format=%u channels=%u rate=%u bits=%u\n",
                            audio_format, channels, sample_rate, bits);
                    return false;
                }
                size_t n = chunk_size / 2;
                std::vector<int16_t> pcm(n);
                file.read(reinterpret_cast<char*>(pcm.data()), n * 2);
                if (!file.good()) {
                    fprintf(stderr, "error: truncated data chunk\n");
                    return false;
                }
                samples.resize(n);
                for (size_t i = 0; i < n; i++) {
                    samples[i] = pcm[i] / 32768.0f;
                }
                return true;
            } else {
                file.seekg(chunk_size + (chunk_size & 1), std::ios::cur);
            }
        }
        fprintf(stderr, "error: no data chunk in '%s'\n", path.c_str());
        return false;
    }

    // Per-utterance zero-mean / unit-variance normalization, matching the HF
    // Wav2Vec2FeatureExtractor (do_normalize: true): (x - mean) / sqrt(var + 1e-7).
    void normalize_utterance(std::vector<float>& samples) {
        double n    = static_cast<double>(samples.size());
        double mean = 0.0;
        for (float v : samples) {
            mean += v;
        }
        mean /= n;
        double var = 0.0;
        for (float v : samples) {
            double d = v - mean;
            var += d * d;
        }
        var /= n;
        double inv_std = 1.0 / std::sqrt(var + 1e-7);
        for (float& v : samples) {
            v = static_cast<float>((v - mean) * inv_std);
        }
    }

    bool write_bin(const std::string& path, const sd::Tensor<float>& tensor) {
        std::ofstream file(path, std::ios::binary);
        if (!file.is_open()) {
            fprintf(stderr, "error: cannot write '%s'\n", path.c_str());
            return false;
        }
        file.write(reinterpret_cast<const char*>(tensor.data()),
                   static_cast<std::streamsize>(tensor.numel() * sizeof(float)));
        return file.good();
    }

    void print_usage(const char* argv0) {
        fprintf(stderr,
                "usage: %s --model <wav2vec2.gguf> --wav <16k mono pcm16 wav> --out <dir> [--threads N]\n"
                "   or: %s --model <wav2vec2.gguf> --wav <wav> --segment-plan FRAMESxFPS "
                "[--segment-plan FRAMESxFPS ...]\n"
                "  --segment-plan prints the Wan2.2-S2V autoregressive segment plan the\n"
                "  engine derives from this WAV (the gate compares it with the reference\n"
                "  plan computed by the wan package for the same WAV).\n",
                argv0, argv0);
    }

    // FRAMESxFPS, e.g. 17x16
    bool parse_plan_config(const char* s, std::pair<int, int>& out) {
        char* end  = nullptr;
        long f     = strtol(s, &end, 10);
        if (end == s || *end != 'x') {
            return false;
        }
        s          = end + 1;
        long fps   = strtol(s, &end, 10);
        if (end == s || *end != '\0' || f <= 0 || fps <= 0) {
            return false;
        }
        out = {static_cast<int>(f), static_cast<int>(fps)};
        return true;
    }

    void print_segment_plan(int64_t t_wav, int frames, int fps) {
        int64_t t30       = wan_s2v::audio_frames_at_30hz(t_wav);
        wan_s2v::Plan plan = wan_s2v::plan_segments(t30, frames, fps);
        printf("plan t_wav=%lld t30=%lld frames=%d fps=%d num_segments=%d t_len=%d total_frames=%d\n",
               (long long)t_wav, (long long)plan.t30, plan.frames, plan.fps,
               plan.num_segments, plan.t_len, plan.total_frames);
        for (const auto& seg : plan.segments) {
            printf("seg %d: audio=[%lld,%lld) drop_motion=%d decode_lat=%d decoded=%d "
                   "emitted=%d global=[%d,%d)",
                   seg.index, (long long)seg.audio_lo, (long long)seg.audio_hi,
                   seg.drop_motion ? 1 : 0, seg.decode_lat_frames, seg.decoded_frames,
                   seg.emitted_frames, seg.emitted_lo, seg.emitted_hi);
            if (seg.index > 0) {
                printf(" motion_lat=%d motion_pix=%d motion_gray_pad=%d motion_src=[%d,%d)",
                       wan_s2v::MOTION_LAT_FRAMES, wan_s2v::MOTION_FRAMES_PIX,
                       seg.motion_gray_pad, seg.motion_src_lo, seg.motion_src_hi);
            }
            printf("\n");
        }
    }

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, wav_path, out_dir;
    std::string backend_name = "cpu";
    int n_threads            = 4;
    std::vector<std::pair<int, int>> plan_configs;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto next       = [&]() -> const char* {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                exit(1);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            model_path = next();
        } else if (arg == "--wav") {
            wav_path = next();
        } else if (arg == "--out") {
            out_dir = next();
        } else if (arg == "--threads") {
            n_threads = atoi(next());
        } else if (arg == "--backend") {
            backend_name = next();
        } else if (arg == "--segment-plan") {
            std::pair<int, int> cfg;
            if (!parse_plan_config(next(), cfg)) {
                fprintf(stderr, "error: --segment-plan expects FRAMESxFPS (e.g. 17x16)\n");
                return 1;
            }
            plan_configs.push_back(cfg);
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (model_path.empty() || wav_path.empty() || (out_dir.empty() && plan_configs.empty())) {
        print_usage(argv[0]);
        return 1;
    }

    sd_set_log_callback(log_callback, nullptr);

    std::vector<float> samples;
    if (!read_wav_pcm16_mono_16k(wav_path, samples)) {
        return 1;
    }
    const size_t min_samples = static_cast<size_t>(Wav2Vec2::Wav2Vec2Config{}.min_input_samples());
    if (samples.size() < min_samples) {
        fprintf(stderr,
                "error: wav too short: %zu samples, the conv stack needs >= %zu (25 ms at 16 kHz)\n",
                samples.size(), min_samples);
        return 1;
    }
    normalize_utterance(samples);
    fprintf(stderr, "loaded %zu samples from %s\n", samples.size(), wav_path.c_str());

    // --backend gpu exists for gate 1-C, the Metal-vs-CPU parity check: the
    // spec caps the divergence at NRMSE <= 1e-3 per point in f16. Raw ggml
    // device enumeration rather than SDBackendManager: the tool needs one
    // backend once, not a cache of them.
    ggml_backend_t backend = nullptr;
    if (backend_name == "gpu") {
        ggml_backend_load_all();
        for (size_t di = 0; di < ggml_backend_dev_count(); di++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(di);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                backend = ggml_backend_dev_init(dev, nullptr);
                fprintf(stderr, "backend: %s\n", ggml_backend_dev_name(dev));
                break;
            }
        }
        if (backend == nullptr) {
            fprintf(stderr, "error: no GPU device (build with SD_METAL=ON?)\n");
            return 1;
        }
    } else {
        backend = sd_backend_cpu_init();
    }
    if (backend == nullptr) {
        fprintf(stderr, "error: failed to init backend\n");
        return 1;
    }

    auto model_manager = std::make_shared<ModelManager>();
    model_manager->set_n_threads(n_threads);
    model_manager->set_enable_mmap(false);
    ModelLoader& model_loader = model_manager->loader();
    if (!model_loader.init_from_file(model_path)) {
        fprintf(stderr, "error: failed to load model '%s'\n", model_path.c_str());
        return 1;
    }

    auto runner = std::make_shared<Wav2Vec2::Wav2Vec2Runner>(backend,
                                                             model_loader.get_tensor_storage_map(),
                                                             "audio_encoders.wav2vec2",
                                                             model_manager);
    std::map<std::string, ggml_tensor*> tensors;
    runner->get_param_tensors(tensors);
    if (!model_manager->register_param_tensors("wav2vec2",
                                               std::move(tensors),
                                               ModelManager::ResidencyMode::ParamBackend,
                                               backend,
                                               backend) ||
        !model_manager->validate_registered_tensors()) {
        fprintf(stderr, "error: failed to register wav2vec2 tensors\n");
        return 1;
    }

    sd::Tensor<float> waveform({static_cast<int64_t>(samples.size())},
                               std::vector<float>(samples.begin(), samples.end()));
    auto stacked = runner->encode(n_threads, waveform, /*capture_control_points=*/out_dir.empty() ? false : true);
    if (stacked.empty()) {
        fprintf(stderr, "error: encode failed\n");
        return 1;
    }

    if (!plan_configs.empty()) {
        // stacked is {1024, T_50Hz, 25}: shape[1] is the wav2vec2 frame count
        // the engine pipeline derives its segment plan from.
        int64_t t_wav = stacked.shape().size() > 1 ? stacked.shape()[1] : 1;
        for (const auto& cfg : plan_configs) {
            print_segment_plan(t_wav, cfg.first, cfg.second);
        }
        if (out_dir.empty()) {
            model_manager.reset();
            runner.reset();
            ggml_backend_free(backend);
            return 0;
        }
    }

    std::vector<std::string> names;
    for (int i = 0; i < 7; i++) {
        names.push_back("conv_" + std::to_string(i));
    }
    names.push_back("feature_projection");
    for (int i = 0; i <= 24; i++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "hidden_state_%02d", i);
        names.push_back(buf);
    }

    std::string shapes_json = "{\n";
    bool first              = true;
    for (const auto& name : names) {
        auto tensor = runner->get_control_point(name);
        if (tensor.empty()) {
            fprintf(stderr, "error: control point '%s' was not captured\n", name.c_str());
            return 1;
        }
        // ggml layout: conv_* is ne [T, 512, 1] (T contiguous) which is numpy
        // [1, 512, T]; token-layout points are ne [1024, T, 1] = numpy [1, T, 1024].
        // shape_from_ggml drops trailing singleton dims (T_frames == 1 leaves a
        // 1-d shape), so missing higher dims read as 1.
        const auto& shape = tensor.shape();
        int64_t d0        = shape.empty() ? 1 : shape[0];
        int64_t d1        = shape.size() > 1 ? shape[1] : 1;
        std::string dims  = "[1, " + std::to_string(d1) + ", " + std::to_string(d0) + "]";
        if (!write_bin(out_dir + "/" + name + ".bin", tensor)) {
            return 1;
        }
        if (!first) {
            shapes_json += ",\n";
        }
        first = false;
        shapes_json += "  \"" + name + "\": " + dims;
    }
    shapes_json += "\n}\n";

    std::ofstream shapes_file(out_dir + "/shapes.json");
    if (!shapes_file.is_open()) {
        fprintf(stderr, "error: cannot write shapes.json in '%s'\n", out_dir.c_str());
        return 1;
    }
    shapes_file << shapes_json;
    shapes_file.close();

    runner->release_control_points();
    fprintf(stderr, "dumped %zu control points to %s\n", names.size(), out_dir.c_str());

    // ModelManager holds raw ggml tensor pointers owned by the runner context:
    // destroy it before the runner (same ordering as UpscalerGGML's dtor).
    model_manager.reset();
    runner.reset();
    ggml_backend_free(backend);
    return 0;
}
