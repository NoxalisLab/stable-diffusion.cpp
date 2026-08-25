// s2v-dit-test: run one Wan2.2-S2V-14B DiT forward on the Phase 2 reference
// corpus and dump the gate control points as raw f32 .bin + shapes.json, in
// the layout the arbiter (docs/specs/s2v-port/prototype/compare_tensors.py)
// expects:
//   block_00, block_01, block_20, block_39   [1, L, 5120]  block outputs
//                                            (before the audio injection)
//   output                                   [C, T, H, W]  final latent
//
// Inputs are the .npy dumps of every tensor argument of the reference
// noise_model.forward at step 0 (names = the Python parameter names).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/ggml_extend.hpp"
#include "model/diffusion/wan.hpp"
#include "model_manager.h"
#include "stable-diffusion.h"

namespace {

    void log_callback(sd_log_level_t level, const char* text, void* /*data*/) {
        const char* tag = "INFO ";
        switch (level) {
            case SD_LOG_DEBUG:
                return;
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

    // Minimal .npy reader: f32 ('<f4'), C-order, header v1/v2.
    bool load_npy(const std::string& path, std::vector<int64_t>& np_shape, std::vector<float>& data) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) {
            fprintf(stderr, "error: cannot open '%s'\n", path.c_str());
            return false;
        }
        char magic[6];
        uint8_t ver[2];
        f.read(magic, 6);
        f.read(reinterpret_cast<char*>(ver), 2);
        if (!f.good() || memcmp(magic, "\x93NUMPY", 6) != 0) {
            fprintf(stderr, "error: '%s' is not a .npy file\n", path.c_str());
            return false;
        }
        uint32_t header_len = 0;
        if (ver[0] == 1) {
            uint16_t l = 0;
            f.read(reinterpret_cast<char*>(&l), 2);
            header_len = l;
        } else {
            f.read(reinterpret_cast<char*>(&header_len), 4);
        }
        std::string header(header_len, '\0');
        f.read(header.data(), header_len);
        if (header.find("'<f4'") == std::string::npos || header.find("'fortran_order': False") == std::string::npos) {
            fprintf(stderr, "error: '%s': only C-order '<f4' arrays are supported\n", path.c_str());
            return false;
        }
        size_t p0 = header.find("'shape': (");
        size_t p1 = header.find(')', p0);
        if (p0 == std::string::npos || p1 == std::string::npos) {
            fprintf(stderr, "error: '%s': malformed npy header\n", path.c_str());
            return false;
        }
        np_shape.clear();
        std::string dims = header.substr(p0 + 10, p1 - p0 - 10);
        for (size_t i = 0; i < dims.size();) {
            while (i < dims.size() && (dims[i] == ' ' || dims[i] == ',')) {
                i++;
            }
            if (i >= dims.size()) {
                break;
            }
            np_shape.push_back(strtoll(dims.c_str() + i, nullptr, 10));
            while (i < dims.size() && dims[i] != ',') {
                i++;
            }
        }
        int64_t numel = 1;
        for (int64_t d : np_shape) {
            numel *= d;
        }
        data.resize(static_cast<size_t>(numel));
        f.read(reinterpret_cast<char*>(data.data()), numel * sizeof(float));
        if (!f.good()) {
            fprintf(stderr, "error: '%s': truncated data\n", path.c_str());
            return false;
        }
        return true;
    }

    // numpy C-order shape -> sd::Tensor shape (lowest dim first), leading
    // singleton batch dims dropped down to <= 4 dims.
    sd::Tensor<float> load_npy_tensor(const std::string& path) {
        std::vector<int64_t> np_shape;
        std::vector<float> data;
        if (!load_npy(path, np_shape, data)) {
            return {};
        }
        while (np_shape.size() > 4 && np_shape.front() == 1) {
            np_shape.erase(np_shape.begin());
        }
        if (np_shape.size() > 4) {
            fprintf(stderr, "error: '%s': more than 4 non-singleton dims\n", path.c_str());
            return {};
        }
        std::vector<int64_t> shape(np_shape.rbegin(), np_shape.rend());
        return sd::Tensor<float>(shape, std::move(data));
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

    std::string shape_json(const sd::Tensor<float>& tensor) {
        const auto& s = tensor.shape();
        std::string out = "[";
        for (size_t i = s.size(); i > 0; i--) {
            out += std::to_string(s[i - 1]);
            if (i > 1) {
                out += ", ";
            }
        }
        return out + "]";
    }

    void print_usage(const char* argv0) {
        fprintf(stderr,
                "usage: %s --model <wan-s2v.gguf> --inputs <dir with .npy> --out <dir> "
                "[--threads N] [--with-motion] [--backend cpu|gpu]\n"
                "   or: %s --model <wan-s2v.gguf> --synth TxWxH [--synth TxWxH ...] "
                "[--seed N] [--timestep T] [--backend cpu|gpu]\n"
                "  --synth runs seeded uniform[-1,1] inputs at latent size T frames x "
                "W x H (e.g. 3x104x60), several configs share one model load, and each "
                "forward is scanned for non-finite output values.\n",
                argv0, argv0);
    }

    // TxWxH, latent-space sizes (W and H must be multiples of the 2x2 patch).
    struct SynthConfig {
        int64_t t = 0, w = 0, h = 0;
    };

    bool parse_synth(const char* s, SynthConfig& cfg) {
        char* end = nullptr;
        cfg.t     = strtoll(s, &end, 10);
        if (end == s || *end != 'x') {
            return false;
        }
        s     = end + 1;
        cfg.w = strtoll(s, &end, 10);
        if (end == s || *end != 'x') {
            return false;
        }
        s     = end + 1;
        cfg.h = strtoll(s, &end, 10);
        return end != s && *end == '\0' && cfg.t > 0 && cfg.w > 0 && cfg.h > 0 &&
               cfg.w % 2 == 0 && cfg.h % 2 == 0;
    }

    sd::Tensor<float> synth_uniform(const std::vector<int64_t>& shape, std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        int64_t numel = 1;
        for (int64_t d : shape) {
            numel *= d;
        }
        std::vector<float> data(static_cast<size_t>(numel));
        for (auto& v : data) {
            v = dist(rng);
        }
        return sd::Tensor<float>(shape, std::move(data));
    }

    struct FiniteScan {
        int64_t n_bad     = 0;
        int64_t first_bad = -1;
        float min_v       = 0.f;
        float max_v       = 0.f;
    };

    FiniteScan scan_finite(const sd::Tensor<float>& t) {
        FiniteScan r;
        const float* v = t.data();
        int64_t n      = t.numel();
        r.min_v        = INFINITY;
        r.max_v        = -INFINITY;
        for (int64_t i = 0; i < n; i++) {
            if (!std::isfinite(v[i])) {
                r.n_bad++;
                if (r.first_bad < 0) {
                    r.first_bad = i;
                }
            } else {
                r.min_v = std::min(r.min_v, v[i]);
                r.max_v = std::max(r.max_v, v[i]);
            }
        }
        return r;
    }

    // --nan-check: per-node eval callback that reports the first op producing
    // a non-finite value (and the finiteness of its sources), then stops.
    bool tensor_all_finite(ggml_tensor* t) {
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
            return true;
        }
        size_t bytes = ggml_nbytes(t);
        std::vector<uint8_t> buf(bytes);
        ggml_backend_tensor_get(t, buf.data(), 0, bytes);
        size_t n = ggml_nelements(t);
        if (t->type == GGML_TYPE_F32) {
            const float* v = reinterpret_cast<const float*>(buf.data());
            for (size_t i = 0; i < n; i++) {
                if (!std::isfinite(v[i])) {
                    return false;
                }
            }
        } else {
            const ggml_fp16_t* v = reinterpret_cast<const ggml_fp16_t*>(buf.data());
            for (size_t i = 0; i < n; i++) {
                if (!std::isfinite(ggml_fp16_to_fp32(v[i]))) {
                    return false;
                }
            }
        }
        return true;
    }

    // Chunked bisection of the whole-graph Metal failure: nodes are submitted
    // to the backend in chunks of --nan-stride nodes (1 = classic per-node
    // check); an optional --nan-focus A,B,S window is instead chunked with
    // stride S. A chunk that fails its endpoint scan names the co-submitted
    // node range that miscomputes.
    int64_t g_node_idx     = 0;   // index of the next node the callback is asked about
    int64_t g_check_idx    = -1;  // index of the node behind the last accepted check
    int64_t g_last_ok_check = -1; // last check that scanned finite
    int64_t g_stride       = 1;
    int64_t g_focus_a      = -1;
    int64_t g_focus_b      = -1;
    int64_t g_focus_stride = 1;

    bool nan_check_cb(ggml_tensor* t, bool ask, void* /*user_data*/) {
        if (ask) {
            int64_t i    = g_node_idx++;
            bool in_focus = g_focus_a >= 0 && i >= g_focus_a && i < g_focus_b;
            int64_t stride = in_focus ? g_focus_stride : g_stride;
            bool need     = ((i - g_check_idx) >= stride) ||
                        (g_focus_a >= 0 && (i + 1 == g_focus_a || i + 1 == g_focus_b));
            if (need) {
                g_check_idx = i;
            }
            return need;
        }
        if (tensor_all_finite(t)) {
            g_last_ok_check = g_check_idx;
            if (g_stride > 1 || g_focus_a >= 0) {
                fprintf(stderr, "NANCHECK: ok    node %-5lld op=%s name='%s'\n",
                        (long long)g_check_idx, ggml_op_desc(t), t->name);
            }
            return true;
        }
        fprintf(stderr, "NANCHECK: first non-finite check at node %lld (previous clean check: node %lld)\n",
                (long long)g_check_idx, (long long)g_last_ok_check);
        fprintf(stderr,
                "NANCHECK: first non-finite node: op=%s name='%s' type=%s ne=[%lld,%lld,%lld,%lld]\n",
                ggml_op_desc(t),
                t->name,
                ggml_type_name(t->type),
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
        for (int i = 0; i < GGML_MAX_SRC && t->src[i] != nullptr; i++) {
            ggml_tensor* s = t->src[i];
            fprintf(stderr,
                    "NANCHECK:   src[%d]: op=%s name='%s' type=%s ne=[%lld,%lld,%lld,%lld] cont=%d finite=%d\n",
                    i,
                    ggml_op_desc(s),
                    s->name,
                    ggml_type_name(s->type),
                    (long long)s->ne[0], (long long)s->ne[1], (long long)s->ne[2], (long long)s->ne[3],
                    ggml_is_contiguous(s) ? 1 : 0,
                    tensor_all_finite(s) ? 1 : 0);
        }
        return false;  // stop the graph walk at the first offender
    }

    // --cpy-offset-test: standalone Metal diagnostic (no model needed).
    // Places a q8_0 5120x5120 tensor and its f32 cast destination after a
    // filler tensor inside one Metal buffer, runs the in-graph dequant
    // (ggml_cpy q8_0 -> f32, the WanLinear high_prec cast) and compares
    // against the CPU dequant. Exercises tensor offsets > 4 GiB.
    int run_cpy_offset_test(double filler_gb) {
        ggml_backend_load_all();
        ggml_backend_t metal = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                metal = ggml_backend_dev_init(dev, nullptr);
                break;
            }
        }
        if (metal == nullptr) {
            fprintf(stderr, "no GPU backend\n");
            return 1;
        }
        const int64_t d      = 5120;
        int64_t filler_elems = (int64_t)(filler_gb * 1e9 / 4.0);

        ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context* ctx   = ggml_init(ip);
        ggml_tensor* filler = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, filler_elems);
        ggml_tensor* w      = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, d, d);
        ggml_tensor* dst    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, d);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, metal);
        if (buf == nullptr) {
            fprintf(stderr, "alloc failed at filler %.1f GB\n", filler_gb);
            return 1;
        }
        printf("buffer %.2f GB, w offset %.3f GB, dst offset %.3f GB\n",
               ggml_backend_buffer_get_size(buf) / 1e9,
               (double)((char*)w->data - (char*)filler->data) / 1e9,
               (double)((char*)dst->data - (char*)filler->data) / 1e9);

        std::vector<float> ref(d * d);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& v : ref) {
            v = dist(rng);
        }
        std::vector<uint8_t> q(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, ref.data(), q.data(), 0, d, d, nullptr);
        ggml_backend_tensor_set(w, q.data(), 0, q.size());
        std::vector<float> expected(d * d);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), expected.data(), d * d);

        ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
        ggml_context* gctx  = ggml_init(gp);
        ggml_tensor* out    = ggml_cpy(gctx, w, dst);
        ggml_cgraph* gf     = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out);
        ggml_status st = ggml_backend_graph_compute(metal, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "RESULT cpy-offset filler=%.1fGB COMPUTE-FAILED status=%d\n", filler_gb, (int)st);
            return 2;
        }
        std::vector<float> got(d * d);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        int64_t n_bad = 0, n_mismatch = 0, first = -1;
        for (int64_t i = 0; i < d * d; i++) {
            if (!std::isfinite(got[i])) {
                n_bad++;
                if (first < 0) {
                    first = i;
                }
            } else if (fabsf(got[i] - expected[i]) > 1e-6f) {
                n_mismatch++;
                if (first < 0) {
                    first = i;
                }
            }
        }
        printf("RESULT cpy-offset filler=%.1fGB nonfinite=%lld mismatch=%lld first=%lld -> %s\n",
               filler_gb, (long long)n_bad, (long long)n_mismatch, (long long)first,
               (n_bad || n_mismatch) ? "FAIL" : "PASS");
        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
        ggml_free(ctx);
        ggml_backend_free(metal);
        return (n_bad || n_mismatch) ? 2 : 0;
    }

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, inputs_dir, out_dir;
    std::string backend_name = "cpu";
    int n_threads            = 8;
    bool with_motion         = false;
    bool all_blocks          = false;
    bool force_f32           = false;
    bool nan_check           = false;
    std::vector<SynthConfig> synth_configs;
    uint32_t synth_seed  = 42;
    float synth_timestep = 999.f;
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
        } else if (arg == "--inputs") {
            inputs_dir = next();
        } else if (arg == "--out") {
            out_dir = next();
        } else if (arg == "--threads") {
            n_threads = atoi(next());
        } else if (arg == "--with-motion") {
            with_motion = true;
        } else if (arg == "--all-blocks") {
            all_blocks = true;
        } else if (arg == "--f32") {
            force_f32 = true;
        } else if (arg == "--backend") {
            backend_name = next();
        } else if (arg == "--nan-check") {
            nan_check = true;
        } else if (arg == "--nan-stride") {
            g_stride = strtoll(next(), nullptr, 10);
        } else if (arg == "--nan-focus") {
            if (sscanf(next(), "%lld,%lld,%lld",
                       (long long*)&g_focus_a, (long long*)&g_focus_b, (long long*)&g_focus_stride) != 3) {
                fprintf(stderr, "error: --nan-focus wants A,B,S (node range [A,B) chunked with stride S)\n");
                return 1;
            }
        } else if (arg == "--cpy-offset-test") {
            return run_cpy_offset_test(atof(next()));
        } else if (arg == "--synth") {
            SynthConfig cfg;
            if (!parse_synth(next(), cfg)) {
                fprintf(stderr, "error: --synth wants TxWxH with even W and H, e.g. 3x104x60\n");
                return 1;
            }
            synth_configs.push_back(cfg);
        } else if (arg == "--seed") {
            synth_seed = static_cast<uint32_t>(strtoul(next(), nullptr, 10));
        } else if (arg == "--timestep") {
            synth_timestep = strtof(next(), nullptr);
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    bool synth = !synth_configs.empty();
    if (model_path.empty() || (!synth && (inputs_dir.empty() || out_dir.empty()))) {
        print_usage(argv[0]);
        return 1;
    }

    sd_set_log_callback(log_callback, nullptr);

    sd::Tensor<float> x, context, ref, motion, cond, audio;
    float timestep = synth_timestep;
    if (!synth) {
        x                = load_npy_tensor(inputs_dir + "/x_0.npy");
        auto t_tensor    = load_npy_tensor(inputs_dir + "/t.npy");
        auto context_raw = load_npy_tensor(inputs_dir + "/context_0.npy");
        ref              = load_npy_tensor(inputs_dir + "/ref_latents.npy");
        motion           = load_npy_tensor(inputs_dir + "/motion_latents.npy");
        cond             = load_npy_tensor(inputs_dir + "/cond_states.npy");
        audio            = load_npy_tensor(inputs_dir + "/audio_input.npy");
        if (x.empty() || t_tensor.empty() || context_raw.empty() || ref.empty() ||
            motion.empty() || cond.empty() || audio.empty()) {
            fprintf(stderr, "error: failed to load the reference inputs from '%s'\n", inputs_dir.c_str());
            return 1;
        }
        timestep = t_tensor.data()[0];

        // zero-pad the text embeddings to text_len rows (the reference pads to 512)
        const int64_t text_len = 512;
        const int64_t text_dim = context_raw.shape()[0];
        int64_t n_rows         = context_raw.numel() / text_dim;
        std::vector<float> ctx_data(static_cast<size_t>(text_dim * text_len), 0.f);
        memcpy(ctx_data.data(), context_raw.data(), static_cast<size_t>(n_rows * text_dim) * sizeof(float));
        context = sd::Tensor<float>({text_dim, text_len}, std::move(ctx_data));

        fprintf(stderr, "inputs loaded: x %s, audio %s, timestep %.1f\n",
                shape_json(x).c_str(), shape_json(audio).c_str(), timestep);
    }

    // --backend gpu mirrors wav2vec2-test: the Metal-vs-CPU parity check.
    ggml_backend_t backend = nullptr;
    if (backend_name == "gpu") {
        ggml_backend_load_all();
        for (size_t di = 0; di < ggml_backend_dev_count(); di++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(di);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                backend = ggml_backend_dev_init(dev, nullptr);
                break;
            }
        }
        if (backend == nullptr) {
            fprintf(stderr, "error: no GPU backend available\n");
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
    ModelLoader& model_loader = model_manager->loader();
    if (!model_loader.init_from_file_and_convert_name(model_path, "model.diffusion_model.")) {
        fprintf(stderr, "error: failed to load model '%s'\n", model_path.c_str());
        return 1;
    }

    if (force_f32) {
        for (auto& [name, ts] : model_loader.get_tensor_storage_map()) {
            ts.expected_type = GGML_TYPE_F32;
        }
    }
    auto runner = std::make_shared<WAN::WanRunner>(backend,
                                                   model_loader.get_tensor_storage_map(),
                                                   "model.diffusion_model",
                                                   model_loader.get_sd_version(),
                                                   model_manager);
    if (!model_manager->register_runner_params("Wan2.2-S2V DiT test",
                                               *runner,
                                               "model.diffusion_model",
                                               ModelManager::ResidencyMode::ParamBackend,
                                               backend,
                                               backend) ||
        !model_manager->validate_registered_tensors()) {
        fprintf(stderr, "error: failed to register model tensors\n");
        return 1;
    }
    fprintf(stderr, "model loaded (%s)\n", runner->get_desc().c_str());

    if (nan_check) {
        sd_set_backend_eval_callback(nan_check_cb, nullptr);
    }

    if (synth) {
        const int64_t latent_ch = 16, audio_dim = 1024, audio_layers = 25;
        const int64_t text_dim = 4096, text_len = 512, text_rows = 10;
        int n_nan = 0;
        for (const auto& cfg : synth_configs) {
            std::mt19937 rng(synth_seed);
            auto sx   = synth_uniform({cfg.w, cfg.h, cfg.t, latent_ch}, rng);
            auto sref = synth_uniform({cfg.w, cfg.h, 1, latent_ch}, rng);
            sd::Tensor<float> smotion;
            if (with_motion) {
                smotion = synth_uniform({cfg.w, cfg.h, 19, latent_ch}, rng);
            }
            // zero pose conditioning, matching the sampler's single-segment path
            sd::Tensor<float> scond({cfg.w, cfg.h, cfg.t, latent_ch},
                                    std::vector<float>(static_cast<size_t>(cfg.w * cfg.h * cfg.t * latent_ch), 0.f));
            // 4*t+1 audio pixel frames -> exactly t latent frames after the
            // causal encoder's x4 downsample and the motion-frame slice
            auto saudio = synth_uniform({4 * cfg.t + 1, audio_dim, audio_layers}, rng);
            auto sctx_rows = synth_uniform({text_dim, text_rows}, rng);
            std::vector<float> ctx_data(static_cast<size_t>(text_dim * text_len), 0.f);
            memcpy(ctx_data.data(), sctx_rows.data(), static_cast<size_t>(text_dim * text_rows) * sizeof(float));
            sd::Tensor<float> sctx({text_dim, text_len}, std::move(ctx_data));

            std::vector<int> synth_capture;
            if (all_blocks) {
                for (int b = 0; b < 40; b++) {
                    synth_capture.push_back(b);
                }
            }
            g_node_idx      = 0;
            g_check_idx     = -1;
            g_last_ok_check = -1;
            int64_t st0 = ggml_time_ms();
            auto out    = runner->compute_s2v(n_threads, sx, timestep, sctx, sref, smotion, scond, saudio,
                                              /*drop_motion=*/!with_motion,
                                              /*motion_frames_pix=*/73,
                                              /*motion_lat_frames=*/19,
                                              synth_capture);
            int64_t st1 = ggml_time_ms();
            if (all_blocks) {
                for (auto& cp : runner->control_points) {
                    auto ct = sd::make_sd_tensor_from_ggml<float>(cp.second);
                    if (ct.empty()) {
                        continue;
                    }
                    auto cs = scan_finite(ct);
                    fprintf(stderr,
                            "CAPTURE %-24s %s bad=%lld first=%lld min=%.6g max=%.6g shape=%s\n",
                            cp.first.c_str(),
                            cs.n_bad ? "NONFINITE" : "FINITE",
                            (long long)cs.n_bad, (long long)cs.first_bad,
                            cs.min_v, cs.max_v, shape_json(ct).c_str());
                    if (!out_dir.empty()) {
                        write_bin(out_dir + "/" + cp.first + ".bin", ct);
                    }
                }
            }
            runner->release_control_points();  // free the compute buffer between sizes
            if (out.empty()) {
                fprintf(stderr, "RESULT synth=%lldx%lldx%lld FORWARD-FAILED wall=%lld ms\n",
                        (long long)cfg.t, (long long)cfg.w, (long long)cfg.h, (long long)(st1 - st0));
                n_nan++;
                continue;
            }
            if (!out_dir.empty()) {
                write_bin(out_dir + "/output.bin", out);
            }
            auto scan = scan_finite(out);
            fprintf(stderr,
                    "RESULT synth=%lldx%lldx%lld vid_tokens=%lld %s bad=%lld first=%lld min=%.4g max=%.4g wall=%lld ms\n",
                    (long long)cfg.t, (long long)cfg.w, (long long)cfg.h,
                    (long long)(cfg.t * (cfg.w / 2) * (cfg.h / 2)),
                    scan.n_bad ? "NONFINITE" : "FINITE",
                    (long long)scan.n_bad, (long long)scan.first_bad,
                    scan.min_v, scan.max_v, (long long)(st1 - st0));
            if (scan.n_bad) {
                n_nan++;
            }
        }
        model_manager.reset();
        runner.reset();
        ggml_backend_free(backend);
        return n_nan == 0 ? 0 : 2;
    }

    std::vector<int> capture_blocks = {0, 1, 20, 39};
    if (all_blocks) {
        capture_blocks.clear();
        for (int i = 0; i < 40; i++) {
            capture_blocks.push_back(i);
        }
    }
    int64_t t0  = ggml_time_ms();
    auto output = runner->compute_s2v(n_threads,
                                      x,
                                      timestep,
                                      context,
                                      ref,
                                      motion,
                                      cond,
                                      audio,
                                      /*drop_motion=*/!with_motion,
                                      /*motion_frames_pix=*/73,
                                      /*motion_lat_frames=*/19,
                                      capture_blocks);
    int64_t t1 = ggml_time_ms();
    if (output.empty()) {
        fprintf(stderr, "error: forward failed\n");
        return 1;
    }
    fprintf(stderr, "forward done in %lld ms\n", (long long)(t1 - t0));

    std::string shapes = "{\n";
    bool first         = true;
    auto dump          = [&](const std::string& name, const sd::Tensor<float>& tensor) -> bool {
        if (tensor.empty()) {
            fprintf(stderr, "error: control point '%s' was not captured\n", name.c_str());
            return false;
        }
        if (!write_bin(out_dir + "/" + name + ".bin", tensor)) {
            return false;
        }
        if (!first) {
            shapes += ",\n";
        }
        first = false;
        shapes += "  \"" + name + "\": " + shape_json(tensor);
        return true;
    };

    for (auto& cp : runner->control_points) {
        if (!dump(cp.first, sd::make_sd_tensor_from_ggml<float>(cp.second))) {
            return 1;
        }
    }
    if (!dump("output", output)) {
        return 1;
    }
    shapes += "\n}\n";

    std::ofstream shapes_file(out_dir + "/shapes.json");
    if (!shapes_file.is_open()) {
        fprintf(stderr, "error: cannot write shapes.json in '%s'\n", out_dir.c_str());
        return 1;
    }
    shapes_file << shapes;
    shapes_file.close();

    runner->release_control_points();
    fprintf(stderr, "dumped %zu control points + output to %s\n", capture_blocks.size(), out_dir.c_str());

    model_manager.reset();
    runner.reset();
    ggml_backend_free(backend);
    return 0;
}
