// wan-s2v-load-test: load smoke for the Wan2.2-S2V-14B port.
// Loads a converted GGUF (or the original safetensors), checks that:
//   1. version detection returns VERSION_WAN2_2_S2V,
//   2. every tensor in the file maps to a registered runner tensor
//      (nothing dropped) and every declared tensor exists in the file
//      (nothing missing), shapes included,
//   3. ModelManager::validate_registered_tensors() passes.
// It does not run a forward pass and does not load the weights.

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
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

    bool is_s2v_specific(const std::string& name) {
        return name.find("audio_injector.") != std::string::npos ||
               name.find("casual_audio_encoder.") != std::string::npos ||
               name.find("frame_packer.") != std::string::npos ||
               name.find("cond_encoder.") != std::string::npos ||
               name.find("trainable_cond_mask.") != std::string::npos;
    }

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <model.gguf | model.safetensors[.index.json]>\n", argv[0]);
        return 1;
    }
    sd_set_log_callback(log_callback, nullptr);

    const std::string model_path = argv[1];
    const std::string prefix     = "model.diffusion_model.";

    auto model_manager        = std::make_shared<ModelManager>();
    ModelLoader& model_loader = model_manager->loader();
    if (!model_loader.init_from_file_and_convert_name(model_path, prefix)) {
        fprintf(stderr, "FAIL: cannot init model loader from '%s'\n", model_path.c_str());
        return 1;
    }

    SDVersion version = model_loader.get_sd_version();
    if (version != VERSION_WAN2_2_S2V) {
        fprintf(stderr, "FAIL: detected version %d, expected VERSION_WAN2_2_S2V (%d)\n",
                (int)version, (int)VERSION_WAN2_2_S2V);
        return 1;
    }
    printf("version detection: VERSION_WAN2_2_S2V OK\n");

    ggml_backend_t backend = sd_backend_cpu_init();

    auto& tensor_storage_map = model_loader.get_tensor_storage_map();
    auto wan                 = std::make_shared<WAN::WanRunner>(backend,
                                                                tensor_storage_map,
                                                                "model.diffusion_model",
                                                                version,
                                                                model_manager);

    std::map<std::string, ggml_tensor*> declared;
    wan->get_param_tensors(declared, "model.diffusion_model");

    size_t storage_total = 0, storage_s2v = 0;
    size_t dropped = 0, dropped_s2v = 0, shape_mismatch = 0;
    for (const auto& [name, ts] : tensor_storage_map) {
        storage_total++;
        bool s2v = is_s2v_specific(name);
        if (s2v) {
            storage_s2v++;
        }
        auto it = declared.find(name);
        if (it == declared.end()) {
            dropped++;
            if (s2v) {
                dropped_s2v++;
            }
            fprintf(stderr, "DROPPED (in file, not declared): %s\n", name.c_str());
            continue;
        }
        const ggml_tensor* t = it->second;
        for (int i = 0; i < 4; i++) {
            if (t->ne[i] != ts.ne[i]) {
                shape_mismatch++;
                fprintf(stderr, "SHAPE MISMATCH: %s file [%lld,%lld,%lld,%lld] vs declared [%lld,%lld,%lld,%lld]\n",
                        name.c_str(),
                        (long long)ts.ne[0], (long long)ts.ne[1], (long long)ts.ne[2], (long long)ts.ne[3],
                        (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
                break;
            }
        }
    }

    size_t missing = 0;
    for (const auto& [name, t] : declared) {
        if (tensor_storage_map.find(name) == tensor_storage_map.end()) {
            missing++;
            fprintf(stderr, "MISSING (declared, not in file): %s\n", name.c_str());
        }
    }

    bool validated = model_manager->register_runner_params("Wan2.2-S2V load smoke",
                                                           *wan,
                                                           "model.diffusion_model",
                                                           ModelManager::ResidencyMode::ParamBackend,
                                                           backend,
                                                           backend) &&
                     model_manager->validate_registered_tensors();

    printf("tensors in file: %zu (S2V-specific: %zu)\n", storage_total, storage_s2v);
    printf("tensors declared by runner: %zu\n", declared.size());
    printf("dropped: %zu (S2V-specific: %zu), missing: %zu, shape mismatches: %zu\n",
           dropped, dropped_s2v, missing, shape_mismatch);
    printf("validate_registered_tensors: %s\n", validated ? "OK" : "FAILED");

    if (dropped != 0 || missing != 0 || shape_mismatch != 0 || !validated) {
        printf("LOAD SMOKE: FAILED\n");
        return 1;
    }
    printf("LOAD SMOKE: PASSED\n");
    return 0;
}
