#ifndef __WAN_S2V_PLAN_HPP__
#define __WAN_S2V_PLAN_HPP__

#include <algorithm>
#include <cstdint>
#include <vector>

// Segment plan of the Wan2.2-S2V autoregressive outer loop: the exact
// arithmetic of wan/speech2video.py::WanS2V.generate with the published 14B
// config (motion_frames=73, drop_first_motion=True, init_first_frame=False).
// Shared between the pipeline and the verification tools so the gate compares
// the very numbers the engine runs with.
namespace wan_s2v {

    constexpr int MOTION_FRAMES_PIX = 73;  // pixel-frame motion history
    constexpr int MOTION_LAT_FRAMES = 19;  // (73 + 3) / 4
    constexpr int WAV2VEC_FPS       = 50;  // wav2vec2 conv stride 320 @ 16 kHz
    constexpr int AUDIO_NATIVE_FPS  = 30;  // AudioEncoder.video_rate

    struct SegmentPlan {
        int index             = 0;
        int64_t audio_lo      = 0;  // audio bucket rows [lo, hi) of this segment
        int64_t audio_hi      = 0;
        bool drop_motion      = true;
        int decode_lat_frames = 0;  // latent frames entering the VAE decode
        int decoded_frames    = 0;  // pixel frames out of the VAE decode
        int emitted_frames    = 0;  // frames contributed to the final video
        int emitted_lo        = 0;  // global pixel-frame window [lo, hi)
        int emitted_hi        = 0;
        // index > 0 only: composition of the 73-pixel-frame motion buffer fed
        // to FramePack -- motion_gray_pad frames of the initial zero (mid-gray)
        // buffer followed by the global pixel frames [motion_src_lo, motion_src_hi).
        int motion_gray_pad = 0;
        int motion_src_lo   = 0;
        int motion_src_hi   = 0;
    };

    struct Plan {
        int64_t t30      = 0;  // audio frames at 30 Hz
        int frames       = 0;  // infer_frames per segment
        int fps          = 0;
        int num_segments = 0;
        int t_len        = 0;  // lat_target_frames per segment
        int total_frames = 0;  // total emitted pixel frames
        std::vector<SegmentPlan> segments;
    };

    // linear_interpolation output_len = int(T_50Hz / 50 * 30)
    inline int64_t audio_frames_at_30hz(int64_t t_wav) {
        return static_cast<int64_t>(static_cast<double>(t_wav) / WAV2VEC_FPS * AUDIO_NATIVE_FPS);
    }

    inline Plan plan_segments(int64_t t30, int frames, int fps) {
        Plan plan;
        plan.t30    = t30;
        plan.frames = frames;
        plan.fps    = fps;
        // min_batch_num of get_audio_embed_bucket_fps (scale = 30 / fps)
        double scale      = static_cast<double>(AUDIO_NATIVE_FPS) / fps;
        plan.num_segments = static_cast<int>(t30 / (frames * scale)) + 1;
        plan.t_len        = (frames + 3 + MOTION_FRAMES_PIX) / 4 - MOTION_LAT_FRAMES;
        int cum           = 0;
        for (int r = 0; r < plan.num_segments; r++) {
            SegmentPlan seg;
            seg.index    = r;
            seg.audio_lo = static_cast<int64_t>(r) * frames;
            seg.audio_hi = seg.audio_lo + frames;
            // "drop_motion_frames": drop_first_motion and r == 0
            seg.drop_motion = (r == 0);
            // decode_latents = cat(ref_latents | motion_latents, latents)
            seg.decode_lat_frames = (seg.drop_motion ? 1 : MOTION_LAT_FRAMES) + plan.t_len;
            seg.decoded_frames    = 4 * seg.decode_lat_frames - 3;
            // image[:, :, -infer_frames:], then image[:, :, 3:] on the first clip
            int kept           = std::min(frames, seg.decoded_frames);
            seg.emitted_frames = kept - (seg.drop_motion ? 3 : 0);
            if (r > 0) {
                // The rolling 73-frame buffer after r segments is always
                // gray_pad + the trailing emitted frames (closed form of the
                // reference cat(buffer[overlap:], image[-overlap:]) updates).
                seg.motion_gray_pad = std::max(0, MOTION_FRAMES_PIX - cum);
                seg.motion_src_lo   = std::max(0, cum - MOTION_FRAMES_PIX);
                seg.motion_src_hi   = cum;
            }
            seg.emitted_lo = cum;
            cum += seg.emitted_frames;
            seg.emitted_hi = cum;
            plan.segments.push_back(seg);
        }
        plan.total_frames = cum;
        return plan;
    }

}  // namespace wan_s2v

#endif  // __WAN_S2V_PLAN_HPP__
