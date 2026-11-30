// =============================================================================
// De Novi (2011) Blobby Soft-Tissue Surgical Simulator — Native CUDA Demo
//
// Reference:
//   Gianluca De Novi, "Soft Tissue Modeling for Virtual Reality Surgery
//   Simulator with Haptic Feedback", PhD Thesis, University of Bologna, 2011.
//   DOI: 10.6092/unibo/amsdottorato/3702
//
// Sequence (1600x900 @ 30 FPS, 18.0 s, 540 frames, 100% GPU Physics + Raymarch):
//   - Phase 1 (0.00 - 3.33 s): Ch. 5 Local Negative-Field Probe Dimpling + Global Haptics
//   - Phase 2 (3.33 - 9.20 s): Ch. 6 Curved #15 Scalpel Incision + 2-Level 6-Sphere Splits
//                              + Ch. 5.3 Pulsating Subcutaneous Vessel + Ch. 3 Blood
//   - Phase 3 (9.20 - 15.80 s): 3/8 Curved Needle + 3 Localized 4-0 Blue Nylon Stitches
//   - Phase 4 (15.80 - 18.00 s): Seamless 3D Inspection Orbit over Closed Forearm Seam
// =============================================================================
#include "blobby_raymarcher.cuh"
#include "blobby_solver.cuh"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace denovi_cu;

namespace {

std::string shellSingleQuote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [output.mp4] [benchmark.json]\n"
              << "  Defaults: ./out/denovi_blobby_surgery.mp4  ./out/benchmark.json\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && (std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0)) {
        printUsage(argv[0]);
        return 0;
    }

    std::string out_mp4  = (argc > 1) ? argv[1] : "./out/denovi_blobby_surgery.mp4";
    std::string out_json = (argc > 2) ? argv[2] : "./out/benchmark.json";

    namespace fs = std::filesystem;
    if (fs::path(out_mp4).has_parent_path()) fs::create_directories(fs::path(out_mp4).parent_path());
    if (fs::path(out_json).has_parent_path()) fs::create_directories(fs::path(out_json).parent_path());

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::cerr << "Error: no CUDA-capable GPU detected.\n";
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "========================================================================\n";
    std::cout << " DE NOVI (2011) BLOBBY SOFT-TISSUE SURGICAL SIMULATOR (CUDA)\n";
    std::cout << " GPU: " << prop.name << " (sm_" << prop.major << prop.minor << ") | "
              << std::fixed << std::setprecision(1)
              << (prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)) << " GiB | SMs: "
              << prop.multiProcessorCount << "\n";
    std::cout << "========================================================================\n";

    DeNoviBlobbySolver sim;
    sim.initForearmOrgan();
    sim.stepGPU(12); // Settle resting Langer pre-strain equilibrium.
    int init_mbs = sim.N_active_mbs;
    int init_links = sim.N_links;
    float rest_rms_v = sim.computeRmsVelocity();
    int init_max_cell = sim.computeMaxGridCellCount();
    std::cout << "[Init] Forearm Blobby Network: " << init_mbs << " metaballs (C2 deg-6) | "
              << init_links << " cross-links | max grid cell=" << init_max_cell << "/" << MAX_PER_CELL
              << " | rest RMS vel=" << std::setprecision(5) << rest_rms_v << " mm/ms\n";

    // Pure Haptic Physics Rate Benchmark (warm GPU clocks, then time 100 implicit substeps).
    // Report both 4-iter interactive haptic mode and 8-iter high-stiffness video mode honestly.
    sim.implicit_iters = 4;
    for (int i = 0; i < 60; ++i) sim.stepImplicitOnce(true);
    auto tb0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) sim.stepImplicitOnce(true);
    auto tb1 = std::chrono::steady_clock::now();
    double haptic_4it_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / 100.0;
    double haptic_4it_hz = 1000.0 / fmax(0.01, haptic_4it_ms);

    sim.implicit_iters = 8;
    for (int i = 0; i < 20; ++i) sim.stepImplicitOnce(true);
    auto tb2 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) sim.stepImplicitOnce(true);
    auto tb3 = std::chrono::steady_clock::now();
    double haptic_8it_ms = std::chrono::duration<double, std::milli>(tb3 - tb2).count() / 100.0;
    double haptic_8it_hz = 1000.0 / fmax(0.01, haptic_8it_ms);

    std::cout << "[Haptic Loop Benchmark] 4-iter: " << std::setprecision(3) << haptic_4it_ms
              << " ms/substep (" << std::setprecision(0) << haptic_4it_hz << " Hz) | 8-iter: "
              << std::setprecision(3) << haptic_8it_ms << " ms/substep ("
              << std::setprecision(0) << haptic_8it_hz << " Hz)\n";

    const int W = 1600, H = 900;
    DeNoviRaymarchRenderer ren;
    ren.init(W, H);

    std::string ffcmd = "ffmpeg -y -f rawvideo -vcodec rawvideo -pix_fmt rgb24 -s "
        + std::to_string(W) + "x" + std::to_string(H)
        + " -r 30 -i - -c:v libx264 -pix_fmt yuv420p -crf 16 -preset fast "
        + shellSingleQuote(out_mp4) + " 2>/dev/null";
    FILE* pipe = popen(ffcmd.c_str(), "w");
    if (!pipe) {
        std::cerr << "Error: failed to launch ffmpeg pipe.\n";
        return 1;
    }

    RayCamGPU cam;
    cam.eye = f3(21.2f, 15.6f, -5.0f);
    cam.target = f3(10.0f, 3.6f, 8.0f);
    cam.up = f3(0.0f, 1.0f, 0.0f);
    cam.prepare(W, H, 30.0f);

    auto t_vid0 = std::chrono::steady_clock::now();
    double phys_ms_sum = 0.0, ren_ms_sum = 0.0;
    int total_frames = 0;
    float peak_probe_force_N = 0.0f;
    float max_orbit_lip_jitter = 0.0f;

    // -------------------------------------------------------------------------
    // PHASE 1 (100 frames = 3.33 s): Ch. 5 Local Negative-Field + Global Haptic Indentation
    // -------------------------------------------------------------------------
    const int F1 = 100;
    for (int f = 0; f < F1; ++f) {
        float u = (float)f / (float)(F1 - 1);
        float tip_y = 15.2f;
        float press = 0.0f;
        if (u < 0.16f) {
            float r = u / 0.16f, sm = r * r * (3.0f - 2.0f * r);
            tip_y = lerpf(15.2f, 6.62f, sm);
        } else if (u < 0.44f) {
            float r = (u - 0.16f) / 0.28f, sm = r * r * (3.0f - 2.0f * r);
            press = sm;
            tip_y = lerpf(6.62f, 5.45f, press);
        } else if (u < 0.58f) {
            press = 1.0f;
            tip_y = 5.45f;
        } else if (u < 0.80f) {
            float r = (u - 0.58f) / 0.22f, sm = r * r * (3.0f - 2.0f * r);
            press = 1.0f - sm;
            tip_y = lerpf(6.62f, 5.45f, press);
        } else {
            float r = (u - 0.80f) / 0.20f, sm = r * r * (3.0f - 2.0f * r);
            tip_y = lerpf(6.62f, 15.5f, sm);
        }

        sim.cleft.pulse_phase = (float)total_frames / 26.0f;
        sim.tool = {};
        sim.tool.mode = 1;
        sim.tool.probe_dir = f3(0.22f, 0.94f, -0.26f).normalized();
        sim.tool.probe_radius = 0.44f;
        sim.tool.tip = f3(incisionCenterX(8.0f), tip_y, 8.0f);

        // Ch. 5, Sec. 5.1 (Fig. 5.4): 3-point negative metaball indentation along probe axis.
        sim.tool.num_neg_pts = (press > 0.01f) ? 3 : 0;
        for (int k = 0; k < sim.tool.num_neg_pts; ++k) {
            f3 tp = sim.tool.tip + sim.tool.probe_dir * (0.30f * k) - f3(0.0f, 0.20f, 0.0f);
            float Rc = 1.52f;
            sim.tool.neg_pts[k] = {tp, Rc, 1.0f / (Rc * Rc), 0.84f * press};
        }

        auto tp0 = std::chrono::steady_clock::now();
        sim.stepGPU(2);
        auto tp1 = std::chrono::steady_clock::now();
        ren.renderGPU(sim, cam);
        auto tp2 = std::chrono::steady_clock::now();

        peak_probe_force_N = fmaxf(peak_probe_force_N, sim.last_haptic_force_mN.norm() * 0.001f);
        phys_ms_sum += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        ren_ms_sum  += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
        std::fwrite(ren.d_rgb, 1, (size_t)W * H * 3, pipe);
        total_frames++;
    }
    std::cout << "  Phase 1 (Ch. 5 Local+Global Indentation) DONE | peak haptic force="
              << std::setprecision(2) << peak_probe_force_N << " N\n";

    // -------------------------------------------------------------------------
    // PHASE 2 (176 frames = 5.87 s): Ch. 6 Curved #15 Scalpel Cut + 2-Level 6-Sphere Splits
    // -------------------------------------------------------------------------
    const int F2 = 176;
    for (int f = 0; f < F2; ++f) {
        float u = (float)f / (float)(F2 - 1);
        sim.cleft.pulse_phase = (float)total_frames / 26.0f;
        sim.tool = {};
        if (u < 0.18f) {
            float r = u / 0.18f, sm = r * r * (3.0f - 2.0f * r);
            float zc = 4.2f;
            sim.tool.mode = 2;
            sim.tool.tip = f3(incisionCenterX(zc), lerpf(15.4f, 4.20f, sm), zc);
            sim.tool.blade_yaw = atanf(incisionTangentDxDz(zc));
        } else if (u < 0.74f) {
            float r = (u - 0.18f) / 0.56f, sm = r * r * (3.0f - 2.0f * r);
            float zc = 4.2f + 7.6f * sm;
            sim.tool.mode = 2;
            sim.tool.tip = f3(incisionCenterX(zc), 4.20f, zc);
            sim.tool.blade_yaw = atanf(incisionTangentDxDz(zc));
        } else if (u < 0.90f) {
            float r = (u - 0.74f) / 0.16f, sm = r * r * (3.0f - 2.0f * r);
            float zc = 11.8f;
            sim.tool.mode = 2;
            sim.tool.tip = f3(incisionCenterX(zc), lerpf(4.20f, 15.8f, sm), zc);
            sim.tool.blade_yaw = atanf(incisionTangentDxDz(zc));
        } else {
            sim.tool.mode = 0;
        }

        auto tp0 = std::chrono::steady_clock::now();
        if (sim.tool.mode == 2 && sim.tool.tip.y < 5.75f && u >= 0.18f) {
            sim.applyScalpelRecursiveCutting(sim.tool.tip.y, sim.tool.tip.z);
        }
        sim.stepGPU(2);
        auto tp1 = std::chrono::steady_clock::now();
        ren.renderGPU(sim, cam);
        auto tp2 = std::chrono::steady_clock::now();

        phys_ms_sum += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        ren_ms_sum  += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
        std::fwrite(ren.d_rgb, 1, (size_t)W * H * 3, pipe);
        total_frames++;
    }
    float open_gape = sim.computeWoundGape();
    std::cout << "  Phase 2 (Ch. 6 Curved Metaball Cut) DONE | splits=" << sim.split_events
              << " | active metaballs=" << sim.N_active_mbs << " | blood drops=" << sim.N_blood
              << " | open Langer gape=" << std::setprecision(2) << open_gape << " mm\n";

    // -------------------------------------------------------------------------
    // PHASE 3 (198 frames = 6.60 s): 3/8 Curved Needle + 3 Localized 4-0 Blue Nylon Stitches
    // -------------------------------------------------------------------------
    float z_st[3] = {5.35f, 8.0f, 10.65f};
    const int F_st = 66;
    for (int k = 0; k < 3; ++k) {
        float xc = incisionCenterX(z_st[k]);
        float base_y = epidermisSurfaceY(xc, z_st[k]) + 0.58f;
        for (int f = 0; f < F_st; ++f) {
            float u = (float)f / (float)(F_st - 1);
            sim.cleft.pulse_phase = (float)total_frames / 26.0f;
            sim.tool = {};
            if (u < 0.14f) {
                float r = u / 0.14f, sm = r * r * (3.0f - 2.0f * r);
                sim.tool.mode = 3;
                sim.tool.needle_center = f3(xc, base_y + lerpf(10.2f, 0.0f, sm), z_st[k]);
                sim.tool.needle_rad = 1.25f;
                sim.tool.needle_tip_ang = -0.98f;
                sim.tool.needle_arc = -2.15f;
                sim.tool.needle_z = z_st[k];
            } else if (u < 0.44f) {
                float r = (u - 0.14f) / 0.30f, sm = r * r * (3.0f - 2.0f * r);
                sim.tool.mode = 3;
                sim.tool.needle_center = f3(xc, base_y, z_st[k]);
                sim.tool.needle_rad = 1.25f;
                sim.tool.needle_tip_ang = lerpf(-0.98f, 1.08f, sm);
                sim.tool.needle_arc = -2.15f;
                sim.tool.needle_z = z_st[k];
            } else if (u < 0.62f) {
                float r = (u - 0.44f) / 0.18f, sm = r * r * (3.0f - 2.0f * r);
                sim.tool.mode = 3;
                sim.tool.needle_center = f3(xc, base_y + lerpf(0.0f, 10.8f, sm), z_st[k]);
                sim.tool.needle_rad = 1.25f;
                sim.tool.needle_tip_ang = lerpf(1.08f, 1.25f, sm);
                sim.tool.needle_arc = -2.15f;
                sim.tool.needle_z = z_st[k];
                if (u >= 0.50f) {
                    if (!sim.d_sutures[k].active) sim.attachSuture(k, z_st[k]);
                    float dt_u = clampf((u - 0.50f) / 0.12f, 0.0f, 1.0f);
                    sim.d_sutures[k].draw_t = dt_u * dt_u * (3.0f - 2.0f * dt_u);
                    float cu = clampf((u - 0.54f) / 0.42f, 0.0f, 1.0f);
                    sim.setSutureCinch(k, cu);
                }
            } else {
                if (!sim.d_sutures[k].active) sim.attachSuture(k, z_st[k]);
                sim.d_sutures[k].draw_t = 1.0f;
                float cu = clampf((u - 0.54f) / 0.42f, 0.0f, 1.0f);
                sim.setSutureCinch(k, cu);
            }
            for (int j = 0; j < k; ++j) {
                sim.d_sutures[j].draw_t = 1.0f;
                sim.setSutureCinch(j, 1.0f);
            }

            auto tp0 = std::chrono::steady_clock::now();
            sim.stepGPU(2);
            auto tp1 = std::chrono::steady_clock::now();
            ren.renderGPU(sim, cam);
            auto tp2 = std::chrono::steady_clock::now();

            phys_ms_sum += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            ren_ms_sum  += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
            std::fwrite(ren.d_rgb, 1, (size_t)W * H * 3, pipe);
            total_frames++;
        }
        std::cout << "  After stitch " << (k + 1) << "/3: gape=" << std::setprecision(2)
                  << sim.computeWoundGape() << " mm\n";
    }

    // -------------------------------------------------------------------------
    // PHASE 4 (66 frames = 2.20 s): Seamless 0-Jump 3D Inspection Orbit
    // -------------------------------------------------------------------------
    const int F4 = 66;
    sim.tool = {};
    const float ang0 = atan2f(11.2f, 13.0f);
    const float rad0 = hypotf(11.2f, 13.0f);
    for (int f = 0; f < F4; ++f) {
        float u = (float)f / (float)(F4 - 1), sm = u * u * (3.0f - 2.0f * u);
        sim.cleft.pulse_phase = (float)total_frames / 26.0f;
        float ang = ang0 + sm * 0.62f;
        float rad = rad0 - sm * 1.4f;
        RayCamGPU co;
        co.eye = f3(10.0f + rad * sinf(ang), 15.6f - 1.9f * sm, 8.0f - rad * cosf(ang));
        co.target = f3(10.0f, 3.6f + 0.35f * sm, 8.0f);
        co.up = f3(0.0f, 1.0f, 0.0f);
        co.prepare(W, H, 30.0f);

        auto tp0 = std::chrono::steady_clock::now();
        sim.stepGPU(1);
        auto tp1 = std::chrono::steady_clock::now();
        ren.renderGPU(sim, co);
        auto tp2 = std::chrono::steady_clock::now();

        max_orbit_lip_jitter = fmaxf(max_orbit_lip_jitter, sim.max_lip_step_delta_mm);
        phys_ms_sum += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        ren_ms_sum  += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
        std::fwrite(ren.d_rgb, 1, (size_t)W * H * 3, pipe);
        total_frames++;
    }

    int ff_rc = pclose(pipe);
    if (ff_rc != 0) {
        std::cerr << "Error: ffmpeg exited with code " << ff_rc << "\n";
        return 1;
    }

    float closed_gape = sim.computeWoundGape();
    float final_rms_v = sim.computeRmsVelocity();
    int final_max_cell = sim.computeMaxGridCellCount();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_vid0).count();
    double avg_phys = phys_ms_sum / std::max(1, total_frames);
    double avg_ren  = ren_ms_sum  / std::max(1, total_frames);
    double gpu_fps  = 1000.0 / fmax(0.1, avg_phys + avg_ren);

    std::cout << "========================================================================\n";
    std::cout << " DE NOVI (2011) BLOBBY CUDA COMPLETE (" << total_frames << " frames @ 1600x900) in "
              << std::setprecision(1) << wall_sec << " s\n";
    std::cout << " Haptic Physics (4-iter): " << std::setprecision(0) << haptic_4it_hz
              << " Hz | (8-iter): " << haptic_8it_hz << " Hz\n";
    std::cout << " Avg Phys/frame: " << std::setprecision(2) << avg_phys
              << " ms | Avg 1600x900 Raymarch: " << avg_ren << " ms ("
              << std::setprecision(1) << gpu_fps << " FPS)\n";
    std::cout << " Stability -> Final RMS Vel: " << std::setprecision(5) << final_rms_v
              << " mm/ms | Max Orbit Lip Jitter: " << max_orbit_lip_jitter
              << " mm | Max Grid Cell: " << final_max_cell << "/" << MAX_PER_CELL << "\n";
    std::cout << " Open Langer Gape: " << std::setprecision(2) << open_gape
              << " mm -> Closed Final Gape: " << closed_gape << " mm\n";
    std::cout << "========================================================================\n";

    std::ofstream jf(out_json);
    if (!jf) {
        std::cerr << "Error: failed to write benchmark JSON to " << out_json << "\n";
        return 1;
    }
    jf << "{\n"
       << "  \"model\": \"De Novi (2011) Blobby Soft-Tissue Surgical Simulator (CUDA)\",\n"
       << "  \"gpu_name\": \"" << prop.name << "\",\n"
       << "  \"sm_arch\": \"sm_" << prop.major << prop.minor << "\",\n"
       << "  \"init_metaballs\": " << init_mbs << ",\n"
       << "  \"final_active_metaballs\": " << sim.N_active_mbs << ",\n"
       << "  \"recursive_split_events\": " << sim.split_events << ",\n"
       << "  \"blood_metaballs\": " << sim.N_blood << ",\n"
       << "  \"max_grid_cell_occupancy\": " << final_max_cell << ",\n"
       << "  \"haptic_physics_4iter_hz\": " << haptic_4it_hz << ",\n"
       << "  \"haptic_physics_8iter_hz\": " << haptic_8it_hz << ",\n"
       << "  \"avg_gpu_physics_ms_per_frame\": " << avg_phys << ",\n"
       << "  \"avg_gpu_raymarch_ms_per_frame\": " << avg_ren << ",\n"
       << "  \"gpu_pipeline_fps\": " << gpu_fps << ",\n"
       << "  \"peak_probe_haptic_N\": " << peak_probe_force_N << ",\n"
       << "  \"open_gape_mm\": " << open_gape << ",\n"
       << "  \"closed_gape_mm\": " << closed_gape << ",\n"
       << "  \"final_rms_vel_mm_per_ms\": " << final_rms_v << ",\n"
       << "  \"max_orbit_lip_jitter_mm\": " << max_orbit_lip_jitter << ",\n"
       << "  \"wall_time_sec\": " << wall_sec << "\n"
       << "}\n";
    return 0;
}
