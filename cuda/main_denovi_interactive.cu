// =============================================================================
// De Novi (2011) Blobby Soft-Tissue Surgical Simulator — Interactive Viewer
//
// Controls:
//   Mouse Move         : Position active surgical tool over the forearm
//   Left Drag / Space  : Engage active tool (indent / cut / suture)
//   Right Drag         : Orbit camera (or Shift + Left Drag)
//   Mouse Wheel        : Zoom camera
//   1 / 2 / 3 / 0      : Blunt Probe / #15 Scalpel / Curved Needle / Inspect
//   Q / E              : Adjust tool depth offset
//   C                  : Cinch / toggle all 3 sutures
//   P                  : Pause / resume physics
//   R                  : Reset forearm tissue
//   H                  : Print controls to terminal
//   Esc                : Quit
// =============================================================================
#include "blobby_raymarcher.cuh"
#include "blobby_solver.cuh"

#include <GL/freeglut.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

using namespace denovi_cu;

namespace {

struct ViewerApp {
    DeNoviBlobbySolver sim;
    DeNoviRaymarchRenderer ren;
    RayCamGPU cam;

    int sim_w = 960;
    int sim_h = 540;
    int win_w = 1280;
    int win_h = 720;
    GLuint tex_id = 0;

    // Orbit camera state
    float cam_yaw   = -0.58f;
    float cam_pitch =  0.52f;
    float cam_dist  = 21.0f;
    f3    cam_target = f3(10.0f, 4.0f, 8.0f);

    // Input state
    int   active_tool = 1; // 0=none, 1=probe, 2=scalpel, 3=needle
    bool  left_down   = false;
    bool  right_down  = false;
    bool  space_down  = false;
    bool  paused      = false;
    bool  show_hud    = true;
    int   last_mx     = 0;
    int   last_my     = 0;

    // Tool target in tissue coordinates
    float tool_x       = 10.0f;
    float tool_z       = 8.0f;
    float prev_tool_x  = 10.0f;
    float prev_tool_z  = 8.0f;
    float blade_yaw    = 0.0f;
    float depth_offset = 0.0f;
    float press_amt    = 0.0f;
    float needle_u     = 0.0f;
    bool  sutures_cinched = false;

    // Timing & metrics
    int frame_count = 0;
    int fps_frames  = 0;
    double fps      = 0.0;
    double last_phys_ms = 0.0;
    double last_ren_ms  = 0.0;
    std::chrono::steady_clock::time_point fps_t0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point title_t0 = std::chrono::steady_clock::now();

    void resetSim() {
        sim.initForearmOrgan();
        sim.implicit_iters = 4; // Interactive 4-iter haptic mode
        sim.stepGPU(12);
        press_amt = 0.0f;
        needle_u = 0.0f;
        depth_offset = 0.0f;
        sutures_cinched = false;
    }

    void updateCamera() {
        float cp = cosf(cam_pitch);
        cam.eye = f3(
            cam_target.x + cam_dist * cp * sinf(cam_yaw),
            cam_target.y + cam_dist * sinf(cam_pitch),
            cam_target.z - cam_dist * cp * cosf(cam_yaw)
        );
        cam.target = cam_target;
        cam.up = f3(0.0f, 1.0f, 0.0f);
        cam.prepare(sim_w, sim_h, 30.0f);
    }

    void projectCursorToForearm(int mx, int my) {
        if (win_w <= 0 || win_h <= 0) return;
        float ndc_x = (2.0f * (float)mx / (float)win_w - 1.0f) * ((float)sim_w / (float)sim_h);
        float ndc_y = (1.0f - 2.0f * (float)my / (float)win_h);
        f3 ray_dir = (cam.fwd + cam.right * (ndc_x * cam.tan_half_fov)
                              + cam.cam_up * (ndc_y * cam.tan_half_fov)).normalized();

        const float plane_y = 6.0f;
        if (fabsf(ray_dir.y) > 1e-4f) {
            float t = (plane_y - cam.eye.y) / ray_dir.y;
            if (t > 0.5f && t < 100.0f) {
                f3 hit = cam.eye + ray_dir * t;
                float nx = clampf(hit.x, 3.5f, 16.5f);
                float nz = clampf(hit.z, 1.5f, 14.5f);
                float dx = nx - prev_tool_x;
                float dz = nz - prev_tool_z;
                if (dx * dx + dz * dz > 0.0025f) {
                    blade_yaw = atan2f(dx, dz);
                    prev_tool_x = nx;
                    prev_tool_z = nz;
                }
                tool_x = nx;
                tool_z = nz;
            }
        }
    }

    void updateToolState(bool engaged) {
        sim.cleft.pulse_phase = (float)frame_count / 26.0f;
        sim.tool = {};
        sim.tool.mode = active_tool;

        float surf_y = epidermisSurfaceY(tool_x, tool_z);

        if (active_tool == 1) {
            // Ch. 5 Blunt Haptic Probe: local negative-field dimpling + global contact force
            float target_press = engaged ? 1.0f : 0.0f;
            press_amt = lerpf(press_amt, target_press, 0.28f);
            float hover_y = surf_y + 2.4f;
            float press_y = surf_y - 0.85f + depth_offset;
            float tip_y = lerpf(hover_y, press_y, press_amt);

            sim.tool.probe_dir = f3(0.22f, 0.94f, -0.26f).normalized();
            sim.tool.probe_radius = 0.44f;
            sim.tool.tip = f3(tool_x, tip_y, tool_z);

            sim.tool.num_neg_pts = (press_amt > 0.02f) ? 3 : 0;
            for (int k = 0; k < sim.tool.num_neg_pts; ++k) {
                f3 tp = sim.tool.tip + sim.tool.probe_dir * (0.30f * k) - f3(0.0f, 0.20f, 0.0f);
                float Rc = 1.52f;
                sim.tool.neg_pts[k] = {tp, Rc, 1.0f / (Rc * Rc), 0.84f * press_amt};
            }
        } else if (active_tool == 2) {
            // Ch. 6 Curved #15 Scalpel
            float target_press = engaged ? 1.0f : 0.0f;
            press_amt = lerpf(press_amt, target_press, 0.35f);
            float hover_y = surf_y + 2.6f;
            float cut_y   = 4.20f + depth_offset;
            float tip_y   = lerpf(hover_y, cut_y, press_amt);

            sim.tool.tip = f3(tool_x, tip_y, tool_z);
            sim.tool.blade_yaw = blade_yaw;
        } else if (active_tool == 3) {
            // 3/8 Curved Needle + 3 suture stations (z = 5.35, 8.0, 10.65)
            float z_st[3] = {5.35f, 8.0f, 10.65f};
            int best_k = 0;
            float best_dz = fabsf(tool_z - z_st[0]);
            for (int k = 1; k < 3; ++k) {
                float dz = fabsf(tool_z - z_st[k]);
                if (dz < best_dz) { best_dz = dz; best_k = k; }
            }
            float sz = (best_dz < 1.6f) ? z_st[best_k] : tool_z;
            float xc = (best_dz < 1.6f && fabsf(tool_x - incisionCenterX(sz)) < 1.8f) ? incisionCenterX(sz) : tool_x;
            float base_y = epidermisSurfaceY(xc, sz) + 0.58f;

            if (engaged) {
                needle_u = fminf(1.0f, needle_u + 0.035f);
            } else {
                needle_u = fmaxf(0.0f, needle_u - 0.06f);
            }

            sim.tool.needle_rad = 1.25f;
            sim.tool.needle_arc = -2.15f;
            sim.tool.needle_z   = sz;
            sim.tool.needle_center = f3(xc, base_y + lerpf(2.2f, 0.0f, fminf(1.0f, needle_u * 3.0f)), sz);
            sim.tool.needle_tip_ang = lerpf(-0.98f, 1.15f, needle_u);

            if (engaged && needle_u > 0.65f && best_dz < 1.6f) {
                if (!sim.d_sutures[best_k].active) sim.attachSuture(best_k, z_st[best_k]);
                sim.d_sutures[best_k].draw_t = 1.0f;
                float cu = clampf((needle_u - 0.65f) / 0.35f, 0.0f, 1.0f);
                sim.setSutureCinch(best_k, cu);
            }
        }
    }

    void toggleAllSutures() {
        sutures_cinched = !sutures_cinched;
        float z_st[3] = {5.35f, 8.0f, 10.65f};
        for (int k = 0; k < 3; ++k) {
            if (sutures_cinched) {
                if (!sim.d_sutures[k].active) sim.attachSuture(k, z_st[k]);
                sim.d_sutures[k].draw_t = 1.0f;
                sim.setSutureCinch(k, 1.0f);
            } else {
                sim.setSutureCinch(k, 0.0f);
            }
        }
    }
};

ViewerApp* g_app = nullptr;

const char* toolName(int mode) {
    switch (mode) {
        case 1: return "Blunt Probe";
        case 2: return "#15 Scalpel";
        case 3: return "Curved Needle";
        default: return "Inspect";
    }
}

void printControls() {
    std::cout << "\n=== De Novi Blobby CUDA Interactive Controls ===\n"
              << "  Mouse Move         : Aim tool over forearm\n"
              << "  Left Drag / Space  : Engage tool (indent / cut / suture)\n"
              << "  Right Drag         : Orbit camera\n"
              << "  Mouse Wheel        : Zoom camera\n"
              << "  1 / 2 / 3 / 0      : Blunt Probe / #15 Scalpel / Needle / Inspect\n"
              << "  Q / E              : Adjust tool depth offset\n"
              << "  C                  : Toggle all 3 sutures cinched\n"
              << "  H                  : Toggle on-screen HUD\n"
              << "  P                  : Pause / resume physics\n"
              << "  R                  : Reset forearm tissue\n"
              << "  Esc                : Quit\n\n";
}

void drawBitmapText(float x, float y, const std::string& text) {
    glRasterPos2f(x, y);
    for (unsigned char c : text) {
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, c);
    }
}

void displayCallback() {
    ViewerApp& app = *g_app;
    bool engaged = app.left_down || app.space_down;
    app.updateCamera();
    app.updateToolState(engaged);

    auto t0 = std::chrono::steady_clock::now();
    if (!app.paused) {
        if (app.active_tool == 2 && engaged && app.sim.tool.tip.y < 5.75f) {
            app.sim.applyScalpelRecursiveCutting(app.sim.tool.tip.y, app.sim.tool.tip.z);
        }
        app.sim.stepGPU(2);
    }
    auto t1 = std::chrono::steady_clock::now();
    app.ren.renderGPU(app.sim, app.cam);
    auto t2 = std::chrono::steady_clock::now();

    app.last_phys_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    app.last_ren_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
    app.frame_count++;
    app.fps_frames++;

    auto now = std::chrono::steady_clock::now();
    double fps_elapsed = std::chrono::duration<double>(now - app.fps_t0).count();
    if (fps_elapsed >= 0.4) {
        app.fps = app.fps_frames / fps_elapsed;
        app.fps_frames = 0;
        app.fps_t0 = now;
    }

    double title_elapsed = std::chrono::duration<double>(now - app.title_t0).count();
    if (title_elapsed >= 0.25) {
        app.title_t0 = now;
        float force_N = app.sim.last_haptic_force_mN.norm() * 0.001f;
        char title[256];
        std::snprintf(title, sizeof(title),
            "De Novi Blobby CUDA | %.1f FPS (phys %.1fms, ray %.1fms) | Tool: %s | Haptic: %.2f N | Splits: %d | Blood: %d",
            app.fps, app.last_phys_ms, app.last_ren_ms, toolName(app.active_tool),
            force_N, app.sim.split_events, app.sim.N_blood);
        glutSetWindowTitle(title);
    }

    glViewport(0, 0, app.win_w, app.win_h);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindTexture(GL_TEXTURE_2D, app.tex_id);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, app.sim_w, app.sim_h,
                    GL_RGB, GL_UNSIGNED_BYTE, app.ren.d_rgb);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glEnable(GL_TEXTURE_2D);
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f, -1.0f);
    glTexCoord2f(1.0f, 1.0f); glVertex2f( 1.0f, -1.0f);
    glTexCoord2f(1.0f, 0.0f); glVertex2f( 1.0f,  1.0f);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f,  1.0f);
    glEnd();
    glDisable(GL_TEXTURE_2D);

    if (app.show_hud) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glColor4f(0.04f, 0.06f, 0.09f, 0.68f);
        glBegin(GL_QUADS);
        glVertex2f(-0.98f, 0.96f);
        glVertex2f(-0.22f, 0.96f);
        glVertex2f(-0.22f, 0.66f);
        glVertex2f(-0.98f, 0.66f);
        glEnd();
        glDisable(GL_BLEND);

        float force_N = app.sim.last_haptic_force_mN.norm() * 0.001f;
        char line1[128], line2[128], line3[128];
        std::snprintf(line1, sizeof(line1), "Tool [1/2/3/0]: %s%s",
                      toolName(app.active_tool), app.paused ? " (PAUSED)" : "");
        std::snprintf(line2, sizeof(line2), "FPS: %.1f | Haptic: %.2f N | Splits: %d",
                      app.fps, force_N, app.sim.split_events);
        std::snprintf(line3, sizeof(line3), "LMB/Space: Act | RMB: Orbit | Wheel: Zoom | R: Reset");

        glColor3f(0.92f, 0.96f, 1.0f);
        drawBitmapText(-0.96f, 0.89f, line1);
        drawBitmapText(-0.96f, 0.81f, line2);
        glColor3f(0.75f, 0.85f, 0.95f);
        drawBitmapText(-0.96f, 0.72f, line3);
    }

    glutSwapBuffers();
}

void idleCallback() {
    glutPostRedisplay();
}

void reshapeCallback(int w, int h) {
    g_app->win_w = std::max(1, w);
    g_app->win_h = std::max(1, h);
}

void mouseCallback(int button, int state, int x, int y) {
    ViewerApp& app = *g_app;
    app.last_mx = x;
    app.last_my = y;

    if (button == GLUT_LEFT_BUTTON) {
        int mods = glutGetModifiers();
        if (mods & GLUT_ACTIVE_SHIFT) {
            app.right_down = (state == GLUT_DOWN);
        } else {
            app.left_down = (state == GLUT_DOWN);
            if (state == GLUT_DOWN) app.projectCursorToForearm(x, y);
        }
    } else if (button == GLUT_RIGHT_BUTTON || button == GLUT_MIDDLE_BUTTON) {
        app.right_down = (state == GLUT_DOWN);
    } else if (button == 3 && state == GLUT_DOWN) {
        app.cam_dist = clampf(app.cam_dist * 0.92f, 7.0f, 45.0f);
    } else if (button == 4 && state == GLUT_DOWN) {
        app.cam_dist = clampf(app.cam_dist * 1.08f, 7.0f, 45.0f);
    }
}

void motionCallback(int x, int y) {
    ViewerApp& app = *g_app;
    int dx = x - app.last_mx;
    int dy = y - app.last_my;
    app.last_mx = x;
    app.last_my = y;

    if (app.right_down) {
        app.cam_yaw   -= dx * 0.006f;
        app.cam_pitch  = clampf(app.cam_pitch + dy * 0.006f, 0.08f, 1.48f);
    } else {
        app.projectCursorToForearm(x, y);
    }
}

void passiveMotionCallback(int x, int y) {
    g_app->last_mx = x;
    g_app->last_my = y;
    g_app->projectCursorToForearm(x, y);
}

void keyboardCallback(unsigned char key, int, int) {
    ViewerApp& app = *g_app;
    switch (key) {
        case 27: // Esc
            glutLeaveMainLoop();
            break;
        case '0': app.active_tool = 0; break;
        case '1': app.active_tool = 1; break;
        case '2': app.active_tool = 2; break;
        case '3': app.active_tool = 3; app.needle_u = 0.0f; break;
        case ' ': app.space_down = true; break;
        case 'q': case 'Q': app.depth_offset = clampf(app.depth_offset - 0.15f, -1.5f, 1.5f); break;
        case 'e': case 'E': app.depth_offset = clampf(app.depth_offset + 0.15f, -1.5f, 1.5f); break;
        case 'c': case 'C': app.toggleAllSutures(); break;
        case 'p': case 'P': app.paused = !app.paused; break;
        case 'h': case 'H': app.show_hud = !app.show_hud; printControls(); break;
        case 'r': case 'R': app.resetSim(); break;
        default: break;
    }
}

void keyboardUpCallback(unsigned char key, int, int) {
    if (key == ' ') g_app->space_down = false;
}

} // namespace

int main(int argc, char** argv) {
    ViewerApp app;
    g_app = &app;

    if (argc >= 3) {
        app.sim_w = clampf((float)std::atoi(argv[1]), 320.0f, 1920.0f);
        app.sim_h = clampf((float)std::atoi(argv[2]), 240.0f, 1080.0f);
    }

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::cerr << "Error: no CUDA-capable GPU detected.\n";
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU: " << prop.name << " (sm_" << prop.major << prop.minor
              << ") | Render: " << app.sim_w << "x" << app.sim_h << "\n";

    app.resetSim();
    app.ren.init(app.sim_w, app.sim_h);
    app.updateCamera();
    printControls();

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);
    glutInitWindowSize(app.win_w, app.win_h);
    glutCreateWindow("De Novi (2011) Blobby CUDA — Interactive Viewer");
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE, GLUT_ACTION_GLUTMAINLOOP_RETURNS);

    glGenTextures(1, &app.tex_id);
    glBindTexture(GL_TEXTURE_2D, app.tex_id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, app.sim_w, app.sim_h, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, nullptr);

    glutDisplayFunc(displayCallback);
    glutIdleFunc(idleCallback);
    glutReshapeFunc(reshapeCallback);
    glutMouseFunc(mouseCallback);
    glutMotionFunc(motionCallback);
    glutPassiveMotionFunc(passiveMotionCallback);
    glutKeyboardFunc(keyboardCallback);
    glutKeyboardUpFunc(keyboardUpCallback);

    glutMainLoop();

    if (app.tex_id) glDeleteTextures(1, &app.tex_id);
    return 0;
}
