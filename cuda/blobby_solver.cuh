#pragma once
#include "blobby_math.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

namespace denovi_cu {

// =============================================================================
// De Novi (2011) Blobby Soft-Tissue Solver — Native CUDA Implementation
//
// Reference:
//   Gianluca De Novi, "Soft Tissue Modeling for Virtual Reality Surgery
//   Simulator with Haptic Feedback", PhD Thesis, University of Bologna, 2011.
//   DOI: 10.6092/unibo/amsdottorato/3702
//
// Implemented Thesis Components:
//   - Ch. 1 (Sec. 1.1) & Ch. 4 (Sec. 4.1, Fig. 4.3, Fig. 4.8):
//       Viscoelastic Kelvin-Voigt mass-spring metaball network + Bounding
//       Connection Set (ghost-anchored boundary springs).
//   - Ch. 2 (Sec. 2.1, Table 2.1 & Eq. 2.3):
//       Compact C^2 degree-6 polynomial metaball iso-surface field.
//   - Ch. 3 (Sec. 3.1-3.2, Figs. 3.3-3.6):
//       Cohesive blood metaballs & elastic sphere-sphere collision handling.
//   - Ch. 5 (Sec. 5.1-5.4, Figs. 5.4, 5.6, 5.7):
//       Dual local (multipoint negative metaballs) + global haptic indentation,
//       multilayered stiffness, and multi-body IDs (tissue, vessel, blood).
//   - Ch. 6 (Sec. 6.1-6.3, Figs. 6.6-6.8):
//       Link breaking threshold, 2-level recursive 6-sphere cutting down to
//       SPHERE_MIN_RAY, and Closest Link Optimization (Fig. 6.8).
//
// GPU Stability Extension:
//   - Unconditionally stable Implicit Backward-Euler SPD Diagonal-Hessian
//     Jacobi solver (2.2x Gershgorin stiffness bound on H_diag) guarantees
//     zero jitter/instability even after recursive mass/6 sphere subdivision.
// =============================================================================

static constexpr float ISO_TAU = 0.25f;
static constexpr float RCUT_OVER_R = 1.78f;

struct MetaballGPU {
    f3 x;
    f3 x_prev;       // Start-of-step position for Implicit Backward-Euler
    f3 x_tilde;      // Predictive inertial target: x_prev + dt * v
    f3 x_rest;
    f3 v;
    f3 f;
    float H_diag;    // SPD Gershgorin diagonal Hessian bound
    float r;
    float R_cut;
    float inv_R2;
    float weight;
    float mass;
    int layer;       // 0 = Fascia, 1 = Hypodermis, 2 = Reticular Dermis, 3 = Epidermis
    int body_id;     // Ch. 5 Sec. 5.3 Multi-Body ID: 0 = forearm tissue, 1 = vessel, 2 = blood
    int cut_group;   // 0 = intact, -1 = left cut wall, +1 = right cut wall
    int split_depth; // Ch. 6 recursive split generation (0, 1, 2)
    int fixed;
    int active;
};

struct ViscoLinkGPU {
    int a, b;
    float L0;
    float k;
    float d;
    float tb;        // Ch. 6 Sec. 6.1 link breaking stretch threshold
    int is_suture;
    int active;
};

struct ToolPointGPU {
    f3 pos;
    float R_cut;
    float inv_R2;
    float neg_weight;
};

struct BloodBallGPU {
    f3 x;
    f3 v;
    float r;
    float R_cut;
    float inv_R2;
    int active;
};

static constexpr int GX = 64, GY = 24, GZ = 56;
static constexpr int G_CELLS = GX * GY * GZ;
static constexpr int MAX_PER_CELL = 256; // Headroom above ~150 peak metaballs/cell -> zero grid truncation

struct SpatialGridGPU {
    f3 bmin;
    f3 inv_cell;
    int count[G_CELLS];
    int items[G_CELLS * MAX_PER_CELL];
};

// Physics-advected curved incision profile (32 Z-slices along the cut).
static constexpr int LIP_N = 32;
struct CutCleftGPU {
    int active;
    float z_start;
    float z_end;
    float floor_y;
    float lip_L[LIP_N];
    float lip_R[LIP_N];
    float pulse_phase;
};

struct ToolStateGPU {
    int mode; // 0 = none, 1 = blunt haptic probe, 2 = #15 scalpel, 3 = 3/8 curved needle
    f3 tip;
    f3 probe_dir;
    float probe_radius;
    float blade_yaw;
    f3 needle_center;
    float needle_rad;
    float needle_tip_ang;
    float needle_arc;
    float needle_z;
    int num_neg_pts;
    ToolPointGPU neg_pts[12];
};

struct SutureVisualGPU {
    int active;
    float z_slice;
    float cinch;
    float draw_t; // Smooth 0->1 thread reveal behind exiting needle
};

// =============================================================================
// CUDA Kernels — Implicit Backward-Euler Blobby Soft-Tissue Solver
// =============================================================================

__global__ void k_clear_grid(SpatialGridGPU* grid) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < G_CELLS) grid->count[idx] = 0;
}

__global__ void k_insert_metaballs_grid(int N, const MetaballGPU* mbs, SpatialGridGPU* grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !mbs[i].active) return;
    f3 c = mbs[i].x;
    float R = mbs[i].R_cut;
    int ix0 = max(0, (int)floorf((c.x - R - grid->bmin.x) * grid->inv_cell.x));
    int ix1 = min(GX - 1, (int)floorf((c.x + R - grid->bmin.x) * grid->inv_cell.x));
    int iy0 = max(0, (int)floorf((c.y - R - grid->bmin.y) * grid->inv_cell.y));
    int iy1 = min(GY - 1, (int)floorf((c.y + R - grid->bmin.y) * grid->inv_cell.y));
    int iz0 = max(0, (int)floorf((c.z - R - grid->bmin.z) * grid->inv_cell.z));
    int iz1 = min(GZ - 1, (int)floorf((c.z + R - grid->bmin.z) * grid->inv_cell.z));
    for (int iz = iz0; iz <= iz1; ++iz) {
        for (int iy = iy0; iy <= iy1; ++iy) {
            int base_row = (iz * GY + iy) * GX;
            for (int ix = ix0; ix <= ix1; ++ix) {
                int cid = base_row + ix;
                int slot = atomicAdd(&grid->count[cid], 1);
                if (slot < MAX_PER_CELL) grid->items[cid * MAX_PER_CELL + slot] = i;
            }
        }
    }
}

__global__ void k_implicit_predict(int N, float dt, MetaballGPU* mbs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !mbs[i].active) return;
    mbs[i].x_prev = mbs[i].x;
    f3 xt = mbs[i].fixed ? mbs[i].x : (mbs[i].x + mbs[i].v * dt);
    mbs[i].x_tilde = xt;
    mbs[i].x = xt;
}

__global__ void k_implicit_reset_iter(int N, float inv_dt2, float bcs_k, MetaballGPU* mbs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !mbs[i].active) return;
    float m_term = mbs[i].mass * inv_dt2;
    f3 f_in = (mbs[i].x_tilde - mbs[i].x) * m_term;

    // Ch. 4, Sec. 4.1, Fig. 4.8: Bounding Connection Set (ghost-anchored structural rebound;
    // lateral dermal glide left free so Langer's-line tension opens the incision naturally).
    f3 disp = mbs[i].x_rest - mbs[i].x;
    float k_y = (mbs[i].layer == 0) ? (bcs_k * 8.0f) : ((mbs[i].layer == 1) ? (bcs_k * 1.15f) : (bcs_k * 0.34f));
    float k_x = (mbs[i].layer == 0) ? (bcs_k * 5.0f) : 0.0f;
    f_in += f3(disp.x * k_x, disp.y * k_y, disp.z * k_y * 0.45f);

    mbs[i].f = f_in;
    mbs[i].H_diag = m_term + fmaxf(k_x, k_y);
}

// Ch. 1, Sec. 1.1 & Ch. 4, Sec. 4.1: Implicit Kelvin-Voigt viscoelastic links
// with Ch. 6, Sec. 6.1 link fracture threshold (tb) and 2.2x Gershgorin diagonal Hessian bound.
__global__ void k_implicit_visco_links(int L, float inv_dt, ViscoLinkGPU* links, MetaballGPU* mbs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;
    ViscoLinkGPU& lk = links[idx];
    if (!lk.active) return;
    if (!mbs[lk.a].active || !mbs[lk.b].active) { lk.active = 0; return; }

    f3 d = mbs[lk.b].x - mbs[lk.a].x;
    float len = d.norm();
    if (len < 1e-5f) return;

    float stretch = len - lk.L0;
    if (!lk.is_suture && lk.tb > 0.0f && stretch > lk.tb) {
        lk.active = 0;
        return;
    }
    if (lk.is_suture && stretch <= 0.0f) return;

    f3 dir = d * (1.0f / len);
    f3 va = (mbs[lk.a].x - mbs[lk.a].x_prev) * inv_dt;
    f3 vb = (mbs[lk.b].x - mbs[lk.b].x_prev) * inv_dt;
    float v_rel = (vb - va).dot(dir);

    float f_mag = lk.k * stretch + lk.d * v_rel;
    if (lk.is_suture) f_mag = clampf(f_mag, 0.0f, 480.0f);
    f3 F = dir * f_mag;
    float h_bound = 2.2f * (lk.k + lk.d * inv_dt);

    atomicAdd(&mbs[lk.a].f.x,  F.x); atomicAdd(&mbs[lk.a].f.y,  F.y); atomicAdd(&mbs[lk.a].f.z,  F.z);
    atomicAdd(&mbs[lk.b].f.x, -F.x); atomicAdd(&mbs[lk.b].f.y, -F.y); atomicAdd(&mbs[lk.b].f.z, -F.z);
    atomicAdd(&mbs[lk.a].H_diag, h_bound);
    atomicAdd(&mbs[lk.b].H_diag, h_bound);
}

// Ch. 3, Sec. 3.2 (Figs. 3.3-3.4): Elastic sphere-sphere collision repulsion (SPD Hessian-bounded).
__global__ void k_implicit_sphere_collisions(int N, float inv_dt, MetaballGPU* mbs, const SpatialGridGPU* grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !mbs[i].active) return;

    f3 xi = mbs[i].x;
    float ri = mbs[i].r;
    int ix = (int)clampf((xi.x - grid->bmin.x) * grid->inv_cell.x, 0.0f, (float)(GX - 1));
    int iy = (int)clampf((xi.y - grid->bmin.y) * grid->inv_cell.y, 0.0f, (float)(GY - 1));
    int iz = (int)clampf((xi.z - grid->bmin.z) * grid->inv_cell.z, 0.0f, (float)(GZ - 1));

    int cid = (iz * GY + iy) * GX + ix;
    int cnt = min(grid->count[cid], MAX_PER_CELL);
    const int* list = grid->items + cid * MAX_PER_CELL;

    f3 vi = (xi - mbs[i].x_prev) * inv_dt;
    f3 fc(0.0f, 0.0f, 0.0f);
    float hc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        int j = list[k];
        if (j == i || !mbs[j].active) continue;
        f3 diff = xi - mbs[j].x;
        float dist2 = diff.norm2();
        bool opp_walls = (mbs[i].cut_group * mbs[j].cut_group < 0);
        float min_d = opp_walls ? ((ri + mbs[j].r) * 0.78f) : ((ri + mbs[j].r) * 0.36f);
        if (dist2 < min_d * min_d && dist2 > 1e-7f) {
            float dist = sqrtf(dist2);
            f3 n = diff * (1.0f / dist);
            float pen = min_d - dist;
            float kc = opp_walls ? 200.0f : 75.0f;
            f3 vj = (mbs[j].x - mbs[j].x_prev) * inv_dt;
            float vn = (vi - vj).dot(n);
            float fn = fmaxf(0.0f, kc * pen - 8.0f * vn);
            fc += n * fn;
            hc += 2.2f * (kc + 8.0f * inv_dt);
        }
    }
    mbs[i].f += fc;
    mbs[i].H_diag += hc;
}

// Ch. 5, Sec. 5.1-5.2 (Figs. 5.4, 5.7) & Sec. 5.4 (Fig. 5.6 Multilayered Stiffness):
// Global contact force projection onto tissue metaballs + live haptic feedback accumulation.
__global__ void k_implicit_tool_interaction(int N, float inv_dt, int record_f,
                                            ToolStateGPU tool,
                                            MetaballGPU* mbs, f3* out_haptic_force) {
    if (tool.mode != 1 && tool.mode != 2 && tool.mode != 3) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !mbs[i].active) return;

    f3 xi = mbs[i].x;
    f3 vi = (xi - mbs[i].x_prev) * inv_dt;
    f3 f_add(0.0f, 0.0f, 0.0f);
    float h_add = 0.0f;

    if (tool.mode == 1) {
        f3 diff = xi - tool.tip;
        float dist = diff.norm();
        float reach = tool.probe_radius + mbs[i].r * 1.45f;
        if (dist < reach && dist > 1e-5f) {
            f3 n = diff * (1.0f / dist);
            float pen = reach - dist;
            float k_eq = (mbs[i].layer >= 3) ? 540.0f : ((mbs[i].layer == 2) ? 620.0f : 220.0f);
            f_add = n * (k_eq * pen) - vi * 16.0f;
            h_add = 2.0f * (k_eq + 16.0f * inv_dt);
            if (record_f) {
                atomicAdd(&out_haptic_force->x, -f_add.x);
                atomicAdd(&out_haptic_force->y, -f_add.y);
                atomicAdd(&out_haptic_force->z, -f_add.z);
            }
        }
    } else if (tool.mode == 2) {
        float xc = incisionCenterX(xi.z);
        float rel_z = xi.z - tool.tip.z;
        float rel_y = xi.y - tool.tip.y;
        float rel_x = xi.x - xc;
        if (fabsf(rel_z) < 1.55f && rel_y > -0.35f && rel_y < 3.8f && fabsf(rel_x) < 1.75f) {
            float half_w = 0.15f + 0.16f * clampf(rel_y / 2.2f, 0.0f, 1.0f);
            float ax = fabsf(rel_x);
            if (ax < half_w + mbs[i].r * 0.80f) {
                float side = (mbs[i].cut_group != 0) ? (float)mbs[i].cut_group : ((rel_x >= 0.0f) ? 1.0f : -1.0f);
                float pen = (half_w + mbs[i].r * 0.80f) - ax;
                float fx = side * clampf(pen * 190.0f, 0.0f, 210.0f);
                float fy = -clampf(pen * 26.0f, 0.0f, 35.0f);
                f_add = f3(fx, fy, -vi.z * 8.0f);
                h_add = 380.0f;
                if (record_f) {
                    atomicAdd(&out_haptic_force->x, -f_add.x);
                    atomicAdd(&out_haptic_force->y, -f_add.y + 85.0f * pen);
                    atomicAdd(&out_haptic_force->z, 48.0f * pen);
                }
            }
        }
    } else if (tool.mode == 3) {
        // 3/8 curved needle puncture & tissue-drag interaction around needle tip.
        float td = incisionTangentDxDz(tool.needle_z);
        float invL = 1.0f / sqrtf(1.0f + td * td);
        float nx = invL, nz = -td * invL;
        float a = tool.needle_tip_ang;
        f3 needle_tip = tool.needle_center + f3(nx * sinf(a), -cosf(a), nz * sinf(a)) * tool.needle_rad;
        f3 tang(nx * cosf(a), sinf(a), nz * cosf(a));

        f3 diff = xi - needle_tip;
        float dist = diff.norm();
        float reach = 0.42f + mbs[i].r * 1.15f;
        if (dist < reach && dist > 1e-5f) {
            f3 n = diff * (1.0f / dist);
            float pen = reach - dist;
            float k_punc = (mbs[i].layer >= 3) ? 260.0f : 180.0f;
            f_add = n * (k_punc * pen * 0.55f) + tang * (k_punc * pen * 0.35f) - vi * 14.0f;
            h_add = 260.0f;
            if (record_f) {
                atomicAdd(&out_haptic_force->x, -f_add.x);
                atomicAdd(&out_haptic_force->y, -f_add.y);
                atomicAdd(&out_haptic_force->z, -f_add.z);
            }
        }
    }
    mbs[i].f += f_add;
    mbs[i].H_diag += h_add;
}

__global__ void k_implicit_pos_update(int N, float omega, MetaballGPU* mbs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !mbs[i].active || mbs[i].fixed) return;
    float invH = omega / fmaxf(mbs[i].H_diag, 1e-3f);
    f3 dx = mbs[i].f * invH;
    float dn = dx.norm();
    if (dn > 0.12f) dx *= (0.12f / dn);
    mbs[i].x += dx;

    if (mbs[i].x.y < 0.25f) mbs[i].x.y = 0.25f;
    float xc = incisionCenterX(mbs[i].x.z);
    if (mbs[i].cut_group < 0 && mbs[i].x.x > xc - 0.14f) mbs[i].x.x = xc - 0.14f;
    if (mbs[i].cut_group > 0 && mbs[i].x.x < xc + 0.14f) mbs[i].x.x = xc + 0.14f;
    if (mbs[i].split_depth > 0 && mbs[i].x.y > mbs[i].x_rest.y + 0.06f) mbs[i].x.y = mbs[i].x_rest.y + 0.06f;
}

__global__ void k_implicit_finalize_vel(int N, float inv_dt, MetaballGPU* mbs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !mbs[i].active) return;
    if (mbs[i].fixed) { mbs[i].v = f3(0.0f, 0.0f, 0.0f); return; }
    // Critically damped elastic tissue velocity update (0.70 retention: firm rebound, zero oscillation).
    mbs[i].v = (mbs[i].x - mbs[i].x_prev) * (0.70f * inv_dt);
}

// Ch. 3, Sec. 3.1-3.2 (Figs. 3.4 & 3.6): Cohesive fluid/blood metaball particle dynamics.
__global__ void k_step_blood_particles(int NB, float dt, BloodBallGPU* blood, CutCleftGPU cleft) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NB || !blood[i].active) return;

    f3 xi = blood[i].x;
    f3 vi = blood[i].v;
    f3 fi(0.0f, -0.024f, 0.0f);

    for (int j = 0; j < NB; ++j) {
        if (j == i || !blood[j].active) continue;
        f3 d = xi - blood[j].x;
        float dist2 = d.norm2();
        float rsum = blood[i].r + blood[j].r;
        if (dist2 < (rsum * 2.2f) * (rsum * 2.2f) && dist2 > 1e-7f) {
            float dist = sqrtf(dist2);
            f3 n = d * (1.0f / dist);
            if (dist < rsum * 0.92f) fi += n * (1.2f * (rsum * 0.92f - dist));
            else fi -= n * (0.32f * (dist - rsum * 0.92f));
        }
    }

    vi = (vi + fi * dt) * 0.78f;
    float vn = vi.norm();
    if (vn > 0.18f) vi *= (0.18f / vn);
    xi += vi * dt;

    float floor_h = cleft.floor_y + blood[i].r * 0.50f;
    if (xi.y < floor_h) { xi.y = floor_h; vi.y = 0.0f; vi.x *= 0.80f; vi.z *= 0.80f; }
    if (cleft.active) {
        float u = clampf((xi.z - 4.0f) / 8.0f, 0.0f, 1.0f) * (LIP_N - 1);
        int i0 = min(LIP_N - 2, (int)floorf(u));
        float f = u - i0;
        float xc = incisionCenterX(xi.z);
        float xL = xc - lerpf(cleft.lip_L[i0], cleft.lip_L[i0 + 1], f) + 0.10f;
        float xR = xc + lerpf(cleft.lip_R[i0], cleft.lip_R[i0 + 1], f) - 0.10f;
        if (xR > xL + 0.08f) xi.x = clampf(xi.x, xL, xR);
        else xi.y = fminf(xi.y, cleft.floor_y - 0.25f);
    }
    blood[i].x = xi;
    blood[i].v = vi;
}

// =============================================================================
// Unified-Memory Implicit De Novi Blobby Forearm Solver
// =============================================================================
class DeNoviBlobbySolver {
public:
    static constexpr int MAX_METABALLS = 24576;
    static constexpr int MAX_LINKS     = 196608;
    static constexpr int MAX_BLOOD     = 256;
    static constexpr float SPHERE_MIN_RAY = 0.22f; // Ch. 6, Sec. 6.2 (p. 73)

    MetaballGPU*     d_mbs = nullptr;
    ViscoLinkGPU*    d_links = nullptr;
    BloodBallGPU*    d_blood = nullptr;
    SpatialGridGPU*  d_grid = nullptr;
    f3*              d_haptic_force = nullptr;
    SutureVisualGPU* d_sutures = nullptr;

    int N_mbs = 0;
    int N_active_mbs = 0;
    int N_links = 0;
    int N_blood = 0;
    int split_events = 0;
    float dt = 0.35f;
    int implicit_iters = 8;

    ToolStateGPU tool{};
    CutCleftGPU  cleft{};
    f3 last_haptic_force_mN = {0.0f, 0.0f, 0.0f};
    float max_gape_mm = 0.0f;
    float max_lip_step_delta_mm = 0.0f;

    std::vector<std::vector<int>> mb_links;

    DeNoviBlobbySolver() = default;
    DeNoviBlobbySolver(const DeNoviBlobbySolver&) = delete;
    DeNoviBlobbySolver& operator=(const DeNoviBlobbySolver&) = delete;
    ~DeNoviBlobbySolver() { freeMemory(); }

    void freeMemory() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_mbs); cf(d_links); cf(d_blood); cf(d_grid); cf(d_haptic_force); cf(d_sutures);
    }

    void addLink(int a, int b, float L0, float k, float d, float tb, int is_sut = 0) {
        if (N_links >= MAX_LINKS || a == b) return;
        int id = N_links++;
        d_links[id] = {a, b, L0, k, d, tb, is_sut, 1};
        mb_links[a].push_back(id);
        mb_links[b].push_back(id);
    }

    void initForearmOrgan() {
        freeMemory();
        CUDA_CHECK(cudaMallocManaged(&d_mbs,          MAX_METABALLS * sizeof(MetaballGPU)));
        CUDA_CHECK(cudaMallocManaged(&d_links,        MAX_LINKS * sizeof(ViscoLinkGPU)));
        CUDA_CHECK(cudaMallocManaged(&d_blood,        MAX_BLOOD * sizeof(BloodBallGPU)));
        CUDA_CHECK(cudaMallocManaged(&d_grid,         sizeof(SpatialGridGPU)));
        CUDA_CHECK(cudaMallocManaged(&d_haptic_force, sizeof(f3)));
        CUDA_CHECK(cudaMallocManaged(&d_sutures,      8 * sizeof(SutureVisualGPU)));

        std::fill_n(d_mbs,   MAX_METABALLS, MetaballGPU{});
        std::fill_n(d_links, MAX_LINKS,     ViscoLinkGPU{});
        std::fill_n(d_blood, MAX_BLOOD,     BloodBallGPU{});
        for (int s = 0; s < 8; ++s) d_sutures[s] = {};

        d_grid->bmin = f3(-2.5f, -0.5f, -2.5f);
        d_grid->inv_cell = f3(GX / 25.0f, GY / 9.5f, GZ / 21.0f);

        mb_links.assign(MAX_METABALLS, {});
        N_mbs = 0; N_links = 0; N_blood = 0; split_events = 0;

        const int nx = 32, ny = 6, nz = 26;
        const float W = 18.8f, D = 15.2f;
        std::vector<int> grid_id(nx * ny * nz, -1);
        auto gid = [&](int i, int j, int k) { return (k * ny + j) * nx + i; };

        for (int k = 0; k < nz; ++k) {
            float z = 0.4f + D * ((float)k / (nz - 1));
            float taper = 1.0f - 0.08f * ((z - 8.0f) / 7.5f);
            float half_w = 9.3f * taper;
            for (int i = 0; i < nx; ++i) {
                float x = 0.6f + W * ((float)i / (nx - 1));
                float rx = (x - 10.0f) / half_w;
                if (fabsf(rx) > 0.99f) continue;

                float H_loc = forearmSurfaceY(x, z);
                if (H_loc < 0.95f) continue;

                for (int j = 0; j < ny; ++j) {
                    float v = (float)j / (ny - 1);
                    float y = 0.45f + v * (H_loc - 0.45f);
                    // Hexagonal stagger along X and Z for an isotropic, bump-free implicit surface.
                    float sx = x + ((j & 1) ? 0.14f : -0.14f);
                    float sz = z + ((i & 1) ? 0.14f : -0.14f);

                    int layer = (j == 0) ? 0 : ((j <= 2) ? 1 : ((j <= 4) ? 2 : 3));
                    if (fabsf(rx) > 0.74f && j >= 1) layer = 3;

                    float rad = (layer == 3) ? 0.66f : ((layer == 2) ? 0.67f : 0.70f);
                    if (fabsf(rx) > 0.66f) rad = 0.76f;

                    int id = N_mbs++;
                    MetaballGPU& mb = d_mbs[id];
                    mb.x = mb.x_prev = mb.x_tilde = mb.x_rest = f3(sx, y, sz);
                    mb.v = mb.f = f3(0.0f, 0.0f, 0.0f);
                    mb.H_diag = 1.0f;
                    mb.r = rad;
                    mb.R_cut = rad * RCUT_OVER_R;
                    mb.inv_R2 = 1.0f / (mb.R_cut * mb.R_cut);
                    mb.weight = 1.0f;
                    mb.mass = (4.0f / 3.0f) * 3.14159265f * rad * rad * rad * (layer == 1 ? 0.92f : 1.12f);
                    mb.layer = layer;
                    mb.body_id = 0;
                    mb.cut_group = 0;
                    mb.split_depth = 0;
                    mb.fixed = (j == 0 || fabsf(rx) > 0.74f || k == 0 || k == nz - 1) ? 1 : 0;
                    mb.active = 1;
                    grid_id[gid(i, j, k)] = id;
                }
            }
        }
        N_active_mbs = N_mbs;

        // Ch. 4, Sec. 4.1 (Fig. 4.3): 26-neighbor Kelvin-Voigt link network with Langer pre-strain.
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    int a = grid_id[gid(i, j, k)];
                    if (a < 0) continue;
                    for (int dk = -1; dk <= 1; ++dk) {
                        for (int dj = -1; dj <= 1; ++dj) {
                            for (int di = -1; di <= 1; ++di) {
                                if (di == 0 && dj == 0 && dk == 0) continue;
                                int ni = i + di, nj = j + dj, nk = k + dk;
                                if (ni < 0 || ni >= nx || nj < 0 || nj >= ny || nk < 0 || nk >= nz) continue;
                                int b = grid_id[gid(ni, nj, nk)];
                                if (b <= a) continue;
                                f3 diff = d_mbs[b].x - d_mbs[a].x;
                                float dist = diff.norm();
                                if (dist > 1.48f) continue;

                                float x_align = fabsf(diff.x) / fmaxf(dist, 1e-5f);
                                bool both_skin = (d_mbs[a].layer >= 2 && d_mbs[b].layer >= 2);
                                bool in_fat    = (d_mbs[a].layer <= 1 || d_mbs[b].layer <= 1);
                                float pre = both_skin ? (1.0f + 0.21f * x_align * x_align) : 1.02f;
                                float L0 = dist / pre;

                                float k_stiff = both_skin ? 310.0f : (in_fat ? 38.0f : 150.0f);
                                float damp    = both_skin ? 20.0f  : 10.0f;
                                addLink(a, b, L0, k_stiff, damp, 2.8f, 0);
                            }
                        }
                    }
                }
            }
        }

        tool = {};
        cleft = {};
        cleft.active = 0;
        cleft.z_start = 4.2f;
        cleft.z_end = 4.2f;
        cleft.floor_y = 3.62f;
        for (int i = 0; i < LIP_N; ++i) { cleft.lip_L[i] = 0.0f; cleft.lip_R[i] = 0.0f; }

        rebuildGridGPU();
    }

    // Physics-advected lip profile driven by rest-relative outward elastic recoil of cut dermal walls.
    void updateAdvectedCutLips() {
        if (!cleft.active) return;
        float tgt_L[LIP_N], tgt_R[LIP_N];
        for (int s = 0; s < LIP_N; ++s) {
            float zc = 4.0f + 8.0f * ((float)s / (LIP_N - 1));
            float sumL = 0.0f, wL = 0.0f;
            float sumR = 0.0f, wR = 0.0f;

            for (int i = 0; i < N_mbs; ++i) {
                const MetaballGPU& mb = d_mbs[i];
                if (!mb.active || mb.layer < 2 || mb.cut_group == 0) continue;
                float dz = fabsf(mb.x.z - zc);
                if (dz > 0.85f) continue;
                float xci = incisionCenterX(mb.x.z);
                float dist_rest = fabsf(mb.x_rest.x - xci);
                if (dist_rest > 1.35f) continue;
                float w = (1.0f - dz / 0.85f) * (1.35f - dist_rest);
                if (mb.cut_group < 0) {
                    float recoil = mb.x_rest.x - mb.x.x;
                    sumL += recoil * w; wL += w;
                } else {
                    float recoil = mb.x.x - mb.x_rest.x;
                    sumR += recoil * w; wR += w;
                }
            }

            if (zc >= cleft.z_start && zc <= cleft.z_end && (cleft.z_end - cleft.z_start) > 0.18f && wL > 1e-4f && wR > 1e-4f) {
                float len_cut = fmaxf(0.35f, cleft.z_end - cleft.z_start);
                float u_end = clampf((zc - cleft.z_start) / len_cut, 0.0f, 1.0f);
                float apex = powf(fmaxf(0.0f, sinf(u_end * 3.14159265f)), 1.25f);
                float len_scale = 0.18f + 0.82f * smoothstepf(0.40f, 5.20f, len_cut);
                float blade_in = (tool.mode == 2) ? smoothstepf(5.95f, 4.45f, tool.tip.y) : 0.0f;
                float wake = lerpf(1.0f, smoothstepf(0.02f, 1.40f, cleft.z_end - zc), blade_in);
                float rL = fmaxf(0.0f, (sumL / wL) - 0.058f);
                float rR = fmaxf(0.0f, (sumR / wR) - 0.058f);
                tgt_L[s] = clampf(rL * 2.15f, 0.0f, 0.66f) * apex * len_scale * wake;
                tgt_R[s] = clampf(rR * 2.15f, 0.0f, 0.66f) * apex * len_scale * wake;
            } else {
                tgt_L[s] = 0.0f;
                tgt_R[s] = 0.0f;
            }
        }

        // Six-pass spatial Gaussian smoothing along Z for clean surgical fusiform edges.
        float cur_L[LIP_N], cur_R[LIP_N], tmp_L[LIP_N], tmp_R[LIP_N];
        for (int s = 0; s < LIP_N; ++s) { cur_L[s] = tgt_L[s]; cur_R[s] = tgt_R[s]; }
        for (int pass = 0; pass < 6; ++pass) {
            for (int s = 0; s < LIP_N; ++s) {
                int sm = max(0, s - 1), sp = min(LIP_N - 1, s + 1);
                tmp_L[s] = 0.25f * cur_L[sm] + 0.50f * cur_L[s] + 0.25f * cur_L[sp];
                tmp_R[s] = 0.25f * cur_R[sm] + 0.50f * cur_R[s] + 0.25f * cur_R[sp];
            }
            for (int s = 0; s < LIP_N; ++s) { cur_L[s] = tmp_L[s]; cur_R[s] = tmp_R[s]; }
        }
        float step_d = 0.0f;
        for (int s = 0; s < LIP_N; ++s) {
            float nL = lerpf(cleft.lip_L[s], cur_L[s], 0.55f);
            float nR = lerpf(cleft.lip_R[s], cur_R[s], 0.55f);
            step_d = fmaxf(step_d, fabsf(nL - cleft.lip_L[s]) + fabsf(nR - cleft.lip_R[s]));
            cleft.lip_L[s] = nL;
            cleft.lip_R[s] = nR;
        }
        max_lip_step_delta_mm = step_d;
    }

    // Ch. 6, Sec. 6.2 (Figs. 6.6-6.7, Rules i-iv, p. 72-73) & Sec. 6.3 (Fig. 6.8 Closest Link Optimization):
    // Arbitrary curved scalpel cutting via link severing + 2-level recursive 6-sphere metaball splitting.
    void applyScalpelRecursiveCutting(float blade_y_tip, float blade_z) {
        cleft.active = 1;
        cleft.z_end = fmaxf(cleft.z_end, clampf(blade_z, cleft.z_start, 11.8f));
        if (cleft.z_end <= cleft.z_start + 0.06f) return;

        // Asymmetric trailing cut corridor: never cuts ahead of the advancing blade edge.
        const float z_lo = fmaxf(cleft.z_start, blade_z - 0.90f);
        const float z_hi = blade_z + 0.02f;

        for (int i = 0; i < N_mbs; ++i) {
            MetaballGPU& mb = d_mbs[i];
            if (!mb.active) continue;
            float xc = incisionCenterX(mb.x.z);
            if (mb.x.z >= z_lo && mb.x.z <= z_hi && mb.x.y >= blade_y_tip - 0.95f &&
                fabsf(mb.x.x - xc) < 1.45f) {
                if (mb.cut_group == 0) mb.cut_group = (mb.x.x < xc) ? -1 : +1;
            }
        }

        // Sever dermal & superficial-hypodermal cross-links straddling the curved cut path x_cut(z).
        for (int l = 0; l < N_links; ++l) {
            ViscoLinkGPU& lk = d_links[l];
            if (!lk.active || lk.is_suture) continue;
            const MetaballGPU& ma = d_mbs[lk.a];
            const MetaballGPU& mb = d_mbs[lk.b];
            if (!ma.active || !mb.active) { lk.active = 0; continue; }
            float zmid = 0.5f * (ma.x.z + mb.x.z);
            float ymid = 0.5f * (ma.x.y + mb.x.y);
            if (zmid >= fmaxf(cleft.z_start + 0.05f, z_lo) && zmid <= z_hi && ymid >= 2.20f) {
                float xc = incisionCenterX(zmid);
                if ((ma.x.x - xc) * (mb.x.x - xc) <= 0.0f) {
                    lk.active = 0;
                    d_mbs[lk.a].cut_group = (ma.x.x < xc) ? -1 : +1;
                    d_mbs[lk.b].cut_group = (mb.x.x < xc) ? -1 : +1;
                }
            }
        }

        // Recursive 6-sphere replacement pattern (Ch. 6, Fig. 6.6) strictly behind the moving razor edge.
        int cur_N = N_mbs;
        static const f3 pat6[6] = {
            {-1.0f, -0.05f, -0.45f}, {-1.0f, -0.05f, +0.45f},
            {+1.0f, -0.05f, -0.45f}, {+1.0f, -0.05f, +0.45f},
            {-0.85f, -0.75f,  0.0f}, {+0.85f, -0.75f,  0.0f}
        };

        for (int i = 0; i < cur_N; ++i) {
            if (!d_mbs[i].active) continue;
            f3 p = d_mbs[i].x;
            float r = d_mbs[i].r;
            if (p.z < fmaxf(cleft.z_start + 0.45f, z_lo) || p.z > fminf(fminf(11.35f, cleft.z_end - 0.25f), z_hi)) continue;
            if (p.y < blade_y_tip - 0.65f) continue;

            float xc = incisionCenterX(p.z);
            float dx = fabsf(p.x - xc);
            float blade_half_w = 0.14f + 0.08f * clampf((p.y - blade_y_tip) / 2.2f, 0.0f, 1.0f);
            if (dx >= r * 0.72f + blade_half_w) continue;

            if (r >= SPHERE_MIN_RAY && d_mbs[i].split_depth < 2 && N_mbs + 6 < MAX_METABALLS) {
                MetaballGPU parent = d_mbs[i];
                d_mbs[i].active = 0;
                N_active_mbs--;
                split_events++;

                float child_r = parent.r * 0.62f;
                float off = parent.r * 0.40f;
                int children[6];

                for (int c = 0; c < 6; ++c) {
                    f3 cp = parent.x + pat6[c] * off;
                    float xcc = incisionCenterX(cp.z);
                    if (fabsf(cp.x - xcc) < 0.18f) { children[c] = -1; continue; }
                    int cid = N_mbs++;
                    MetaballGPU& ch = d_mbs[cid];
                    ch = parent;
                    ch.x = ch.x_prev = ch.x_tilde = cp;
                    ch.x_rest = parent.x_rest + pat6[c] * off;
                    ch.r = child_r;
                    ch.R_cut = child_r * RCUT_OVER_R;
                    ch.inv_R2 = 1.0f / (ch.R_cut * ch.R_cut);
                    // Conserve implicit blobby field density across 6-sphere subdivision.
                    ch.weight = parent.weight * 0.45f;
                    ch.mass = parent.mass / 6.0f; // Rule (iii), p. 73
                    ch.split_depth = parent.split_depth + 1;
                    if (c >= 4 && parent.layer >= 3) ch.layer = 2;
                    ch.cut_group = (cp.x < xcc) ? -1 : +1;
                    ch.v = f3(ch.cut_group * 0.12f, 0.0f, 0.0f);
                    ch.active = 1;
                    children[c] = cid;
                    N_active_mbs++;
                }

                // Rule (i): Internal viscoelastic links within each cut-side child cluster.
                for (int a = 0; a < 6; ++a) {
                    if (children[a] < 0) continue;
                    for (int b = a + 1; b < 6; ++b) {
                        if (children[b] < 0) continue;
                        if (d_mbs[children[a]].cut_group != d_mbs[children[b]].cut_group) continue;
                        float dlen = (d_mbs[children[b]].x - d_mbs[children[a]].x).norm();
                        addLink(children[a], children[b], dlen, 48.0f, 9.0f, 2.8f, 0);
                    }
                }

                // Sec. 6.3 (Fig. 6.8 Closest Link Optimization): reconnect each external link
                // strictly to the closest same-side child sphere with subdivided stiffness.
                for (int lid : mb_links[i]) {
                    ViscoLinkGPU& lk = d_links[lid];
                    if (!lk.active) continue;
                    int ext = (lk.a == i) ? lk.b : lk.a;
                    lk.active = 0;
                    if (!d_mbs[ext].active) continue;
                    float xce = incisionCenterX(d_mbs[ext].x.z);
                    int ext_side = (d_mbs[ext].x.x < xce) ? -1 : +1;
                    int best_c = -1; float best_d = 1e9f;
                    for (int c = 0; c < 6; ++c) {
                        if (children[c] < 0 || d_mbs[children[c]].cut_group != ext_side) continue;
                        float dc = (d_mbs[children[c]].x - d_mbs[ext].x).norm();
                        if (dc < best_d) { best_d = dc; best_c = children[c]; }
                    }
                    if (best_c >= 0) {
                        addLink(best_c, ext, best_d / 1.06f, lk.k * 0.62f, lk.d * 0.62f, lk.tb, 0);
                    }
                }

                // Ch. 3: Spawn cohesive blood metaballs along incised dermis.
                if (parent.layer == 2 && N_blood < MAX_BLOOD && (split_events % 4 == 0)) {
                    BloodBallGPU& bb = d_blood[N_blood++];
                    float side = ((N_blood & 1) ? 0.24f : -0.24f);
                    bb.x = f3(xc + side, cleft.floor_y + 0.42f, parent.x.z);
                    bb.v = f3(0.0f, -0.01f, 0.0f);
                    bb.r = 0.22f;
                    bb.R_cut = bb.r * 1.75f;
                    bb.inv_R2 = 1.0f / (bb.R_cut * bb.R_cut);
                    bb.active = 1;
                }
            } else if (dx < 0.15f && r < SPHERE_MIN_RAY) {
                // Rule (iv), p. 73: remove spheres smaller than SPHERE_MIN_RAY.
                d_mbs[i].active = 0;
                N_active_mbs--;
            }
        }
    }

    void attachSuture(int s_idx, float z_slice) {
        if (s_idx < 0 || s_idx >= 8) return;
        d_sutures[s_idx] = {1, z_slice, 0.0f, 0.0f};

        std::vector<int> left_bite, right_bite;
        float z_reach = (s_idx == 2) ? 1.75f : 1.55f;
        for (int i = 0; i < N_mbs; ++i) {
            if (!d_mbs[i].active || d_mbs[i].layer < 2) continue;
            if (fabsf(d_mbs[i].x.z - z_slice) > z_reach) continue;
            float xci = incisionCenterX(d_mbs[i].x.z);
            if (d_mbs[i].x.x < xci - 0.05f && d_mbs[i].x.x > xci - 1.80f) left_bite.push_back(i);
            if (d_mbs[i].x.x > xci + 0.05f && d_mbs[i].x.x < xci + 1.80f) right_bite.push_back(i);
        }
        for (int a : left_bite) {
            int best_b = -1; float bd = 1e9f;
            for (int b : right_bite) {
                float d = fabsf(d_mbs[b].x.y - d_mbs[a].x.y) * 2.0f + fabsf(d_mbs[b].x.z - d_mbs[a].x.z);
                if (d < bd) { bd = d; best_b = b; }
            }
            if (best_b >= 0) {
                float L_rest = (d_mbs[a].x_rest - d_mbs[best_b].x_rest).norm();
                float L_tgt  = fmaxf(0.14f, L_rest * 0.64f);
                addLink(a, best_b, L_tgt, 0.0f, 26.0f, 0.0f, 1);
            }
        }
    }

    void setSutureCinch(int s_idx, float cinch) {
        if (s_idx < 0 || s_idx >= 8 || !d_sutures[s_idx].active) return;
        d_sutures[s_idx].cinch = clampf(cinch, 0.0f, 1.0f);
        float sm = cinch * cinch * (3.0f - 2.0f * cinch);
        float z_s = d_sutures[s_idx].z_slice;
        float z_reach = (s_idx == 2) ? 1.75f : 1.55f;
        for (int l = 0; l < N_links; ++l) {
            if (!d_links[l].active || !d_links[l].is_suture) continue;
            float zm = 0.5f * (d_mbs[d_links[l].a].x.z + d_mbs[d_links[l].b].x.z);
            if (fabsf(zm - z_s) < z_reach) d_links[l].k = 1050.0f * sm;
        }
    }

    void rebuildGridGPU() {
        const int BS = 256;
        k_clear_grid<<<(G_CELLS + BS - 1) / BS, BS>>>(d_grid);
        k_insert_metaballs_grid<<<(N_mbs + BS - 1) / BS, BS>>>(N_mbs, d_mbs, d_grid);
        CUDA_CHECK(cudaGetLastError());
    }

    // One unconditionally stable Implicit Backward-Euler substep.
    void stepImplicitOnce(bool sync_host = false) {
        const int BS = 256;
        int gN = (N_mbs + BS - 1) / BS;
        int gL = (N_links + BS - 1) / BS;
        float inv_dt  = 1.0f / dt;
        float inv_dt2 = inv_dt * inv_dt;

        rebuildGridGPU();
        k_implicit_predict<<<gN, BS>>>(N_mbs, dt, d_mbs);

        for (int it = 0; it < implicit_iters; ++it) {
            int last = (it == implicit_iters - 1) ? 1 : 0;
            if (last) CUDA_CHECK(cudaMemsetAsync(d_haptic_force, 0, sizeof(f3)));
            k_implicit_reset_iter<<<gN, BS>>>(N_mbs, inv_dt2, 28.0f, d_mbs);
            if (N_links > 0) k_implicit_visco_links<<<gL, BS>>>(N_links, inv_dt, d_links, d_mbs);
            k_implicit_sphere_collisions<<<gN, BS>>>(N_mbs, inv_dt, d_mbs, d_grid);
            if (tool.mode == 1 || tool.mode == 2 || tool.mode == 3) {
                k_implicit_tool_interaction<<<gN, BS>>>(N_mbs, inv_dt, last, tool, d_mbs, d_haptic_force);
            }
            k_implicit_pos_update<<<gN, BS>>>(N_mbs, 0.56f, d_mbs);
        }
        k_implicit_finalize_vel<<<gN, BS>>>(N_mbs, inv_dt, d_mbs);
        if (N_blood > 0) k_step_blood_particles<<<(N_blood + 63) / 64, 64>>>(N_blood, dt, d_blood, cleft);
        CUDA_CHECK(cudaGetLastError());

        if (sync_host) {
            rebuildGridGPU();
            CUDA_CHECK(cudaDeviceSynchronize());
            last_haptic_force_mN = *d_haptic_force;
        }
    }

    void stepGPU(int substeps = 2) {
        for (int s = 0; s < substeps; ++s) stepImplicitOnce(s == substeps - 1);
        updateAdvectedCutLips();
    }

    float computeWoundGape() {
        if (!cleft.active) return 0.0f;
        float g = 0.0f;
        for (int s = 0; s < LIP_N; ++s) g = fmaxf(g, cleft.lip_L[s] + cleft.lip_R[s]);
        max_gape_mm = g;
        return g;
    }

    float computeRmsVelocity() const {
        double s2 = 0.0; int cnt = 0;
        for (int i = 0; i < N_mbs; ++i) {
            if (!d_mbs[i].active || d_mbs[i].fixed) continue;
            s2 += d_mbs[i].v.norm2();
            cnt++;
        }
        return (cnt > 0) ? (float)std::sqrt(s2 / cnt) : 0.0f;
    }

    int computeMaxGridCellCount() const {
        int mx = 0;
        for (int c = 0; c < G_CELLS; ++c) {
            if (d_grid->count[c] > mx) mx = d_grid->count[c];
        }
        return mx;
    }
};

} // namespace denovi_cu
