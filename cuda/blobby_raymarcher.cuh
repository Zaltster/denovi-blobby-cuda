#pragma once
#include "blobby_solver.cuh"

namespace denovi_cu {

// =============================================================================
// Direct GPU Per-Pixel Implicit Raymarcher for De Novi (2011) Blobby Tissue
//
// Features:
//   - Direct GPU raymarching + 7-step bisection root-finding on the C^2 m=6
//     metaball iso-surface (replaces Marching Cubes from Ch. 2, Sec. 2.3).
//   - 2-sample rotated-grid subpixel AA for crisp instrument/suture silhouettes.
//   - Ch. 5, Sec. 5.3 Multi-Body embedded pulsating subcutaneous vessel (ID = 1).
//   - Ch. 3 cohesive blood metaballs pooling in the open incision bed (ID = 2).
//   - Ch. 5, Sec. 5.5 procedural C^2 quintic Perlin dermal micro-relief.
//   - True horizontal progressive 3-stage suture closure into a 3D crimson
//     surgical micro-crevice seam with hand-tied 4-0 blue nylon knots.
// =============================================================================

struct RayCamGPU {
    f3 eye, target, up;
    f3 fwd, right, cam_up;
    float tan_half_fov;
    int W, H;

    void prepare(int w, int h, float fov_deg = 30.0f) {
        W = w; H = h;
        fwd = (target - eye).normalized();
        right = fwd.cross(up).normalized();
        cam_up = right.cross(fwd).normalized();
        tan_half_fov = tanf(0.5f * fov_deg * 3.14159265f / 180.0f);
    }
};

__device__ __forceinline__ float sminPoly(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return lerpf(b, a, h) - k * h * (1.0f - h);
}

// Physics-advected curved surgical cleft cavity (> 0 inside open incision).
// Scales horizontal wall & feather width with live lip opening so suturing pulls walls
// horizontally together into a 3D dark-crimson micro-crevice seam.
__device__ __forceinline__ float evalCleftCavity(const f3& p, const CutCleftGPU& cleft,
                                                 float& out_open_w, float& out_feather) {
    out_open_w = 0.0f;
    out_feather = 0.045f;
    if (!cleft.active || cleft.z_end <= cleft.z_start + 0.08f) return -10.0f;
    if (p.z < cleft.z_start - 0.30f || p.z > cleft.z_end + 0.30f) return -10.0f;

    float u = clampf((p.z - 4.0f) / 8.0f, 0.0f, 1.0f) * (LIP_N - 1);
    int i0 = min(LIP_N - 2, (int)floorf(u));
    float frac = u - i0;
    float openL = lerpf(cleft.lip_L[i0], cleft.lip_L[i0 + 1], frac);
    float openR = lerpf(cleft.lip_R[i0], cleft.lip_R[i0 + 1], frac);
    out_open_w = openL + openR;

    float xc = incisionCenterX(p.z);
    float xL = xc - openL;
    float xR = xc + openR;
    float mid_x = 0.5f * (xL + xR);
    float half_open = 0.5f * (xR - xL);

    float d_z0 = p.z - cleft.z_start;
    float d_z1 = cleft.z_end - p.z;
    float d_z  = fminf(d_z0, d_z1);
    float z_taper = smoothstepf(0.0f, 0.85f, d_z);

    // Smooth horizontal open factor: scales carve feather from 0.21 (open) -> 0.042 (sutured seam).
    float open_t = smoothstepf(0.02f, 0.34f, half_open);
    out_feather = lerpf(0.042f, 0.21f, open_t);

    // Tight 3D closed incision micro-crevice so overhead light catches both apposed skin lips.
    float eff_half = fmaxf(half_open, 0.028f * z_taper);

    float epi_y = epidermisSurfaceY(mid_x, p.z) - 0.05f;
    float depth_frac = clampf((epi_y - p.y) / fmaxf(0.5f, epi_y - cleft.floor_y), 0.0f, 1.0f);
    float wall_half = eff_half * (1.0f - 0.28f * depth_frac);

    float org_edge = 0.003f * perlin2C2(p.z * 2.8f, p.y * 2.4f) * smoothstepf(0.05f, 0.25f, half_open);
    float d_x = (wall_half + org_edge) - fabsf(p.x - mid_x);

    // Maintain a genuine 0.36 mm micro-crevice when closed (never raising a pale flat floor).
    float end_ramp = z_taper * z_taper;
    float closed_depth = 0.36f * end_ramp;
    float loc_floor = lerpf(epi_y - closed_depth, cleft.floor_y, open_t * end_ramp);
    float d_y = p.y - loc_floor;

    float r_xy = lerpf(0.028f, 0.14f, open_t);
    float r_z  = lerpf(0.08f,  0.22f, open_t);
    return sminPoly(sminPoly(d_x, d_y, r_xy), d_z, r_z);
}

// Ch. 5, Sec. 5.3 Multi-Body ID = 1: True Lipschitz-1 pulsating subcutaneous vessel in wound bed.
__device__ __forceinline__ float evalVesselSDF(const f3& p, float pulse_phase) {
    float zc = clampf(p.z, 3.8f, 12.2f);
    float vx = incisionCenterX(zc) + 0.10f * cosf((zc - 8.0f) * 0.55f);
    float beat = sinf(pulse_phase * 6.2831853f);
    float beat2 = powf(fmaxf(0.0f, beat), 2.0f);
    float vy = 3.88f + 0.028f * beat2;
    float vr = 0.28f + 0.022f * beat2;
    return f3(p.x - vx, p.y - vy, p.z - zc).norm() - vr;
}

__device__ __forceinline__ float evalFieldScalarGPU(const f3& p,
                                                    const MetaballGPU* mbs,
                                                    const SpatialGridGPU* grid,
                                                    const ToolStateGPU& tool,
                                                    const CutCleftGPU& cleft) {
    // Clean anatomical cross-section planes at z = 1.40 (near) and z = 14.60 (far).
    if (p.z < 1.18f || p.z > 14.82f) return 0.0f;
    float z_slab = smoothstepf(1.20f, 1.46f, p.z) * (1.0f - smoothstepf(14.54f, 14.80f, p.z));

    float fx = (p.x - grid->bmin.x) * grid->inv_cell.x;
    float fy = (p.y - grid->bmin.y) * grid->inv_cell.y;
    float fz = (p.z - grid->bmin.z) * grid->inv_cell.z;
    if (fx < 0.0f || fy < 0.0f || fz < 0.0f || fx >= (float)GX || fy >= (float)GY || fz >= (float)GZ) return 0.0f;
    int cid = ((int)fz * GY + (int)fy) * GX + (int)fx;
    int cnt = min(grid->count[cid], MAX_PER_CELL);
    if (cnt == 0) return 0.0f;
    const int* list = grid->items + cid * MAX_PER_CELL;

    float phi = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const MetaballGPU& mb = mbs[list[k]];
        if (!mb.active) continue;
        phi += metaballPhi6Val(p, mb.x, mb.inv_R2, mb.weight);
    }

    // Ch. 5, Sec. 5.1 (Fig. 5.4): Multipoint negative metaballs for local tool indentation.
    for (int t = 0; t < tool.num_neg_pts; ++t) {
        phi -= metaballPhi6Val(p, tool.neg_pts[t].pos, tool.neg_pts[t].inv_R2, tool.neg_pts[t].neg_weight);
    }

    phi *= z_slab;

    float open_w, feather;
    float dc = evalCleftCavity(p, cleft, open_w, feather);
    if (cleft.active && dc > -feather) {
        float z_clip = smoothstepf(cleft.z_start + 0.12f, cleft.z_start + 0.58f, p.z)
                     * (1.0f - smoothstepf(cleft.z_end - 0.58f, cleft.z_end - 0.12f, p.z));
        float carve = smoothstepf(-feather, 0.02f, dc) * z_clip;
        phi -= carve * (phi + 1.65f) * 1.65f;
    }

    return phi;
}

__device__ __forceinline__ void evalTissueShadingGPU(const f3& p,
                                                     const CutCleftGPU& cleft,
                                                     const SutureVisualGPU* sutures,
                                                     f3& out_albedo, float& out_wet) {
    // Fitzpatrick III living human volar forearm skin albedo.
    f3 warm_skin(0.79f, 0.56f, 0.45f);
    out_albedo = warm_skin;
    out_wet = 0.0f;

    // 1. Freshly incised surgical wall, adipose bed, micro-puncture sites, & apposed crimson seam.
    float open_w = 0.0f, feather = 0.045f;
    evalCleftCavity(p, cleft, open_w, feather);
    if (cleft.active && p.z >= cleft.z_start - 0.25f && p.z <= cleft.z_end + 0.25f) {
        float xc = incisionCenterX(p.z);
        float half_open = 0.5f * open_w;
        float dist_x = fabsf(p.x - xc);

        // Pinpoint suture puncture blush aligned directly to where each 4-0 nylon loop pierces the skin.
        float punc_w = 0.0f;
        for (int s = 0; s < 3; ++s) {
            if (!sutures[s].active || sutures[s].draw_t <= 0.10f) continue;
            float zs = sutures[s].z_slice;
            if (fabsf(p.z - zs) > 0.35f) continue;
            float xcs = incisionCenterX(zs);
            float tx = incisionTangentDxDz(zs);
            float inv_l = rsqrtf(1.0f + tx * tx);
            float nx = 1.0f * inv_l, nz = -tx * inv_l;
            float lu_f = clampf((zs - 4.0f) / 8.0f, 0.0f, 1.0f) * (LIP_N - 1);
            int i0 = min(LIP_N - 2, (int)floorf(lu_f));
            float fr = lu_f - i0;
            float bL = 0.86f + lerpf(cleft.lip_L[i0], cleft.lip_L[i0 + 1], fr) - 0.16f;
            float bR = 0.86f + lerpf(cleft.lip_R[i0], cleft.lip_R[i0 + 1], fr) - 0.16f;
            float dL = hypotf(p.x - (xcs - nx * bL), p.z - (zs - nz * bL));
            float dR = hypotf(p.x - (xcs + nx * bR), p.z - (zs + nz * bR));
            punc_w = fmaxf(punc_w, 1.0f - smoothstepf(0.018f, 0.062f, fminf(dL, dR)));
        }

        if (dist_x < half_open + 2.10f) {
            float surf_y = epidermisSurfaceY(p.x, p.z) - 0.09f;
            float depth = fmaxf(0.0f, surf_y - p.y);
            float open_t = smoothstepf(0.02f, 0.34f, half_open);

            float x_corr = 1.0f - smoothstepf(half_open + 0.03f + 0.22f * open_t,
                                              half_open + 0.14f + 1.45f * open_t, dist_x);
            float z_corr = smoothstepf(cleft.z_start - 0.12f, cleft.z_start + 0.08f, p.z)
                         * (1.0f - smoothstepf(cleft.z_end - 0.08f, cleft.z_end + 0.12f, p.z));
            float z_inner = smoothstepf(cleft.z_start + 0.04f, cleft.z_start + 0.36f, p.z)
                          * (1.0f - smoothstepf(cleft.z_end - 0.36f, cleft.z_end - 0.04f, p.z));

            float inside_w = x_corr * z_corr * smoothstepf(0.035f, 0.20f, depth);
            float seam_core = (1.0f - smoothstepf(0.012f, 0.048f, dist_x)) * z_inner * (1.0f - open_t * 0.85f);
            float edge_blush = (1.0f - smoothstepf(0.025f, 0.18f, dist_x)) * z_inner * (1.0f - open_t) * 0.22f;

            float n_fib = fbmSkinC2(p.z * 2.2f, p.y * 3.0f);
            float n_lob = perlin2C2(p.z * 3.8f + p.x * 1.8f, p.y * 3.8f - p.x * 1.5f);

            float t_derm = smoothstepf(0.06f, 0.28f, depth);
            float t_subd = smoothstepf(0.38f, 0.85f, depth);
            float t_fat  = smoothstepf(0.92f, 1.50f, depth);

            f3 col_epi  = f3(0.68f, 0.26f, 0.24f);
            f3 col_derm = f3(0.58f, 0.13f, 0.15f) * (0.90f + 0.18f * n_fib);
            f3 col_deep = f3(0.42f, 0.065f, 0.085f) * (0.88f + 0.22f * n_fib);
            float septa = smoothstepf(-0.12f, 0.20f, n_lob);
            f3 col_fat  = lerpf3(f3(0.54f, 0.16f, 0.13f), f3(0.80f, 0.59f, 0.22f), septa) * (0.92f + 0.14f * n_fib);

            f3 wall_col = lerpf3(warm_skin, col_epi, t_derm);
            wall_col = lerpf3(wall_col, col_derm, smoothstepf(0.16f, 0.52f, depth));
            wall_col = lerpf3(wall_col, col_deep, t_subd);
            wall_col = lerpf3(wall_col, col_fat,  t_fat);

            float wall_wet = 0.52f * smoothstepf(0.38f, 1.05f, depth);
            f3 res_col = lerpf3(warm_skin, f3(0.70f, 0.41f, 0.36f), edge_blush);
            res_col = lerpf3(res_col, wall_col, inside_w);
            f3 seam_col = f3(0.28f, 0.035f, 0.046f) * (0.88f + 0.22f * n_fib);
            res_col = lerpf3(res_col, seam_col, seam_core * 0.92f);
            res_col = lerpf3(res_col, f3(0.46f, 0.14f, 0.15f), punc_w * 0.52f);

            out_albedo = res_col;
            out_wet    = fmaxf(inside_w * wall_wet, fmaxf(seam_core * 0.35f, punc_w * 0.25f));
            return;
        }
    }

    // 2. Anatomical cutaway cross-section on the clipped Z-ends (z < 1.65 or z > 14.35).
    float end_z = fminf(p.z - 1.38f, 14.62f - p.z);
    if (end_z > 0.38f) {
        out_albedo = warm_skin;
        out_wet = 0.0f;
        return;
    }

    float surf_y = epidermisSurfaceY(p.x, p.z);
    float depth = fmaxf(0.0f, surf_y - p.y);
    float n_lob = perlin2C2(p.x * 4.2f, p.y * 4.5f);
    f3 cs_col = warm_skin;
    cs_col = lerpf3(cs_col, f3(0.65f, 0.31f, 0.31f), smoothstepf(0.32f, 0.68f, depth));
    f3 fat_cs = lerpf3(f3(0.74f, 0.54f, 0.32f), f3(0.83f, 0.70f, 0.42f), smoothstepf(-0.25f, 0.30f, n_lob));
    cs_col = lerpf3(cs_col, fat_cs, smoothstepf(1.55f, 2.05f, depth));
    cs_col = lerpf3(cs_col, f3(0.73f, 0.69f, 0.67f), smoothstepf(3.65f, 4.15f, depth));

    float end_blend = 1.0f - smoothstepf(0.04f, 0.38f, end_z);
    out_albedo = lerpf3(warm_skin, cs_col, end_blend);
    out_wet = 0.14f * end_blend;
}

__device__ __forceinline__ f3 calcTissueNormalGPU(const f3& p,
                                                  const MetaballGPU* mbs,
                                                  const SpatialGridGPU* grid,
                                                  const ToolStateGPU& tool,
                                                  const CutCleftGPU& cleft) {
    const float e = 0.025f;
    float gx = evalFieldScalarGPU(p + f3(e, 0.0f, 0.0f), mbs, grid, tool, cleft)
             - evalFieldScalarGPU(p - f3(e, 0.0f, 0.0f), mbs, grid, tool, cleft);
    float gy = evalFieldScalarGPU(p + f3(0.0f, e, 0.0f), mbs, grid, tool, cleft)
             - evalFieldScalarGPU(p - f3(0.0f, e, 0.0f), mbs, grid, tool, cleft);
    float gz = evalFieldScalarGPU(p + f3(0.0f, 0.0f, e), mbs, grid, tool, cleft)
             - evalFieldScalarGPU(p - f3(0.0f, 0.0f, e), mbs, grid, tool, cleft);
    f3 n(-gx, -gy, -gz);
    float nl = n.norm();
    return (nl > 1e-7f) ? (n * (1.0f / nl)) : f3(0.0f, 1.0f, 0.0f);
}

__device__ __forceinline__ float evalBloodFieldGPU(const f3& p, int NB, const BloodBallGPU* blood, f3& out_grad) {
    float phi = 0.0f;
    out_grad = f3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < NB; ++i) {
        if (!blood[i].active) continue;
        phi += metaballPhi6(p, blood[i].x, blood[i].inv_R2, 1.0f, out_grad);
    }
    return phi;
}

// Analytic SDF of Surgical Instruments, Needle-Driver Jaws, 4-0 Nylon Sutures, Vessel, & Drape.
// Material IDs:
//   1 = Mirror-Polished Surgical Steel (Probe, #15 Blade, 3/8 Curved Needle)
//   2 = Brushed Satin Stainless Handle (#3 Bard-Parker Handle, Castroviejo Jaws)
//   3 = 4-0 Blue Monofilament Nylon Suture & Surgeon's Knot
//   4 = Sterile Surgical Drape
//   5 = Embedded Pulsating Subcutaneous Vessel (Ch. 5, Sec. 5.3 Multi-Body ID = 1)
__device__ __forceinline__ float evalSceneToolsSDF(const f3& p, const ToolStateGPU& tool,
                                                   const CutCleftGPU& cleft,
                                                   const SutureVisualGPU* sutures,
                                                   int& out_mat) {
    float d_min = p.y - 0.12f;
    out_mat = 4;

    if (cleft.active) {
        float dv = evalVesselSDF(p, cleft.pulse_phase);
        if (dv < d_min) { d_min = dv; out_mat = 5; }
    }

    // 1. Stainless Haptic Palpation Probe (Ch. 5)
    if (tool.mode == 1) {
        f3 p_top = tool.tip + tool.probe_dir * 14.0f;
        float d_tip = (p - tool.tip).norm() - tool.probe_radius;
        float d_shaft = sdTaperCapsule(p, tool.tip + tool.probe_dir * (tool.probe_radius * 0.4f),
                                       p_top, tool.probe_radius * 0.62f, tool.probe_radius * 0.96f);
        float dp = sminPoly(d_tip, d_shaft, 0.08f);
        if (dp < d_min) { d_min = dp; out_mat = 1; }
    }

    // 2. Bard-Parker #15 Surgical Scalpel (handle tilted back 22 deg; leading cutting belly crosses
    //    living epidermis at exact tool.tip.z).
    if (tool.mode == 2) {
        const float tilt = 0.38f;
        float cA = cosf(tilt), sA = sinf(tilt);
        float cY = cosf(tool.blade_yaw), sY = sinf(tool.blade_yaw);
        f3 rel = p - tool.tip;
        float rx = rel.x * cY - rel.z * sY;
        float rz = rel.x * sY + rel.z * cY - 0.44f;
        float lx = rx;
        float lu = rel.y * cA - rz * sA;
        float lv = rel.y * sA + rz * cA;

        float u_cl = clampf(lu, 0.0f, 3.15f);
        float t_u = u_cl / 3.15f;
        float edge_v = (t_u < 0.36f) ? (0.12f + 0.34f * sinf((t_u / 0.36f) * 1.5708f))
                                     : lerpf(0.46f, 0.30f, (t_u - 0.36f) / 0.64f);
        float spine_v = lerpf(-0.10f, -0.40f, powf(t_u, 0.62f));
        float b_mid_v = 0.5f * (edge_v + spine_v);
        float b_half_v = 0.5f * (edge_v - spine_v);
        float frac_v = clampf((edge_v - lv) / fmaxf(0.08f, edge_v - spine_v), 0.0f, 1.0f);
        float hw = 0.015f + 0.072f * frac_v;
        float d_blade = sdBox(f3(lx, lv - b_mid_v, lu - 1.575f), f3(hw, b_half_v, 1.575f)) - 0.010f;
        float d_handle = sdBox(f3(lx, lv + 0.05f, lu - 8.60f), f3(0.12f, 0.32f, 5.50f)) - 0.040f;
        if (d_blade < d_min) { d_min = d_blade; out_mat = 1; }
        if (d_handle < d_min) { d_min = d_handle; out_mat = 2; }
    }

    // 3. 3/8-Circle Curved Surgical Needle + Castroviejo Needle-Driver Jaws + Swaged 4-0 Blue Thread
    if (tool.mode == 3) {
        float tx = incisionTangentDxDz(tool.needle_z);
        float inv_l = rsqrtf(1.0f + tx * tx);
        float nx = 1.0f * inv_l;
        float nz = -tx * inv_l;

        float a_tip  = tool.needle_tip_ang;
        float a_tail = a_tip + tool.needle_arc;
        const int SEGS = 18;
        for (int s = 0; s < SEGS; ++s) {
            float u0 = (float)s / SEGS, u1 = (float)(s + 1) / SEGS;
            float ang0 = lerpf(a_tail, a_tip, u0), ang1 = lerpf(a_tail, a_tip, u1);
            f3 p0 = tool.needle_center + f3(nx * sinf(ang0), -cosf(ang0), nz * sinf(ang0)) * tool.needle_rad;
            f3 p1 = tool.needle_center + f3(nx * sinf(ang1), -cosf(ang1), nz * sinf(ang1)) * tool.needle_rad;
            float r0 = (u0 > 0.72f) ? lerpf(0.056f, 0.014f, (u0 - 0.72f) / 0.28f) : 0.056f;
            float r1 = (u1 > 0.72f) ? lerpf(0.056f, 0.014f, (u1 - 0.72f) / 0.28f) : 0.056f;
            float dn = sdTaperCapsule(p, p0, p1, r0, r1);
            if (dn < d_min) { d_min = dn; out_mat = 1; }
        }

        // Needle-driver jaws gripping upper trailing third (strictly above intact skin).
        float a_grip = lerpf(a_tail, a_tip, 0.22f);
        f3 grip_p = tool.needle_center + f3(nx * sinf(a_grip), -cosf(a_grip), nz * sinf(a_grip)) * tool.needle_rad;
        float skin_h = epidermisSurfaceY(grip_p.x, grip_p.z);
        if (grip_p.y < skin_h + 0.14f) grip_p.y = skin_h + 0.14f;
        f3 jaw_dir = f3(-0.26f * nx, 0.94f, -0.22f).normalized();
        float d_jaws = sdTaperCapsule(p, grip_p, grip_p + jaw_dir * 11.5f, 0.095f, 0.21f);
        if (d_jaws < d_min) { d_min = d_jaws; out_mat = 2; }

        // Swaged 4-0 blue nylon thread trailing from needle eye (lifts smoothly off-screen with needle).
        f3 eye_p = tool.needle_center + f3(nx * sinf(a_tail), -cosf(a_tail), nz * sinf(a_tail)) * tool.needle_rad;
        float xc = incisionCenterX(tool.needle_z);
        float lift_y = fmaxf(0.0f, tool.needle_center.y - 6.85f);
        f3 entry_p(xc - nx * 1.02f, 0.0f, tool.needle_z - nz * 1.02f);
        entry_p.y = epidermisSurfaceY(entry_p.x, entry_p.z) + 0.08f + lift_y * 0.85f;
        f3 tail_p(xc - nx * 2.55f, 0.0f, tool.needle_z - nz * 2.55f - 0.50f);
        tail_p.y = epidermisSurfaceY(tail_p.x, tail_p.z) + 0.07f + lift_y;
        f3 mid_p = lerpf3(tail_p, eye_p, 0.55f);
        mid_p.x = lerpf(mid_p.x, entry_p.x, 0.55f);
        mid_p.z = lerpf(mid_p.z, entry_p.z, 0.55f);
        mid_p.y = fmaxf(epidermisSurfaceY(mid_p.x, mid_p.z) + 0.12f, 0.5f * (tail_p.y + eye_p.y) - 0.15f);

        f3 prev = tail_p;
        for (int s = 1; s <= 12; ++s) {
            float t = (float)s / 12.0f, u = 1.0f - t;
            f3 cur = tail_p * (u * u) + mid_p * (2.0f * u * t) + eye_p * (t * t);
            if (t < 0.88f) cur.y = fmaxf(cur.y, epidermisSurfaceY(cur.x, cur.z) + 0.07f);
            float dt = sdCapsule(p, prev, cur, 0.034f);
            if (dt < d_min) { d_min = dt; out_mat = 3; }
            prev = cur;
        }
    }

    // 4. Tangent-Aligned 4-0 Blue Monofilament Nylon Interrupted Stitches & Double-Throw Surgeon's Knots
    for (int s = 0; s < 3; ++s) {
        if (!sutures[s].active || sutures[s].draw_t <= 0.02f) continue;
        float zs = sutures[s].z_slice;
        float xc = incisionCenterX(zs);
        float tx = incisionTangentDxDz(zs);
        float inv_l = rsqrtf(1.0f + tx * tx);
        float nx = 1.0f * inv_l, nz = -tx * inv_l;
        float tan_x = tx * inv_l, tan_z = 1.0f * inv_l;

        float lu_f = clampf((zs - 4.0f) / 8.0f, 0.0f, 1.0f) * (LIP_N - 1);
        int i0 = min(LIP_N - 2, (int)floorf(lu_f));
        float frac = lu_f - i0;
        float oL = lerpf(cleft.lip_L[i0], cleft.lip_L[i0 + 1], frac);
        float oR = lerpf(cleft.lip_R[i0], cleft.lip_R[i0 + 1], frac);

        float bite_L = 0.86f + oL;
        float bite_R = 0.86f + oR;
        f3 pL(xc - nx * bite_L, 0.0f, zs - nz * bite_L);
        f3 pR(xc + nx * bite_R, 0.0f, zs + nz * bite_R);
        pL.y = epidermisSurfaceY(pL.x, pL.z) - 0.12f;
        pR.y = epidermisSurfaceY(pR.x, pR.z) - 0.12f;

        float arch_lift = lerpf(0.34f, 0.28f, sutures[s].cinch);
        f3 pc(0.5f * (pL.x + pR.x), fmaxf(pL.y, pR.y) + arch_lift, 0.5f * (pL.z + pR.z));

        float max_t = clampf(sutures[s].draw_t, 0.0f, 1.0f);
        f3 prev = pL;
        for (int k = 1; k <= 10; ++k) {
            float t = max_t * ((float)k / 10.0f), u = 1.0f - t;
            f3 cur = pL * (u * u) + pc * (2.0f * u * t) + pR * (t * t);
            float ds = sdCapsule(p, prev, cur, 0.042f);
            if (ds < d_min) { d_min = ds; out_mat = 3; }
            prev = cur;
        }

        if (sutures[s].cinch > 0.35f) {
            float tk = 0.70f, uk = 1.0f - tk;
            f3 kp = pL * (uk * uk) + pc * (2.0f * uk * tk) + pR * (tk * tk) + f3(0.0f, 0.040f, 0.0f);
            float ks = smoothstepf(0.35f, 0.65f, sutures[s].cinch);
            f3 n_dir(nx, 0.0f, nz), t_dir(tan_x, 0.0f, tan_z);
            float dk1 = sdCapsule(p, kp - n_dir * (0.072f * ks), kp + n_dir * (0.072f * ks), 0.054f * ks);
            float dk2 = sdCapsule(p, kp - t_dir * (0.052f * ks) + f3(0.0f, 0.022f * ks, 0.0f),
                                     kp + t_dir * (0.052f * ks) + f3(0.0f, 0.022f * ks, 0.0f), 0.046f * ks);
            f3 tail1 = kp + (t_dir * (0.24f * ks) + n_dir * (0.22f * ks)) + f3(0.0f, 0.036f * ks, 0.0f);
            f3 tail2 = kp + (-t_dir * (0.16f * ks) + n_dir * (0.25f * ks)) + f3(0.0f, 0.028f * ks, 0.0f);
            float dt1 = sdTaperCapsule(p, kp, tail1, 0.033f * ks, 0.019f * ks);
            float dt2 = sdTaperCapsule(p, kp, tail2, 0.033f * ks, 0.019f * ks);
            float dk = fminf(fminf(dk1, dk2), fminf(dt1, dt2));
            if (dk < d_min) { d_min = dk; out_mat = 3; }
        }
    }

    return d_min;
}

__device__ __forceinline__ f3 calcToolsNormal(const f3& p, const ToolStateGPU& tool,
                                              const CutCleftGPU& cleft,
                                              const SutureVisualGPU* sutures) {
    const float e = 0.010f;
    int m = 0;
    float dx = evalSceneToolsSDF(p + f3(e, 0.0f, 0.0f), tool, cleft, sutures, m)
             - evalSceneToolsSDF(p - f3(e, 0.0f, 0.0f), tool, cleft, sutures, m);
    float dy = evalSceneToolsSDF(p + f3(0.0f, e, 0.0f), tool, cleft, sutures, m)
             - evalSceneToolsSDF(p - f3(0.0f, e, 0.0f), tool, cleft, sutures, m);
    float dz = evalSceneToolsSDF(p + f3(0.0f, 0.0f, e), tool, cleft, sutures, m)
             - evalSceneToolsSDF(p - f3(0.0f, 0.0f, e), tool, cleft, sutures, m);
    return f3(dx, dy, dz).normalized();
}

__device__ __forceinline__ float calcSoftShadow(const f3& ro, const f3& rd,
                                                const MetaballGPU* mbs, const SpatialGridGPU* grid,
                                                const ToolStateGPU& tool, const CutCleftGPU& cleft,
                                                const SutureVisualGPU* sutures) {
    float res = 1.0f;
    float t = 0.16f;
    int dummy = 0;
    for (int i = 0; i < 24; ++i) {
        f3 p = ro + rd * t;
        float dt_tool = evalSceneToolsSDF(p, tool, cleft, sutures, dummy);
        if (dummy != 4 && dummy != 5) {
            if (dt_tool < 0.008f) return 0.25f;
            res = fminf(res, clampf(7.5f * dt_tool / t, 0.25f, 1.0f));
        }
        float phi = evalFieldScalarGPU(p, mbs, grid, tool, cleft);
        if (phi > ISO_TAU + 0.04f) return 0.38f;
        t += clampf(fminf(dt_tool, 0.34f), 0.12f, 0.44f);
        if (t > 9.5f) break;
    }
    return res;
}

__device__ __forceinline__ uint8_t toneMap8(float v) {
    float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    float m = clampf((v * (a * v + b)) / (v * (c * v + d) + e), 0.0f, 1.0f);
    return (uint8_t)clampf(powf(m, 1.0f / 1.15f) * 255.0f, 0.0f, 255.0f);
}

__device__ __forceinline__ f3 traceOneRay(const f3& ro, const f3& rd, float bg_v, int NB,
                                          const MetaballGPU* mbs, const BloodBallGPU* blood,
                                          const SpatialGridGPU* grid, const ToolStateGPU& tool,
                                          const CutCleftGPU& cleft, const SutureVisualGPU* sutures) {
    f3 bmin(-3.5f, 0.0f, -3.5f), bmax(23.5f, 15.0f, 19.5f);
    f3 inv_rd(1.0f / (fabsf(rd.x) < 1e-6f ? 1e-6f : rd.x),
              1.0f / (fabsf(rd.y) < 1e-6f ? 1e-6f : rd.y),
              1.0f / (fabsf(rd.z) < 1e-6f ? 1e-6f : rd.z));
    f3 t0v((bmin.x - ro.x) * inv_rd.x, (bmin.y - ro.y) * inv_rd.y, (bmin.z - ro.z) * inv_rd.z);
    f3 t1v((bmax.x - ro.x) * inv_rd.x, (bmax.y - ro.y) * inv_rd.y, (bmax.z - ro.z) * inv_rd.z);
    float t_near = fmaxf(0.15f, fmaxf(fmaxf(fminf(t0v.x, t1v.x), fminf(t0v.y, t1v.y)), fminf(t0v.z, t1v.z)));
    float t_far  = fminf(52.0f, fminf(fminf(fmaxf(t0v.x, t1v.x), fmaxf(t0v.y, t1v.y)), fmaxf(t0v.z, t1v.z)));

    f3 col = lerpf3(f3(0.052f, 0.078f, 0.118f), f3(0.022f, 0.034f, 0.054f), bg_v);
    if (t_near >= t_far) return col;

    int hit_type = 0, hit_mat = 0;
    float t_hit = t_far;

    // Pass A: Analytic Surgical Instruments, 4-0 Nylon Sutures, Embedded Vessel & Sterile Drape
    float t = t_near;
    for (int s = 0; s < 120 && t < t_far; ++s) {
        f3 p = ro + rd * t;
        int mat_id = 0;
        float d = evalSceneToolsSDF(p, tool, cleft, sutures, mat_id);
        if (d < 0.0040f) {
            hit_type = 3; hit_mat = mat_id; t_hit = t;
            break;
        }
        t += fmaxf(d * 0.72f, 0.013f);
    }

    // Pass B: De Novi C^2 Degree-6 Blobby Forearm + Ch. 3 Cohesive Blood Metaballs
    f3 obmin(-1.5f, 0.12f, 1.15f), obmax(21.5f, 7.6f, 14.85f);
    f3 ot0((obmin.x - ro.x) * inv_rd.x, (obmin.y - ro.y) * inv_rd.y, (obmin.z - ro.z) * inv_rd.z);
    f3 ot1((obmax.x - ro.x) * inv_rd.x, (obmax.y - ro.y) * inv_rd.y, (obmax.z - ro.z) * inv_rd.z);
    float ot_n = fmaxf(t_near, fmaxf(fmaxf(fminf(ot0.x, ot1.x), fminf(ot0.y, ot1.y)), fminf(ot0.z, ot1.z)));
    float ot_f = fminf(t_hit,  fminf(fminf(fmaxf(ot0.x, ot1.x), fmaxf(ot0.y, ot1.y)), fmaxf(ot0.z, ot1.z)));

    if (ot_n < ot_f) {
        float tm = ot_n, prev_tm = ot_n;
        f3 bg_tmp;
        for (int s = 0; s < 235 && tm < ot_f; ++s) {
            f3 p = ro + rd * tm;
            float phi_t = evalFieldScalarGPU(p, mbs, grid, tool, cleft);
            float phi_b = (NB > 0 && p.y > 2.2f && p.y < 5.4f && fabsf(p.x - 10.0f) < 2.6f)
                ? evalBloodFieldGPU(p, NB, blood, bg_tmp) : 0.0f;

            if (phi_b >= 0.28f || phi_t >= ISO_TAU) {
                bool is_blood = (phi_b >= 0.28f && phi_b > phi_t * 0.85f);
                float lo = prev_tm, hi = tm;
                for (int bi = 0; bi < 7; ++bi) {
                    float mid = 0.5f * (lo + hi);
                    f3 pm = ro + rd * mid;
                    float fm = is_blood
                        ? (evalBloodFieldGPU(pm, NB, blood, bg_tmp) - 0.28f)
                        : (evalFieldScalarGPU(pm, mbs, grid, tool, cleft) - ISO_TAU);
                    if (fm >= 0.0f) hi = mid; else lo = mid;
                }
                t_hit = 0.5f * (lo + hi);
                hit_type = is_blood ? 2 : 1;
                break;
            }
            prev_tm = tm;
            float step = (phi_t <= 1e-4f) ? 0.14f : lerpf(0.088f, 0.034f, clampf(phi_t / ISO_TAU, 0.0f, 1.0f));
            tm += step;
        }
    }

    if (hit_type > 0) {
        f3 P = ro + rd * t_hit;
        f3 V = -rd;
        f3 L1 = f3(0.42f, 0.85f, -0.32f).normalized();
        f3 L2 = f3(-0.65f, 0.52f, 0.55f).normalized();
        f3 L3 = f3(0.10f, 0.35f, -0.92f).normalized();

        f3 N(0.0f, 1.0f, 0.0f), albedo(0.79f, 0.56f, 0.45f);
        float rough = 0.45f, sss = 0.0f, metallic = 0.0f, clearcoat = 0.0f;

        if (hit_type == 1) {
            float wet = 0.0f;
            evalTissueShadingGPU(P, cleft, sutures, albedo, wet);
            N = calcTissueNormalGPU(P, mbs, grid, tool, cleft);
            float dist_fade = clampf(16.0f / fmaxf(8.0f, t_hit), 0.35f, 1.0f);
            float e = 0.040f;
            if (wet < 0.28f) {
                float h0 = fbmSkinC2(P.x, P.z);
                float hx = fbmSkinC2(P.x + e, P.z) - h0;
                float hz = fbmSkinC2(P.x, P.z + e) - h0;
                N = (N + f3(-hx * 0.48f * dist_fade, 0.0f, -hz * 0.48f * dist_fade)).normalized();
                albedo *= (0.986f + 0.024f * h0);
            } else {
                float h0 = perlin2C2(P.z * 3.8f + P.x * 1.4f, P.y * 3.8f);
                float hy = perlin2C2(P.z * 3.8f + P.x * 1.4f, (P.y + e) * 3.8f) - h0;
                float hz = perlin2C2((P.z + e) * 3.8f + P.x * 1.4f, P.y * 3.8f) - h0;
                N = (N + f3(0.0f, -hy * 0.65f, -hz * 0.65f)).normalized();
            }
            rough     = lerpf(0.48f, 0.24f, wet);
            sss       = lerpf(0.65f, 0.88f, wet);
            clearcoat = lerpf(0.06f, 0.45f, wet);
        } else if (hit_type == 2) {
            f3 grad(0.0f, 0.0f, 0.0f);
            evalBloodFieldGPU(P, NB, blood, grad);
            N = (-grad).normalized();
            albedo = f3(0.30f, 0.012f, 0.020f);
            rough = 0.06f; sss = 0.52f; clearcoat = 1.0f;
        } else {
            N = calcToolsNormal(P, tool, cleft, sutures);
            if (hit_mat == 1) {
                albedo = f3(0.92f, 0.95f, 0.98f); rough = 0.10f; metallic = 0.96f;
            } else if (hit_mat == 2) {
                albedo = f3(0.64f, 0.68f, 0.74f); rough = 0.24f; metallic = 0.90f;
            } else if (hit_mat == 3) {
                albedo = f3(0.08f, 0.46f, 0.96f); rough = 0.22f; metallic = 0.16f; clearcoat = 0.56f;
            } else if (hit_mat == 5) {
                albedo = f3(0.34f, 0.07f, 0.18f); rough = 0.12f; sss = 0.68f; clearcoat = 0.96f;
            } else {
                float wv = 0.96f + 0.04f * sinf(P.x * 14.0f) * sinf(P.z * 14.0f);
                float vign = clampf(1.15f - 0.022f * ((P.x - 10.0f) * (P.x - 10.0f) + (P.z - 8.0f) * (P.z - 8.0f)), 0.32f, 1.0f);
                albedo = f3(0.07f, 0.16f, 0.25f) * (wv * vign);
                rough = 0.84f;
            }
        }

        if (hit_type == 3 && N.dot(V) < 0.0f) N = -N;
        float sh = (hit_type == 1 || hit_mat == 4 || hit_mat == 5)
            ? calcSoftShadow(P + N * 0.045f, L1, mbs, grid, tool, cleft, sutures) : 1.0f;

        float ndl1 = N.dot(L1);
        float diff1 = fmaxf(0.0f, ndl1) * sh;
        float diff2 = fmaxf(0.0f, N.dot(L2));
        float diff3 = fmaxf(0.0f, N.dot(L3));

        float wrap1 = fmaxf(0.0f, (ndl1 + 0.48f) / 1.48f) * lerpf(0.45f, 1.0f, sh);
        f3 sss_col = f3(0.95f, 0.20f, 0.11f) * (sss * fmaxf(0.0f, wrap1 - diff1) * 0.54f);

        f3 H1 = (L1 + V).normalized();
        f3 H2 = (L2 + V).normalized();
        float ndv = fmaxf(0.06f, N.dot(V));
        float fres = 0.04f + 0.96f * powf(1.0f - ndv, 4.0f);
        float exp1 = fmaxf(6.0f, 2.0f / fmaxf(0.010f, rough * rough) - 2.0f);
        float sp1 = powf(fmaxf(0.0f, N.dot(H1)), exp1) * sh;
        float sp2 = powf(fmaxf(0.0f, N.dot(H2)), exp1 * 0.5f) * 0.35f;
        float coat = clearcoat * powf(fmaxf(0.0f, N.dot(H1)), 120.0f) * (0.35f + 0.65f * fres) * sh;

        f3 spec_tint = (metallic > 0.5f) ? lerpf3(f3(1.0f, 1.0f, 1.0f), albedo, 0.75f) : f3(1.0f, 0.97f, 0.94f);
        f3 diffuse_c = albedo * (1.0f - 0.72f * metallic);
        col = diffuse_c * (0.18f + 0.82f * diff1 + 0.24f * diff2 + 0.14f * diff3) + sss_col;
        col += spec_tint * ((sp1 + sp2) * (metallic > 0.5f ? 0.95f : (0.18f + 0.48f * fres)));
        col += f3(1.0f, 0.98f, 0.96f) * (coat * 0.88f);

        if (metallic > 0.5f) {
            f3 R = N * (2.0f * N.dot(V)) - V;
            float env = smoothstepf(-0.2f, 0.85f, R.y);
            col += albedo * lerpf3(f3(0.14f, 0.18f, 0.24f), f3(0.76f, 0.82f, 0.90f), env) * 0.56f;
        }
    }
    return col;
}

__global__ void k_raymarch_blobby_scene(RayCamGPU cam, int NB,
                                        const MetaballGPU* mbs, const BloodBallGPU* blood,
                                        const SpatialGridGPU* grid, ToolStateGPU tool,
                                        CutCleftGPU cleft, const SutureVisualGPU* sutures,
                                        uint8_t* out_rgb) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= cam.W || py >= cam.H) return;

    float aspect = (float)cam.W / (float)cam.H;
    float bg_v = (float)py / (float)cam.H;

    // 2-sample rotated-grid subpixel anti-aliasing.
    static constexpr float ox[2] = {0.25f, 0.75f};
    static constexpr float oy[2] = {0.375f, 0.625f};
    f3 acc(0.0f, 0.0f, 0.0f);
    for (int aa = 0; aa < 2; ++aa) {
        float ndc_x = ((px + ox[aa]) / cam.W * 2.0f - 1.0f) * aspect * cam.tan_half_fov;
        float ndc_y = (1.0f - (py + oy[aa]) / cam.H * 2.0f) * cam.tan_half_fov;
        f3 rd = (cam.fwd + cam.right * ndc_x + cam.cam_up * ndc_y).normalized();
        acc += traceOneRay(cam.eye, rd, bg_v, NB, mbs, blood, grid, tool, cleft, sutures);
    }
    f3 col = acc * 0.5f;

    int idx = (py * cam.W + px) * 3;
    out_rgb[idx + 0] = toneMap8(col.x);
    out_rgb[idx + 1] = toneMap8(col.y);
    out_rgb[idx + 2] = toneMap8(col.z);
}

class DeNoviRaymarchRenderer {
public:
    int W = 1600, H = 900;
    uint8_t* d_rgb = nullptr;

    DeNoviRaymarchRenderer() = default;
    DeNoviRaymarchRenderer(const DeNoviRaymarchRenderer&) = delete;
    DeNoviRaymarchRenderer& operator=(const DeNoviRaymarchRenderer&) = delete;

    void init(int w = 1600, int h = 900) {
        if (d_rgb) { cudaFree(d_rgb); d_rgb = nullptr; }
        W = w; H = h;
        CUDA_CHECK(cudaMallocManaged(&d_rgb, (size_t)W * H * 3));
    }
    ~DeNoviRaymarchRenderer() {
        if (d_rgb) { cudaFree(d_rgb); d_rgb = nullptr; }
    }

    void renderGPU(const DeNoviBlobbySolver& sim, const RayCamGPU& cam) {
        dim3 blk(16, 16);
        dim3 grd((W + 15) / 16, (H + 15) / 16);
        k_raymarch_blobby_scene<<<grd, blk>>>(cam, sim.N_blood, sim.d_mbs, sim.d_blood,
                                              sim.d_grid, sim.tool, sim.cleft, sim.d_sutures, d_rgb);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

} // namespace denovi_cu
