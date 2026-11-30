#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define HD __host__ __device__ __forceinline__

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err = (call);                                                     \
        if (err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA Error %s:%d: %s\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(err));                                    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace denovi_cu {

struct f3 {
    float x, y, z;
    HD f3() : x(0.0f), y(0.0f), z(0.0f) {}
    HD f3(float a, float b, float c) : x(a), y(b), z(c) {}
    HD f3 operator+(const f3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    HD f3 operator-(const f3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    HD f3 operator-() const { return {-x, -y, -z}; }
    HD f3 operator*(float s) const { return {x * s, y * s, z * s}; }
    HD f3 operator*(const f3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    HD f3& operator+=(const f3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    HD f3& operator-=(const f3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    HD f3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
    HD float dot(const f3& o) const { return x * o.x + y * o.y + z * o.z; }
    HD f3 cross(const f3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    HD float norm2() const { return x * x + y * y + z * z; }
    HD float norm() const { return sqrtf(norm2()); }
    HD f3 normalized() const {
        float n = norm();
        return (n > 1e-8f) ? (*this * (1.0f / n)) : f3(0.0f, 1.0f, 0.0f);
    }
};

HD f3 operator*(float s, const f3& v) { return v * s; }
HD float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
HD float lerpf(float a, float b, float t) { return a + (b - a) * t; }
HD f3 lerpf3(const f3& a, const f3& b, float t) { return a + (b - a) * t; }
HD float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / fmaxf(1e-6f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Smooth curved surgical incision centerline x_cut(z) demonstrating mesh-free arbitrary cutting.
HD float incisionCenterX(float z) {
    return 10.0f + 0.55f * sinf((z - 8.0f) * 0.62f);
}
HD float incisionTangentDxDz(float z) {
    return 0.55f * 0.62f * cosf((z - 8.0f) * 0.62f);
}

// Shared anatomical volar forearm dome profile (top metaball centers + approximate phi = 0.25 epidermis height).
HD float forearmSurfaceY(float x, float z) {
    float taper = 1.0f - 0.08f * ((z - 8.0f) / 7.5f);
    float half_w = 9.5f * taper;
    float rx = (x - 10.0f) / half_w;
    float arch = powf(fmaxf(0.0f, 1.0f - 0.88f * rx * rx), 0.48f);
    return 5.45f * arch;
}
HD float epidermisSurfaceY(float x, float z) {
    return forearmSurfaceY(x, z) + 0.68f;
}

// =============================================================================
// Compact C^2 Degree-6 Polynomial Metaball Kernel
//   Reference: G. De Novi (2011), Ch. 2, Sec. 2.1, Table 2.1 (Wyvill Soft-Object
//              compact polynomial family) & Eq. 2.3 (iso-surface summation).
//   phi(q) = weight * (1 - q^2)^3   for q = ||p - c|| / R_cut < 1,  else 0
//   Satisfies phi(1) = phi'(1) = phi''(1) = 0 for C^2-continuous normals.
// =============================================================================
HD float metaballPhi6(const f3& p, const f3& c, float inv_R2, float weight, f3& out_grad) {
    f3 d = p - c;
    float q2 = d.norm2() * inv_R2;
    if (q2 >= 1.0f) return 0.0f;
    float u = 1.0f - q2;
    float u2 = u * u;
    float val = weight * u2 * u;
    out_grad += d * (-6.0f * weight * u2 * inv_R2);
    return val;
}

HD float metaballPhi6Val(const f3& p, const f3& c, float inv_R2, float weight) {
    f3 d = p - c;
    float q2 = d.norm2() * inv_R2;
    if (q2 >= 1.0f) return 0.0f;
    float u = 1.0f - q2;
    return weight * u * u * u;
}

// =============================================================================
// C^2 Quintic Gradient Perlin Noise — Procedural Surface Micro-Relief Texture
//   Reference: G. De Novi (2011), Ch. 5, Sec. 5.5 (Procedural textures f(u,v)).
// =============================================================================
HD float hash2f(float x, float z) {
    float h = sinf(x * 127.1f + z * 311.7f) * 43758.5453123f;
    return h - floorf(h);
}
HD float gradDot2(float ix, float iz, float fx, float fz) {
    float ang = hash2f(ix, iz) * 6.2831853f;
    return cosf(ang) * fx + sinf(ang) * fz;
}
HD float perlin2C2(float x, float z) {
    float ix = floorf(x), iz = floorf(z);
    float fx = x - ix, fz = z - iz;
    // Quintic C^2 fade: 6t^5 - 15t^4 + 10t^3 (zero 1st & 2nd derivatives at cell boundaries).
    float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float uz = fz * fz * fz * (fz * (fz * 6.0f - 15.0f) + 10.0f);
    float g00 = gradDot2(ix,        iz,        fx,        fz);
    float g10 = gradDot2(ix + 1.0f, iz,        fx - 1.0f, fz);
    float g01 = gradDot2(ix,        iz + 1.0f, fx,        fz - 1.0f);
    float g11 = gradDot2(ix + 1.0f, iz + 1.0f, fx - 1.0f, fz - 1.0f);
    return lerpf(lerpf(g00, g10, ux), lerpf(g01, g11, ux), uz);
}

// Rotated multi-octave C^2 dermal micro-relief (eliminates axis-aligned artifacts).
HD float fbmSkinC2(float x, float z) {
    float n1 = perlin2C2(x * 1.85f + z * 0.45f, -x * 0.45f + z * 1.45f);
    float n2 = perlin2C2(x * 4.2f - z * 1.8f + 13.7f, x * 1.8f + z * 4.2f + 7.1f);
    float n3 = perlin2C2(x * 8.4f + z * 4.1f + 29.3f, -x * 4.1f + z * 8.4f + 19.4f);
    return 0.58f * n1 + 0.32f * n2 + 0.10f * n3;
}

HD float sdCapsule(const f3& p, const f3& a, const f3& b, float r) {
    f3 pa = p - a, ba = b - a;
    float h = clampf(pa.dot(ba) / fmaxf(1e-6f, ba.dot(ba)), 0.0f, 1.0f);
    return (pa - ba * h).norm() - r;
}

HD float sdTaperCapsule(const f3& p, const f3& a, const f3& b, float r0, float r1) {
    f3 pa = p - a, ba = b - a;
    float h = clampf(pa.dot(ba) / fmaxf(1e-6f, ba.dot(ba)), 0.0f, 1.0f);
    return (pa - ba * h).norm() - lerpf(r0, r1, h);
}

HD float sdBox(const f3& p, const f3& b) {
    f3 q(fabsf(p.x) - b.x, fabsf(p.y) - b.y, fabsf(p.z) - b.z);
    f3 qm(fmaxf(q.x, 0.0f), fmaxf(q.y, 0.0f), fmaxf(q.z, 0.0f));
    return qm.norm() + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f);
}

} // namespace denovi_cu
