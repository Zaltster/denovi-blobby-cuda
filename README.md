# De Novi (2011) Blobby Soft-Tissue Surgical Simulator — Native CUDA

A 100% native CUDA C++20 implementation of the **mesh-free blobby soft-tissue modeling framework** introduced in **Dr. Gianluca De Novi’s 2011 PhD thesis** at the University of Bologna:

> **Gianluca De Novi**, *"Soft Tissue Modeling for Virtual Reality Surgery Simulator with Haptic Feedback"*, PhD Thesis, DEIS — Alma Mater Studiorum, Università di Bologna, 2011.  
> DOI: [10.6092/unibo/amsdottorato/3702](https://doi.org/10.6092/unibo/amsdottorato/3702)

Running end-to-end on a single **NVIDIA GeForce RTX 5090 (`sm_120`)**, the solver achieves **`1,803 Hz`** implicit haptic stepping (`1,201 Hz` at full 8-iteration video convergence) alongside **`65.2 FPS`** direct GPU per-pixel implicit raymarching at `1600 × 900` (2× rotated-grid subpixel AA).

---

## Visual Walkthrough (`1600 × 900`, 100% GPU Physics + Implicit Raymarching)

Full 18-second `1600 × 900 @ 30 FPS` rendered video: [`docs/media/denovi_blobby_surgery.mp4`](docs/media/denovi_blobby_surgery.mp4)

| Phase 1 — Ch. 5 Local + Global Indentation | Phase 2 — Ch. 6 Curved `#15` Scalpel Cut |
| :---: | :---: |
| ![Phase 1 Probe Indentation](docs/media/phase1_probe.png) | ![Phase 2 Curved Scalpel Cut](docs/media/phase2_scalpel.png) |
| **Phase 2 — Open Wound & Adipose Bed** | **Phase 3 — Progressive 3-Stage Suturing** |
| ![Phase 2 Open Wound](docs/media/phase2_open_wound.png) | ![Phase 3 Curved Needle Suturing](docs/media/phase3_suturing.png) |

<p align="center">
  <img src="docs/media/phase4_closed_orbit.png" alt="Phase 4 Closed Surgical Seam 3D Orbit" width="760"/>
  <br/>
  <em>Phase 4 — Seamless 3D inspection orbit over the closed 3-suture hairline surgical seam.</em>
</p>

---

## Thesis-to-Code Mapping

Every core modeling component maps directly to the corresponding chapter and section of Dr. De Novi’s thesis, alongside clearly noted GPU extensions for modern hardware:

| Thesis Reference | Algorithm / Concept | Implementation |
| :--- | :--- | :--- |
| **Ch. 1, Sec. 1.1** | Viscoelastic Kelvin–Voigt mass-spring links (`F = k ΔL + d v_rel`) | [`k_implicit_visco_links`](cuda/blobby_solver.cuh) |
| **Ch. 2, Sec. 2.1 (Table 2.1, Eq. 2.3)** | Compact $C^2$ degree-6 polynomial metaball field (`φ(q) = (1 - q²)³`, Wyvill *Soft Object* family) & iso-surface summation | [`metaballPhi6`](cuda/blobby_math.cuh), [`evalFieldScalarGPU`](cuda/blobby_raymarcher.cuh) |
| **Ch. 3, Sec. 3.1–3.2 (Figs. 3.3–3.6)** | Cohesive blood metaball particles & elastic sphere-sphere collision repulsion | [`k_step_blood_particles`](cuda/blobby_solver.cuh), [`k_implicit_sphere_collisions`](cuda/blobby_solver.cuh) |
| **Ch. 4, Sec. 4.1 (Figs. 4.3, 4.8)** | 3D 26-neighbor viscoelastic metaball network + **Bounding Connection Set** (ghost-anchored structural springs) | [`initForearmOrgan`](cuda/blobby_solver.cuh), [`k_implicit_reset_iter`](cuda/blobby_solver.cuh) |
| **Ch. 5, Sec. 5.1–5.2 (Figs. 5.4, 5.7)** | Dual **local + global** deformation: multipoint negative metaballs attached to the tool carve local indentation while contact forces propagate globally & return live haptic feedback | [`k_implicit_tool_interaction`](cuda/blobby_solver.cuh), [`evalFieldScalarGPU`](cuda/blobby_raymarcher.cuh) |
| **Ch. 5, Sec. 5.3** | **Multi-Body Interaction** (`body_id`: `0` forearm tissue, `1` embedded pulsating subcutaneous vessel, `2` cohesive blood) | [`evalVesselSDF`](cuda/blobby_raymarcher.cuh) |
| **Ch. 5, Sec. 5.4 (Fig. 5.6)** | **Multilayered Surfaces** with distinct layer stiffnesses (fascia, hypodermis, reticular dermis, epidermis) | [`k_implicit_tool_interaction`](cuda/blobby_solver.cuh) |
| **Ch. 5, Sec. 5.5** | Procedural 2D surface micro-relief texture (`f(u, v)`) using rotated $C^2$ quintic Perlin noise | [`fbmSkinC2`](cuda/blobby_math.cuh) |
| **Ch. 6, Sec. 6.1** | Link fracture breaking threshold (`tb`) | [`k_implicit_visco_links`](cuda/blobby_solver.cuh) |
| **Ch. 6, Sec. 6.2 (Figs. 6.6–6.7, Rules i–iv)** | Arbitrary curved mesh-free cutting via link severing + 2-level recursive **6-sphere splitting** (`mass / 6`) down to `SPHERE_MIN_RAY` | [`applyScalpelRecursiveCutting`](cuda/blobby_solver.cuh) |
| **Ch. 6, Sec. 6.3 (Fig. 6.8)** | **Closest Link Optimization**: reconnecting external links strictly to the closest same-side child sphere | [`applyScalpelRecursiveCutting`](cuda/blobby_solver.cuh) |

### Modern GPU Extensions Beyond the 2011 Thesis
1. **Unconditionally Stable Implicit Backward-Euler SPD Jacobi Solver:** Adds a `2.2×` Gershgorin diagonal Hessian stiffness bound (`H_diag`) per metaball so subdivided `mass / 6` child spheres remain strictly shake-free at `>1 kHz` without requiring tiny explicit timesteps.
2. **Direct Per-Pixel GPU Implicit Raymarching:** Replaces Marching Cubes (Ch. 2, Sec. 2.3) with direct raymarching + 7-step bisection root-finding and 2× rotated-grid subpixel AA on the $C^2$ scalar field, eliminating polygon stair-stepping.
3. **Physics-Advected Surgical Cleft & 3-Stage Suture Closure:** Couples live rest-relative dermal Langer recoil to a smooth surgical incision cavity and three localized 4-0 blue nylon interrupted sutures that close the wound horizontally into a 3D crimson micro-crevice seam.

---

## Verified RTX 5090 (`sm_120`) Benchmarks

Raw benchmark output: [`docs/benchmark_rtx5090.json`](docs/benchmark_rtx5090.json)  
Compiled with `nvcc -O3 -std=c++20 --use_fast_math -Xcompiler -Wall,-Wextra,-Werror` (zero warnings).

| Metric | Verified Value |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 (`sm_120`, 170 SMs, 31.4 GiB GDDR7) |
| **Haptic Physics Rate (4-iter interactive mode)** | **`1,803 Hz`** (`0.555 ms/substep`) |
| **Haptic Physics Rate (8-iter video mode)** | **`1,201 Hz`** (`0.833 ms/substep`) |
| **Full `1600 × 900` 2×AA Pipeline Rate** | **`65.2 FPS`** (`8.62 ms` physics + `6.71 ms` raymarching) |
| **540-Frame (18.0 s) Total Wall Time** | **`15.9 s`** |
| **Metaball Network** | `4,728 → 4,988` active $C^2$ deg-6 metaballs · `49,038` links · `59` recursive splits · `7` blood drops |
| **Peak Spatial Grid Occupancy** | `150 / 256` metaballs/cell (zero cell truncation) |
| **Peak Haptic Palpation Force (Phase 1)** | **`1.41 N`** |
| **Progressive 3-Stage Closure Gape** | `1.29 mm` open → `1.28 mm` (Stitch 1/3) → `0.59 mm` (Stitch 2/3) → **`0.15 mm`** (Stitch 3/3) |
| **Stability / Zero-Shake Proof** | Final RMS velocity **`0.00006 mm/ms`** · Max orbit lip jitter **`0.00072 mm`** · Open-hold pixel sign-flip **`0.0020%`** |

---

## Build & Run

### Prerequisites
- NVIDIA GPU + CUDA Toolkit 12.x (`nvcc` with C++20 support)
- `ffmpeg` on `PATH` (for H.264 MP4 encoding)

### Option 1: Make (auto-detects local GPU architecture)
```bash
make
./denovi_blobby_cuda ./out/denovi_blobby_surgery.mp4 ./out/benchmark.json
```
To target a specific GPU architecture (e.g., RTX 4090 `sm_89`, RTX 5090 `sm_120`):
```bash
make CUDA_ARCH=sm_89
```

### Option 2: CMake
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/denovi_blobby_cuda ./out/denovi_blobby_surgery.mp4 ./out/benchmark.json
```

### Option 3: Docker (NVIDIA Container Toolkit)
```bash
docker build --build-arg CUDA_ARCH=sm_120 --build-arg CUDA_COMPUTE=compute_120 -t denovi-blobby-cuda .
docker run --rm --gpus all -v "$(pwd)/out:/app/out" denovi-blobby-cuda
```

---

## Repository Layout
```text
.
├── cuda/
│   ├── blobby_math.cuh        # f3 math, C^2 degree-6 metaball kernel, C^2 Perlin relief, SDF primitives
│   ├── blobby_solver.cuh      # Implicit Backward-Euler Kelvin-Voigt solver, Ch. 5 haptics, Ch. 6 6-sphere cutting
│   ├── blobby_raymarcher.cuh  # Direct GPU per-pixel implicit raymarcher, 2xAA, surgical tools & suture shading
│   └── main_denovi_demo.cu    # 4-phase 540-frame demo driver & dual haptic/pipeline benchmarking harness
├── docs/
│   ├── benchmark_rtx5090.json # Verified RTX 5090 (sm_120) benchmark JSON
│   └── media/                 # Rendered 1600x900 MP4 & phase keyframe stills
├── CMakeLists.txt
├── Dockerfile
├── Makefile
└── LICENSE
```

## License & Attribution
Code in this repository is released under the [MIT License](LICENSE).  
All foundational blobby soft-tissue modeling, local/global negative-metaball indentation, multi-body interaction, and recursive sphere-splitting cutting algorithms are credited to **Dr. Gianluca De Novi (2011)** ([DOI: 10.6092/unibo/amsdottorato/3702](https://doi.org/10.6092/unibo/amsdottorato/3702)).
