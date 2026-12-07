# Problem 2 Architecture: Dimensional & Geometric Metrology

> Scope note: Per Section 0 and Section 11 of the plan, Problem 2 is an architectural design only (not implemented in `src/cad_inspect/`). It builds directly on the aligned CAD/real frame and per-part refined anchors produced by Problem 1.

## System Overview

Problem 2 takes:
1. **Inputs from Problem 1:** Aligned CAD render, warped per-part stencil mask (`warped_id_map`), local per-part offsets `refine_offset_px` (S3), and `AlignmentResult` confidence.
2. **Metrology Inputs:** A per-part engineering **tolerance table** (in mm for nominal width/diameter, positional offsets, angular orientation, and profile deviation) and a **scale reference** (planar fiducial, known reference part on the same plane, or camera calibration + depth).

The metrology engine executes four sequential stages:

```
Aligned CAD + Real + Tolerance Table (mm) + Scale Reference
   |
   v
[1] Evidence Extraction
   Narrow band between eroded & dilated warped CAD mask ->
   GrabCut / watershed / SAM (box + anchor point prompts) -> sub-pixel edge snap
   |
   +--> (Single-plane / uncalibrated 2D) -----> [2] 2D Planar Branch
   |                                            scale ref / 4-pt planar homography
   |                                            dx, dy, symmetry-aware dtheta,
   |                                            IoU, 95th-pct Hausdorff, width/diam
   |                                            1.5 px resolution floor gate
   |
   +--> (Multi-plane / arbitrary 3D) ---------> [3] 3D Arbitrary-Viewpoint Branch
                                                undistort -> MegaPose (RGB) /
                                                FoundationPose (RGB-D) -> silhouette/edge
                                                refine -> ID+depth buffer comparison
                                                dX, dY, dZ (mm), dR (deg), Z^2 budget
   |
   v
[4] Uncertainty-Budget Decision
   |d| + U <= tol  -> PASS
   |d| - U >  tol  -> FAIL
   otherwise       -> MARGINAL
```

---

## Stage 1: Evidence Extraction

- **Narrow-band contour localization:** For each `PRESENT` part (or `VISIBLE` part under inspection), construct a search band `B_k` between the eroded warped CAD mask (`erode(M_k, r_in)`) and dilated warped CAD mask (`dilate(M_k, r_out)`), shifted by Problem 1's local `refine_offset_px`.
- **Foreground segmentation inside `B_k`:**
  - Classical path: seeded GrabCut or marker-based Watershed using `erode(M_k, r_in)` as definite foreground and `dilate(M_k, r_out)^c` as definite background.
  - Foundation-model path: SAM prompted with the refined anchor bounding box + positive centroid point from `S1/S3` and negative background points outside `B_k`.
- **Sub-pixel edge snapping:** Fit sub-pixel edge positions along outward contour normals via 1D parabolic interpolation of smoothed gradient magnitude peaks (Steger / Canny-Deriche zero-crossings) so contour coordinates are continuous floating-point `(x, y)` points rather than integer pixel steps.

---

## Stage 2: 2D Planar Branch

Scale in pixels-per-mm is physically valid **only on a single plane** (or across coplanar features at constant working distance):

- **Scale calibration:**
  - Option A: a coplanar fiducial marker (e.g. AprilTag / checkerboard) of known physical size on the inspection plane.
  - Option B: a calibrated reference part of known nominal dimension on the same plane (e.g., outer plate width or nominal bolt head flat-to-flat), giving `px_per_mm`.
  - Option C: 4+ known coplanar CAD-to-world points defining a metric planar homography `H_metric` (`(u, v) -> (X_mm, Y_mm)`).
- **Geometric & dimensional metrics:**
  - **Positional offset `(dx, dy)`:** Centroid displacement between the extracted sub-pixel real contour and the aligned CAD part centroid (converted to mm via `px_per_mm` or `H_metric`).
  - **Orientation offset `dtheta` (symmetry-aware):** Estimated via contour PCA or `cv2.minAreaRect`, reduced modulo the part's rotational symmetry group:
    - **Hex nuts / hex bolt heads:** 6-fold rotational symmetry → reduce `dtheta` modulo **60 deg** (`[-30, +30]` deg).
    - **Circular washers / round pins:** `SO(2)` axisymmetric → `dtheta` is **not observable** (`dtheta = None`, status `NOT_OBSERVABLE`).
  - **Shape & profile agreement:**
    - **Mask IoU:** Intersection-over-Union between the extracted real mask and the refined CAD mask.
    - **95th-percentile Hausdorff distance (`HD95`):** Robust symmetric contour distance rejecting isolated edge glitches while bounding worst-case profile deviation.
    - **Feature size (`width` / `diameter`):** Measured caliper width / fitted circle diameter vs nominal dimension from the tolerance table.
- **Resolution floor (`~1.5 px`):**
  - If the engineering tolerance converted to pixels (`tol_px = tol_mm * px_per_mm`) is below **~1.5 px**, sub-pixel edge uncertainty dominates the measurement; the engine must refuse a hard `PASS`/`FAIL` and report **`NOT_VERIFIABLE_AT_RESOLUTION`**. Note that **1.5 px is a minimum-tolerance gate, not an upper bound on edge localization uncertainty** (real edge error `u_edge` can exceed 1.5 px under blur, specular highlights, or low contrast and must be propagated explicitly into `U`).

---

## Stage 3: 3D Arbitrary-Viewpoint Branch

When parts lie on different depth planes, protrude out-of-plane, or are imaged from an arbitrary 3D viewpoint:

- **Camera calibration & undistortion:** Estimate intrinsics `K` and lens distortion `D` (Zhang calibration) and undistort real frames before pose estimation.
- **6-DoF pose estimation & refinement:**
  - Estimate coarse 6-DoF CAD-to-camera pose `(R, t)` using **MegaPose** (monocular RGB) or **FoundationPose** (RGB-D when depth is available).
  - Refine `(R, t)` by minimizing CAD-rendered silhouette & crease-edge reprojection error against extracted sub-pixel real edges.
- **Buffer rendering & comparison:**
  - Render per-part **stencil ID** and **Z-depth** buffers from the CAD mesh at the refined camera pose `(R, t)`.
  - Compare real segmentation/depth against rendered buffers to output **`dX, dY, dZ` (mm)**, **`dR` (deg)**, **3D bounding-box deviation**, and **CAD-edge reprojection error (px)**.
- **Depth uncertainty & upstream mask-pipeline recommendation:**
  - Depth is the weak axis: **monocular depth error grows roughly linearly with distance over apparent object size** (`sigma_Z ~ (Z / apparent_size_px) * sigma_px`), whereas **stereo triangulation depth error grows with `Z^2`** (`sigma_Z ~ (Z^2 / (f * B)) * sigma_disp`).
  - **Upstream integration note:** Request the **camera intrinsics/extrinsics model and depth buffer** from the synthetic stencil-mask generator; pairing the stencil ID mask with its native depth buffer yields a direct 3D point `(X, Y, Z)` per mask pixel, eliminating 2D-to-3D scale ambiguity.

---

## Stage 4: Uncertainty-Budget Decision Rule

Every reported measurement `d` carries an explicit combined expanded uncertainty **`U`** (`U = k * sqrt(u_calib^2 + u_reg^2 + u_edge^2 + u_depth^2)`), combining:
- `u_calib`: scale / fiducial / camera-intrinsics uncertainty
- `u_reg`: residual registration / `AlignmentResult` uncertainty
- `u_edge`: sub-pixel contour localization uncertainty (empirically characterized; the 1.5 px floor is only a minimum-tolerance gate, not a bound on `u_edge`)
- `u_depth`: out-of-plane parallax, monocular `Z / size`, or stereo `Z^2` depth uncertainty (in 3D branch)

Decision rule against engineering tolerance `tol`:
- **`PASS`:** `|d| + U <= tol` (measurement plus uncertainty margin lies strictly within tolerance)
- **`FAIL`:** `|d| - U > tol` (measurement exceeds tolerance even after subtracting uncertainty)
- **`MARGINAL`:** otherwise (measurement lies within the `tol ± U` guard band; flagged for physical gauge check)

## Practical Deliverable Boundary

With uncalibrated phone photos and no depth sensor, **2D in-plane metrics** (Stage 2 with a coplanar reference part or fiducial, subject to the 1.5 px resolution floor) are the **defensible near-term deliverable**. Absolute millimeter accuracy in arbitrary 3D scenes is a **production roadmap item** requiring calibrated intrinsics, depth/RGB-D or multi-view geometry, and controlled lighting—not a claim of the current single-view pipeline.
