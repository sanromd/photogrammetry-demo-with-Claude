# NOTES

## Handoff

Goal: Simulate frozen-moment photogrammetry with a synthetic Blender mermaid. Use thousands of stills and millions of points, with the mermaid in great detail. Make the demo run on a Fedora 45 PC with an RTX 4090.

Status: The demo profile (573 stills, dense OpenMVS) ran on CPU in the build container. The full profile (2617 stills) is configured but not run.

Completed work, with evidence:
- v1: 290 stills, simple mermaid, 82,236 sparse points, 12 s video. Evidence: `results/v1_290_stills/`.
- v2 scene: shaped head and face, ears, eyes, hands with fingers, scale relief by Voronoi displacement, 240 hair strands. Evidence: `results/v2_573_stills/stills_sheet.jpg`.
- v2 capture: 573 stills, 190 on wide rings (5.0 m to 5.8 m), 383 on close rings (1.5 m to 2.4 m), including rings below her chest and face. Evidence: `results/v2_573_stills/cameras_gt.json`.
- v2 SfM: 568 of 573 registered, 102,639 sparse points, camera position error median 0.45 mm. Evidence: `results/v2_573_stills/eval.json`.
- v2 dense: 563 OpenMVS depth maps at 1200 px x 800 px; fused with `scripts/fuse_depthmaps.py` into 13.8 million points (2.9 million seen by 10 or more maps). Evidence: `results/v2_573_stills/eval.json`, `points_dense_500k.ply`.
- v2 video: 288 frames, 720 px x 1280 px, 2.3 million squares per frame. Evidence: `results/v2_573_stills/mermaid_pointcloud_v2.mp4`.

Failed approaches:
- Guided matching with 20,000 features: block 1 of 4 took more than 9 min on 4 CPU cores. Stopped. Unguided matching registered all stills.
- OpenCV EXR reading: `cv2.imread` returned None for Cycles half-float EXR. Use the `OpenEXR` package.
- Blender ocean modifier: the generated grid was offset and did not cover the view. Replaced with a polar mesh with summed waves.
- Download from download.blender.org and api.anaconda.org: blocked by the container proxy. bpy comes from PyPI; OpenMVS and COLMAP command-line tools come from conda.anaconda.org.
- COLMAP PatchMatch in pycolmap: needs CUDA. OpenMVS CPU build is the dense path in the container.
- OpenMVS built-in fusion (dense-fuse filter): killed by the out-of-memory killer at 72 % with 16 GB RAM. Use `--fusion-mode 1` (depth maps only) and `scripts/fuse_depthmaps.py`.
- Dense cloud with 2 or more agreeing maps: blue-white shells at silhouettes (sky and sea colour bleeding into edges). Render only points seen by 10 or more maps (`render.min_views`).
- First v2 video: the scatter and regroup transitions with 2.3 million points filled 40 % of the video with noise. Transitions are now shorter and most points shrink instead of flying.

Open issues:
- The GPU path (`--gpu`), the CUDA environment file, and the full profile are not tested. The container had no GPU.
- `--mapper global` is not tested.
- Times for the full profile are estimates with low confidence.
- No licence file. The owner decides the licence.

Assumptions:
- Full-frame sensor, 36 mm x 24 mm, for the 43 mm lens.
- Water and spray are diffuse ("frozen foam"), because real water does not reconstruct.
- Ground-truth camera centres select the match pairs. On real photos, use exhaustive or vocabulary-tree matching.

Next steps:
1. Run `./run_all.sh --gpu --config config_full.toml` on the RTX 4090. Record the stage times in this file.
2. If OpenMVS CUDA fails, set `reconstruct.dense = "colmap"` and try COLMAP PatchMatch.
3. Tune the fly-through keys in `scripts/04_render_pointcloud.py` for the denser cloud.

## Journal

- 2026-12-21: v1 built and run on CPU (4 cores): capture about 80 min, SfM about 8 min, render about 25 min.
- 2026-12-22: `run_all.sh` ran all 5 stages with a tiny config (52 stills at 480 px, OpenMVS dense, fusion): 736,750 fused points, video written.
- 2026-12-21: User asked for thousands of stills, millions of points, and a detailed mermaid. Added v2 model, close camera rings, OpenMVS dense stage, and the full profile. v2 capture about 2 h 10 min, SfM 18 min, depth maps 2 h 29 min plus 2 x 39 min consistency, fusion 7 min, render 80 min.
