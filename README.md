# Photogrammetry demo with Claude

A simulation of the "frozen moment photogrammetry" look: a dense point cloud of a scene frozen in time, drawn as small camera-facing squares, with a virtual camera flying through it. Here the "real world" is a procedural Blender scene of a mermaid frozen mid-leap. A virtual 43 mm camera takes hundreds to thousands of stills of it, COLMAP and OpenMVS reconstruct a point cloud from those stills, and Blender renders the cloud as a portrait video.

The reference workflow (a creator's description of an Instagram reel) is: take a few hundred photos of a scene while the talent stands completely still, align them in Agisoft Metashape, then build the shot in Unity and finish it in Nuke. This repository replaces each tool with an open one.

| Stage | Script | Reference tool | Tool here |
| --- | --- | --- | --- |
| 1 Scene | `scripts/01_build_scene.py` | the real world | Blender 5.3.1 (bpy), procedural only |
| 2 Capture | `scripts/02_capture.py` | camera, a few hundred photos | Cycles, 43 mm lens on a 36 mm x 24 mm sensor |
| 3 Reconstruct | `scripts/03_reconstruct.py` | Metashape | COLMAP 4.2.1 (pycolmap) for SfM (structure from motion: camera poses and sparse points), OpenMVS 2.4.0 for dense depth maps, `scripts/fuse_depthmaps.py` for fusion |
| 4 Render | `scripts/04_render_pointcloud.py` | Unity | Blender Cycles: squares, glow points, lens depth of field |
| 5 Composite | `scripts/05_composite.py` | Nuke | Python: bloom, ACES tone curve, teal and amber grade, grain |

## Two profiles

| Profile | File | Stills | Still size | Dense depth maps | Video | Where it ran |
| --- | --- | --- | --- | --- | --- | --- |
| Demo | `config.toml` | 573 (383 close to the mermaid) | 1200 px x 800 px | 600 px x 400 px | 720 px x 1280 px | build container, 4 CPU cores, no GPU |
| Full | `config_full.toml` | 2617 (1915 close to the mermaid) | 2400 px x 1600 px | 1200 px x 800 px | 1080 px x 1920 px | not run; target is an RTX 4090 |

## Results from the build container

All numbers below are measured in the build container (4 CPU cores, 16 GB RAM, no GPU) on 2026-12-21. See `results/`.

Demo profile (`results/v2_573_stills/`):

| Step | Result | Time on 4 CPU cores |
| --- | --- | --- |
| Capture | 573 stills at 1200 px x 800 px, 8 Cycles samples | about 2 h 10 min (11 s to 15 s per still) |
| SfM | 568 of 573 registered, 102,639 sparse points, mean reprojection error 0.50 px | 18 min |
| Camera poses against ground truth | position error median 0.45 mm, 95th percentile 1.9 mm; rotation error median 0.007 degrees, 95th percentile 0.067 degrees | |
| Dense depth maps (OpenMVS) | 563 depth maps at 1200 px x 800 px | 2 h 29 min, then 2 x 39 min geometric consistency |
| Fusion (`scripts/fuse_depthmaps.py`) | 13.8 million points seen by 2 or more depth maps; 6.8 million by 4 or more; 2.9 million by 10 or more | 7 min |
| Video | 288 frames at 720 px x 1280 px, 32 samples, 2.3 million squares per frame (points seen by 10 or more depth maps) | 80 min (about 16 s per frame) |

The fusion uses 2 mm voxels within 0.6 m of the mermaid's spine and 12 mm voxels elsewhere. OpenMVS's own fusion was stopped by the out-of-memory killer at 72 % (16 GB RAM), so the demo exports depth maps only and fuses them with a streaming voxel grid.

An end-to-end test of `run_all.sh` with a tiny config (52 stills at 480 px) ran all five stages, including OpenMVS and the fusion script, on 2026-12-22.

The first run (`results/v1_290_stills/`) used a simpler mermaid model and 290 stills on rings 4.8 m to 5.8 m from the subject. It gave 82,236 sparse points and no dense cloud.

## What the simulation shows

- Real water does not reconstruct: it moves, it reflects, and it is transparent, so features do not match between photos. The scene therefore uses a rough, diffuse "frozen foam" material for the sea and the spray. This is the virtual equivalent of a scene that stands completely still.
- The mermaid faces the water at the top of her leap. Cameras on rings above her see only her back. The capture therefore has rings 30 degrees and 50 degrees below her chest and face.
- Gaps in the cloud are surfaces that no still saw, or saw without texture.
- Ground-truth camera centres are used twice: to select which image pairs to match (like GPS-based spatial matching, to save time), and to measure the pose error. The solver never receives the poses. On real photos, use exhaustive or vocabulary-tree matching.
- Sparse point count is set by image content and resolution, not by the feature limit: 12,000 and 20,000 SIFT features per still gave 81,904 and 82,236 points on the same 290 stills.

## Requirements

- Linux on x86_64. Tested in an Ubuntu-based container. Target: Fedora 45 with an NVIDIA RTX 4090.
- micromamba.
- Free disk space: about 5 GB for the demo profile, about 60 GB for the full profile (estimate).
- For the GPU path: an NVIDIA driver that supports OptiX and CUDA 12 or 13.

## Install

1. Clone the repository.
   ```bash
   git clone https://github.com/sanromd/photogrammetry-demo-with-claude
   cd photogrammetry-demo-with-claude
   ```
2. Create the main environment (Blender as a Python module, pycolmap, and tools).
   ```bash
   micromamba create -f environment.yml
   ```
3. Create the dense reconstruction environment (OpenMVS and COLMAP command-line tools).
   ```bash
   micromamba create -f environment-mvs-cuda.yml
   ```
   Use `environment-mvs-cpu.yml` instead on a machine without an NVIDIA GPU. The CPU file was tested in the build container. The CUDA file was not tested.
4. Activate the main environment, and put the dense tools on the path.
   ```bash
   micromamba activate photogrammetry-demo
   export PATH="$PATH:$MAMBA_ROOT_PREFIX/envs/mvs/bin"
   DensifyPointCloud --help | head -3
   ```

## Run

1. Run the full profile on the GPU.
   ```bash
   ./run_all.sh --gpu --config config_full.toml
   ```
2. Run the demo profile on the CPU.
   ```bash
   ./run_all.sh --config config.toml
   ```
3. Run only some stages, for example render and composite again after you change the look.
   ```bash
   ./run_all.sh --gpu --config config_full.toml --from 4 --to 5
   ```
4. Find the video at `work/mermaid_pointcloud.mp4` (or at the `paths.work` folder in the config).

Each stage skips outputs that already exist. To run a stage again, delete its output folder in `work/` first. `--gpu` sets Cycles to OptiX (or CUDA). OpenMVS uses CUDA when the CUDA build is on the path. SIFT features and matching run on the CPU, because the PyPI pycolmap wheel is CPU-only.

| Path in `work/` | Made by stage | Contents |
| --- | --- | --- |
| `scene.blend` | 1 | the procedural scene |
| `capture/` | 2 | `images/img_####.jpg` and `cameras_gt.json` (ground-truth poses) |
| `colmap/` | 3 | `database.db`, `sparse/0`, `points.npz`, `points.ply`, `dense/`, `points_dense.npz`, `eval.json` |
| `frames/` | 4 | `frame_####.exr`, linear HDR |
| `mermaid_pointcloud.mp4` | 5 | the final video |

## Time estimates for the full profile on an RTX 4090

These are inferred, not measured. Confidence: low. The main unknowns are Cycles OptiX speed for this scene and OpenMVS CUDA speed per depth map.

| Stage | Estimate | Basis |
| --- | --- | --- |
| 2 Capture, 2617 stills | 1 h to 2 h | 1 s to 3 s per still on OptiX, against 12 s to 15 s per 1200 px still on 4 CPU cores |
| 3 SfM | 1 h to 2 h | features and matching on the CPU; global mapper |
| 3 Dense | 1 h to 3 h | 1 s to 4 s per 1200 px depth map with CUDA |
| 4 Render, 288 frames | 15 min to 45 min | up to 20 million squares per frame |

## Configuration

All parameters are in the config file. The most important ones:

| Key | Demo | Meaning |
| --- | --- | --- |
| `capture.focal_mm` | 43.0 | focal length of the virtual camera |
| `capture.sensor_mm` | 36.0 | sensor width (full frame assumed) |
| `capture.width_px` | 1200 | still width; height is 2/3 of the width |
| `capture.rings` | 5 rings, 190 stills | wide rings: elevation (degrees), radius (m), number of stills |
| `capture.close` | 18 rings, 383 stills | close rings: centre x, y, z (m), elevation (degrees), radius (m), number of stills |
| `reconstruct.mapper` | incremental | `global` is faster for thousands of stills |
| `reconstruct.dense` | openmvs | `none`, `openmvs`, or `colmap` (CUDA only) |
| `reconstruct.dense_level` | 1 | OpenMVS depth-map scale: 0 full, 1 half, 2 quarter |
| `render.fstop` | 1.8 | aperture of the fly-through camera; smaller means more blur |
| `render.glow_fraction` | 0.004 | fraction of points drawn as glowing squares |
| `composite.grain` | 0.035 | film grain strength |

## Notes

- The scene is fully procedural. It uses no third-party models, textures, or images.
- No licence file is included yet.
- Assumptions, findings, and open issues are in `NOTES.md`.
