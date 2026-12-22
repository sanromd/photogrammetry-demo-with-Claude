#!/usr/bin/env bash
# Run the whole demo: scene -> stills -> reconstruction -> point-cloud render -> composite.
# Usage: ./run_all.sh [--gpu] [--from N] [--to N] [--config FILE]
#   --gpu     render with Cycles on the GPU (OptiX or CUDA).
#   --from/--to  run only stages N..M (1 = scene, 2 = stills, 3 = reconstruct, 4 = render, 5 = composite).
# Stages skip outputs that already exist, so you can stop and restart.
set -euo pipefail
cd "$(dirname "$0")"
CFG=config.toml; GPU=""; FROM=1; TO=5
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="--gpu"; shift ;;
    --from) FROM="$2"; shift 2 ;;
    --to) TO="$2"; shift 2 ;;
    --config) CFG="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
c() { python scripts/cfg.py "$CFG" "$1"; }
W=$(c paths.work); mkdir -p "$W"
run() { [[ $1 -ge $FROM && $1 -le $TO ]]; }

if run 1; then
  echo "== 1 scene"; python scripts/01_build_scene.py "$W/scene.blend"
fi
if run 2; then
  echo "== 2 stills"
  python scripts/02_capture.py "$W/scene.blend" "$W/capture" $GPU \
    --focal-mm "$(c capture.focal_mm)" --sensor-mm "$(c capture.sensor_mm)" \
    --width "$(c capture.width_px)" --samples "$(c capture.samples)" --rings "$(c capture.rings)" --close "$(c capture.close)" --bounces "$(c capture.bounces)"
fi
if run 3; then
  echo "== 3 reconstruct"
  python scripts/03_reconstruct.py "$W/capture" "$W/colmap" \
    --features "$(c reconstruct.max_features)" --neighbours "$(c reconstruct.neighbours)" --mapper "$(c reconstruct.mapper)" \
    --dense "$(c reconstruct.dense)" --dense-level "$(c reconstruct.dense_level)" --dense-max-points "$(c reconstruct.dense_max_points)"
fi
PTS="$W/colmap/points.npz"; [[ -f "$W/colmap/points_dense.npz" ]] && PTS="$W/colmap/points_dense.npz"
if run 4; then
  echo "== 4 render point cloud ($PTS)"
  python scripts/04_render_pointcloud.py "$PTS" "$W/frames" $GPU \
    --width "$(c render.width_px)" --height "$(c render.height_px)" --fps "$(c render.fps)" \
    --seconds "$(c render.seconds)" --samples "$(c render.samples)" --lens "$(c render.lens_mm)" \
    --fstop "$(c render.fstop)" --glow-fraction "$(c render.glow_fraction)" --crop-radius "$(c render.crop_radius_m)" \
    --min-track "$(c render.min_views)" --max-points "$(c render.max_points)"
fi
if run 5; then
  echo "== 5 composite"
  python scripts/05_composite.py "$W/frames" "$W/mermaid_pointcloud.mp4" --fps "$(c render.fps)" \
    --exposure "$(c composite.exposure)" --bloom "$(c composite.bloom)" --grain "$(c composite.grain)" --crf "$(c composite.crf)"
fi
echo "done: $W/mermaid_pointcloud.mp4"
