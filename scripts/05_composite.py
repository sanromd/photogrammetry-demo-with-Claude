"""Composite the point-cloud frames (in place of Nuke): bloom, tone map, teal and amber grade,
lifted blacks, vignette and film grain, then encode an H.264 MP4 with ffmpeg.

Run:  python 05_composite.py FRAMEDIR OUT.mp4 [--fps 24] [--bloom 0.7] [--grain 0.035] [--keep-png]
Reads FRAMEDIR/frame_####.exr (linear HDR from 04_render_pointcloud.py).
"""
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import argparse, glob, subprocess, shutil
import numpy as np
import cv2
import OpenEXR

def read_exr(fn):
    with OpenEXR.File(fn) as f:
        ch = f.channels()
        px = ch["RGBA"].pixels if "RGBA" in ch else ch["RGB"].pixels
    return px[..., :3].astype(np.float32)

ap = argparse.ArgumentParser()
ap.add_argument("framedir"); ap.add_argument("out")
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--exposure", type=float, default=0.9)
ap.add_argument("--bloom", type=float, default=0.7)
ap.add_argument("--grain", type=float, default=0.035)
ap.add_argument("--crf", type=int, default=18)
ap.add_argument("--keep-png", action="store_true")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.framedir, "frame_*.exr")))
pngdir = os.path.join(a.framedir, "graded"); os.makedirs(pngdir, exist_ok=True)
rng = np.random.default_rng(1)

def aces(x):                      # Narkowicz fit of the ACES filmic curve
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)

for i, fn in enumerate(files):
    img = read_exr(fn)                                                     # RGB, linear
    h, w = img.shape[:2]; s = h / 1280.0
    # bloom: bright pass, three blur radii
    lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    bright = img * np.clip((lum - 0.9) / 1.5, 0, 1)[..., None]
    bloom = sum(wt * cv2.GaussianBlur(bright, (0, 0), sg * s) for sg, wt in ((3, 0.5), (12, 0.35), (40, 0.25)))
    x = (img + a.bloom * bloom) * a.exposure
    y = np.clip(aces(x), 0, 1) ** (1 / 2.2)                              # display space from here on
    # grade: teal shadows, amber highlights, gently lifted blacks, a little contrast and saturation
    l = (y @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    shadows = np.clip(1 - l / 0.5, 0, 1) ** 2; highs = np.clip((l - 0.5) / 0.5, 0, 1)
    y = y + shadows * np.array([-0.010, 0.012, 0.018]) + highs * np.array([0.05, 0.015, -0.04])
    y = 0.5 + (y - 0.5) * 1.08
    y = 0.035 + y * (1 - 0.035)                                           # lifted blacks
    l = (y @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    y = l + (y - l) * 1.10
    # vignette
    yy, xx = np.mgrid[0:h, 0:w]; rr = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    y *= (1 - 0.30 * np.clip(rr - 0.35, 0, None) ** 1.6)[..., None]
    # grain (luma-weighted, slightly soft, new pattern every frame)
    g = rng.normal(0, 1, (h, w)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.6 * max(s, 0.5)) * 1.6
    y = y + a.grain * g[..., None] * (0.6 + 0.4 * (1 - y))
    out = (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(pngdir, f"g_{i:04d}.png"), out[..., ::-1])
print(f"graded {len(files)} frames")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(pngdir, "g_%04d.png"),
                "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], check=True)
print("wrote", a.out)
if not a.keep_png:
    shutil.rmtree(pngdir)
