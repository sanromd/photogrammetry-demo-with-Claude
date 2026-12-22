"""Low-memory fusion of OpenMVS depth maps into a coloured point cloud.

Run:  python fuse_depthmaps.py DENSEDIR OUT.npz [--fine-mm 2.0] [--coarse-mm 12.0] [--near-m 0.6]
          [--min-views 2] [--min-conf 0.0] [--crop-radius 6.0]
Reads DENSEDIR/depth####.dmap (written by DensifyPointCloud) and the images named in them.

Why: OpenMVS's own fusion ran out of memory (16 GB) on 568 depth maps of 1200 px x 800 px.
This script streams one map at a time and merges points into voxels:
  - fine voxels (default 2 mm) within --near-m of the mermaid's spine, coarse voxels (12 mm) elsewhere;
  - a voxel is kept only if at least --min-views depth maps put a point in it (multi-view agreement);
  - colour is the mean of the image colours that fell into the voxel.
"""
import argparse, glob, os, struct, time
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("densedir"); ap.add_argument("out")
ap.add_argument("--fine-mm", type=float, default=2.0); ap.add_argument("--coarse-mm", type=float, default=12.0)
ap.add_argument("--near-m", type=float, default=0.6, help="distance from the spine that gets fine voxels")
ap.add_argument("--min-views", type=int, default=2); ap.add_argument("--min-conf", type=float, default=0.0)
ap.add_argument("--crop-radius", type=float, default=6.0, help="horizontal distance from the subject, m")
ap.add_argument("--stride", type=int, default=1, help="use every n-th pixel")
a = ap.parse_args()

def read_dmap(fn):
    b = open(fn, "rb").read(); o = 0
    name, typ, _ = struct.unpack_from("<HBB", b, o); o += 4
    assert name == 0x5244, "not an OpenMVS depth map"
    iw, ih, dw, dh = struct.unpack_from("<4I", b, o); o += 16
    o += 8                                                       # depth min, max
    L, = struct.unpack_from("<H", b, o); o += 2; img = b[o:o + L].decode(); o += L
    n, = struct.unpack_from("<I", b, o); o += 4 + 4 * n          # neighbour view ids
    K = np.frombuffer(b, "<f8", 9, o).reshape(3, 3); o += 72
    R = np.frombuffer(b, "<f8", 9, o).reshape(3, 3); o += 72
    C = np.frombuffer(b, "<f8", 3, o); o += 24
    d = np.frombuffer(b, "<f4", dw * dh, o).reshape(dh, dw); o += 4 * dw * dh
    if typ & 2: o += 12 * dw * dh                                # normals
    conf = np.frombuffer(b, "<f4", dw * dh, o).reshape(dh, dw) if typ & 4 else np.ones_like(d)
    return img, (iw, ih), K, R, C, d, conf

# Spine of the mermaid, the same curve as in 01_build_scene.py (fine voxels near it)
s = np.linspace(0, 1, 400)
spine = np.c_[-1.35 + 2.25 * s, 0.06 * np.sin(2.2 * np.pi * s), 0.12 + 2.45 * s - 0.85 * s * s + 0.18 * np.sin(np.pi * s)]
from scipy.spatial import cKDTree
spine_kd = cKDTree(spine)
centre = np.array([-0.15, 0.0])

OFF = 1 << 19
def keys(P, v, flag):
    q = np.floor(P / v).astype(np.int64) + OFF
    return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2] | (np.int64(flag) << 61)

acc_k = np.empty(0, np.int64); acc_c = np.empty((0, 3)); acc_p = np.empty((0, 3)); acc_n = np.empty(0, np.int64)
pend = []
def merge(final=False):
    global acc_k, acc_c, acc_p, acc_n, pend
    if not pend: return
    k = np.concatenate([acc_k] + [x[0] for x in pend]); c = np.concatenate([acc_c] + [x[1] for x in pend])
    p = np.concatenate([acc_p] + [x[2] for x in pend]); nv = np.concatenate([acc_n] + [x[3] for x in pend])
    pend = []
    u, inv = np.unique(k, return_inverse=True)
    acc_n = np.bincount(inv, weights=nv).astype(np.int64)
    acc_c = np.stack([np.bincount(inv, weights=c[:, j]) for j in range(3)], 1)
    acc_p = np.stack([np.bincount(inv, weights=p[:, j]) for j in range(3)], 1)
    acc_k = u

files = sorted(f for f in glob.glob(os.path.join(a.densedir, "depth*.dmap")) if ".geo." not in f)   # skip partial files of an interrupted run
t0 = time.time(); total = 0
for i, fn in enumerate(files):
    img, (iw, ih), K, R, C, d, conf = read_dmap(fn)
    dh, dw = d.shape
    vv, uu = np.mgrid[0:dh:a.stride, 0:dw:a.stride]
    dd = d[vv, uu]; cc = conf[vv, uu]
    m = (dd > 0) & (cc >= a.min_conf)
    u_, v_, z = uu[m].astype(np.float64), vv[m].astype(np.float64), dd[m].astype(np.float64)
    sx, sy = iw / dw, ih / dh                                        # depth map may be smaller than the image
    x = ((u_ + 0.5) * sx - 0.5 - K[0, 2]) / K[0, 0] * z
    y = ((v_ + 0.5) * sy - 0.5 - K[1, 2]) / K[1, 1] * z
    P = (np.c_[x, y, z]) @ R + C                                     # camera -> world: R^T X_c + C
    keep = np.linalg.norm(P[:, :2] - centre, axis=1) < a.crop_radius
    P = P[keep]; u_, v_ = u_[keep], v_[keep]
    rgb = np.asarray(Image.open(os.path.join(a.densedir, img)).convert("RGB").resize((dw, dh)), np.float64)
    col = rgb[v_.astype(int), u_.astype(int)]
    near = spine_kd.query(P, distance_upper_bound=a.near_m)[0] < a.near_m
    kf = keys(P[near], a.fine_mm / 1000, 0); kc = keys(P[~near], a.coarse_mm / 1000, 1)
    k = np.concatenate([kf, kc]); col = np.concatenate([col[near], col[~near]]); P = np.concatenate([P[near], P[~near]])
    # one vote per depth map per voxel
    u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    pc = np.stack([np.bincount(inv, weights=col[:, j]) for j in range(3)], 1) / cnt[:, None]
    pp = np.stack([np.bincount(inv, weights=P[:, j]) for j in range(3)], 1) / cnt[:, None]
    pend.append((u, pc, pp, np.ones(len(u), np.int64))); total += len(P)
    if len(pend) >= 25 or i == len(files) - 1:
        merge()
        print(f"{i+1}/{len(files)} maps, {total/1e6:.0f} M pixels, {len(acc_k)/1e6:.2f} M voxels, {time.time()-t0:.0f} s", flush=True)

good = acc_n >= a.min_views
xyz = (acc_p[good] / acc_n[good, None]).astype(np.float32)
rgb = np.clip(acc_c[good] / acc_n[good, None], 0, 255).astype(np.uint8)
np.savez_compressed(a.out, xyz=xyz, rgb=rgb, err=np.zeros(len(xyz), np.float32), track=acc_n[good].astype(np.int32))
print(f"fused points: {len(xyz)} (voxels seen by >= {a.min_views} maps), fine near the mermaid: {((acc_k[good] >> 61) & 1 == 0).sum()}")
