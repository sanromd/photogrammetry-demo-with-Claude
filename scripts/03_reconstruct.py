"""Structure-from-motion on the virtual stills with COLMAP (pycolmap), in place of Metashape.

Run:  python 03_reconstruct.py CAPDIR WORKDIR [--features 20000] [--neighbours 30] [--mapper incremental|global]
          [--dense none|openmvs|colmap] [--dense-level 1] [--dense-max-points 6000000]
Reads CAPDIR/images/*.jpg and CAPDIR/cameras_gt.json.
Writes WORKDIR/database.db, WORKDIR/sparse/0, WORKDIR/points.npz, WORKDIR/points.ply, WORKDIR/eval.json.

Intrinsics are fixed to the known 43 mm / 36 mm sensor values (PINHOLE, no distortion),
as a photographer would enter EXIF focal length. Poses are NOT given to the solver.
Ground-truth camera centres are used for two things only:
  1. Choosing which image pairs to match (like GPS-tagged "spatial matching"), to keep CPU time low.
  2. Evaluating the solved poses afterwards (similarity alignment, then position and angle errors).
--dense openmvs runs OpenMVS DensifyPointCloud (CPU or CUDA build; `DensifyPointCloud` and `InterfaceCOLMAP` on PATH).
--dense colmap runs COLMAP PatchMatch stereo and fusion (needs a CUDA build of `colmap` on PATH).
Dense output: WORKDIR/points_dense.npz, in the same metric frame as the sparse points.
"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np
import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("capdir"); ap.add_argument("workdir")
ap.add_argument("--features", type=int, default=20000)
ap.add_argument("--neighbours", type=int, default=30)
ap.add_argument("--dense", default="none", choices=["none", "openmvs", "colmap"])
ap.add_argument("--dense-level", type=int, default=1, help="OpenMVS --resolution-level: 0 full, 1 half, 2 quarter")
ap.add_argument("--dense-max-points", type=int, default=6000000, help="random subsample of the dense cloud for rendering")
ap.add_argument("--mapper", default="incremental", choices=["incremental", "global"])
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
img_dir = os.path.join(a.capdir, "images")
gt = json.load(open(os.path.join(a.capdir, "cameras_gt.json")))
names = [c["name"] for c in gt["cameras"] if os.path.exists(os.path.join(img_dir, c["name"]))]
gt_by = {c["name"]: c for c in gt["cameras"]}
db = os.path.join(a.workdir, "database.db")
T = {}

# 1. Features
t0 = time.time()
if not os.path.exists(db):
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "PINHOLE"
    ro.camera_params = f"{gt['fx_px']},{gt['fx_px']},{gt['cx']},{gt['cy']}"
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = a.features
    eo.sift.first_octave = -1            # upsample once: more, smaller features
    eo.sift.peak_threshold = 0.0045
    eo.max_image_size = 3200
    pycolmap.extract_features(db, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=ro, extraction_options=eo)
T["features_s"] = time.time() - t0

# 2. Pairs: k nearest camera centres with similar viewing direction (spatial matching)
C = np.array([gt_by[n]["center"] for n in names])
D = np.array([np.array(gt_by[n]["R_w2c"])[2] for n in names])   # optical axis in world
pairs = set()
for i in range(len(names)):
    d = np.linalg.norm(C - C[i], axis=1); cosang = D @ D[i]
    score = d + 3.0 * (1 - cosang)
    for j in np.argsort(score)[1:a.neighbours + 1]:
        pairs.add(tuple(sorted((names[i], names[j]))))
pair_file = os.path.join(a.workdir, "pairs.txt")
with open(pair_file, "w") as f:
    f.writelines(f"{p} {q}\n" for p, q in sorted(pairs))
print(f"{len(names)} images, {len(pairs)} pairs")

# 3. Matching and geometric verification
t0 = time.time()
mo = pycolmap.FeatureMatchingOptions(); mo.guided_matching = False
po = pycolmap.ImportedPairingOptions(); po.match_list_path = pair_file
pycolmap.match_image_pairs(db, matching_options=mo, pairing_options=po)
T["matching_s"] = time.time() - t0

# 4. Incremental SfM (intrinsics held fixed)
t0 = time.time()
sp = os.path.join(a.workdir, "sparse"); shutil.rmtree(sp, ignore_errors=True); os.makedirs(sp)
opt = pycolmap.IncrementalPipelineOptions()
opt.ba_refine_focal_length = False; opt.ba_refine_principal_point = False; opt.ba_refine_extra_params = False
opt.triangulation.min_angle = 1.0
if a.mapper == "global":                       # GLOMAP-style global SfM, much faster for thousands of images
    recs = pycolmap.global_mapping(db, img_dir, sp)
else:
    recs = pycolmap.incremental_mapping(db, img_dir, sp, options=opt)
T["mapping_s"] = time.time() - t0
rec = max(recs.values(), key=lambda r: r.num_reg_images())
print(rec.summary())

# 5. Evaluate against ground truth: Sim(3) from solved to true camera centres
reg = [im for im in rec.images.values() if im.has_pose]
rn = [im.name for im in reg]
sim = pycolmap.align_reconstruction_to_locations(rec, rn, np.array([gt_by[n]["center"] for n in rn]),
                                                 min_common_images=3, ransac_options=pycolmap.RANSACOptions(max_error=0.05))
rec.transform(sim)                               # now in Blender world metres
pos_err, ang_err = [], []
for im in reg:
    g = gt_by[im.name]
    cw = im.cam_from_world()
    pos_err.append(np.linalg.norm(np.array(im.projection_center()) - np.array(g["center"])))
    Rest = cw.rotation.matrix(); Rgt = np.array(g["R_w2c"])
    dR = Rest @ Rgt.T                                   # angle from the skew part: precise near 0
    ang_err.append(np.degrees(np.arctan2(np.linalg.norm([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2, (np.trace(dR) - 1) / 2)))
pos_err, ang_err = np.array(pos_err), np.array(ang_err)

pts = np.array([p.xyz for p in rec.points3D.values()])
rgb = np.array([p.color for p in rec.points3D.values()], dtype=np.uint8)
err = np.array([p.error for p in rec.points3D.values()])
trk = np.array([p.track.length() for p in rec.points3D.values()])
np.savez_compressed(os.path.join(a.workdir, "points.npz"), xyz=pts.astype(np.float32), rgb=rgb, err=err.astype(np.float32), track=trk.astype(np.int32))
with open(os.path.join(a.workdir, "points.ply"), "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for p, c in zip(pts, rgb):
        f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
ev = dict(images_total=len(names), images_registered=len(reg), pairs=len(pairs), points=int(len(pts)),
          mean_track_length=float(trk.mean()), mean_reproj_error_px=float(err.mean()),
          sim3_scale=float(sim.scale),
          cam_pos_err_m=dict(median=float(np.median(pos_err)), p95=float(np.percentile(pos_err, 95)), max=float(pos_err.max())),
          cam_rot_err_deg=dict(median=float(np.median(ang_err)), p95=float(np.percentile(ang_err, 95)), max=float(ang_err.max())),
          timing_s=T)
json.dump(ev, open(os.path.join(a.workdir, "eval.json"), "w"), indent=1)
print(json.dumps(ev, indent=1))

def ply_to_npz(fn, out, max_points):
    with open(fn, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"): n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append((line.split()[2], {"float": "<f4", "uchar": "u1", "double": "<f8"}[line.split()[1]]))
            elif line == "end_header": break
        v = np.frombuffer(f.read(np.dtype(props).itemsize * n), dtype=np.dtype(props), count=n)
    if n > max_points:
        v = v[np.random.default_rng(0).choice(n, max_points, replace=False)]
    xyz = np.c_[v["x"], v["y"], v["z"]].astype(np.float32)
    rgb = np.c_[v["red"], v["green"], v["blue"]].astype(np.uint8)
    np.savez_compressed(out, xyz=xyz, rgb=rgb, err=np.zeros(len(v), np.float32), track=np.full(len(v), 99, np.int32))
    print(f"dense points: {n} (kept {len(v)})")
    return n

if a.dense != "none":
    dd = os.path.join(a.workdir, "dense"); rec_dir = os.path.join(a.workdir, "sparse_aligned")
    os.makedirs(rec_dir, exist_ok=True); rec.write(rec_dir)
    t0 = time.time()
    pycolmap.undistort_images(dd, rec_dir, img_dir)                       # PINHOLE: a plain copy, plus the stereo layout
    if a.dense == "openmvs":
        run = lambda *c: subprocess.run(list(c), check=True, cwd=dd)
        run("InterfaceCOLMAP", "-i", ".", "-o", "scene.mvs", "--image-folder", "images", "-w", dd)
        # Depth maps only (--fusion-mode 1). OpenMVS's own fusion ran out of 16 GB of memory on 568 maps,
        # so fuse_depthmaps.py fuses them with a streaming voxel grid instead.
        run("DensifyPointCloud", "scene.mvs", "--resolution-level", str(a.dense_level), "--fusion-mode", "1", "-w", dd)
        t1 = time.time()
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuse_depthmaps.py"),
                        dd, os.path.join(a.workdir, "points_dense.npz")], check=True)
        nd = int(len(np.load(os.path.join(a.workdir, "points_dense.npz"))["xyz"]))
    else:
        run = lambda *c: subprocess.run(["colmap", *c], check=True)
        run("patch_match_stereo", "--workspace_path", dd, "--PatchMatchStereo.geom_consistency", "true")
        fused = os.path.join(dd, "fused.ply")
        run("stereo_fusion", "--workspace_path", dd, "--output_path", fused)
    if a.dense == "colmap":
        nd = ply_to_npz(fused, os.path.join(a.workdir, "points_dense.npz"), a.dense_max_points)
    ev["dense"] = dict(method=a.dense, level=a.dense_level, points=int(nd), seconds=time.time() - t0)
    json.dump(ev, open(os.path.join(a.workdir, "eval.json"), "w"), indent=1)
