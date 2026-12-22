"""Virtual photogrammetry capture: a few hundred stills of the frozen scene with a 43 mm lens.

Run:  python 02_capture.py SCENE.blend OUTDIR [--width 1600] [--samples 32] [--start 0] [--end -1] [--gpu]
Writes OUTDIR/images/img_####.jpg and OUTDIR/cameras_gt.json (ground-truth poses).

Camera: 43 mm focal length on a 36 mm x 24 mm full-frame sensor (assumed), 3:2 images.
Rig: rings on a hemisphere around the subject, full 360 degrees, with small random
jitter in radius, height and aim, as a handheld photographer would produce.
"""
import sys, json, math, random, argparse, os
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("outdir")
ap.add_argument("--width", type=int, default=1200)
ap.add_argument("--samples", type=int, default=12)
ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--focal-mm", type=float, default=43.0); ap.add_argument("--sensor-mm", type=float, default=36.0)
ap.add_argument("--rings", default="", help='JSON list of [elevation_deg, radius_m, count] around the subject centre')
ap.add_argument("--close", default="", help='JSON list of [x, y, z, elevation_deg, radius_m, count]: close rings around points on the mermaid')
ap.add_argument("--bounces", type=int, default=3)
ap.add_argument("--dry", action="store_true", help="write poses only")
a = ap.parse_args(argv)

bpy.ops.wm.open_mainfile(filepath=a.scene)
scn = bpy.context.scene
C = bpy.data.objects["SubjectCentre"].location.copy()

FOCAL_MM, SENSOR_MM = a.focal_mm, a.sensor_mm
W = a.width; H = int(round(W * 2 / 3))

# Rings: (elevation deg, radius m, count)
rings = [(3, 4.8, 70), (14, 5.0, 70), (27, 5.2, 64), (42, 5.4, 50), (60, 5.6, 28), (80, 5.8, 8)]
if a.rings:
    rings = [tuple(x) for x in json.loads(a.rings)]
rng = random.Random(11)
groups = [(C, el, R, n) for el, R, n in rings]
if a.close:
    groups += [(Vector(x[:3]), x[3], x[4], int(x[5])) for x in json.loads(a.close)]
poses = []
k = 0
for gi, (ctr, el, R, n) in enumerate(groups):
    phase = rng.uniform(0, 2 * math.pi)
    order = range(n) if gi % 2 == 0 else range(n - 1, -1, -1)   # serpentine, as walked
    jit = 0.05 * R                                                  # aim jitter scales with distance
    for i in order:
        az = phase + 2 * math.pi * i / n + rng.gauss(0, 0.01)
        e = math.radians(el + rng.gauss(0, 1.5)); r = R * (1 + rng.gauss(0, 0.04))
        pos = ctr + Vector((r * math.cos(e) * math.cos(az), r * math.cos(e) * math.sin(az), r * math.sin(e)))
        pos.z = max(pos.z, 0.35)                                   # camera above the frozen sea
        aim = ctr + Vector((rng.gauss(0, jit), rng.gauss(0, jit), rng.gauss(0, jit * 0.8)))
        roll = rng.gauss(0, math.radians(2.0))
        poses.append(dict(name=f"img_{k:04d}.jpg", pos=list(pos), aim=list(aim), roll=roll)); k += 1

cam_data = bpy.data.cameras.new("Cam43")
cam_data.lens = FOCAL_MM; cam_data.sensor_fit = "HORIZONTAL"; cam_data.sensor_width = SENSOR_MM
cam_data.clip_start = 0.05; cam_data.clip_end = 500
cam = bpy.data.objects.new("Cam43", cam_data); scn.collection.objects.link(cam); scn.camera = cam

r = scn.render
r.engine = "CYCLES"; r.resolution_x = W; r.resolution_y = H; r.resolution_percentage = 100
r.image_settings.file_format = "JPEG"; r.image_settings.quality = 94
scn.cycles.samples = a.samples; scn.cycles.use_denoising = True
scn.cycles.max_bounces = a.bounces
scn.view_settings.view_transform = "AgX"; scn.view_settings.exposure = -0.3   # fixed exposure
if a.gpu:
    p = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            p.compute_device_type = t; p.get_devices(); break
        except TypeError:
            pass
    for d in p.devices: d.use = True
    scn.cycles.device = "GPU"

os.makedirs(os.path.join(a.outdir, "images"), exist_ok=True)
gt = []
end = len(poses) if a.end < 0 else a.end
for p in poses:
    pos, aim = Vector(p["pos"]), Vector(p["aim"])
    q = (aim - pos).to_track_quat("-Z", "Y")
    from mathutils import Quaternion
    q = q @ Quaternion((0, 0, 1), p["roll"])
    cam.location = pos; cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = q
    bpy.context.view_layer.update()
    M = cam.matrix_world.copy()
    # COLMAP convention: x_cam = R_w2c X + t, camera looks along +z, y down.
    R_c2w = M.to_3x3() @ __import__("mathutils").Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    R_w2c = R_c2w.transposed(); t = -(R_w2c @ M.translation)
    gt.append(dict(name=p["name"], center=list(M.translation), R_w2c=[list(row) for row in R_w2c], t=list(t)))
gt_meta = dict(width=W, height=H, focal_mm=FOCAL_MM, sensor_mm=SENSOR_MM,
               fx_px=FOCAL_MM / SENSOR_MM * W, cx=W / 2, cy=H / 2, cameras=gt)
with open(os.path.join(a.outdir, "cameras_gt.json"), "w") as f:
    json.dump(gt_meta, f, indent=1)
print(f"{len(poses)} poses; fx = {gt_meta['fx_px']:.1f} px; HFOV = {2*math.degrees(math.atan(SENSOR_MM/2/FOCAL_MM)):.1f} deg")
if a.dry:
    sys.exit(0)

import time
for p, g in list(zip(poses, gt))[a.start:end]:
    out = os.path.join(a.outdir, "images", p["name"])
    if os.path.exists(out):
        continue
    pos, aim = Vector(p["pos"]), Vector(p["aim"])
    from mathutils import Quaternion
    cam.location = pos; cam.rotation_quaternion = (aim - pos).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), p["roll"])
    r.filepath = out; t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"{p['name']} {time.time()-t0:.1f} s", flush=True)
