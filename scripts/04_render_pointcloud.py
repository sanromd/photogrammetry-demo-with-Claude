"""Render the reconstructed point cloud as camera-facing squares, with a fly-through and
scatter/regroup transitions, in Blender Cycles (in place of Unity).

Run:  python 04_render_pointcloud.py POINTS.npz OUTDIR [--width 720 --height 1280 --fps 24 --seconds 12]
          [--samples 32] [--fstop 1.8] [--frames a:b] [--gpu] [--preview]
Writes OUTDIR/frame_####.exr (linear HDR, RGBA half) for 05_composite.py.

Look (inferred from the reference reel): each point is a small square that faces the camera,
about 1 % of points are larger and emissive so bloom turns them into glowing squares,
real lens depth of field gives square bokeh, the background is a dark void.
"""
import sys, argparse, math, os, time
import numpy as np
import bpy
from mathutils import Vector, Matrix
from scipy.spatial import cKDTree

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument("points"); ap.add_argument("outdir")
ap.add_argument("--width", type=int, default=720); ap.add_argument("--height", type=int, default=1280)
ap.add_argument("--fps", type=int, default=24); ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--samples", type=int, default=32); ap.add_argument("--fstop", type=float, default=1.8)
ap.add_argument("--lens", type=float, default=28.0)
ap.add_argument("--frames", default=""); ap.add_argument("--gpu", action="store_true")
ap.add_argument("--glow-fraction", type=float, default=0.004)
ap.add_argument("--crop-radius", type=float, default=4.5, help="keep points within this horizontal distance of the subject, m")
ap.add_argument("--max-err", type=float, default=1.5, help="max reprojection error, px")
ap.add_argument("--min-track", type=int, default=3)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--max-points", type=int, default=0, help="random subsample after filtering (0 = keep all)")
a = ap.parse_args(argv)
rng = np.random.default_rng(a.seed)
os.makedirs(a.outdir, exist_ok=True)

# ---------------------------------------------------------------- points
d = np.load(a.points)
xyz, rgb = d["xyz"].astype(np.float64), d["rgb"].astype(np.float64) / 255.0
rad = np.linalg.norm(xyz[:, :2] - [-0.15, 0], axis=1) / a.crop_radius
edge = np.clip((1 - rad) / 0.35, 0, 1)                      # ragged edge: thin out the outer 35 %
keep = (d["err"] <= a.max_err) & (d["track"] >= a.min_track) & (xyz[:, 2] > -0.6) & (rng.random(len(xyz)) < edge ** 1.5)
xyz, rgb = xyz[keep], rgb[keep]
if a.max_points and len(xyz) > a.max_points:
    sel = rng.choice(len(xyz), a.max_points, replace=False); xyz, rgb = xyz[sel], rgb[sel]
N = len(xyz)
if N < 10:
    raise SystemExit(f"only {N} points after filtering: lower --min-track, raise --crop-radius, or check stage 3")
kd = cKDTree(xyz); dk, _ = kd.query(xyz, k=5)
size = np.clip(0.9 * dk[:, 4], 0.0035, 0.03) * rng.uniform(0.75, 1.25, N)    # square edge, metres
glow = rng.random(N) < a.glow_fraction
size[glow] *= 2.2
emit = np.where(glow, rng.uniform(3, 9, N), 1.0)
col = rgb ** 2.2                                                                # sRGB -> linear
col[glow] = 0.5 * col[glow] + 0.5 * np.array([1.0, 0.85, 0.6])                  # warm glints
print(f"{N} points kept of {len(keep)}; {glow.sum()} glowing; median size {1000*np.median(size):.1f} mm")

# scatter field: per-point direction and delay (wave from the top down)
sdir = rng.normal(size=(N, 3)); sdir /= np.linalg.norm(sdir, axis=1, keepdims=True)
sdir[:, 2] = np.abs(sdir[:, 2]) * 0.6 + 0.2
sdist = rng.uniform(0.6, 3.5, N)
hnorm = (xyz[:, 2] - xyz[:, 2].min()) / np.ptp(xyz[:, 2])
delay = 0.55 * (1 - hnorm) + 0.25 * rng.random(N)
flyer = rng.random(N) < min(1.0, 150000 / N)                 # at most about 150,000 points fly in transitions

def smooth(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

# ---------------------------------------------------------------- camera path (Catmull-Rom)
C = np.array([-0.15, 0.0, 0.95])
keys = [  # (time fraction, camera position, look-at and focus target), metres. She faces the water (-z).
    (0.00, (5.5, -4.5, 2.8), (-0.15, 0.0, 0.95)),     # wide, points regroup
    (0.12, (2.6, -3.2, 1.5), (-0.10, 0.0, 1.00)),     # whole figure
    (0.24, (-0.4, -1.5, 0.55), (-1.00, 0.0, 0.40)),   # low, at the splash and fluke
    (0.36, (-1.0, -1.0, 1.15), (-0.55, 0.0, 0.85)),   # along the tail scales
    (0.48, (0.1, -1.0, 1.25), (0.30, 0.0, 1.50)),     # chest, from below
    (0.60, (1.25, -0.55, 1.05), (0.76, 0.0, 1.60)),   # face, from below and in front
    (0.70, (1.55, 0.10, 1.35), (0.78, 0.0, 1.66)),    # face, close
    (0.80, (2.20, 1.20, 2.60), (1.15, 0.0, 1.95)),    # hands and hair, from behind
    (0.90, (0.40, 2.30, 2.90), (0.00, 0.0, 1.20)),    # over the top
    (1.00, (-3.5, 5.5, 4.0), (-0.15, 0.0, 0.95)),     # pull back, points scatter
]
kt = np.array([k[0] for k in keys]); kp = np.array([k[1] for k in keys], float); ka = np.array([k[2] for k in keys], float)
def cr(P, t):
    i = np.clip(np.searchsorted(kt, t) - 1, 0, len(kt) - 2)
    u = (t - kt[i]) / (kt[i + 1] - kt[i]); u = u * u * (3 - 2 * u) * 0.35 + u * 0.65     # ease
    p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)

# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
me = bpy.data.meshes.new("cloud")
quad = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
me.vertices.add(4 * N); me.loops.add(4 * N); me.polygons.add(N)
me.loops.foreach_set("vertex_index", np.arange(4 * N, dtype=np.int32))
me.polygons.foreach_set("loop_start", np.arange(0, 4 * N, 4, dtype=np.int32))
me.polygons.foreach_set("loop_total", np.full(N, 4, dtype=np.int32))
ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
ca.data.foreach_set("color", np.repeat(np.c_[col, np.ones(N)], 4, axis=0).ravel().astype(np.float32))
ea = me.attributes.new("emit", "FLOAT", "POINT")
ea.data.foreach_set("value", np.repeat(emit, 4).astype(np.float32))
me.vertices.foreach_set("co", np.zeros(12 * N, dtype=np.float32))
me.update(); me.validate()
ob = bpy.data.objects.new("cloud", me); scn.collection.objects.link(ob)

mat = bpy.data.materials.new("squares"); mat.use_nodes = True
nt = mat.node_tree; nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
ac = nt.nodes.new("ShaderNodeAttribute"); ac.attribute_name = "Col"
ae = nt.nodes.new("ShaderNodeAttribute"); ae.attribute_name = "emit"
nt.links.new(ac.outputs["Color"], em.inputs["Color"]); nt.links.new(ae.outputs["Fac"], em.inputs["Strength"])
nt.links.new(em.outputs[0], out.inputs["Surface"])
me.materials.append(mat)

w = bpy.data.worlds.new("void"); scn.world = w
w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.004, 0.008, 0.010, 1)

cd = bpy.data.cameras.new("fly"); cd.lens = a.lens; cd.sensor_width = 36; cd.sensor_fit = "VERTICAL" if a.height > a.width else "HORIZONTAL"
cd.clip_start = 0.02; cd.clip_end = 200
cd.dof.use_dof = True; cd.dof.aperture_fstop = a.fstop; cd.dof.aperture_blades = 4; cd.dof.aperture_rotation = math.radians(45)
cam = bpy.data.objects.new("fly", cd); scn.collection.objects.link(cam); scn.camera = cam

r = scn.render
r.engine = "CYCLES"; r.resolution_x = a.width; r.resolution_y = a.height; r.resolution_percentage = 100
r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "16"; r.image_settings.exr_codec = "ZIP"
r.film_transparent = False
scn.cycles.samples = a.samples; scn.cycles.use_denoising = False
scn.cycles.max_bounces = 0; r.filter_size = 1.2
scn.view_settings.view_transform = "Standard"
if a.gpu:
    p = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA", "HIP"):
        try:
            p.compute_device_type = t; p.get_devices(); break
        except TypeError:
            pass
    for dv in p.devices: dv.use = True
    scn.cycles.device = "GPU"

nf = int(round(a.fps * a.seconds))
fr = range(nf)
if a.frames:
    f0, f1 = (int(x) for x in a.frames.split(":")); fr = range(f0, min(f1, nf))
co = np.empty((N * 4, 3))
for f in fr:
    out_path = os.path.join(a.outdir, f"frame_{f:04d}.exr")
    if os.path.exists(out_path):
        continue
    t = f / (nf - 1)
    # camera
    pos, tgt = cr(kp, t), cr(ka, t)
    q = Vector(tgt - pos).to_track_quat("-Z", "Y")
    cam.location = Vector(pos); cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = q
    cd.dof.focus_distance = float(np.linalg.norm(tgt - pos))
    bpy.context.view_layer.update()
    R = np.array(cam.matrix_world.to_3x3()); right, up = R[:, 0], R[:, 1]
    # transitions: regroup in the first 18 %, scatter in the last 20 %
    s_in = 1 - smooth((t - delay * 0.06) / 0.05)        # regrouped by t = 0.11
    s_out = smooth((t - 0.88 - delay * 0.06) / 0.05)    # scatter in the last 12 %
    s = np.maximum(s_in, s_out)
    swirl = np.c_[-sdir[:, 1], sdir[:, 0], np.zeros(N)]
    P = xyz + (sdir * sdist[:, None] + swirl * 0.6 * sdist[:, None]) * (s ** 1.5)[:, None]
    sz = size * np.where(flyer, 1 + 1.5 * s, 1 - s)        # most points shrink away, a few fly
    co[:] = (P[:, None, :] + (quad[None, :, 0:1] * right + quad[None, :, 1:2] * up) * sz[:, None, None]).reshape(-1, 3)
    me.vertices.foreach_set("co", co.astype(np.float32).ravel()); me.update()
    r.filepath = out_path; t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"frame {f}/{nf} {time.time()-t0:.1f} s", flush=True)
