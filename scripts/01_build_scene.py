"""Build a procedural mermaid frozen mid-leap, with a frozen splash, on a frozen sea.

Run:  python 01_build_scene.py OUT.blend      (bpy module)
  or: blender -b -P 01_build_scene.py -- OUT.blend

Everything is procedural (no external assets). Units: metres. Water surface at z = 0.
Design choice: water and spray use a rough, diffuse "frozen foam" material, because
specular or transparent water gives no stable features for photogrammetry.
"""
import sys, math, random
import bpy, bmesh
from mathutils import Vector, Matrix, noise

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
OUT = argv[0] if argv else "scene.blend"
rng = random.Random(7)

bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene

# ---------------------------------------------------------------- helpers
def node_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return m, nt, bsdf

def ramp(nt, stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    el = r.color_ramp.elements
    el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
    el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
    for p, c in stops[1:-1]:
        e = el.new(p); e.color = (*c, 1)
    return r

def obj_from_bm(name, bm, mat=None, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    scn.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    return ob

# ---------------------------------------------------------------- materials
# Skin: warm, with fine mottling so a matcher finds some texture.
skin, nt, b = node_mat("Skin")
tc = nt.nodes.new("ShaderNodeTexCoord")
nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 60; nz.inputs["Detail"].default_value = 8
nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
r = ramp(nt, [(0.30, (0.42, 0.22, 0.14)), (0.5, (0.56, 0.32, 0.22)), (0.72, (0.64, 0.40, 0.29))])
pz = nt.nodes.new("ShaderNodeTexNoise"); pz.inputs["Scale"].default_value = 420; pz.inputs["Detail"].default_value = 2
nt.links.new(tc.outputs["Object"], pz.inputs["Vector"])
mixs = nt.nodes.new("ShaderNodeMath"); mixs.operation = "MULTIPLY_ADD"; mixs.inputs[1].default_value = 0.10
nt.links.new(pz.outputs["Fac"], mixs.inputs[0]); nt.links.new(nz.outputs["Fac"], mixs.inputs[2])
sub_ = nt.nodes.new("ShaderNodeMath"); sub_.operation = "SUBTRACT"; sub_.inputs[1].default_value = 0.05
nt.links.new(mixs.outputs[0], sub_.inputs[0])
nt.links.new(sub_.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.55
b.inputs["Subsurface Weight"].default_value = 0.08

# Scales: Voronoi cells, bronze to teal.
scales, nt, b = node_mat("Scales")
tc = nt.nodes.new("ShaderNodeTexCoord")
vo = nt.nodes.new("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 55
vo.feature = "F1"
nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 4
nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
r1 = ramp(nt, [(0.2, (0.004, 0.04, 0.06)), (0.5, (0.015, 0.17, 0.18)), (0.75, (0.05, 0.30, 0.26)), (0.92, (0.38, 0.26, 0.07)), (1.0, (0.70, 0.50, 0.18))])
mix = nt.nodes.new("ShaderNodeMath"); mix.operation = "MULTIPLY_ADD"
nt.links.new(vo.outputs["Distance"], mix.inputs[0]); mix.inputs[1].default_value = 0.9
nt.links.new(nz.outputs["Fac"], mix.inputs[2])
nt.links.new(mix.outputs[0], r1.inputs[0]); nt.links.new(r1.outputs[0], b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.4
b.inputs["Metallic"].default_value = 0.25

# Fins: translucent-looking teal with veins (kept opaque for matching).
fins, nt, b = node_mat("Fins")
tc = nt.nodes.new("ShaderNodeTexCoord")
wv = nt.nodes.new("ShaderNodeTexWave"); wv.inputs["Scale"].default_value = 12; wv.inputs["Distortion"].default_value = 6
nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
r = ramp(nt, [(0.0, (0.01, 0.16, 0.18)), (0.6, (0.08, 0.40, 0.38)), (1.0, (0.60, 0.50, 0.25))])
nt.links.new(wv.outputs["Fac"], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.45

hair, nt, b = node_mat("Hair")
b.inputs["Base Color"].default_value = (0.09, 0.05, 0.03, 1); b.inputs["Roughness"].default_value = 0.5

# Frozen foam water: rough and diffuse, deep teal with foam streaks.
water, nt, b = node_mat("FrozenFoamWater")
tc = nt.nodes.new("ShaderNodeTexCoord")
n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 1.2; n1.inputs["Detail"].default_value = 12; n1.inputs["Roughness"].default_value = 0.65
n2 = nt.nodes.new("ShaderNodeTexVoronoi"); n2.inputs["Scale"].default_value = 2.2; n2.feature = "DISTANCE_TO_EDGE"
n3 = nt.nodes.new("ShaderNodeTexNoise"); n3.inputs["Scale"].default_value = 9; n3.inputs["Detail"].default_value = 6
for n in (n1, n2, n3):
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
base = ramp(nt, [(0.3, (0.005, 0.045, 0.065)), (0.5, (0.02, 0.13, 0.17)), (0.7, (0.06, 0.28, 0.30))])
nt.links.new(n1.outputs["Fac"], base.inputs[0])
web = nt.nodes.new("ShaderNodeMapRange"); web.inputs[1].default_value = 0.0; web.inputs[2].default_value = 0.035
web.inputs[3].default_value = 0.30; web.inputs[4].default_value = 0.0
nt.links.new(n2.outputs["Distance"], web.inputs[0])
# foam near the splash: radial falloff from P0, broken up by fine noise
P0w = (-1.35 + 2.25 * 0.07, 0.0, 0.0)
sep = nt.nodes.new("ShaderNodeVectorMath"); sep.operation = "DISTANCE"; sep.inputs[1].default_value = P0w
nt.links.new(tc.outputs["Object"], sep.inputs[0])
fall = nt.nodes.new("ShaderNodeMapRange"); fall.inputs[1].default_value = 0.4; fall.inputs[2].default_value = 2.2
fall.inputs[3].default_value = 1.0; fall.inputs[4].default_value = 0.0
nt.links.new(sep.outputs["Value"], fall.inputs[0])
brk = nt.nodes.new("ShaderNodeMath"); brk.operation = "MULTIPLY"
nt.links.new(fall.outputs[0], brk.inputs[0]); nt.links.new(n3.outputs["Fac"], brk.inputs[1])
brk2 = nt.nodes.new("ShaderNodeMath"); brk2.operation = "MULTIPLY"; brk2.inputs[1].default_value = 2.2; brk2.use_clamp = True
nt.links.new(brk.outputs[0], brk2.inputs[0])
mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MAXIMUM"; mx.use_clamp = True
nt.links.new(web.outputs[0], mx.inputs[0]); nt.links.new(brk2.outputs[0], mx.inputs[1])
mixc = nt.nodes.new("ShaderNodeMix"); mixc.data_type = "RGBA"
nt.links.new(mx.outputs[0], mixc.inputs["Factor"]); nt.links.new(base.outputs[0], mixc.inputs["A"])
mixc.inputs["B"].default_value = (0.70, 0.80, 0.80, 1)
nt.links.new(mixc.outputs["Result"], b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.45

spray, nt, b = node_mat("FrozenSpray")
tc = nt.nodes.new("ShaderNodeTexCoord")
nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 25
nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
r = ramp(nt, [(0.3, (0.30, 0.50, 0.55)), (0.7, (0.80, 0.88, 0.90))])
nt.links.new(nz.outputs["Fac"], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.7

rock, nt, b = node_mat("Rock")
tc = nt.nodes.new("ShaderNodeTexCoord")
nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 8; nz.inputs["Detail"].default_value = 14
nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
r = ramp(nt, [(0.3, (0.06, 0.05, 0.05)), (0.5, (0.22, 0.19, 0.16)), (0.7, (0.45, 0.42, 0.36))])
nt.links.new(nz.outputs["Fac"], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.9

# ---------------------------------------------------------------- spine
def spine(s):
    """Arc from fluke (s=0) to crown of head (s=1). Breaching pose, travelling +x."""
    x = -1.35 + 2.25 * s
    z = 0.12 + 2.45 * s - 0.85 * s * s + 0.18 * math.sin(math.pi * s)
    y = 0.06 * math.sin(2.2 * math.pi * s)          # slight S-curve
    return Vector((x, y, z))

def tangent(s, h=1e-3):
    return (spine(min(1, s + h)) - spine(max(0, s - h))).normalized()

def half_axes(s):
    """(half-width along y, half-depth in the bending plane) in metres."""
    pts = [(0.00, 0.020, 0.015), (0.06, 0.040, 0.035), (0.30, 0.110, 0.095), (0.50, 0.170, 0.135),
           (0.56, 0.180, 0.130), (0.64, 0.135, 0.105), (0.74, 0.165, 0.110), (0.79, 0.200, 0.105),
           (0.83, 0.090, 0.070), (0.85, 0.052, 0.052), (0.87, 0.052, 0.052)]
    for (s0, a0, b0), (s1, a1, b1) in zip(pts, pts[1:]):
        if s0 <= s <= s1:
            t = (s - s0) / (s1 - s0); t = t * t * (3 - 2 * t)
            return a0 + t * (a1 - a0), b0 + t * (b1 - b0)
    return pts[-1][1], pts[-1][2]

def frame(s):
    T = tangent(s)
    Y = Vector((0, 1, 0))
    N = T.cross(Y).normalized()
    B = N.cross(T).normalized()
    return T, B, N  # B ~ lateral, N ~ dorsal/ventral

def sweep(name, s0, s1, nseg, nring, mat):
    bm = bmesh.new()
    rings = []
    for i in range(nseg + 1):
        s = s0 + (s1 - s0) * i / nseg
        c = spine(s); T, B, N = frame(s); a, bb = half_axes(s)
        ring = []
        for j in range(nring):
            t = 2 * math.pi * j / nring
            ring.append(bm.verts.new(c + B * (a * math.cos(t)) + N * (bb * math.sin(t))))
        rings.append(ring)
    for i in range(nseg):
        for j in range(nring):
            bm.faces.new((rings[i][j], rings[i][(j + 1) % nring], rings[i + 1][(j + 1) % nring], rings[i + 1][j]))
    bmesh.ops.contextual_create(bm, geom=rings[0]); bmesh.ops.contextual_create(bm, geom=rings[-1])
    ob = obj_from_bm(name, bm, mat)
    ob.modifiers.new("sub", "SUBSURF").levels = 1
    return ob

tail = sweep("Tail", 0.0, 0.60, 110, 32, scales)
tail.modifiers["sub"].levels = 2
vtex = bpy.data.textures.new("scale_relief", "VORONOI"); vtex.noise_scale = 0.022; vtex.distance_metric = "DISTANCE"
dm = tail.modifiers.new("scales", "DISPLACE"); dm.texture = vtex; dm.strength = -0.004; dm.mid_level = 0.0
torso = sweep("Torso", 0.56, 0.87, 60, 32, skin)
torso.modifiers["sub"].levels = 2

# Head: unit sphere shaped into a head, local axes x = lateral, y = towards the crown, z = back of head.
# The face is on local -z.
def gauss(x, y, cx, cy, sx, sy):
    return math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
hc = spine(0.935); T, B, N = frame(0.935)
hb_ = bmesh.new(); bmesh.ops.create_uvsphere(hb_, u_segments=96, v_segments=64, radius=1.0)
for v in hb_.verts:
    x, y, z = v.co
    if y < -0.15:                                   # jaw tapers towards the chin
        k = 1 - 0.28 * min(1, (-y - 0.15) / 0.85); v.co.x *= k
        if z > 0: v.co.z *= 1 - 0.25 * min(1, (-y - 0.15) / 0.85)
    if z < 0:                                       # face features, pushed along -z
        f = (-z) ** 2
        d = (0.20 * gauss(x, y, 0, -0.10, 0.10, 0.28)          # nose
             + 0.07 * gauss(x, y, 0, 0.30, 0.55, 0.10)         # brow
             - 0.09 * gauss(abs(x), y, 0.33, 0.14, 0.15, 0.10) # eye sockets
             + 0.07 * gauss(x, y, 0, -0.44, 0.24, 0.07)        # lips
             - 0.03 * gauss(x, y, 0, -0.52, 0.22, 0.03)        # mouth line
             + 0.06 * gauss(x, y, 0, -0.75, 0.20, 0.12)        # chin
             + 0.04 * gauss(abs(x), y, 0.42, -0.25, 0.15, 0.18))  # cheeks
        v.co.z -= d * f
    v.co.x *= 0.085; v.co.y *= 0.118; v.co.z *= 0.103
head = obj_from_bm("Head", hb_, skin)
head.matrix_world = Matrix.Translation(hc) @ Matrix((B, T, N)).transposed().to_4x4()
eye_m, nt, b = node_mat("Eye"); b.inputs["Base Color"].default_value = (0.05, 0.08, 0.07, 1); b.inputs["Roughness"].default_value = 0.3
for sx in (1, -1):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.011)
    e = bpy.context.object; e.name = f"Eye{sx}"; e.data.materials.append(eye_m)
    e.location = hc + B * (sx * 0.028) + T * 0.016 - N * 0.088
    ear = bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=1)
    ea = bpy.context.object; ea.name = f"Ear{sx}"; ea.data.materials.append(skin)
    ea.location = hc + B * (sx * 0.083) - T * 0.005; ea.scale = (0.008, 0.028, 0.018)
    ea.rotation_mode = "QUATERNION"; ea.rotation_quaternion = Matrix((B, T, N)).transposed().to_quaternion()
    bpy.ops.object.shade_smooth()

# Scaled top band over the chest (modesty band, same scales material).
band = sweep("ChestBand", 0.735, 0.785, 6, 24, scales)
band.scale = (1, 1, 1)
for v in band.data.vertices:  # push outward slightly
    pass
band.modifiers.new("disp", "DISPLACE").strength = 0.008

# ---------------------------------------------------------------- fluke and fins
def leaf(name, origin, u, v, outline, mat, thick=0.018):
    bm = bmesh.new()
    vs = [bm.verts.new(origin + u * a + v * b) for a, b in outline]
    bm.faces.new(vs)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    ob = obj_from_bm(name, bm, mat, smooth=False)
    m = ob.modifiers.new("sol", "SOLIDIFY"); m.thickness = thick; m.offset = 0
    ob.modifiers.new("sub", "SUBSURF").levels = 2
    return ob

T0, B0, N0 = frame(0.02)
back = -T0
lobe = []
for k in range(25):          # right lobe outline in (along-back, lateral)
    t = k / 24
    lobe.append((0.42 * math.sin(math.pi * t) ** 0.8 + 0.08 * t, 0.42 * t + 0.04 * math.sin(2 * math.pi * t)))
outline = [(0.0, 0.0)] + lobe + [(0.12, 0.0)] + [(a, -b) for a, b in reversed(lobe)]
leaf("Fluke", spine(0.0), back, B0, outline, fins)

for side in (1, -1):         # hip fins
    s = 0.52; T, B, N = frame(s)
    o = spine(s) + B * side * 0.14
    leaf(f"HipFin{side}", o, -T, B * side, [(0, 0), (0.18, 0.10), (0.30, 0.16), (0.22, 0.04), (0.10, 0.0)], fins, 0.01)

# ---------------------------------------------------------------- arms
def tube(name, pts, radii, mat, nring=12):
    bm = bmesh.new(); rings = []
    for i, (p, r) in enumerate(zip(pts, radii)):
        d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        a = d.orthogonal().normalized(); bvec = d.cross(a)
        rings.append([bm.verts.new(p + (a * math.cos(2 * math.pi * j / nring) + bvec * math.sin(2 * math.pi * j / nring)) * r) for j in range(nring)])
    for i in range(len(rings) - 1):
        for j in range(nring):
            bm.faces.new((rings[i][j], rings[i][(j + 1) % nring], rings[i + 1][(j + 1) % nring], rings[i + 1][j]))
    bmesh.ops.contextual_create(bm, geom=rings[0]); bmesh.ops.contextual_create(bm, geom=rings[-1])
    ob = obj_from_bm(name, bm, mat); ob.modifiers.new("sub", "SUBSURF").levels = 1
    return ob

def bez(p0, p1, p2, n):
    return [p0 * (1 - t) ** 2 + p1 * 2 * t * (1 - t) + p2 * t * t for t in [i / (n - 1) for i in range(n)]]

Ts, Bs, Ns = frame(0.80)
for side in (1, -1):
    sh = spine(0.80) + Bs * side * 0.19
    reach = (tangent(0.95) * 1.0 + Vector((0.25, 0, 0.35))).normalized()
    elbow = sh + reach * 0.30 + Bs * side * 0.10
    hand = sh + reach * 0.62 + Bs * side * (0.05 if side > 0 else 0.12)
    pts = bez(sh, elbow, hand, 14)
    radii = [0.050 - 0.015 * i / 13 + 0.006 * math.exp(-((i - 7) / 2.0) ** 2) for i in range(14)]
    tube(f"Arm{side}", pts, radii, skin, nring=20)
    # palm and five fingers, spread like a diver's hands
    fwd = (hand - pts[-2]).normalized(); lat = Bs * side; nrm = fwd.cross(lat).normalized()
    palm_c = hand + fwd * 0.045
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1, location=palm_c)
    h = bpy.context.object; h.name = f"Palm{side}"; h.data.materials.append(skin); bpy.ops.object.shade_smooth()
    h.matrix_world = Matrix.Translation(palm_c) @ Matrix((fwd, lat, nrm)).transposed().to_4x4() @ Matrix.Diagonal((0.048, 0.040, 0.016, 1))
    for fi, (off, L, spread) in enumerate([(-0.030, 0.070, -0.25), (-0.011, 0.085, -0.08), (0.008, 0.090, 0.04), (0.026, 0.080, 0.16), (0.045, 0.060, 0.75)]):
        base = palm_c + fwd * (0.035 if fi < 4 else -0.005) + lat * off
        dirf = (fwd * math.cos(spread) + lat * math.sin(spread) - nrm * 0.15).normalized()
        fp = [base + dirf * L * (i / 7) - nrm * 0.012 * (i / 7) ** 2 for i in range(8)]
        tube(f"Finger{side}_{fi}", fp, [0.0085 - 0.0025 * i / 7 for i in range(8)], skin, nring=10)

# ---------------------------------------------------------------- hair (flung back)
hb = bmesh.new()
clumps = [rng.uniform(0, 2 * math.pi) for _ in range(18)]
for k in range(240):
    th = rng.choice(clumps) + rng.gauss(0, 0.12)
    root = hc + B * 0.07 * math.cos(th) + N * (0.06 + 0.03 * math.sin(th)) + T * rng.uniform(-0.02, 0.06)
    cl = math.sin(3 * th); dirv = (-T * 1.0 + N * (0.35 + 0.25 * math.cos(th)) + B * (0.4 * cl + rng.gauss(0, 0.06)) + Vector((0, 0, -0.25))).normalized()
    L = rng.uniform(0.45, 0.85); prev = root; pts = [root]
    for i in range(1, 16):
        t = i / 15
        wob = Vector((0, 0.05 * math.sin(6 * t + k), 0.04 * math.cos(5 * t + 2 * k)))
        pts.append(root + dirv * L * t + wob * t)
    tube_pts = pts
    rings = []
    for i, p in enumerate(tube_pts):
        d = (tube_pts[min(i + 1, 15)] - tube_pts[max(i - 1, 0)]).normalized()
        a = d.orthogonal().normalized(); bv = d.cross(a); r = 0.0075 * (1 - 0.8 * i / 15)
        rings.append([hb.verts.new(p + (a * math.cos(2 * math.pi * j / 6) + bv * math.sin(2 * math.pi * j / 6)) * r) for j in range(6)])
    for i in range(15):
        for j in range(6):
            hb.faces.new((rings[i][j], rings[i][(j + 1) % 6], rings[i + 1][(j + 1) % 6], rings[i + 1][j]))
obj_from_bm("Hair", hb, hair)

# ---------------------------------------------------------------- sea (frozen wave field)
# Polar grid, radius 30 m, finer near the subject. Height = sum of directional waves + noise
# + a raised mound where the tail leaves the water.
P0 = spine(0.07); P0.z = 0.0
waves = [(0.07, 5.5, 0.3), (0.05, 3.7, 1.4), (0.035, 2.3, 2.6), (0.02, 1.3, 4.0), (0.012, 0.7, 5.1), (0.008, 0.45, 0.9)]
def sea_h(x, y):
    h = 0.0
    for amp, lam, ang in waves:
        k = 2 * math.pi / lam
        ph = k * (x * math.cos(ang) + y * math.sin(ang))
        h += amp * (math.sin(ph) + 0.25 * math.sin(2 * ph + 1.0))
    h += 0.03 * noise.noise(Vector((x * 0.9, y * 0.9, 0.3)))
    d = math.hypot(x - P0.x, y - P0.y)
    h += 0.16 * math.exp(-(d / 0.55) ** 2) - 0.06 * math.exp(-((d - 1.0) / 0.25) ** 2)
    return h
sb_ = bmesh.new(); radii = [0.0]
while radii[-1] < 30:
    radii.append(radii[-1] + max(0.04, 0.035 * radii[-1]))
nang = 360; grid = []
for i, rr in enumerate(radii):
    if i == 0:
        grid.append([sb_.verts.new((0, 0, sea_h(0, 0)))]); continue
    row = []
    for j in range(nang):
        a = 2 * math.pi * j / nang; x, y = rr * math.cos(a), rr * math.sin(a)
        row.append(sb_.verts.new((x, y, sea_h(x, y))))
    grid.append(row)
for j in range(nang):
    sb_.faces.new((grid[0][0], grid[1][j], grid[1][(j + 1) % nang]))
for i in range(1, len(grid) - 1):
    for j in range(nang):
        sb_.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][(j + 1) % nang], grid[i][(j + 1) % nang]))
sea = obj_from_bm("Sea", sb_, water)
print("sea verts", len(sea.data.vertices))

# ---------------------------------------------------------------- frozen splash
sb = bmesh.new()
def droplet(c, r):
    m = Matrix.Translation(c) @ Matrix.Diagonal((r, r, r * rng.uniform(1.0, 1.8), 1))
    bmesh.ops.create_icosphere(sb, subdivisions=2, radius=1.0, matrix=m)
for i in range(900):                               # crown and column under the fluke
    ang = rng.uniform(0, 2 * math.pi); rad = abs(rng.gauss(0.45, 0.18))
    h = abs(rng.gauss(0, 0.45)) * (1.4 - rad)
    c = P0 + Vector((rad * math.cos(ang), rad * math.sin(ang), h))
    droplet(c, rng.uniform(0.006, 0.03))
for i in range(1100):                              # sheet of water shed along the tail
    s = rng.uniform(0.0, 0.55); T, B, N = frame(s); a, bb = half_axes(s)
    off = B * rng.gauss(0, a * 1.6) - N * abs(rng.gauss(0, 0.25)) - T * abs(rng.gauss(0, 0.15))
    c = spine(s) + off
    if c.z > 0.02:
        droplet(c, rng.uniform(0.004, 0.022))
spr = obj_from_bm("Spray", sb, spray)

# Crown wall: frustum with ragged rim.
cb = bmesh.new(); nring, nh = 64, 10; rows = []
for i in range(nh + 1):
    t = i / nh; row = []
    for j in range(nring):
        a = 2 * math.pi * j / nring
        jag = 1 + 0.9 * max(0, noise.noise(Vector((math.cos(a) * 3, math.sin(a) * 3, 7.1))))
        r = 0.32 + 0.30 * t + 0.04 * noise.noise(Vector((a * 2, t * 4, 1.3)))
        z = -0.05 + 0.42 * t * jag
        row.append(cb.verts.new(P0 + Vector((r * math.cos(a), r * math.sin(a), z))))
    rows.append(row)
for i in range(nh):
    for j in range(nring):
        cb.faces.new((rows[i][j], rows[i][(j + 1) % nring], rows[i + 1][(j + 1) % nring], rows[i + 1][j]))
crown = obj_from_bm("Crown", cb, spray)
crown.modifiers.new("sol", "SOLIDIFY").thickness = 0.02

# ---------------------------------------------------------------- rocks for context
for k, (x, y, s) in enumerate([(2.6, 1.6, 0.9), (-2.4, -2.2, 0.6), (3.2, -1.8, 0.45)]):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=s, location=(x, y, -0.15))
    rk = bpy.context.object; rk.name = f"Rock{k}"; rk.scale = (1.2, 1.0, 0.75)
    tex = bpy.data.textures.new(f"rt{k}", "CLOUDS"); tex.noise_scale = 0.35
    d = rk.modifiers.new("d", "DISPLACE"); d.texture = tex; d.strength = 0.35 * s
    rk.data.materials.append(rock)

# ---------------------------------------------------------------- light and world
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(52), 0, math.radians(35)))
sun = bpy.context.object; sun.data.energy = 2.6; sun.data.angle = math.radians(1.5)
sun.data.color = (1.0, 0.93, 0.82)
w = bpy.data.worlds.new("World"); scn.world = w; w.use_nodes = True
wt = w.node_tree; bg = wt.nodes["Background"]
sky = wt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_disc = False; sky.sun_elevation = math.radians(38); sky.sun_rotation = math.radians(215)
wt.links.new(sky.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 0.18

# Mark the subject centre for the capture rig.
bpy.ops.object.empty_add(location=(-0.15, 0, 0.95)); bpy.context.object.name = "SubjectCentre"

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("saved", OUT, "spray tris", len(spr.data.polygons))
