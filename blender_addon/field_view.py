"""
Warped GPIS Blender 工具 - 方向场与证据可视化

这个模块不参与雕刻解算，只负责把"看不见的量"画出来：

1. Direction Field Overlay：把 J^T J 的主拉伸方向写成顶点色
   （色相 = 方向 mod 180°，明度 = 拉伸比），并沿曲面画出引导曲线。
   远场 α=0 的地方是暗的，被笔刷影响的带是亮的，于是"覆盖范围"一眼可见。
2. Fold Stress Sweep：同一组 s 上并排给出未正则化 / 已正则化的法向，
   逐顶点按 det J 上色，正上方俯视。折叠（det<0）会以红色区域直接出现，
   正则化后同一处变蓝绿。
3. Before/After Rig：同一噪声种子下，左侧无 warp（各向同性）、右侧加 warp，
   固定正交相机。两边的唯一差别就是 φ，这正是论文要证明的那一件事。

三个算子都只新建/删除以 WG_View_ 开头的对象与材质，可重复点击。
"""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from .scnoise_sandbox import (
    evaluate_noise2d,
    SIGMA2_X,
    SIGMA2_Y,
    KERNEL_RADIUS,
    IMPULSE_DENSITY_PER_KERNEL,
    SEED,
    AMPLITUDE,
    DENSITY,
)
from .warpfield import CurveWarpField

VIEW_PREFIX = "WG_View_"
COLOR_ATTR = "WG_DirectionField"
GUIDE_NAME = VIEW_PREFIX + "GuideCurve"

# 记录开启叠加前的视口着色，关闭时原样恢复
_SHADING_STATE = {}
# 记录被叠加替换掉的材质，关闭时原样恢复（按对象名）
_SAVED_MATERIALS = {}


# ---------------------------------------------------------------------------
# 数学：J^T J 的主轴与拉伸比
# ---------------------------------------------------------------------------
def stretch_axes(J):
    """(N,2,2) 的 Jacobian → 主拉伸方向角（mod π）与拉伸比。

    G = J^T J 是对称正定矩阵，主轴就是被拉得最长的参数方向。
    2x2 情形不必调 eig，闭式解即可：λ = T/2 ± sqrt(T²/4 - det)。
    """
    J = np.asarray(J, dtype=float)
    g00 = J[:, 0, 0] ** 2 + J[:, 1, 0] ** 2
    g01 = J[:, 0, 0] * J[:, 0, 1] + J[:, 1, 0] * J[:, 1, 1]
    g11 = J[:, 0, 1] ** 2 + J[:, 1, 1] ** 2

    T = g00 + g11
    D = g00 * g11 - g01 ** 2
    disc = np.sqrt(np.maximum(0.25 * T * T - D, 0.0))
    lam_max = 0.5 * T + disc
    lam_min = np.maximum(0.5 * T - disc, 1e-12)

    # λ_max 对应的特征向量：g01≠0 时取 (g01, λ-g00)，否则主轴落在坐标轴上
    vx = g01.copy()
    vy = lam_max - g00
    degenerate = np.abs(g01) < 1e-12
    if np.any(degenerate):
        x_major = g00 >= g11
        vx[degenerate] = np.where(x_major[degenerate], 1.0, 0.0)
        vy[degenerate] = np.where(x_major[degenerate], 0.0, 1.0)

    theta = np.arctan2(vy, vx) % np.pi
    ratio = np.sqrt(lam_max / lam_min)
    return theta, ratio


def hsv_to_rgb(h, s, v):
    """向量化 HSV→RGB，h/s/v ∈ [0,1]。"""
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, t, v])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v, v, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


# 低饱和循环色带（首尾闭合）。刻意避开纯绿/品红，保证"方向"是唯一变量，
# 亮度和饱和度不再抢戏；同一个函数给实时叠加、静态图和 HUD 共用。
_DIR_PALETTE = np.array([
    [0.28, 0.40, 0.70],
    [0.24, 0.58, 0.68],
    [0.83, 0.76, 0.45],
    [0.90, 0.62, 0.32],
    [0.82, 0.42, 0.40],
    [0.66, 0.42, 0.64],
    [0.28, 0.40, 0.70],
], dtype=float)


def direction_palette(h01):
    """把归一化方向 h∈[0,1) 映射到上面那条循环色带。标量/数组都支持。"""
    h = np.mod(np.asarray(h01, dtype=float), 1.0)
    scaled = h * (len(_DIR_PALETTE) - 1)
    i = np.clip(np.floor(scaled).astype(int), 0, len(_DIR_PALETTE) - 2)
    f = (scaled - i)[..., None]
    return _DIR_PALETTE[i] * (1.0 - f) + _DIR_PALETTE[i + 1] * f


def direction_rgba(theta, ratio, strength, det=None):
    """方向色图：色相=拉伸轴，明度=归一化拉伸比。远场退成中性深灰。

    det 给定时只画"被拉伸"（det≥1）的一侧：曲线 warp 在影响边界会留一圈
    det<1 的压缩回弹，那里的主轴比反而极大（被压到 ε），照常上色会得到一条
    亮到刺眼、色相还转了 90° 的环，把笔迹本身盖住。显示上直接判为没有拉伸，
    边界交给 ±R 的细线去说。
    """
    s = float(max(strength, 1e-6))
    ratio = np.asarray(ratio, dtype=float)
    strength01 = np.clip((ratio - 1.0) / (s - 1.0), 0.0, 1.0) if s > 1.0001 else np.zeros_like(ratio)
    if det is not None:
        strength01 = strength01 * (np.asarray(det, dtype=float) >= 1.0 - 1e-6)
    base = direction_palette(np.asarray(theta, dtype=float) / np.pi)
    grey = np.array([0.50, 0.52, 0.55])
    # 强度低时向中性灰收敛并整体压暗：方向读不出来的地方不要假装有方向
    rgb = grey + (base - grey) * (0.25 + 0.75 * strength01)[:, None]
    rgb = rgb * (0.28 + 0.72 * strength01)[:, None]
    return np.concatenate([rgb, np.ones((rgb.shape[0], 1))], axis=1)


def det_rgba(det, eps=0.15):
    """det J 色图：红=折叠（det<0），青绿=被夹在下限 ε 上，蓝灰=被拉伸。"""
    det = np.asarray(det, dtype=float)
    out = np.empty((det.shape[0], 3), dtype=float)
    base = np.array([0.62, 0.63, 0.64])

    fold = det < 0.0
    out[fold] = (0.86, 0.08, 0.08)

    # 夹在 ε 上的那一圈用明确的青绿，和"折叠"形成红→青的对立叙事
    clamp = (~fold) & (det <= eps * 1.05)
    out[clamp] = (0.13, 0.62, 0.50)

    mid = (~fold) & (~clamp) & (det < 1.0)
    t = np.clip((det[mid] - eps) / max(1.0 - eps, 1e-6), 0.0, 1.0)[:, None]
    out[mid] = np.array([0.86, 0.66, 0.34]) * (1.0 - t) + base * t

    hi = det >= 1.0
    t = np.clip((det[hi] - 1.0) / 3.0, 0.0, 1.0)[:, None]
    out[hi] = base * (1.0 - t) + np.array([0.24, 0.40, 0.72]) * t
    return np.concatenate([out, np.ones((det.shape[0], 1))], axis=1)


# ---------------------------------------------------------------------------
# 网格 / 材质 / 顶点色
# ---------------------------------------------------------------------------
def _wipe_view_objects():
    """删掉本模块上一次建的对象与数据块（前缀 WG_View_），并还原世界环境。"""
    _restore_world()
    for obj in [o for o in bpy.data.objects if o.name.startswith(VIEW_PREFIX)]:
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                 bpy.data.cameras, bpy.data.lights, bpy.data.worlds):
        for block in [b for b in coll if b.name.startswith(VIEW_PREFIX)]:
            try:
                coll.remove(block)
            except Exception:
                pass


def _use_world(rgb, strength):
    """给对比镜头一个受控的背景/环境光，退出时还原用户原来的世界。"""
    scene = bpy.context.scene
    if scene.world is not None and not scene.world.name.startswith(VIEW_PREFIX):
        scene["wg_prev_world"] = scene.world.name
    world = bpy.data.worlds.get(VIEW_PREFIX + "World")
    if world is None:
        world = bpy.data.worlds.new(VIEW_PREFIX + "World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bg.inputs[1].default_value = strength
    scene.world = world


def _restore_world():
    scene = bpy.context.scene
    prev = scene.get("wg_prev_world")
    if not prev:
        return
    world = bpy.data.worlds.get(prev)
    if world is not None:
        scene.world = world
    try:
        del scene["wg_prev_world"]
    except Exception:
        pass


def _box3(a):
    """3x3 均值，边界复制。"""
    p = np.pad(a, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


def smooth_orientation(field, P, grid=160, passes=2):
    """在参数域的规则网格上求主方向，按双角平均做几遍平滑，再回采样到顶点。

    引导折线逐段取切向，方向场在弯道内侧会跳变。这里只做显示用的致密化，
    不改动 warp 本身：方向角按 cos2θ / sin2θ 平均，180° 的等价性自动成立。
    """
    axis = np.linspace(-1.0, 1.0, grid)
    gx, gy = np.meshgrid(axis, axis, indexing="xy")
    G = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    theta, ratio = stretch_axes(field.jacobian(G))
    c = np.cos(2.0 * theta).reshape(grid, grid)
    s = np.sin(2.0 * theta).reshape(grid, grid)
    r = ratio.reshape(grid, grid)
    for _ in range(passes):
        c, s, r = _box3(c), _box3(s), _box3(r)
    th = 0.5 * np.arctan2(s, c)

    ix = np.clip(np.rint((P[:, 0] + 1.0) * 0.5 * (grid - 1)).astype(int), 0, grid - 1)
    iy = np.clip(np.rint((P[:, 1] + 1.0) * 0.5 * (grid - 1)).astype(int), 0, grid - 1)
    return th[iy, ix] % np.pi, r[iy, ix]


def _write_colors(obj, rgba, name=COLOR_ATTR):
    mesh = obj.data
    attr = mesh.color_attributes.get(name)
    if attr is None:
        attr = mesh.color_attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
    if len(attr.data) != len(mesh.vertices):
        mesh.color_attributes.remove(attr)
        attr = mesh.color_attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
    attr.data.foreach_set("color", np.asarray(rgba, dtype=np.float32).ravel())
    try:
        mesh.color_attributes.active_color = attr
        mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(attr)
    except Exception:
        pass
    return attr


def _emission_material(name, attr_name):
    """用顶点色直接发光的材质：色相不被高光和法线吃掉。"""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for node in list(nt.nodes):
        if node.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(node)
    out = nt.nodes.get("Material Output") or nt.nodes.new("ShaderNodeOutputMaterial")

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = attr_name
    attr.location = (-500, 0)

    try:
        emit = nt.nodes.new("ShaderNodeEmission")
    except RuntimeError:
        emit = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(attr.outputs["Color"], emit.inputs["Emission Color"])
        emit.inputs["Emission Strength"].default_value = 1.0
        emit.inputs["Roughness"].default_value = 1.0
        emit.inputs["Metallic"].default_value = 0.0
    else:
        emit.inputs["Strength"].default_value = 1.0
    emit.location = (-250, 0)

    nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs[0], out.inputs["Surface"])
    return mat


def _surface_material(name, rgb, rough=0.35):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = rough
    return mat


def _set_viewport_colors(on):
    """实心模式下按顶点色显示（不开材质预览也能看到方向场）。"""
    try:
        screen = bpy.context.screen
        if screen is None:
            return
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                sh = space.shading
                if on:
                    _SHADING_STATE.setdefault("color_type", sh.color_type)
                    _SHADING_STATE.setdefault("light", sh.light)
                    sh.color_type = "VERTEX"
                    sh.light = "FLAT"
                else:
                    if "color_type" in _SHADING_STATE:
                        sh.color_type = _SHADING_STATE["color_type"]
                    if "light" in _SHADING_STATE:
                        sh.light = _SHADING_STATE["light"]
    except Exception:
        pass


def _make_grid(name, size, resolution, plane="xy"):
    """建一张 resolution² 的规则网格，返回 (obj, P(N,2))。

    plane="xy" 时网格躺在 XY 平面、参数就是 (x,y)；
    plane="xz" 时网格竖在 XZ 平面、参数是 (x,z)，用于正面相机。
    """
    n = max(8, int(resolution))
    axis = np.linspace(-0.5 * size, 0.5 * size, n)
    X, Z = np.meshgrid(axis, axis, indexing="xy")
    P = np.stack([X.ravel(), Z.ravel()], axis=-1).astype(np.float32)

    verts = np.zeros((P.shape[0], 3), dtype=np.float32)
    verts[:, 0] = P[:, 0]
    if plane == "xz":
        verts[:, 2] = P[:, 1]
    else:
        verts[:, 1] = P[:, 1]

    faces = []
    for j in range(n - 1):
        row = j * n
        for i in range(n - 1):
            a = row + i
            faces.append((a, a + 1, a + n + 1, a + n))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.validate()
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, P


def _make_sphere(name, radius, useg=128, vseg=64):
    import bmesh

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=useg, v_segments=vseg, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _write_xyz(obj, xyz):
    buf = np.asarray(xyz, dtype=np.float32).ravel()
    obj.data.vertices.foreach_set("co", buf)
    obj.data.update()


def _add_text(name, body, location, size=0.06, color=(0.10, 0.10, 0.12), face="front",
              align="CENTER"):
    """face="front" 面向 -Y（正面相机），face="top" 躺在 XY 平面（俯视相机）。"""
    cu = bpy.data.curves.new(name, type="FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = location
    ob.rotation_euler = (math.radians(90.0), 0.0, 0.0) if face == "front" else (0.0, 0.0, 0.0)
    mat = bpy.data.materials.get(VIEW_PREFIX + "TextMat")
    if mat is None:
        mat = _surface_material(VIEW_PREFIX + "TextMat", color, rough=0.9)
    cu.materials.append(mat)
    return ob


def _add_light(name, location, energy, size=2.0, target=(0.0, 0.0, 0.0)):
    from mathutils import Vector

    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.size = size
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = location
    direction = Vector(target) - Vector(location)
    ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return ob


def _add_camera(name, location, look_at, ortho_scale):
    cam_data = bpy.data.cameras.new(name)
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.01
    cam_data.clip_end = 200.0
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = location
    direction = np.asarray(look_at, dtype=float) - np.asarray(location, dtype=float)
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    # 正交相机朝向：-Z 指向目标，Y 朝上
    from mathutils import Vector
    cam.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


# ---------------------------------------------------------------------------
# 参数域：优先 UV，其次世界 XY
# ---------------------------------------------------------------------------
def param_coords(obj):
    """返回 (N,2) 参数坐标，已归一化到 [-1,1]。

    有 UV 的网格（论文里的球/环都是 320² UV 网格）用 UV 均值，
    没有 UV 的用世界 XY。两者都映射到 [-1,1]，好让同一个引导曲线通用。
    """
    mesh = obj.data
    n = len(mesh.vertices)
    uv = mesh.uv_layers.active
    if uv is not None and len(mesh.loops) > 0:
        loops = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        uv.data.foreach_get("uv", loops)
        loops = loops.reshape(-1, 2)
        lv = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", lv)
        sums = np.zeros((n, 2), dtype=np.float64)
        np.add.at(sums, lv, loops)
        counts = np.bincount(lv, minlength=n).astype(np.float64)
        uv_v = sums / np.maximum(counts, 1.0)[:, None]
        lo = uv_v.min(axis=0)
        span = np.maximum(uv_v.max(axis=0) - lo, 1e-9)
        return (2.0 * (uv_v - lo) / span - 1.0).astype(np.float32)

    buf = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", buf)
    co = buf.reshape(n, 3).astype(np.float64)
    co = co @ np.array(obj.matrix_world, dtype=float)[:3, :3].T
    co += np.array(obj.matrix_world, dtype=float)[:3, 3]
    xy = co[:, :2]
    lo = xy.min(axis=0)
    span = np.maximum(xy.max(axis=0) - lo, 1e-9)
    return (2.0 * (xy - lo) / span - 1.0).astype(np.float32)


def guide_polyline(span=1.0, samples=192, amplitude=0.22, waves=1.0):
    """引导曲线（与实时雕刻里用的那条一致）：y = a·sin(2π·waves·x)。

    采样密一点，warp 逐段取切向造成的折痕才不会变成一道硬边。
    """
    x = np.linspace(-span, span, samples)
    y = amplitude * np.sin(2.0 * np.pi * waves * x)
    return np.stack([x, y], axis=-1)


def _object_xform(obj):
    """(3x3 旋转·缩放, 平移)。不用 matrix_world：对象刚建好、刚改完 location 时
    依赖图还没算，matrix_world 可能还是旧值（引导线会因此落回原点附近）。"""
    from mathutils import Matrix

    M = np.array(Matrix.LocRotScale(obj.location, obj.rotation_euler, obj.scale), dtype=float)
    return M[:3, :3], M[:3, 3], M


def _stroke_curve_world(obj, P_param, pts, lift=0.0):
    """把参数域的引导曲线贴到曲面上：逐点找参数域最近顶点，取其世界坐标。

    直接拿"最近顶点"的坐标会让折线在网格上行成阶梯（网格越粗锯齿越明显，
    弯道处还会回折成小环），所以有 BVH 时改投到三角形内部：从最近顶点外侧
    一点做 closest_point_on_mesh，取插值后的位置与法向。
    """
    n = len(P_param)
    mesh = obj.data
    buf = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", buf)
    co_local = buf.reshape(n, 3).astype(float)
    R, T, M = _object_xform(obj)
    co = co_local @ R.T + T

    # 法向偏移：沿顶点法向抬一点，避免和曲面 z-fighting（法向也要跟着物体旋转）
    nrm = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("normal", nrm)
    nrm = nrm.reshape(n, 3).astype(float) @ R.T

    pts = np.asarray(pts, dtype=float)
    idx = np.asarray(
        [int(np.argmin(np.sum((P_param - p[None, :]) ** 2, axis=1))) for p in pts],
        dtype=int,
    )

    out = co[idx] + nrm[idx] * lift
    try:
        from mathutils import Vector

        inv = M.inverted()
        for i, k in enumerate(idx):
            start = Vector(co[k] + nrm[k] * max(lift, 1e-4) * 4.0)
            hit, loc, n_hit, _ = obj.closest_point_on_mesh(inv @ start)
            if not hit:
                continue
            w = np.array(M @ loc, dtype=float)
            wn = np.array(R @ np.asarray(n_hit, dtype=float), dtype=float)
            ln = float(np.linalg.norm(wn))
            wn = wn / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0])
            out[i] = w + wn * lift
    except Exception:
        pass
    return out, co[idx]


def _add_guide_curve(obj, P_param, lift, guide=None, name=None, color=(1.0, 0.42, 0.06),
                     width=None):
    """把引导折线贴到曲面上画出来；guide 缺省时退回硬编码正弦。"""
    name = name or GUIDE_NAME
    if name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    pts = guide_polyline() if guide is None else np.asarray(guide, dtype=float)
    world, _ = _stroke_curve_world(obj, P_param, pts, lift)
    cu = bpy.data.curves.new(name, type="CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = float(width) if width else max(lift * 0.6, 0.002)
    cu.bevel_resolution = 2
    spline = cu.splines.new("POLY")
    spline.points.add(len(world) - 1)
    for i, p in enumerate(world):
        spline.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    out = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(out)
    mat_name = VIEW_PREFIX + ("BoundaryMat" if color[0] < 0.5 else "GuideMat")
    cu.materials.append(_surface_material(mat_name, color, rough=0.6))
    return out


def _distance_isoline(field, radius, grid):
    """在参数域求 r = R 的等值线（marching squares），返回线段端点列表。

    之前是沿引导线逐点沿法向偏移 ±R：只要引导线的曲率半径小于 R（正弦引导线
    必然如此），偏移线就会自己相交，画出一串小三角。距离等值线按定义不会自交，
    画出来才是真正的"影响边界"。
    """
    g = int(np.clip(grid, 60, 320))
    axis = np.linspace(-1.0, 1.0, g)
    G = np.stack(np.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)
    _, _, _, r = field._project(G)
    v = r.reshape(g, g)
    L = float(radius)
    step = axis[1] - axis[0]

    segs = []
    for j in range(g - 1):
        v00, v01 = v[j, :-1], v[j, 1:]
        v10, v11 = v[j + 1, :-1], v[j + 1, 1:]
        c = ((v00 < L).astype(np.int8) + (v01 < L) + (v10 < L) + (v11 < L))
        idx = np.flatnonzero(c == 2)
        if idx.size == 0:
            continue
        x0, x1 = axis[idx], axis[idx + 1]
        y0, y1 = axis[j], axis[j + 1]
        eps = 1e-12
        X = np.stack([
            x0 + (L - v00[idx]) / (v01[idx] - v00[idx] + eps) * step,
            np.full(idx.shape, x1),
            x0 + (L - v10[idx]) / (v11[idx] - v10[idx] + eps) * step,
            np.full(idx.shape, x0),
        ], axis=1)
        Y = np.stack([
            np.full(idx.shape, y0),
            y0 + (L - v01[idx]) / (v11[idx] - v01[idx] + eps) * step,
            np.full(idx.shape, y1),
            y0 + (L - v00[idx]) / (v10[idx] - v00[idx] + eps) * step,
        ], axis=1)
        E = np.stack([
            (v00[idx] < L) != (v01[idx] < L),
            (v01[idx] < L) != (v11[idx] < L),
            (v11[idx] < L) != (v10[idx] < L),
            (v10[idx] < L) != (v00[idx] < L),
        ], axis=1)
        for k in range(idx.size):
            hit = np.flatnonzero(E[k])
            if hit.size != 2:
                continue
            a, b = int(hit[0]), int(hit[1])
            segs.append(((X[k, a], Y[k, a]), (X[k, b], Y[k, b])))
    return segs


def _add_boundary_curves(obj, P_param, guide, radius, lift, grid=160):
    """沿 r=R 的等值线画影响边界（不再做逐点法向偏移，避免自交）。"""
    guide = np.asarray(guide, dtype=float)
    if len(guide) < 2 or radius <= 1e-9:
        return
    if len(P_param) > 60000:
        grid = 110  # 顶点多的时候少求几条线段，argmin 是这里的瓶颈
    if len(guide) > 96:
        # _project 是 (顶点 × 段数) 的稠密距离，笔迹很长时先降采样再求等值线
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
        tgt = np.linspace(0.0, s[-1], 96)
        guide = np.stack([np.interp(tgt, s, guide[:, 0]),
                          np.interp(tgt, s, guide[:, 1])], axis=-1)
    field = CurveWarpField(guide, radius=float(radius), strength=1.0)
    segs = _distance_isoline(field, float(radius), grid)
    if not segs:
        return
    pts = np.array([p for seg in segs for p in seg], dtype=float)
    world, _ = _stroke_curve_world(obj, P_param, pts, lift * 0.8)

    name = VIEW_PREFIX + "Boundary"
    if name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    cu = bpy.data.curves.new(name, type="CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = max(lift * 0.16, 0.0008)
    cu.bevel_resolution = 1
    for k in range(len(segs)):
        sp = cu.splines.new("POLY")
        sp.points.add(1)
        p0, p1 = world[2 * k], world[2 * k + 1]
        sp.points[0].co = (p0[0], p0[1], p0[2], 1.0)
        sp.points[1].co = (p1[0], p1[1], p1[2], 1.0)
    obj_out = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(obj_out)
    cu.materials.append(_surface_material(VIEW_PREFIX + "BoundaryMat", (0.20, 0.50, 0.72),
                                          rough=0.6))
    return obj_out


def _add_swatch(name, location, size, rgb):
    """图例色块：一个很小的四边形，避免再引入一套材质逻辑。"""
    x, y, z = location
    h = 0.5 * size
    verts = [(x - h, y - h, z), (x + h, y - h, z), (x + h, y + h, z), (x - h, y + h, z)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh.materials.append(_surface_material(VIEW_PREFIX + name + "Mat", rgb, rough=0.5))
    return obj


def last_stroke(obj):
    """读取 v0.4.2 实时雕刻提交的最后一笔；没有就返回 None。"""
    if obj is None:
        return None
    try:
        flat = obj.get("wg_last_stroke")
        if not flat:
            return None
        stride = int(obj.get("wg_last_stroke_stride", 2))
        arr = np.asarray(flat, dtype=float)
        if stride < 2 or arr.size < 2 * stride:
            return None
        pts = arr.reshape(-1, stride)[:, :2]
        if len(pts) < 2:
            return None
        return (pts,
                float(obj.get("wg_last_stroke_radius", 0.4)),
                float(obj.get("wg_last_stroke_strength", 2.5)))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. 方向场叠加
# ---------------------------------------------------------------------------
class OBJECT_OT_warped_gpis_direction_overlay(bpy.types.Operator):
    bl_idname = "object.warped_gpis_direction_overlay"
    bl_label = "Show Direction Field"
    bl_description = ("Paint the major stretch direction of J^T J as vertex colors "
                      "(hue = direction mod 180 deg, brightness = stretch) and draw the guide curve")
    bl_options = {"REGISTER", "UNDO"}

    warp_strength: FloatProperty(name="Warp Strength", default=2.5, min=1.01, max=12.0)
    radius: FloatProperty(name="Guide Radius", default=0.4, min=0.05, max=2.0)
    clear: BoolProperty(name="Clear Overlay", default=False)

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select a mesh object first")
            return {"CANCELLED"}

        if self.clear:
            attr = obj.data.color_attributes.get(COLOR_ATTR)
            if attr is not None:
                obj.data.color_attributes.remove(attr)
            # 存的是材质**名字**而不是引用：中间要是点过 7（论文观感会把所有材质
            # 换成新的 Paper_*），旧材质没有用户就会被释放，再 append 旧引用会抛
            # ReferenceError: StructRNA of type Material has been removed。
            saved_name = _SAVED_MATERIALS.pop(obj.name, None)
            saved = bpy.data.materials.get(saved_name) if saved_name else None
            current = obj.data.materials[0] if obj.data.materials else None
            showing_field = current is not None and current.name.startswith(VIEW_PREFIX)
            if showing_field and saved is not None:
                # 当前确实是方向场材质，才需要还原
                obj.data.materials.clear()
                obj.data.materials.append(saved)
            elif obj.data.materials:
                # 中间点过 7 的话，材质已经是新的 Paper_*（可能带 .001 后缀），
                # 直接保留当前这套，只摘掉方向场材质
                for i in range(len(obj.data.materials) - 1, -1, -1):
                    mat = obj.data.materials[i]
                    if mat is not None and mat.name.startswith(VIEW_PREFIX):
                        obj.data.materials.pop(index=i)
            if GUIDE_NAME in bpy.data.objects:
                bpy.data.objects.remove(bpy.data.objects[GUIDE_NAME], do_unlink=True)
            _set_viewport_colors(False)
            self.report({"INFO"}, "Direction overlay cleared")
            return {"FINISHED"}

        P = param_coords(obj)
        stroke = last_stroke(obj)
        if stroke is not None:
            guide, radius, strength = stroke
            source = "last sculpt stroke"
        else:
            guide = guide_polyline()
            radius, strength = self.radius, self.warp_strength
            source = "sine fallback (no stroke recorded)"
        field = CurveWarpField(guide, radius=radius, strength=strength)
        det_before = field.det_jacobian(P)
        scale = field.regularize(P, eps=0.15)
        theta, ratio = smooth_orientation(field, P)
        det = field.det_jacobian(P)

        rgba = direction_rgba(theta, ratio, max(field.strength, 1.0), det=det)
        _write_colors(obj, rgba)

        mat = _emission_material(VIEW_PREFIX + "DirectionMat", COLOR_ATTR)
        if obj.name not in _SAVED_MATERIALS:
            current = obj.data.materials[0] if obj.data.materials else None
            # 已是我们自己的方向场材质就不算"原材质"，否则 Hide 时会还原成一坨色图
            _SAVED_MATERIALS[obj.name] = (
                None if current is None or current.name.startswith(VIEW_PREFIX) else current.name
            )
        if not obj.data.materials:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat

        diag = _diag(obj)
        lift = 0.012 * diag
        _add_guide_curve(obj, P, lift=lift, guide=guide, width=max(lift * 0.30, 0.001))
        _add_boundary_curves(obj, P, guide, radius, lift)
        # 静态图也要能自解释：色相/明度/边界的含义直接写在画面里
        bb = np.array([list(c) for c in obj.bound_box], dtype=float)
        M = np.array(obj.matrix_world, dtype=float)
        wb = bb @ M[:3, :3].T + M[:3, 3]
        _add_text(
            VIEW_PREFIX + "OverlayLegend",
            "hue = stretch direction\nbrightness = stretch ratio\n"
            "orange = guide · thin = influence R",
            (float(wb[:, 0].min()), float(wb[:, 1].min()), float(wb[:, 2].max()) + 0.10 * diag),
            size=0.052 * diag, face="top",
        )
        _set_viewport_colors(True)

        covered = float(np.mean((ratio - 1.0) / max(field.strength - 1.0, 1e-6) > 0.05))
        self.report({"INFO"},
                    f"Direction overlay from {source}: s={field.strength:.2f} "
                    f"(scale {scale:.2f}), coverage {100 * covered:.1f}%, "
                    f"min det J {det.min():.3f}, max stretch {ratio.max():.2f}x")
        print(f"[WarpedGPIS] direction overlay  source={source}"
              f"  s_raw={strength:.2f}  s_used={field.strength:.2f}"
              f"  min_det_raw={det_before.min():.4f}  min_det={det.min():.4f}"
              f"  coverage={covered * 100:.1f}%")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 2. 折叠压力扫描
# ---------------------------------------------------------------------------
class OBJECT_OT_warped_gpis_fold_sweep(bpy.types.Operator):
    bl_idname = "object.warped_gpis_fold_sweep"
    bl_label = "Fold Stress Sweep"
    bl_description = ("Side-by-side planes at several warp strengths, colored by det J: "
                      "top row unregularized (folds in red), bottom row regularized")
    bl_options = {"REGISTER", "UNDO"}

    strengths: StringProperty(name="Strengths", default="1,2,4,8,12")
    resolution: IntProperty(name="Grid", default=72, min=24, max=256)
    size: FloatProperty(name="Panel Size", default=0.9, min=0.2, max=3.0)
    z_scale: FloatProperty(name="Relief", default=0.18, min=0.0, max=0.5)

    def execute(self, context):
        try:
            s_list = [float(v) for v in self.strengths.replace(" ", "").split(",") if v]
        except ValueError:
            self.report({"ERROR"}, "Strengths must be comma-separated numbers, e.g. 1,2,4,8,12")
            return {"CANCELLED"}
        if not s_list:
            self.report({"ERROR"}, "No strengths given")
            return {"CANCELLED"}

        _wipe_view_objects()
        guide = guide_polyline()
        diag = self.size
        rows = [("unregularized", False), ("regularized (eps=0.15)", True)]
        report_lines = []
        folded = 0
        det_mat = _emission_material(VIEW_PREFIX + "DetMat", COLOR_ATTR)
        _use_world((1.0, 1.0, 1.0), 1.0)
        # 整组抬到场景上方，避免和用户自己雕刻的物体 z-fighting
        z0 = 2.2 * self.size

        for r, (row_name, regularize) in enumerate(rows):
            y = (0.5 - r) * 2.0 * diag
            title = ("unregularized (det < 0 means the map folds over itself)" if not regularize
                     else "regularized to det J >= 0.15")
            _add_text(VIEW_PREFIX + f"Row{r}", title, (0.0, y + 0.72 * diag, z0 + 0.02),
                      size=0.12 * diag, face="top")

            for c, s in enumerate(s_list):
                x = (c - (len(s_list) - 1) / 2.0) * 1.18 * diag
                name = VIEW_PREFIX + f"S{r}_{c}"
                obj, P = _make_grid(name, self.size, self.resolution, plane="xy")
                obj.location = (x, y, z0)

                field = CurveWarpField(guide, radius=0.4, strength=s)
                det_raw = field.det_jacobian(P)
                scale = 1.0
                if regularize:
                    scale = field.regularize(P, eps=0.15)
                det = field.det_jacobian(P)

                Q = field.warp(P)
                noise, _ = evaluate_noise2d(
                    Q, SEED, 1.0, SIGMA2_X, SIGMA2_Y,
                    KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL,
                    amplitude=AMPLITUDE, density=DENSITY,
                )
                # 由折叠造成的凹陷单独画出来：红区会连同几何一起陷下去
                dip = np.clip(det, -1.0, 0.0) * 0.6
                xyz = np.zeros((P.shape[0], 3), dtype=np.float32)
                xyz[:, 0] = P[:, 0]
                xyz[:, 1] = P[:, 1]
                xyz[:, 2] = self.z_scale * diag * (0.5 * noise + dip)
                _write_xyz(obj, xyz)

                _write_colors(obj, det_rgba(det, eps=0.15))
                obj.data.materials.clear()
                obj.data.materials.append(det_mat)

                _add_text(VIEW_PREFIX + f"Lbl{r}_{c}",
                          f"s = {s:g}   min det {det.min():+.2f}",
                          (x, y - 0.72 * diag, z0 + 0.02), size=0.10 * diag, face="top")
                if det.min() < 0.0:
                    folded += 1
                report_lines.append(
                    f"{row_name:24s} s={s:5.2f}  scale={scale:5.2f}  "
                    f"min det raw={det_raw.min():+7.3f}  min det used={det.min():+7.3f}  "
                    f"folded verts={int(np.sum(det < 0.0))}"
                )

        # 统一色标：红=折叠，青绿=被夹在 eps，蓝灰=拉伸（横向排一行，放在标签下方）
        legend = [
            ((0.86, 0.08, 0.08), "fold  det < 0"),
            ((0.13, 0.62, 0.50), "clamped at eps"),
            ((0.24, 0.40, 0.72), "stretched"),
        ]
        ly = -1.96 * diag
        for i, (rgb, txt) in enumerate(legend):
            lx = (i - 1) * 1.18 * diag - 0.34 * diag
            _add_swatch(VIEW_PREFIX + f"Swatch{i}", (lx, ly, z0 + 0.02), 0.11 * diag, rgb)
            _add_text(VIEW_PREFIX + f"SwatchLbl{i}", txt,
                      (lx + 0.09 * diag, ly, z0 + 0.02), size=0.072 * diag, face="top",
                      align="LEFT")

        width = 1.18 * diag * max(len(s_list) - 1, 1) + 1.4 * diag
        # 竖向要容下两行面板 + 标签 + 色标（y 到 -2.1·diag）；16:9 下 ortho 高度约占 0.56
        _add_camera(VIEW_PREFIX + "SweepCam", (0.0, 0.0, z0 + 7.6 * diag), (0.0, 0.0, z0),
                    ortho_scale=max(width, 7.6 * diag))
        _set_viewport_colors(True)

        text = bpy.data.texts.get("WG_FoldSweepReport")
        if text is not None:
            bpy.data.texts.remove(text)
        text = bpy.data.texts.new("WG_FoldSweepReport")
        text.write("\n".join(report_lines))

        print("[WarpedGPIS] fold sweep")
        for line in report_lines:
            print("  " + line)
        self.report({"INFO"}, f"Fold sweep built: {len(report_lines)} panels, "
                              f"{folded} with negative min det J; table in WG_FoldSweepReport")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 3. 固定相机前后对比
# ---------------------------------------------------------------------------
class OBJECT_OT_warped_gpis_compare_rig(bpy.types.Operator):
    bl_idname = "object.warped_gpis_compare_rig"
    bl_label = "Before / After Rig"
    bl_description = ("Two panels from the same noise seed and amplitude: left stationary, "
                      "right warped, with a fixed orthographic camera")
    bl_options = {"REGISTER", "UNDO"}

    shape: EnumProperty(
        name="Base",
        items=[("plane", "Plane (facing camera)", ""), ("sphere", "Sphere (UV chart)", "")],
        default="plane",
    )
    resolution: IntProperty(name="Resolution", default=96, min=24, max=256)
    z_scale: FloatProperty(name="Relief", default=0.10, min=0.0, max=1.0)
    frequency: FloatProperty(name="Feature Density", default=2.6, min=0.5, max=8.0)
    warp_strength: FloatProperty(name="Warp Strength", default=3.0, min=1.01, max=12.0)

    def execute(self, context):
        _wipe_view_objects()
        guide = guide_polyline()
        half = 0.62
        oy = -6.0  # 整组推到场景前方，避开用户自己的雕刻物体

        _use_world((0.62, 0.64, 0.68), 0.28)

        # 固定机位要配固定灯位，否则浮雕读不出来
        _add_light(VIEW_PREFIX + "KeyLight", (-1.5, oy - 2.2, 1.7), 70.0, size=1.6, target=(0.0, oy, 0.0))
        _add_light(VIEW_PREFIX + "FillLight", (1.9, oy - 1.7, 0.5), 18.0, size=2.4, target=(0.0, oy, 0.0))

        for side, s in (("Before_Isotropic", 1.0), ("After_Warped", self.warp_strength)):
            x = -half if s == 1.0 else half

            if self.shape == "sphere":
                obj = _make_sphere(VIEW_PREFIX + side, radius=0.42,
                                   useg=max(128, self.resolution), vseg=max(64, self.resolution // 2))
                mesh = obj.data
                n = len(mesh.vertices)
                buf = np.empty(n * 3, dtype=np.float32)
                mesh.vertices.foreach_get("co", buf)
                co = buf.reshape(n, 3).astype(float)
                r = np.maximum(np.linalg.norm(co, axis=1), 1e-9)
                theta = np.arctan2(co[:, 1], co[:, 0]) / np.pi
                phi = np.arcsin(np.clip(co[:, 2] / r, -1.0, 1.0)) / (0.5 * np.pi)
                P = np.stack([theta, phi], axis=-1).astype(np.float32)
                nrm = co / r[:, None]
                base = co.copy()
            else:
                obj, P = _make_grid(VIEW_PREFIX + side, 0.82, self.resolution, plane="xz")
                nrm = np.tile(np.array([0.0, -1.0, 0.0]), (P.shape[0], 1))
                buf = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
                obj.data.vertices.foreach_get("co", buf)
                base = buf.reshape(-1, 3).astype(float)

            field = CurveWarpField(guide, radius=0.4, strength=s)
            field.regularize(P, eps=0.15)
            freq = self.frequency * (1.35 if self.shape == "sphere" else 1.0)
            Q = field.warp(P) * freq
            noise, _ = evaluate_noise2d(
                Q, SEED, 1.0, SIGMA2_X, SIGMA2_Y,
                KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL,
                amplitude=AMPLITUDE, density=DENSITY,
            )
            # 球面上的振幅要更克制，否则球轮廓保不住，读者只会看到一堆刺
            relief = self.z_scale * (0.55 if self.shape == "sphere" else 1.0)
            h = relief * np.tanh(0.9 * noise)

            xyz = base.copy()
            if self.shape == "sphere":
                xyz = base + nrm * h[:, None]
            else:
                xyz[:, 1] = -h

            _write_xyz(obj, xyz.astype(np.float32))
            obj.location = (x, oy, 0.0)
            if self.shape == "sphere":
                # 把 UV 接缝转到背后，正面看不到一条硬缝
                obj.rotation_euler = (0.0, 0.0, math.radians(-90.0))
            # 引导线是按 matrix_world 贴到曲面上的，而 location 刚改过：
            # 不先刷新依赖图，matrix_world 还是旧的，线会飘在两个面板中间
            bpy.context.view_layer.update()

            # 在 warped 面板上把引导线画出来：让读者看到"方向来自这一笔"，
            # 而不是只看出一张更波纹的噪声图
            if s != 1.0:
                if self.shape == "sphere":
                    g = guide_polyline(span=1.0, samples=192, amplitude=0.22)
                else:
                    g = guide_polyline(span=0.41, samples=192, amplitude=0.22 * 0.41)
                _add_guide_curve(obj, P, lift=0.012, guide=g,
                                 name=VIEW_PREFIX + "Guide_" + side)

            rgb = (0.30, 0.50, 0.86) if s == 1.0 else (0.90, 0.40, 0.22)
            obj.data.materials.clear()
            obj.data.materials.append(_surface_material(VIEW_PREFIX + "Mat_" + side, rgb, 0.30))

            det = field.det_jacobian(P)
            head = ("stationary (no warp)" if s == 1.0
                    else f"warped · s = {field.strength:.1f} · guide = stroke")
            _add_text(VIEW_PREFIX + "Lbl_" + side, f"{head}\nmin det J {det.min():.2f}",
                      (x, oy - 0.34, -0.66), size=0.075)

            print(f"[WarpedGPIS] compare rig  {side}: s={field.strength:.2f}  "
                  f"min det J={det.min():+.3f}  relief={self.z_scale:.2f}  freq={self.frequency:.1f}")

        _add_camera(VIEW_PREFIX + "CompareCam", (0.0, oy - 4.0, 0.0), (0.0, oy, 0.0), ortho_scale=2.6)
        self.report({"INFO"}, "Before/after rig ready; camera is fixed (front, orthographic)")
        return {"FINISHED"}


def _diag(obj):
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    return float(np.linalg.norm(co.max(axis=0) - co.min(axis=0)))


classes = [
    OBJECT_OT_warped_gpis_direction_overlay,
    OBJECT_OT_warped_gpis_fold_sweep,
    OBJECT_OT_warped_gpis_compare_rig,
]
