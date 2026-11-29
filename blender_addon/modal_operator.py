"""
Warped GPIS Blender 工具 - 雕刻 Operator

包含两个算子：
- OBJECT_OT_warped_gpis_sculpt：一次性雕刻，一次解算全部约束后出图；
- OBJECT_OT_warped_gpis_sculpt_modal：实时交互雕刻。把「先验场 + 路径条件作用修正」
  留在内存里，每落一笔只解一个 3x3 的小线性系统（单约束），因此既实时、又能做很细的
  粒度。笔刷半径、落点、光圈见各类的 docstring。

两者共用 ResourceMonitor 做资源监控与超限退出，结果写回顶点 Z 坐标。
"""

import time

import numpy as np
import bpy

from .resource_monitor import ResourceMonitor, ResourceExceedError, publish, LIVE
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
from .pathwise_conditioning import PathwiseConditioner
from .field_view import direction_rgba, stretch_axes, direction_palette

# 实时方向叠加：顶点色属性 + 材质里以 Emission 混合回去的节点前缀。
# 用独立属性名，避免和 6「Show Direction Field」的静态叠加互相覆盖。
LIVE_ATTR = "WG_LiveDirection"
LIVE_NODE_PREFIX = "WG_LiveOverlay"


class OBJECT_OT_warped_gpis_sculpt(bpy.types.Operator):
    bl_idname = "object.warped_gpis_sculpt"
    bl_label = "Sculpt SCNoise"
    bl_description = ("One-shot: evaluate the SCNoise prior + curve warp + pathwise conditioning "
                      "over the whole mesh and write it back")
    bl_options = {"REGISTER", "UNDO"}

    use_warp: bpy.props.BoolProperty(name="Enable Curve Warp", default=True)
    warp_strength: bpy.props.FloatProperty(name="Warp Strength", default=2.5, min=0.1, max=5.0)
    use_condition: bpy.props.BoolProperty(name="Apply Condition", default=True)
    z_scale: bpy.props.FloatProperty(name="Z Scale", default=0.3, min=0.0, max=2.0)

    # 资源阈值：按用户机器 32GB 内存 / 16GB 显存设定
    _thresholds = {
        "rss_mb": 24000.0,
        "system_ram_used_mb": 28000.0,
        "gpu_memory_used_mb": 12000.0,
        "duration_s": 120.0,
    }

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select a mesh object first")
            return {"CANCELLED"}

        mesh = obj.data
        if len(mesh.vertices) == 0:
            self.report({"ERROR"}, "Mesh has no vertices")
            return {"CANCELLED"}

        # 读取顶点世界坐标（整批 foreach_get + 一次矩阵乘）
        world_matrix = np.array(obj.matrix_world, dtype=float)
        inv_world = np.array(obj.matrix_world.inverted(), dtype=float)
        coords = _world_coords(mesh, world_matrix, len(mesh.vertices))
        P = coords[:, :2].astype(np.float32)

        self.report({"INFO"}, f"Processing {len(P)} vertices...")

        try:
            with ResourceMonitor(interval=0.05, thresholds=self._thresholds) as mon:
                # 构造曲线 WarpField
                if self.use_warp:
                    n_samples = 60
                    x_curve = np.linspace(P[:, 0].min(), P[:, 0].max(), n_samples)
                    y_curve = 0.2 * np.sin(2.0 * np.pi * x_curve)
                    points = np.stack([x_curve, y_curve], axis=-1)
                    field = CurveWarpField(points, radius=0.4, strength=self.warp_strength)
                    field.regularize(P, eps=0.15)
                    Q = field.warp(P)
                else:
                    Q = P.copy()

                # SCNoise 先验
                f_warp, grad_q = evaluate_noise2d(
                    Q, SEED, 1.0, SIGMA2_X, SIGMA2_Y,
                    KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL,
                    amplitude=AMPLITUDE, density=DENSITY
                )

                # 世界空间梯度
                if self.use_warp:
                    J = field.jacobian(P)
                    grad_prior = np.einsum("nij,nj->ni", J.transpose(0, 2, 1), grad_q)
                else:
                    grad_prior = grad_q

                # Pathwise Conditioning：在平面上做一个凸起和一个凹陷
                if self.use_condition:
                    sigma = np.sqrt(SIGMA2_X)
                    cond = PathwiseConditioner(sigma=sigma, jitter=1e-4)
                    cx = float(np.median(P[:, 0]))
                    cy = float(np.median(P[:, 1]))
                    cond.add_constraint(position=[cx, cy], value=1.0, gradient=[0.0, 0.0])
                    cond.add_constraint(position=[cx + 0.3, cy + 0.1], value=-0.8, gradient=[0.0, 0.0])
                    f_cond, _ = cond.condition(P, f_warp, grad_prior)
                else:
                    f_cond = f_warp

            # 写回顶点 Z 坐标（向量化：整批取坐标 → 只改 Z → 整批写回）
            n = len(P)
            buf = np.empty(n * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", buf)
            world = coords.copy()
            world[:, 2] += self.z_scale * f_cond
            local_z = np.c_[world, np.ones(n)] @ inv_world.T
            buf[2::3] = local_z[:, 2]
            mesh.vertices.foreach_set("co", buf)

            mesh.update()
            bpy.context.view_layer.update()
            # 这一步是同步阻塞的（面板在跑的时候刷新不了），所以只挂最终结果，
            # 让面板在结束之后还能看到这次运行的峰值。
            publish("Sculpt SCNoise", mon, False, verts=n)

        except ResourceExceedError as exc:
            self.report({"ERROR"}, f"Resource limit exceeded, aborted: {exc}")
            return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Sculpt failed: {exc}")
            return {"CANCELLED"}

        # 打印资源报告
        print("\n[Warped GPIS Blender] Resource usage peaks:")
        print(mon.summary())

        self.report({"INFO"}, "Sculpt done")
        return {"FINISHED"}


# 模态会话的笔刷状态，供 N 面板回显（会话结束置回 active=False）
BRUSH_STATE = {"active": False, "radius": 0.15, "sigma": 0.075,
               "channel": "both", "overlay": True}

# 当前正在跑的模态会话。面板事件在模式运行期间是放行的（见 modal），"3" 因此变成可点，
# 必须挡住第二次进入，否则会叠出两套 modal 回调 / 绘制回调 / 监控线程。
_ACTIVE_SESSION = {"op": None}


def _world_coords(mesh, world_matrix, n):
    """整批取顶点本地坐标 → 一次矩阵乘得到世界坐标。

    原来是逐顶点跑 Python 循环（`world_matrix @ np.append(v.co, 1.0)`），512²（26 万
    顶点）上要 1~3 s，正好卡在"刚点 3 就顿住"的那一下。foreach_get 整批取再一次矩阵乘
    只要十几毫秒。
    """
    buf = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", buf)
    return buf.reshape(n, 3).astype(float) @ world_matrix[:3, :3].T + world_matrix[:3, 3]


def _find_window_region(context):
    """找 3D 视口的 WINDOW 区域 + 它的 region_3d。

    从 N 面板按钮 invoke 时 `context.region` 是侧栏的 UI 区域、`context.region_data`
    为 None，直接拿它做 region_2d_to_origin_3d 会算不出落点（笔刷永远落不了笔、光圈也
    不动），所以显式去 area.regions 里取 WINDOW。
    """
    area = getattr(context, "area", None)
    if area is not None and area.type == "VIEW_3D":
        for reg in area.regions:
            if reg.type == "WINDOW":
                return reg, getattr(area.spaces.active, "region_3d", None)
    return getattr(context, "region", None), getattr(context, "region_data", None)


def _draw_guide_stroke(op, gpu, batch_for_shader):
    """把已经画出去的笔迹画成亮线，并画出影响边界与拉伸轴刻度。

    亮线 = 当前这一笔（正在喂给 warp 的 guide）；暗线 = 上一笔，留着对照。
    两侧细线 = guide 的影响边界 r=R：出了这条线纹理就不再被这一笔拉动。
    切平面刻度 = 该处纹理被拉伸的轴（J 的特征向量），长度随拉伸比增大——
    "笔往哪走、纹理往哪拉、影响到哪"三件事在同一帧里全部可见。
    """
    groups = (
        (getattr(op, "_stroke_done", None),
         getattr(op, "_stroke_done_normals", None),
         getattr(op, "_stroke_done_ratio", None),
         (0.55, 0.85, 1.00, 0.30), 1.5),
        (getattr(op, "_stroke_world", None),
         getattr(op, "_stroke_normals", None),
         getattr(op, "_stroke_ratio", None),
         (0.20, 0.85, 1.00, 1.00), 2.5),
    )
    R = float(getattr(op, "guide_radius", 0.4))
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    shader.bind()

    for pts, normals, ratios, color, width in groups:
        if not pts:
            continue
        n_pts = len(pts)
        shader.uniform_float("color", color)
        gpu.state.line_width_set(width)
        if n_pts >= 2:
            batch = batch_for_shader(shader, "LINE_STRIP",
                                     {"pos": [tuple(np.asarray(p, dtype=float).tolist())
                                              for p in pts]})
            batch.draw(shader)
        if n_pts < 2:
            continue

        # 每个落点的切向 / 切平面法向：边界与刻度都贴着曲面走
        tangents, bitangents = [], []
        for i in range(n_pts):
            a = np.asarray(pts[max(i - 1, 0)], dtype=float)
            b = np.asarray(pts[min(i + 1, n_pts - 1)], dtype=float)
            t = b - a
            ln = float(np.linalg.norm(t))
            if ln < 1e-9:
                tangents.append(None)
                bitangents.append(None)
                continue
            t = t / ln
            nrm = np.array([0.0, 0.0, 1.0])
            if normals is not None and i < len(normals):
                nrm = np.asarray(normals[i], dtype=float)
                nl = float(np.linalg.norm(nrm))
                nrm = nrm / nl if nl > 1e-9 else np.array([0.0, 0.0, 1.0])
            bit = np.cross(nrm, t)
            bl = float(np.linalg.norm(bit))
            if bl < 1e-9:
                bit = np.array([-t[1], t[0], 0.0])
                bl = float(np.linalg.norm(bit))
            bit = bit / bl if bl > 1e-9 else np.array([1.0, 0.0, 0.0])
            tangents.append(t)
            bitangents.append(bit)

        # 影响边界 r = ±R（用同一组 bitangent，避免边界线穿进曲面）
        for sign in (1.0, -1.0):
            edge = []
            for i, p in enumerate(pts):
                if bitangents[i] is None:
                    continue
                edge.append(tuple((np.asarray(p, dtype=float) + sign * R * bitangents[i]).tolist()))
            if len(edge) >= 2:
                shader.uniform_float("color", (0.30, 0.72, 0.98, 0.38 if sign > 0 else 0.30))
                gpu.state.line_width_set(1.0)
                batch_for_shader(shader, "LINE_STRIP", {"pos": edge}).draw(shader)

        # 拉伸轴刻度：长度 ∝ sqrt(ratio)，一眼看出哪一段拉得更狠
        segs = []
        for i, p in enumerate(pts):
            if bitangents[i] is None:
                continue
            ratio = 1.0
            if ratios is not None and i < len(ratios):
                ratio = max(float(ratios[i]), 1.0)
            L = float(np.clip(0.22 * R * np.sqrt(ratio), 0.08 * R, 0.70 * R))
            p = np.asarray(p, dtype=float)
            segs.append(tuple((p - bitangents[i] * L).tolist()))
            segs.append(tuple((p + bitangents[i] * L).tolist()))
        if segs:
            shader.uniform_float("color", (0.85, 0.95, 1.00, 0.75))
            gpu.state.line_width_set(1.0)
            batch_for_shader(shader, "LINES", {"pos": segs}).draw(shader)

    gpu.state.line_width_set(1.0)
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.blend_set("NONE")


def _draw_brush_ring(op):
    """视口笔刷光圈 + 笔迹预览（POST_VIEW，世界空间绘制）。

    注意：这里必须是**模块级函数 + 显式 args**，不要用绑定方法——draw_handler
    的调用约定在不同 Blender 版本对绑定方法的处理不一致，用模块级函数最稳。
    """
    try:
        import gpu
        from gpu_extras.batch import batch_for_shader
    except Exception:
        return

    # 笔迹预览独立于光标：鼠标停在面板上时也继续显示
    try:
        _draw_guide_stroke(op, gpu, batch_for_shader)
    except Exception:
        pass

    hit = getattr(op, "cur_hit", None)
    if hit is None:
        return
    try:
        import gpu
        from gpu_extras.batch import batch_for_shader

        loc, nrm = hit
        radius = 2.0 * op._sigma()  # 高斯核 exp(-r^2/4σ²) 的 1/e 半径

        n = np.asarray(nrm, dtype=float)
        ln = float(np.linalg.norm(n))
        n = n / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0])
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(n[2])) > 0.9 else np.array([0.0, 0.0, 1.0])
        t1 = np.cross(ref, n)
        t1 = t1 / max(float(np.linalg.norm(t1)), 1e-9)
        t2 = np.cross(n, t1)

        ang = np.linspace(0.0, 2.0 * np.pi, 65)
        ring = loc + radius * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2)
        pos = [tuple(p) for p in ring.tolist()]

        # 橙色=加料（凸起），蓝色=减料（下压）
        color = (0.30, 0.60, 1.00, 1.0) if getattr(op, "_invert", False) else (1.00, 0.55, 0.12, 1.0)

        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINE_LOOP", {"pos": pos})

        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")  # 关深度测试，保证光圈永远看得见
        gpu.state.line_width_set(2.0)
        shader.bind()
        shader.uniform_float("color", color)
        batch.draw(shader)

        # 外环 = guide 影响半径 R：虚线，提示"纹理被影响到哪里为止"
        R = float(getattr(op, "guide_radius", 0.4))
        if R > radius * 1.05:
            ang2 = np.linspace(0.0, 2.0 * np.pi, 97)
            ring2 = loc + R * (np.cos(ang2)[:, None] * t1 + np.sin(ang2)[:, None] * t2)
            segs = []
            for i in range(0, len(ang2) - 1, 2):
                segs.append(tuple(ring2[i].tolist()))
                segs.append(tuple(ring2[i + 1].tolist()))
            shader.uniform_float("color", (0.15, 0.82, 1.00, 0.55))
            gpu.state.line_width_set(1.0)
            batch_for_shader(shader, "LINES", {"pos": segs}).draw(shader)

        gpu.state.line_width_set(1.0)
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.blend_set("NONE")
    except Exception:
        # 画不出光圈不影响雕刻本身，静默跳过
        pass


def _resource_line():
    """HUD 里的资源读数：和 N 面板同一份数据，压成一行最关键的。

    论文要说明的是"这套交互是消费得起的"，所以录屏时最该同框出现的三个数是
    单笔耗时（→ fps）、常驻内存和显存；峰值留给 N 面板，HUD 只放实时值。
    """
    mon = LIVE.get("monitor")
    if mon is None:
        return "resources  run 2 / 3 to collect"
    last, _peak, _elapsed = mon.live()
    if last is None:
        return "resources  run 2 / 3 to collect"

    def mb(value):
        return "-" if value is None else f"{value:.0f}"

    def pct(value):
        return "-" if value is None else f"{value:.0f}"

    cost = LIVE.get("cost") or {}
    dab = cost.get("dab_avg_ms") or cost.get("dab_ms")
    dab_txt = f"{dab:.1f} ms" if dab else "-"
    fps_txt = f"{1000.0 / dab:.0f} fps" if dab else "- fps"
    return (f"CPU {pct(last.cpu_percent_total)}%   RSS {mb(last.rss_mb)} MB"
            f"   VRAM {mb(last.gpu_memory_used_mb)} MB"
            f"   dab {dab_txt}   {fps_txt}   {cost.get('dabs', 0)} dabs")


def _draw_hud(op):
    """视口左下角常驻图例 / 读数（POST_PIXEL，屏幕空间）。

    图例本身就是"不可见量"的说明书：色相=拉伸方向，明度=拉伸比，
    虚线环=影响半径 R；旁边同时给出 s、min det、覆盖面积，录视频时不用旁白。
    """
    try:
        import blf
        import gpu
        from gpu_extras.batch import batch_for_shader
    except Exception:
        return

    reg = getattr(op, "region", None)
    if reg is None:
        return
    try:
        w, h = float(reg.width), float(reg.height)
    except Exception:
        return
    if w <= 0 or h <= 0:
        return

    label = {"both": "height + direction", "direction": "direction only",
             "height": "height only"}.get(getattr(op, "channel", "both"), "?")
    s = getattr(op, "_stroke_strength", None)
    if s is None:
        s = getattr(op, "warp_strength", 2.5)
    det = getattr(op, "_last_min_det", None)
    det_txt = f"{det:.2f}" if det is not None else "--"
    cover = float(getattr(op, "_band_cover", 0.0)) * 100.0
    R = float(getattr(op, "guide_radius", 0.4))
    on = bool(getattr(op, "_overlay_on", False))

    pad, bw, bh = 12.0, 372.0, 112.0
    x0, y0 = pad, h - pad - bh

    # 半透明底板 + 色相条（放在文字上方）
    try:
        gpu.matrix.push()
        gpu.matrix.load_identity()
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        shader.bind()
        gpu.state.blend_set("ALPHA")
        shader.uniform_float("color", (0.05, 0.06, 0.08, 0.72))
        batch_for_shader(shader, "TRI_FAN", {"pos": [
            (x0, y0), (x0 + bw, y0), (x0 + bw, y0 + bh), (x0, y0 + bh)
        ]}).draw(shader)

        n_cells = 18
        cell_w = (bw - 28.0) / n_cells
        for i in range(n_cells):
            rgb = direction_palette(i / max(n_cells - 1, 1))
            shader.uniform_float("color", (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0))
            x = x0 + 14.0 + i * cell_w
            batch_for_shader(shader, "TRI_FAN", {"pos": [
                (x, y0 + bh - 12.0), (x + cell_w + 0.5, y0 + bh - 12.0),
                (x + cell_w + 0.5, y0 + bh - 22.0), (x, y0 + bh - 22.0)
            ]}).draw(shader)
    except Exception:
        pass
    finally:
        try:
            gpu.state.blend_set("NONE")
            gpu.matrix.pop()
        except Exception:
            pass

    # 文字
    try:
        font = 0
        try:
            blf.size(font, 11)
        except TypeError:
            blf.size(font, 11, 72)
        blf.color(font, 1.0, 1.0, 1.0, 1.0)
        lines = (
            f"channel {label}   overlay {'on' if on else 'off'}   |   "
            f"s {float(s):.2f}   R {R:.2f}   min det {det_txt}   band {cover:.0f}%",
            "hue = stretch axis   brightness = stretch   dashed ring = influence R",
            "C channel   D overlay   scroll / [ ] / F size   Ctrl invert   RMB exit",
            _resource_line(),
        )
        ty = y0 + 60.0
        for i, line in enumerate(lines):
            blf.color(font, 1.0, 1.0, 1.0, 1.0 if i < 2 else 0.72)
            blf.position(font, x0 + 14.0, ty - i * 15.0, 0)
            blf.draw(font, line)
    except Exception:
        pass


class OBJECT_OT_warped_gpis_sculpt_modal(bpy.types.Operator):
    """实时交互雕刻：左键涂抹，滚轮 / [ ] / 长按 F 拖动改笔刷大小，Ctrl 反向，右键 / Esc 退出。

    与「2. 雕刻 SCNoise」的区别：这里把「先验场 + 路径条件作用修正」都留在内存里，
    每落一笔只解一个 3x3 的小线性系统（单约束），因此既实时、又能做很细的粒度。

    每笔的修正量是高斯核 δ(p) = Δ · exp(-|p-c|² / (4σ²))：
    - 笔触中心被**精确** pin 到笔刷值（不会差一点、也不会过冲）；
    - 影响半径 = 2σ，由笔刷半径线性决定（σ = 半径/2）；
    - σ 下限取一个顶点间距，避免 σ 小于网格间距时只在单个顶点上起尖刺。

    方向从哪来：默认（stroke_drives）把**画出来的笔迹本身**当作 curve-warp 的引导
    折线——每落一笔就把笔尖追加到折线上、重建 CurveWarpField，并只在新段的影响范围
    内重算 Q 与先验高度。于是「笔往哪走」直接决定「纹理往哪拉」（拉伸轴 = 笔迹法向），
    笔刷这才真的改到了方向场，而不是只改高度。
    """

    bl_idname = "object.warped_gpis_sculpt_modal"
    bl_label = "Live Sculpt SCNoise"
    bl_description = ("Interactive sculpting: LMB to paint, scroll / [ ] / hold F to resize, "
                      "Ctrl to invert, right-click / Esc to exit")
    bl_options = {"REGISTER", "UNDO"}

    use_warp: bpy.props.BoolProperty(name="Enable Curve Warp", default=True)
    warp_strength: bpy.props.FloatProperty(name="Warp Strength", default=2.5, min=0.1, max=5.0)
    z_scale: bpy.props.FloatProperty(name="Z Scale", default=0.1, min=0.0, max=2.0)
    brush_value: bpy.props.FloatProperty(name="Brush Strength", default=1.0, min=-5.0, max=5.0)
    brush_radius: bpy.props.FloatProperty(
        name="Brush Radius", default=0.15, min=0.01, max=2.0,
        description="Brush influence radius (world space); kernel sigma = radius / 2, "
                    "floor is one vertex spacing",
    )
    guide_radius: bpy.props.FloatProperty(
        name="Guide Radius", default=0.4, min=0.05, max=2.0,
        description="Influence radius of the stroke guide: texture is stretched across "
                    "the drawn path within this distance",
    )
    stroke_drives: bpy.props.BoolProperty(
        name="Stroke Drives Warp", default=True,
        description="Use the painted stroke as the warp guide (stretch direction follows "
                    "the brush) instead of the hard-coded sine guide",
    )
    channel: bpy.props.EnumProperty(
        name="Brush Channel",
        items=[
            ("both", "Height + Direction", "Raise/lower the surface and steer the texture"),
            ("direction", "Direction Only", "Keep the height, only steer the texture direction"),
            ("height", "Height Only", "Raise/lower only; do not build a warp guide"),
        ],
        default="both",
        description="Which quantity the brush edits; C cycles it in the viewport",
    )
    live_overlay: bpy.props.BoolProperty(
        name="Live Direction Overlay", default=True,
        description="Paint hue = stretch direction, brightness = stretch ratio onto the mesh "
                    "while sculpting (D toggles it)",
    )
    base_gain: bpy.props.FloatProperty(
        name="Base Relief", default=0.35, min=0.0, max=1.5,
        description="Scale of the SCNoise base relief relative to the brush height; lower it "
                    "so a stroke is readable instead of being buried in the noise",
    )

    # 资源阈值：按用户机器 32GB 内存 / 16GB 显存设定。
    # 监控覆盖**整个模态会话**（见 invoke / _finish），故 duration_s 是会话总时长
    # 上限，与项目其他脚本一致取 2400 s。
    _thresholds = {
        "rss_mb": 24000.0,
        "system_ram_used_mb": 28000.0,
        "gpu_memory_used_mb": 12000.0,
        "duration_s": 2400.0,
    }

    def modal(self, context, event):
        # 模态期间视角可能被旋转/缩放，投影矩阵会变；每次事件都重新取一次，
        # 否则"绕转视角后鼠标映射失效"。
        # 只在鼠标位于 3D 视口的 WINDOW 区域时取：鼠标停在 N 面板上时 context.region
        # 是侧栏的 UI 区域，拿它做投影会把笔刷映射到别处。
        reg = context.region
        if reg is not None and reg.type == "WINDOW":
            self.region = reg
            self.rv3d = context.region_data

        if event.type in {"RIGHTMOUSE", "ESC"}:
            self._finish(context)
            return {"CANCELLED"}

        # 定时重绘面板（资源数字自己走）。要排在「非视口区域放行」之前——鼠标停在
        # N 面板上时同样得刷新，否则数字冻在旧值。
        # 不能拿句柄比对：Blender 5.2 的 bpy.types.Event 没有 `timer` 属性（实测
        # AttributeError: 'Event' object has no attribute 'timer'）。本会话只注册了
        # 一个定时器，按类型判定即可；用 PASS_THROUGH 而不是 RUNNING_MODAL，
        # 免得吞掉别的定时器事件。
        if event.type == "TIMER" and getattr(self, "_timer", None) is not None:
            self._redraw()
            return {"PASS_THROUGH"}

        # 模态算子会吞掉窗口里的所有事件：只要模式还在跑，N 面板上的按钮就全都点不动，
        # 用户看到的就是"点任何按钮都没反应、卡住了"（实测报障）。鼠标不在 3D 视口上时
        # 一律把事件放行给 UI，于是面板随时可点（含 4 套观感 / 5 渲染），视口内的涂抹
        # 完全不受影响；落笔只在视口里发生。
        if reg is not None and reg.type != "WINDOW":
            if event.type in {"LEFTMOUSE", "MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
                self._lmb_down = False  # 拖到面板上就断笔，免得松手后还"空手继续画"
            return {"PASS_THROUGH"}

        # 中键 / NDOF 的视图导航照常工作（否则雕刻时没法转视角）
        if event.type in {"MIDDLEMOUSE", "NDOF_MOTION"}:
            return {"PASS_THROUGH"}

        # ---- 笔刷大小 ----
        if event.type in {"WHEELUPMOUSE", "RIGHT_BRACKET"} and event.value == "PRESS":
            self._set_radius(self.brush_radius * 1.15)
            return {"RUNNING_MODAL"}
        if event.type in {"WHEELDOWNMOUSE", "LEFT_BRACKET"} and event.value == "PRESS":
            self._set_radius(self.brush_radius / 1.15)
            return {"RUNNING_MODAL"}

        if event.type == "F":
            if event.value == "PRESS" and not self._size_mode:
                self._size_mode = True
                self._size_anchor_x = event.mouse_x
                self._size_anchor_r = self.brush_radius
                self._update_status(context)
            elif event.value == "RELEASE":
                self._size_mode = False
                self._update_status(context)
            return {"RUNNING_MODAL"}

        if self._size_mode:
            if event.type == "MOUSEMOVE":
                # 不用 event.mouse_x_delta（该属性在不同版本存在性不确定），手动做差
                dx = event.mouse_x - self._size_anchor_x
                self._set_radius(self._size_anchor_r * (2.0 ** (dx / 250.0)))
                self._refresh_cursor(context, event)
            return {"RUNNING_MODAL"}

        # ---- 通道 / 叠加开关 ----
        if event.type == "C" and event.value == "PRESS":
            if not self._lmb_down:
                self._cycle_channel()
                self._update_status(context)
            return {"RUNNING_MODAL"}

        if event.type == "D" and event.value == "PRESS":
            if not self._lmb_down and self.channel != "height":
                self._overlay_on = not self._overlay_on
                BRUSH_STATE["overlay"] = self._overlay_on
                self._set_overlay_strength(1.0 if self._overlay_on else 0.0)
                if self._overlay_on:
                    self._ensure_overlay_material()
                self._update_status(context)
            return {"RUNNING_MODAL"}

        if event.type in {"LEFT_CTRL", "RIGHT_CTRL"}:
            self._invert = event.value == "PRESS"
            self._update_status(context)
            return {"RUNNING_MODAL"}

        # ---- 鼠标移动 ----
        # 注意：Blender 里"按住左键拖动"发出的是 MOUSEMOVE 事件，LEFTMOUSE 只有
        # PRESS / RELEASE（外加一个不可靠的 CLICK_DRAG）。所以必须自己记住左键是否
        # 按下，否则拖拽时只会在按下那一点留下一笔，涂不出线条。
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self._refresh_cursor(context, event)
            if self._lmb_down:
                self._invert = bool(event.ctrl)
                if not self._sculpt_at_mouse(context, event):
                    self._finish(context)  # 资源超限，退出会话
                    return {"CANCELLED"}
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                self._lmb_down = True
                self._invert = bool(event.ctrl)
                self._last_dab = None  # 新的一笔：让"点一下"必定生效（跳过抽稀）
                self._refresh_cursor(context, event, force=True)
                if not self._sculpt_at_mouse(context, event):
                    self._finish(context)
                    return {"CANCELLED"}
            elif event.value == "RELEASE":
                self._lmb_down = False
                self._commit_stroke()
            return {"RUNNING_MODAL"}

        return {"RUNNING_MODAL"}

    def invoke(self, context, event):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select a mesh object first")
            return {"CANCELLED"}

        n = len(obj.data.vertices)
        if n == 0:
            self.report({"ERROR"}, "Mesh has no vertices")
            return {"CANCELLED"}

        # 面板事件在模式运行期间是放行的（见 modal），所以"3"在运行中可点：这里必须挡住
        # 第二次进入，否则会叠出两套 modal 回调 / 绘制回调 / 监控线程。
        if _ACTIVE_SESSION["op"] is not None:
            self.report({"WARNING"}, "Live sculpt mode is already running: exit with right-click / Esc, then re-enter")
            return {"CANCELLED"}
        _ACTIVE_SESSION["op"] = self

        self.obj = obj
        self.mesh = obj.data
        # 从面板按钮调用时 context.region 是侧栏的 UI 区域（region_data 为 None），拿它
        # 做投影算不出落点；显式取 3D 视口的 WINDOW 区域。
        self.region, self.rv3d = _find_window_region(context)
        self.area = context.area

        # 读取顶点世界坐标并缓存（整批 foreach_get + 一次矩阵乘）
        world_matrix = np.array(obj.matrix_world, dtype=float)
        inv_world = np.array(obj.matrix_world.inverted(), dtype=float)
        self.world_matrix = world_matrix
        self.inv_world = inv_world

        coords = _world_coords(self.mesh, world_matrix, n)
        self.P = coords[:, :2].astype(np.float32)
        self.base_z = coords[:, 2].copy()
        self.coords = coords.copy()

        # 单个顶点覆盖的世界空间面积 → 顶点间距：笔刷核宽的地板，
        # 低于它就会变成"只推动一个顶点"的尖刺，而不是细粒度雕刻。
        xy_span = np.maximum(self.P.max(axis=0) - self.P.min(axis=0), 1e-9)
        self.spacing = float(np.sqrt(float(xy_span[0] * xy_span[1]) / n))

        # 交互状态（每次进入模式都重置，避免上一轮的残留）
        self._invert = False
        self._lmb_down = False
        self._size_mode = False
        self._size_anchor_x = 0
        self._size_anchor_r = self.brush_radius
        self._last_dab = None
        self._cursor_px = None
        self.cur_hit = None
        self._draw_handle = None
        self._muted_mods = {}  # 被静音的叠加修改器 → 原 show_viewport 值
        self._dab_times = []   # 最近若干笔的耗时（ms），供面板显示平滑均值
        self._dab_count = 0
        self._timer = None

        # 资源监控覆盖**整个模态会话**：monitor.__exit__ 要 join 采样线程，而线程
        # 正处在 time.sleep(interval) 中，若每笔开关会附带约 interval/2 的固定等待。
        # 超限判定仍在后台采样线程里做，_sculpt_at_mouse 每笔调用
        # raise_if_exceeded() 检查，故退出机制不变。
        self.mon = ResourceMonitor(interval=0.05, thresholds=self._thresholds)
        self.mon.__enter__()
        # 面板在会话期间要实时显示资源，这里把 monitor 挂出去
        publish("Live Sculpt", self.mon, True, verts=n, dabs=0)

        # ---- 方向从哪来 ----
        # stroke_drives=True：画出来的笔迹就是 warp 的 guide，方向随笔画实时生成，
        # 笔刷因此"真的能改变方向场"；False 退回硬编码的正弦引导（旧行为）。
        self._driving = bool(self.use_warp and self.stroke_drives and self.channel != "height")
        # 高度通道：direction-only 时不写 ψ，只让纹理重采样
        self._apply_height = bool(self.channel != "direction")
        self._overlay_on = bool(self.live_overlay and self.channel != "height")
        self._stroke_pts = []      # 当前这一笔的参数域折线（guide 的输入域）
        self._stroke_world = []    # 同一笔在世界空间的落点，仅供视口预览
        self._stroke_normals = []  # 同一笔的表面法向，画切平面刻度 / 影响边界用
        self._stroke_ratio = []    # 同一笔各点的拉伸比，刻度长度按它缩放
        self._stroke_done = []     # 上一笔已提交的落点，画成暗色留着看方向
        self._stroke_done_normals = []
        self._stroke_done_ratio = []
        self._stroke_strength = None   # 这一笔正则化之后的 strength，后续段沿用
        self._stroke_field = None
        self._reg_sample = self.P[:: max(1, n // 4096)]   # 正则化用的粗采样
        # 先验高度用哪种口径：absolute = 直接显示噪声（平网格）；
        # delta = 噪声的差分（已有形状，只叠一层"重采样"的相对变化，不覆盖旧成果）
        self._prior_mode = None

        # 实时方向色带：顶点色 + 材质 Emission 叠加；只在笔刷窗口内写
        self._dir_rgba = np.zeros((n, 4), dtype=np.float32)
        self._dir_rgba[:, 3] = 0.0
        self._mat_edits = []
        self._hud_handle = None
        self._last_min_det = None
        self._band_cover = 0.0
        self._init_live_colors()

        try:
            # 构造 WarpField
            if self.use_warp and not self._driving:
                # 旧路径：一条硬编码正弦作为引导，进入模式时就固定
                n_samples = 60
                x_curve = np.linspace(self.P[:, 0].min(), self.P[:, 0].max(), n_samples)
                y_curve = 0.2 * np.sin(2.0 * np.pi * x_curve)
                points = np.stack([x_curve, y_curve], axis=-1)
                self.field = CurveWarpField(points, radius=0.4, strength=self.warp_strength)
                self.field.regularize(self.P, eps=0.15)
                self.Q = self.field.warp(self.P)
            else:
                self.field = None
                self.Q = self.P.copy()

            # 已提交笔画的输出 = 下一笔 warp 的输入域（合成：φ_n(...φ_1(P))）
            self.Q_base = self.Q.copy()

            # 先验场（只用它的值：作为"底面"显示；梯度这一路在交互笔刷里用不到）
            f_prior, _grad_q = evaluate_noise2d(
                self.Q, SEED, 1.0, SIGMA2_X, SIGMA2_Y,
                KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL,
                amplitude=AMPLITUDE, density=DENSITY
            )

            # 显示高度 = base_z + z_scale * (phi_base + psi)
            #   phi_base：底面（先验噪声场，或 0）
            #   psi     ：笔刷累积出来的位移场
            #
            # ψ 必须**独立于** phi_base。曾经直接拿"先验噪声场 + δ"当累积场，笔刷目标
            # 值就变成相对当地噪声的绝对值：同一个笔刷值在噪声高处表现为"削平"、低处
            # 表现为"猛堆"，完全无法预判；而且 f_prior 的梯度很大，每笔为了抹平梯度
            # 会在两侧造出奇对称旁瓣，连涂直接堆到 2.9 倍。改成 ψ 之后，笔刷目标就是
            # "相对当前底面抬高/压低多少"，与当地噪声无关。
            if float(np.max(np.abs(self.base_z))) < 1e-6:
                # 网格还是平的 → 按 z_scale 把 SCNoise 先验铺上去，本模式可单独使用
                self.base_z[:] = 0.0
                self.phi_base = f_prior
                self._prior_mode = "absolute" if self._driving else None
                note = "SCNoise base generated from z_scale; ready to sculpt"
            else:
                # 已有形状（跑过第 2 步，或上一次雕过）→ 原样保留，笔刷只在上面叠加，
                # 既不二次叠加噪声，也不覆盖已有成果
                self.phi_base = np.zeros(n, dtype=float)
                if self._driving:
                    # 形状已烘焙，单独的 Q 改不动任何可见量。这里改用噪声的**差分**：
                    # phi_base = noise(Q) − noise(P)，只在笔迹附近叠一层"把先验重新拉
                    # 伸一遍"的相对变化；不落笔时为 0，旧成果一寸不动。
                    self._prior_mode = "delta"
                    self._noise_P = f_prior   # 此时 Q = P，f_prior 就是 noise(P)
                note = "Existing shape detected; brush adds on top (no overwrite)"

            self.psi = np.zeros(n, dtype=float)
            self.psi_grad = np.zeros((n, 2), dtype=float)
            self._mute_overlays(True)  # 先静音叠加再写回，否则首次写回就要等几秒
            self._write_mesh()
            self._ensure_overlay_material()

            BRUSH_STATE["active"] = True
            BRUSH_STATE["channel"] = self.channel
            BRUSH_STATE["overlay"] = self._overlay_on
            self._set_radius(self.brush_radius)

            # 初始化本身（noise 评估）就是内存峰值所在，先查一次
            self.mon.raise_if_exceeded()

        except ResourceExceedError as exc:
            self._teardown(context)
            self.report({"ERROR"}, f"Resource limit exceeded, aborted: {exc}")
            return {"CANCELLED"}
        except Exception as exc:
            self._teardown(context)
            self.report({"ERROR"}, f"Initialization failed: {exc}")
            return {"CANCELLED"}

        # 笔刷光圈：POST_VIEW 绘制，贴着真实曲面跟着鼠标走
        try:
            self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
                _draw_brush_ring, (self,), "WINDOW", "POST_VIEW"
            )
        except Exception:
            self._draw_handle = None

        # 图例 / 读数：POST_PIXEL，固定在视口左下角
        try:
            self._hud_handle = bpy.types.SpaceView3D.draw_handler_add(
                _draw_hud, (self,), "WINDOW", "POST_PIXEL"
            )
        except Exception:
            self._hud_handle = None

        # 面板每 0.2 s 重绘一次，资源数字才会自己走；只靠鼠标移动触发重绘的话，
        # 手停下时面板就冻在旧数值上。
        try:
            self._timer = context.window_manager.event_timer_add(0.2, window=context.window)
        except Exception:
            self._timer = None

        try:
            context.window_manager.modal_handler_add(self)
        except Exception as exc:
            # 起不来就要收干净，否则绘制回调 / 监控线程会留下
            self._teardown(context)
            self.report({"ERROR"}, f"Cannot enter live sculpt mode: {exc}")
            return {"CANCELLED"}

        self._update_status(context)
        if self._muted_mods:
            note += f" ({len(self._muted_mods)} overlay modifier(s) muted; restored on exit)"
        self.report({"INFO"}, f"{note} | LMB to paint, C channel, D overlay, scroll / [ ] / hold F to resize, Ctrl to invert, right-click / Esc to exit")
        return {"RUNNING_MODAL"}

    # ------------------------------------------------------------------
    # 笔刷大小
    # ------------------------------------------------------------------
    def _sigma(self, radius=None):
        """笔刷半径 → 高斯核宽 sigma。

        笔触影响半径 = 2σ（exp(-r²/4σ²) 的 1/e 处），所以取 σ = 半径/2 时，
        "画出来的圈"就等于设定的半径。下限取一个顶点间距：再小就只剩单个顶点
        在动，出来的是尖刺而不是细粒度笔触。
        """
        r = self.brush_radius if radius is None else radius
        return max(0.5 * float(r), self.spacing)

    def _set_radius(self, radius):
        self.brush_radius = float(min(2.0, max(0.01, radius)))
        BRUSH_STATE["radius"] = self.brush_radius
        BRUSH_STATE["sigma"] = self._sigma()
        self._redraw()

    # ------------------------------------------------------------------
    # 落点：对真实变形曲面做射线求交
    # ------------------------------------------------------------------
    def _raycast_surface(self, context, mx, my):
        """屏幕坐标 → 与**真实曲面**的交点 (世界坐标, 法向)；打空返回 None。

        之前是直接和 z=0 平面求交，曲面一旦被雕起来，交点就和看到的表面差很远，
        于是"按下去的位置"对不上。这里改成对实际几何做 ray_cast。
        """
        if self.region is None or self.rv3d is None:
            return None

        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

        origin = region_2d_to_origin_3d(self.region, self.rv3d, (mx, my))
        direction = region_2d_to_vector_3d(self.region, self.rv3d, (mx, my))
        if origin is None or direction is None:
            return None
        d = np.asarray(direction, dtype=float)
        dn = float(np.linalg.norm(d))
        if dn < 1e-12:
            return None

        try:
            dg = context.evaluated_depsgraph_get()
            hit, loc, nrm, _idx, obj, _mat = context.scene.ray_cast(dg, origin, d / dn)
        except Exception:
            return None
        if not hit or obj is None:
            return None
        # 只认自己的那块网格：打到别的物体上就当作没命中（否则会在错误的面上落笔）
        if getattr(obj, "original", obj) is not self.obj:
            return None
        return np.array(loc, dtype=float), np.array(nrm, dtype=float)

    def _refresh_cursor(self, context, event, force=False):
        """更新笔刷光圈位置。"""
        mx, my = event.mouse_region_x, event.mouse_region_y
        if not force and self._cursor_px is not None:
            if abs(mx - self._cursor_px[0]) < 2 and abs(my - self._cursor_px[1]) < 2:
                return  # 鼠标没怎么动，省掉一次 ray_cast + 重绘
        self._cursor_px = (mx, my)
        self.cur_hit = self._raycast_surface(context, mx, my)
        self._redraw()

    # ------------------------------------------------------------------
    # 落笔
    # ------------------------------------------------------------------
    def _sculpt_at_mouse(self, context, event):
        """在鼠标落点施加一次笔触。返回 False 表示资源超限，需要退出模态。"""
        hit = self.cur_hit
        if hit is None:
            return True  # 没打到网格：不动笔

        center = hit[0]
        sigma = self._sigma()

        # 拖拽抽稀：落点没走够一个步长就跳过，避免同一处反复解同一个笔触
        step = max(0.6 * sigma, self.spacing)
        if self._last_dab is not None:
            if float(np.linalg.norm(center[:2] - self._last_dab[:2])) < step:
                return True
        self._last_dab = center.copy()

        target = -float(self.brush_value) if self._invert else float(self.brush_value)
        t0 = time.perf_counter()

        # 笔尖 = 离落点最近的真实顶点；约束加在它上面，保证"笔尖就是被改的那个点"
        idx = int(np.argmin(np.linalg.norm(self.P - center[:2], axis=1)))
        pos = self.P[idx]

        # 只在笔刷邻域内求解。δ(r) = Δ·exp(-r²/4σ²) 在 4σ 之外已衰减到 1e-7·Δ，
        # 对全域求解纯属浪费——实测单笔耗时与**网格总顶点数**成正比、与笔刷大小无关
        # （128²=4ms，512²=67ms），网格越细越卡，于是细粒度雕刻被分辨率卡死。
        # 局部化后单笔只与"笔刷覆盖多少顶点"有关，网格可以放心细分到 512² 甚至更细。
        #
        # direction-only 通道完全跳过 ψ：笔刷只改方向场，不改可见高度。
        sel = np.zeros(len(self.P), dtype=bool)
        if getattr(self, "_apply_height", True):
            dist2 = np.linalg.norm(self.P - pos, axis=1)
            brush_sel = dist2 <= 4.0 * sigma
            P_loc = self.P[brush_sel]
            psi_loc = self.psi[brush_sel]
            grad_loc = self.psi_grad[brush_sel]

            # 单约束路径条件作用：以「笔刷累积场 ψ」为新的先验，δ 会**精确**把该点 pin 到
            # target（δ(c) = target - ψ(c)），影响范围由 σ 决定，粒度完全跟笔刷半径走。
            #
            # 梯度约束的目标取"该点当前的梯度"（即梯度残差 = 0），而不是 0：强制把梯度抹成
            # 0 会在笔触两侧造出一对奇对称旁瓣，连涂会过冲。残差为 0 时 α 的梯度分量归零，
            # δ 退化成纯高斯 δ(p) = Δ·exp(-|p-c|²/(4σ²))，单调、不过冲。
            cond = PathwiseConditioner(sigma=sigma, jitter=1e-5)
            cond.add_constraint(position=pos, value=target, gradient=self.psi_grad[idx])

            try:
                # 会话级监控在后台采样线程里判超限，这里只做一次属性检查
                self.mon.raise_if_exceeded()
                psi_new, grad_new = cond.condition(P_loc, psi_loc, grad_loc)
            except ResourceExceedError as exc:
                self.report({"ERROR"}, f"Resource limit exceeded, aborted: {exc}")
                return False

            # 封顶：本笔只把"还没到目标值"的地方抬/压到目标，已经到（或超过）目标的地方
            # 一律不动。
            # 没有这一步的话，拖拽时每一笔都会把已经涂过的区域再顶高一截——笔刷前沿的
            # ψ 还低、残差大，而它的高斯尾巴又落回身后已经涂满的地方，越拖越堆
            # （实测拖一条线，起点能堆到 1.7 倍目标值）。加上封顶后平台值**恰好**等于
            # 笔刷值；顺带低强度笔刷也不会把之前的高强度笔画削平。
            if target > 0.0:
                psi_new = np.where(psi_loc >= target, psi_loc, np.minimum(psi_new, target))
            else:
                psi_new = np.where(psi_loc <= target, psi_loc, np.maximum(psi_new, target))

            self.psi[brush_sel] = psi_new
            self.psi_grad[brush_sel] = grad_new
            sel |= brush_sel

        # 把落点接成 guide：往后这一笔的方向由笔迹决定，笔刷才真的在改方向场
        warp_sel = self._update_stroke_warp(self.Q_base[idx], center, hit[1])
        if warp_sel is not None:
            sel |= warp_sel

        # 会话中途换材质（例如刚点了 7 套观感）时把叠加重新挂回去
        if hasattr(self, "_sync_overlay_materials"):
            self._sync_overlay_materials()
        if sel.any():
            self._write_mesh(sel)
        self._redraw()

        # 单笔成本，供 N 面板显示：最近 30 笔的均值比单笔值稳，笔触快慢看不出跳变
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._dab_times = (self._dab_times + [dt_ms])[-30:]
        self._dab_count += 1
        cost = LIVE["cost"]
        cost["dab_ms"] = dt_ms
        cost["dab_avg_ms"] = sum(self._dab_times) / len(self._dab_times)
        cost["dabs"] = self._dab_count
        return True

    # ------------------------------------------------------------------
    # 笔迹 = warp guide
    # ------------------------------------------------------------------
    def _update_stroke_warp(self, pos, world_pos, normal=None):
        """把落点追加进 guide 折线，并只重算附近顶点的 warp 与先验高度。

        返回本次受影响顶点的布尔掩码（没更新返回 None）。

        三件事保证了它能实时：
        1. **紧支性** —— CurveWarpField 的权重 smoothstep(r/R) 在 r ≥ R 处严格为 0，
           所以新增一段只可能影响"到新段不超过 R"的点，其余顶点沿用旧值；
        2. **不重算正则化** —— det(J) = 1 + (s-1)α，α 只跟 u = r/R 有关，与折线形状
           无关，所以一笔之内 strength 只需要算一次；
        3. **只重算真的被推动的点** —— 新段两端 smoothstep → 0，那圈顶点的位移小于
           1e-4，跳过它们可以再省掉一半以上的噪声评估。

        pos 用 Q_base 坐标（当前这一笔 warp 的**输入域**）：笔迹是画在形变后的曲面上
        的，要回拉到输入域才是 pullback 的正确参照。
        """
        if not self._driving:
            return None

        # 折线抽稀：相邻点挨得太近时，段的切向会被顶点抖动带偏，方向在场里"打摆"
        step = max(3.0 * self.spacing, 0.2 * self.guide_radius)
        pts = self._stroke_pts
        if pts and float(np.linalg.norm(pos - pts[-1])) < step:
            return None
        pts.append(np.asarray(pos, dtype=float).copy())
        self._stroke_world.append(np.asarray(world_pos, dtype=float).copy())
        if not hasattr(self, "_stroke_normals"):
            self._stroke_normals = []
        if not hasattr(self, "_stroke_ratio"):
            self._stroke_ratio = []
        self._stroke_normals.append(
            np.asarray(normal if normal is not None else (0.0, 0.0, 1.0), dtype=float).copy()
        )
        if len(pts) < 2:
            self._stroke_ratio.append(1.0)   # 单点构不成折线，还谈不上方向
            return None

        field = CurveWarpField(np.asarray(pts), radius=self.guide_radius,
                               strength=self.warp_strength)
        if self._stroke_strength is None:
            field.regularize(self._reg_sample, eps=0.15)
            self._stroke_strength = field.strength
        else:
            field.strength = self._stroke_strength
        self._stroke_field = field

        # 笔尖处的拉伸比：刻度长度 / HUD 读数用
        try:
            _th, ratio_now = stretch_axes(field.jacobian(np.asarray(pos, dtype=float)[None, :]))
            self._stroke_ratio.append(float(ratio_now[0]))
        except Exception:
            self._stroke_ratio.append(1.0)

        # 新段（上一落点 → pos，长 seg）的影响范围：到 pos 不超过 R + seg 的点
        seg = float(np.linalg.norm(pts[-1] - pts[-2]))
        win = np.linalg.norm(self.Q_base - pos, axis=1) <= (self.guide_radius + seg)
        if not win.any():
            return None

        idx_win = np.flatnonzero(win)
        Q_new = field.warp(self.Q_base[idx_win])
        moved = np.any(np.abs(Q_new - self.Q_base[idx_win]) > 1e-4, axis=1)
        if not moved.any():
            return None
        sel_idx = idx_win[moved]
        self.Q[sel_idx] = Q_new[moved]

        if self._prior_mode is not None:
            vals, _ = evaluate_noise2d(
                self.Q[sel_idx], SEED, 1.0, SIGMA2_X, SIGMA2_Y,
                KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL,
                amplitude=AMPLITUDE, density=DENSITY
            )
            if self._prior_mode == "delta":
                vals = vals - self._noise_P[sel_idx]
            self.phi_base[sel_idx] = vals

        # 实时方向色带：只在叠加开启时算；direction-only 时这就是唯一反馈
        if getattr(self, "_overlay_on", False):
            self._update_direction_colors(field, pos, seg)

        sel = np.zeros(len(self.P), dtype=bool)
        sel[sel_idx] = True
        return sel

    # ------------------------------------------------------------------
    # 实时方向色带（顶点色 → 材质 Emission 叠加）
    # ------------------------------------------------------------------
    def _init_live_colors(self):
        """建立 / 重置实时方向色带的顶点色属性（POINT domain）。"""
        try:
            attrs = self.mesh.color_attributes
            attr = attrs.get(LIVE_ATTR)
            if attr is not None and len(attr.data) != len(self.mesh.vertices):
                attrs.remove(attr)
                attr = None
            if attr is None:
                attr = attrs.new(name=LIVE_ATTR, type="FLOAT_COLOR", domain="POINT")
            attr.data.foreach_set("color", self._dir_rgba.ravel())
        except Exception:
            pass

    def _write_live_colors(self):
        try:
            attr = self.mesh.color_attributes.get(LIVE_ATTR)
            if attr is not None:
                attr.data.foreach_set("color", self._dir_rgba.ravel())
        except Exception:
            pass

    def _update_direction_colors(self, field, pos, seg=0.0):
        """在落点窗口内写 hue=θ、亮度=拉伸比、alpha=覆盖遮罩。

        alpha 收到 0（r=R 处完全透明），所以"影响范围"有明确边界，
        不会出现整片网格被染色的假象。
        """
        dist = np.linalg.norm(self.Q_base - pos, axis=1)
        win = dist <= (self.guide_radius + seg + 1e-9)
        if not win.any():
            return
        try:
            Jw = field.jacobian(self.Q_base[win])
            theta, ratio = stretch_axes(Jw)
        except Exception:
            return
        # det<1 = 被压回弹的那一圈（影响边界）：主轴比很大但那是"压"，不是"拉"，
        # 不参与上色，否则会在笔迹外圈画出一条更亮、色相转 90° 的假方向
        det = Jw[:, 0, 0] * Jw[:, 1, 1] - Jw[:, 0, 1] * Jw[:, 1, 0]
        stretched = det >= 1.0 - 1e-6
        rgba = direction_rgba(theta, ratio, max(float(field.strength), 1.0), det=det)
        u = dist[win] / max(float(self.guide_radius), 1e-9)
        edge = np.clip((1.0 - u) / 0.18, 0.0, 1.0)
        meaningful = np.clip((ratio - 1.0) / 0.06, 0.0, 1.0) * stretched
        rgba[:, 3] = (edge * meaningful * 0.92).astype(np.float32)
        self._dir_rgba[win] = rgba
        self._write_live_colors()
        self._band_cover = float(np.mean(self._dir_rgba[:, 3] > 0.05))

    def _sync_overlay_materials(self):
        """材质槽被换掉（套观感 / 重载）后，把叠加节点重新挂上。"""
        if getattr(self, "_overlay_on", False):
            self._ensure_overlay_material()

    def _ensure_overlay_material(self):
        """在当前所有材质里插入：原表面 ⊕ Emission(顶点色 × alpha)。

        不替换材质，只在输出节点前做一次 Mix Shader；退出时原样拆掉，所以
        1/2/3 的纸感材质、用户自己的材质都保持不变。
        """
        if not getattr(self, "_overlay_on", False):
            return
        for slot in getattr(self.obj, "material_slots", []):
            mat = slot.material
            if mat is None or not mat.use_nodes or mat.node_tree is None:
                continue
            nt = mat.node_tree
            if any(n.name.startswith(LIVE_NODE_PREFIX) for n in nt.nodes):
                continue
            # 观感算子可能重建了同一个材质的节点树：先丢掉已经失效的旧记录，
            # 否则退出时会按旧节点名误删新节点。只比对名字——节点被删掉之后
            # 再访问它的 .name 会抛 ReferenceError。
            self._mat_edits = [
                rec for rec in self._mat_edits
                if rec["mat"] != mat or rec["mix_name"] in nt.nodes
            ]
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out is None:
                continue
            surf = out.inputs.get("Surface")
            if surf is None or not surf.is_linked:
                continue
            src = surf.links[0].from_socket
            try:
                attr = nt.nodes.new("ShaderNodeAttribute")
                attr.name = LIVE_NODE_PREFIX + "Attr"
                attr.attribute_type = "GEOMETRY"
                attr.attribute_name = LIVE_ATTR
                emit = nt.nodes.new("ShaderNodeEmission")
                emit.name = LIVE_NODE_PREFIX + "Emit"
                emit.inputs["Strength"].default_value = 1.0
                nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
                mul = nt.nodes.new("ShaderNodeMath")
                mul.name = LIVE_NODE_PREFIX + "Strength"
                mul.operation = "MULTIPLY"
                mul.inputs[1].default_value = 1.0
                nt.links.new(attr.outputs["Alpha"], mul.inputs[0])
                mix = nt.nodes.new("ShaderNodeMixShader")
                mix.name = LIVE_NODE_PREFIX + "Mix"
                nt.links.new(mul.outputs[0], mix.inputs[0])
                nt.links.new(src, mix.inputs[1])
                nt.links.new(emit.outputs[0], mix.inputs[2])
                nt.links.new(mix.outputs[0], surf)
                # 只记名字 / 插槽标识，不长期持有节点引用：节点树被重建后
                # 旧引用会抛 ReferenceError，退出时就拆不干净
                self._mat_edits.append({
                    "mat": mat,
                    "out_name": out.name,
                    "src_node": src.node.name,
                    "src_socket": src.identifier,
                    "mix_name": mix.name,
                    "names": [attr.name, emit.name, mul.name, mix.name],
                })
            except Exception:
                continue

    def _set_overlay_strength(self, value):
        for rec in getattr(self, "_mat_edits", []):
            try:
                nt = rec["mat"].node_tree
                node = nt.nodes.get(rec["names"][2]) if nt is not None else None
                if node is not None:
                    node.inputs[1].default_value = float(value)
            except Exception:
                pass

    def _remove_overlay_material(self):
        """拆掉叠加节点并把原连接连回去（幂等）。"""
        for rec in reversed(getattr(self, "_mat_edits", [])):
            try:
                nt = rec["mat"].node_tree
                if nt is None:
                    continue
                out = nt.nodes.get(rec["out_name"])
                mix = nt.nodes.get(rec["mix_name"])
                src_node = nt.nodes.get(rec["src_node"])
                if out is None or mix is None or src_node is None:
                    continue  # 节点树已被重建，这条记录失效
                surf = out.inputs.get("Surface")
                src = next((s for s in src_node.outputs if s.identifier == rec["src_socket"]), None)
                if surf is None or src is None:
                    continue
                for node_name in rec["names"]:
                    node = nt.nodes.get(node_name)
                    if node is not None:
                        nt.nodes.remove(node)
                for link in list(surf.links):
                    nt.links.remove(link)
                nt.links.new(src, surf)
            except Exception:
                pass
        self._mat_edits = []

    def _cycle_channel(self):
        order = ["both", "direction", "height"]
        try:
            i = order.index(self.channel)
        except ValueError:
            i = 0
        self.channel = order[(i + 1) % len(order)]
        self._driving = bool(self.use_warp and self.stroke_drives and self.channel != "height")
        self._apply_height = bool(self.channel != "direction")
        self._overlay_on = bool(self.live_overlay and self.channel != "height")
        BRUSH_STATE["channel"] = self.channel
        BRUSH_STATE["overlay"] = self._overlay_on
        self._set_overlay_strength(1.0 if self._overlay_on else 0.0)
        if self._overlay_on:
            self._ensure_overlay_material()
        # 中途换通道：当前这一笔作废，下一笔在新通道里重新开始
        self._stroke_pts = []
        self._stroke_world = []
        self._stroke_normals = []
        self._stroke_ratio = []
        self._stroke_strength = None
        self._stroke_field = None
        self._last_dab = None
        # 立刻按新通道重写一次：切到 direction-only 时高度应马上让位给方向
        try:
            self._write_mesh()
        except Exception:
            pass
        self._redraw()

    def _commit_stroke(self):
        """松开左键：把这一笔固化，下一笔在它的**输出**上继续合成 φ_n(...φ_1(P))。"""
        if self._driving and len(self._stroke_pts) >= 2:
            self.Q_base = self.Q.copy()
            # 这一笔的最小 det：HUD 里直接报，和论文的 ε 对得上
            try:
                det = self._stroke_field.det_jacobian(self._reg_sample)
                self._last_min_det = float(np.min(det))
            except Exception:
                self._last_min_det = None
            # 存成自定义属性：6「Show Direction Field」退出模式后读它，
            # 静态图就不再是那条硬编码正弦，而是你刚画的那一笔。
            # 存**世界空间落点归一化到 [-1,1]**，和 field_view.param_coords 同一口径，
            # 所以静态图上的引导线会落在你实际画的位置（而不是 warp 前的输入域）。
            try:
                world_xy = np.array([p[:2] for p in self._stroke_world], dtype=float)
                lo = self.P.min(axis=0)
                span = np.maximum(self.P.max(axis=0) - lo, 1e-9)
                norm_xy = 2.0 * (world_xy - lo) / span - 1.0
                flat = [float(v) for p in norm_xy for v in p]
                self.obj["wg_last_stroke"] = flat
                self.obj["wg_last_stroke_stride"] = 2
                self.obj["wg_last_stroke_radius"] = float(
                    self.guide_radius * float(np.mean(2.0 / span))
                )
                self.obj["wg_last_stroke_strength"] = float(
                    self._stroke_strength or self.warp_strength
                )
                self.obj["wg_last_stroke_min_det"] = float(
                    self._last_min_det if self._last_min_det is not None else 0.0
                )
            except Exception:
                pass
        if self._stroke_world:
            self._stroke_done = self._stroke_world
            self._stroke_done_normals = self._stroke_normals
            self._stroke_done_ratio = self._stroke_ratio
        self._stroke_pts = []
        self._stroke_world = []
        self._stroke_normals = []
        self._stroke_ratio = []
        self._stroke_strength = None
        self._stroke_field = None
        self._last_dab = None
        self._redraw()

    def _write_mesh(self, sel=None):
        """把「底面 + 笔刷位移」写回顶点 Z。

        sel=None 全量写回（初始化用）；否则只重算 sel 那部分顶点的 z——一笔只动一小片，
        没必要时时对整张网格做矩阵运算。
        注：foreach_get/foreach_set 只能整批读写、无法只给部分顶点，所以缓冲区仍是全量；
        省掉的是 O(N) 的 numpy 运算，在 512²（26 万顶点）上差别明显。
        x/y 从不改变，所以局部 z 只需第 2 行：local_z = m20*wx + m21*wy + m22*wz + m23。
        """
        if hasattr(self, "_muted_mods"):
            self._mute_overlays(True)  # 会话中途新加的叠加（例如刚点了 7）同样静音
        n = len(self.P)
        psi_term = self.psi if getattr(self, "_apply_height", True) else 0.0
        # 平网格上压低底噪，让笔迹读得出来；已有形状上的 delta 不要压，
        # 否则方向重采样的变化也会一起被削弱。
        gain = (1.0 if getattr(self, "_prior_mode", None) == "delta"
                else float(getattr(self, "base_gain", 1.0)))
        z_world = self.base_z + self.z_scale * (gain * self.phi_base + psi_term)

        buf = np.empty(n * 3, dtype=np.float32)
        self.mesh.vertices.foreach_get("co", buf)

        idx = np.arange(n) if sel is None else np.flatnonzero(sel)
        m2 = self.inv_world[2]
        buf[3 * idx + 2] = (
            m2[0] * self.coords[idx, 0] + m2[1] * self.coords[idx, 1]
            + m2[2] * z_world[idx] + m2[3]
        ).astype(np.float32)

        self.mesh.vertices.foreach_set("co", buf)
        self.mesh.update()
        # 让下一次 ray_cast 用到新几何（否则落点会一直用旧曲面）
        try:
            self.obj.update_tag()
        except Exception:
            pass
        bpy.context.view_layer.update()

    # ------------------------------------------------------------------
    # 状态栏 / 重绘 / 收尾
    # ------------------------------------------------------------------
    def _redraw(self):
        area = getattr(self, "area", None)
        if area is not None:
            area.tag_redraw()

    def _update_status(self, context):
        ws = getattr(context, "workspace", None)
        if ws is None:
            return
        sigma = self._sigma()
        tip = "subtract (dent)" if self._invert else "add (bump)"
        floor = "  ! at vertex-spacing lower bound" if 0.5 * self.brush_radius < self.spacing else ""
        mode = "  <- drag horizontally to resize" if self._size_mode else ""
        if getattr(self, "_driving", False):
            guide = f"guide = stroke (R {self.guide_radius:.2f}, direction ⟂ stroke)"
        else:
            guide = "guide = fixed sine curve"
        action = {"both": "height + direction", "direction": "direction only",
                  "height": "height only"}.get(self.channel, self.channel)
        det = getattr(self, "_last_min_det", None)
        det_txt = f"min det {det:.2f}" if det is not None else "min det --"
        msg = (
            f"Radius {self.brush_radius:.3f} | sigma={sigma:.4f}{floor}"
            f" | Strength {self.brush_value:+.2f} | {tip}{mode}"
            f" | channel {action} | overlay {'on' if self._overlay_on else 'off'} | {det_txt}"
            f" | {guide}"
            f"   |   C channel, D overlay, scroll / [ ] / F resize, Ctrl invert, RMB exit"
        )
        try:
            ws.status_text_set(msg)
        except Exception:
            pass

    def _clear_status(self, context):
        ws = getattr(context, "workspace", None)
        if ws is None:
            return
        try:
            ws.status_text_set(None)
        except Exception:
            pass

    def _remove_draw_handler(self):
        for attr, kind in (("_draw_handle", "POST_VIEW"), ("_hud_handle", "POST_PIXEL")):
            h = getattr(self, attr, None)
            if h is None:
                continue
            setattr(self, attr, None)
            try:
                bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
            except Exception:
                pass

    def _remove_timer(self):
        h = getattr(self, "_timer", None)
        if h is None:
            return
        self._timer = None
        try:
            bpy.context.window_manager.event_timer_remove(h)
        except Exception:
            pass

    def _stop_monitor(self):
        """关闭会话级资源监控并打印峰值（幂等：只关一次）。"""
        mon = getattr(self, "mon", None)
        if mon is None:
            return
        self.mon = None
        try:
            mon.__exit__(None, None, None)
        except ResourceExceedError:
            pass  # 超限已在 _sculpt_at_mouse 里报告过
        # 面板继续显示这次会话的最终峰值：monitor 留在 LIVE 里，只把 running 置 False
        publish("Live Sculpt", mon, False, **LIVE["cost"])
        print("\n[Warped GPIS Blender] Live sculpt resource usage peaks:")
        print(mon.summary())

    def _mute_overlays(self, on):
        """临时静音 / 恢复插件自己加的叠加修改器（WG_Overlay_*）。

        叠加修改器每次写回顶点都会被 depsgraph 重算，代价极大——实测 256² 点云单次
        2.9 s、512² 5.1 s（线框 0.23 s / 1.1 s），笔一拖就像死机。雕刻期间它们对落笔
        毫无用处（落点打的是真实曲面），所以整场静音，退出模式时按原状恢复。
        """
        obj = getattr(self, "obj", None)
        state = getattr(self, "_muted_mods", None)
        if obj is None or state is None:
            return
        from . import paper_look

        for mod in obj.modifiers:
            if not mod.name.startswith(paper_look._OVERLAY_PREFIX):
                continue
            if on:
                if mod.name not in state:
                    state[mod.name] = mod.show_viewport
                    mod.show_viewport = False
            elif mod.name in state:
                mod.show_viewport = state.pop(mod.name)

    def _teardown(self, context):
        """统一收尾：关监控线程、摘绘制回调与定时器、清状态栏（幂等）。"""
        self._stop_monitor()
        self._remove_draw_handler()
        self._remove_timer()
        self._remove_overlay_material()
        try:
            attr = self.mesh.color_attributes.get(LIVE_ATTR)
            if attr is not None:
                self.mesh.color_attributes.remove(attr)
        except Exception:
            pass
        self._clear_status(context)
        self._mute_overlays(False)
        BRUSH_STATE["active"] = False
        if _ACTIVE_SESSION["op"] is self:
            _ACTIVE_SESSION["op"] = None

    def _finish(self, context):
        self._teardown(context)
        self.report({"INFO"}, "Exited live sculpt mode")

    def cancel(self, context):
        # 被外部事件（如重载文件）打断时也要收尾，避免采样线程/绘制回调残留
        self._teardown(context)
