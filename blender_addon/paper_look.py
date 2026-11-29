"""
Warped GPIS Blender 工具 - 论文观感预设 + 视频渲染

作用（录制前点一下即可）：把当前场景套成论文插图那套观感 ——
纯白背景（相机光线看到白、光照环境压暗）+ 三点面光源 + 论文配色金属材质
+ 正交 3/4 视角 + `Standard` 视图变换，并把 3D 视图切到 Rendered、隐藏叠加层。
随后可直接用外部工具录屏；也可以直接让本模块把场景渲染成 MP4。

论文里有好几套效果，故本模块把观感拆成 4 个可选项，在 N 面板下拉即可（见下方预设表）：
    配色 PALETTES      论文出现过的 6 种材质颜色，外加一套「蓝(baseline)+铜(ours)」对比色
    视角 VIEWS         三分之四 / 正视 / 顶视
    背景 BACKGROUNDS   纯白（论文默认）/ 浅灰 / 深灰
    显示叠加 OVERLAYS  无 / 线框 / 剖面 / 点云
公共基础（三点光、正交相机、Standard 变换、无地板阴影）保持不变，四项叠加组合。

关键实测结论（本机 Blender 5.2.2 LTS）
--------------------------------------
- 引擎 ID 为 `BLENDER_EEVEE`（4.2 时代的 `BLENDER_EEVEE_NEXT` 已改名，写老名字会 TypeError）。
- EEVEE 支持世界着色器里的 `Light Path > Is Camera Ray`，所以论文那套「相机看到纯白、
  光照环境压暗」的白底方案在 EEVEE 下同样成立（实测四角 = (1.0,1.0,1.0)）。
- 默认视图变换是 AgX（会压暗高光、发灰），必须切 `Standard` 才与论文图一致。
- `Action.fcurves` 在 4.4+ 的 slotted Action 里已移除（5.2 实测 hasattr 为 False），
  须走 `action.layers[].strips[].channelbags[].fcurves`。
- `image_settings.file_format` 枚举被 `media_type` 过滤：`media_type='IMAGE'` 时
  FFMPEG 不在可选列表（报 `enum "FFMPEG" not found`），必须先设 `media_type='VIDEO'`。
- `ortho_scale` 作用于画面**长边**，16:9 下短边留白须再乘宽高比，否则物体被放大 1.78 倍。
- Blender 5.2 自带 Python 3.13 已内置 psutil / pynvml，资源峰值可直接采到。

关于「录屏」的边界（重要）
--------------------------
Blender 自身只能渲染**场景动画**（帧驱动的内容，如本模块的转台相机），
它渲染不出鼠标光标、菜单弹出和 N 面板操作。真正的「操作录屏」必须由 Blender 外部录制：
    ffmpeg -f gdigrab -framerate 30 -i desktop -c:v libx264 -crf 18 -pix_fmt yuv420p out.mp4
或直接用 Win+Alt+R / OBS。本模块的「渲染转台视频」负责的是前者，两者不要混为一谈。
"""

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy
from bpy.props import EnumProperty, PointerProperty
from bpy.types import Operator, PropertyGroup
from mathutils import Vector

from .resource_monitor import ResourceMonitor, publish

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
CONFIG = {
    # 光照方案的版本标记：面板会把它显示出来，也用来判断内存里的子模块是不是旧版
    "lighting": "studio_v2",
    # 输出：留空则自动落到 <blend 所在目录>/outputs/demo_video/；blend 未保存则退到临时目录
    "out_dir": "",
    "video_name": "warped_gpis_demo",

    "engine": "BLENDER_EEVEE",
    "resolution": (1920, 1080),
    "fps": 30,
    "seconds": 12.0,          # 转台视频时长；总帧数 = seconds * fps
    "samples": 64,            # EEVEE 时间性抗锯齿采样（渲染用）

    # 转台：相机绕 Z 轴匀速环绕。关掉则渲染静止画面（时长内冻结）
    "turntable": True,
    "turntable_degrees": 360.0,
    "turntable_start_deg": 0.0,

    # 论文白底世界：相机光线看到纯白，照明/反射走摄影棚渐变环境（setup_world）
    "env_gain": 1.0,
    # 三点柔光箱：距离拉远、面积加大、功率收敛。
    # 原来的 900 W 灯贴得近，金属表面只留下一条压曝的高光带，
    # 未受光的部分又因为环境接近全黑而糊成一片——改成远距柔光后过渡才连续。
    "lights": [
        ("Key",  (5.5, -4.8, 6.5), 250.0, 7.0, (1.00, 0.97, 0.93)),
        ("Fill", (-6.5, -3.2, 3.0), 80.0, 9.0, (0.90, 0.95, 1.00)),
        ("Rim",  (-2.2, 6.0, 5.2), 180.0, 6.0, (1.00, 1.00, 1.00)),
    ],

    # 材质：按对象名关键字匹配论文配色；匹配不到用 "default"
    # roughness 比第一版略高，避免镜面高光在 1080p 下被压成一条白线
    "palette": {
        "direct":  {"rgb": (0.38, 0.55, 0.82), "metallic": 1.0, "rough": 0.30},
        "warped":  {"rgb": (0.86, 0.42, 0.26), "metallic": 1.0, "rough": 0.32},
        "default": {"rgb": (0.82, 0.45, 0.28), "metallic": 0.9, "rough": 0.34},
    },

    "view_dir": (2.4, -2.4, 1.7),   # 论文的三分之四视角方向
    # 构图：正交尺寸 = 包围盒对角线 × frame_fill × 宽高比（ortho_scale 作用于长边）
    "frame_fill": 1.15,
    "hide_overlays": True,          # 录制时隐藏网格/坐标轴等叠加层，画面更干净

    # 渲染期间记录五资源峰值，超阈值即以退出码 86 硬退出（见 ResourceGuard）
    "report_resources": True,
}

# ---------------------------------------------------------------------------
# 观感预设：论文里真实出现过的几套效果，供 N 面板下拉选择
# ---------------------------------------------------------------------------
# 配色取自论文 Fig.8 / Fig.9 与 step27b_render.py 的实测参数，
# 三个数分别是 Principled BSDF 的 Base Color / Metallic / Roughness。
_PAPER_COLORS = {
    "copper":    ((0.86, 0.42, 0.26), 1.0, 0.32),   # ours 主色
    "steel":     ((0.38, 0.55, 0.82), 1.0, 0.30),   # stationary baseline
    "champagne": ((0.92, 0.68, 0.22), 0.9, 0.34),   # Marching Cubes 体数据
    "rose":      ((0.88, 0.34, 0.52), 0.4, 0.36),   # Arc 笔画
    "deepblue":  ((0.16, 0.42, 0.85), 0.7, 0.34),   # Vertical 笔画
    "magenta":   ((0.85, 0.28, 0.60), 0.5, 0.34),   # torus / 多曲线
}


def _mat(key):
    rgb, metallic, rough = _PAPER_COLORS[key]
    return {"rgb": rgb, "metallic": metallic, "rough": rough}


# 每个配色预设就是一个 palette 字典，键是"对象名关键字"，改对象名即可换色；
# 匹配不到任何关键字时用 "default"，所以只给 default 的预设 = 全场统一色。
# 这与 apply_materials() 里既有的匹配逻辑完全一致。
PALETTES = {
    "paper_pair": {
        "label": "Paper Pair · blue (baseline) + copper (ours)",
        "palette": {"direct": _mat("steel"), "warped": _mat("copper"), "default": _mat("copper")},
    },
    "copper": {"label": "Copper · ours primary", "palette": {"default": _mat("copper")}},
    "steel": {"label": "Steel · stationary baseline", "palette": {"default": _mat("steel")}},
    "champagne": {"label": "Champagne · Marching Cubes", "palette": {"default": _mat("champagne")}},
    "rose": {"label": "Rose · Arc stroke", "palette": {"default": _mat("rose")}},
    "deepblue": {"label": "Deep Blue · Vertical stroke", "palette": {"default": _mat("deepblue")}},
    "magenta": {"label": "Magenta · multi-curve", "palette": {"default": _mat("magenta")}},
}

# 与 blender_render.py 里的 VIEWS 同一套方向，论文的正视图即出自这里
VIEWS = {
    "three_quarter": {"label": "Three-quarter (paper default)", "dir": (2.4, -2.4, 1.7)},
    "front": {"label": "Front", "dir": (0.0, -1.0, 0.0)},
    "top": {"label": "Top", "dir": (0.0, 0.0, 1.0)},
}

# bg_rgb 是"相机光线看到的颜色"，env_gain 是渐变环境的亮度倍率。
# 论文全部用纯白；浅灰/深灰是为了让浅色或深色材质对比更清楚。
BACKGROUNDS = {
    "white": {"label": "White (paper default)", "bg_rgb": (1.0, 1.0, 1.0), "env_gain": 1.0},
    "light_gray": {"label": "Light gray", "bg_rgb": (0.62, 0.62, 0.65), "env_gain": 0.9},
    "dark_gray": {"label": "Dark gray", "bg_rgb": (0.11, 0.11, 0.13), "env_gain": 0.65},
}

OVERLAYS = {
    "none": {"label": "None"},
    "wireframe": {"label": "Wireframe"},
    "section": {"label": "Section (cut half, show interior)"},
    "points": {"label": "Point Cloud"},
}

DEFAULT_LOOK = {
    "palette": "paper_pair",
    "view": "three_quarter",
    "background": "white",
    "overlay": "none",
}

# CONFIG 是"本次生效的配置"，下游（输出路径 / 转台 / 渲染）都读它。
# BASE_CONFIG 是出厂基线，切换预设时从它出发派生，避免预设之间互相污染。
BASE_CONFIG = dict(CONFIG)


def build_config(look=None):
    """把 4 个预设合并进 BASE_CONFIG，返回一份新的生效配置（不改 BASE_CONFIG）。"""
    look = {**DEFAULT_LOOK, **(look or {})}
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CONFIG.items()}

    pal = PALETTES.get(look["palette"]) or PALETTES[DEFAULT_LOOK["palette"]]
    cfg["palette"] = {k: dict(v) for k, v in pal["palette"].items()}

    view = VIEWS.get(look["view"]) or VIEWS[DEFAULT_LOOK["view"]]
    cfg["view_dir"] = view["dir"]

    bg = BACKGROUNDS.get(look["background"]) or BACKGROUNDS[DEFAULT_LOOK["background"]]
    cfg["bg_rgb"] = bg["bg_rgb"]
    cfg["env_gain"] = bg["env_gain"]

    cfg["overlay"] = look["overlay"]
    cfg["look"] = look
    return cfg


MAX_CPU_THREADS = 8
RESOURCE_THRESHOLDS = {
    "rss_mb": 24000.0,
    "system_ram_used_mb": 28000.0,
    "gpu_memory_used_mb": 12000.0,
    "duration_s": 2400.0,
}
EXIT_CODE_RESOURCE = 86

_TAG = "[WarpedGPIS/PaperLook]"


def log(msg):
    print(f"{_TAG} {msg}")


# ---------------------------------------------------------------------------
# 1. 场景外观
# ---------------------------------------------------------------------------
def setup_world(env_gain=1.0, bg_rgb=(1.0, 1.0, 1.0)):
    """论文白底 + 摄影棚渐变环境。

    背景（相机光线）仍是纯白纸面；照明与反射走一张**沿世界 Z 上亮下暗的渐变**。
    原来非相机光线几乎是全黑（0.05），金属材质除了被灯直射的一条高光之外没有再
    可反射的东西，于是边缘直接溶进白背景、看起来像一块剪影。换成渐变环境后，
    金属表面能读到"天光 → 地平线 → 地面"的连续过渡，边缘和起伏都靠明度差显形，
    也不再需要近距离大功率灯去"打亮"。

    bg_rgb 换背景色（浅灰 / 深灰），env_gain 是整张渐变环境的亮度倍率。
    """
    world = bpy.data.worlds.get("PaperStudioWorld") or bpy.data.worlds.new("PaperStudioWorld")
    # 上一版建的世界叫 PaperWhiteWorld，改名后顺手清掉，避免 .blend 里越积越多
    old = bpy.data.worlds.get("PaperWhiteWorld")
    if old is not None:
        bpy.data.worlds.remove(old)

    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputWorld")

    # 相机光线：纯白纸面
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0)
    bg_cam.inputs[1].default_value = 1.0

    # 照明 / 反射：世界方向 Z → 渐变（下方暗地面，上方亮天光）
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    bg_env = nt.nodes.new("ShaderNodeBackground")

    stops = ramp.color_ramp.elements
    stops[0].position = 0.0
    stops[0].color = (0.055, 0.058, 0.068, 1.0)
    stops[1].position = 1.0
    stops[1].color = (1.0, 1.0, 1.0, 1.0)
    horizon = stops.new(0.52)
    horizon.color = (0.34, 0.35, 0.37, 1.0)
    bg_env.inputs[1].default_value = float(max(env_gain, 0.0))

    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    nt.links.new(ramp.outputs["Color"], bg_env.inputs[0])
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    bpy.context.scene.world = world
    return world


def _scene_objects():
    """当前场景的对象，顺带滤掉空槽。

    `_clear_paper_objects()` 用 `bpy.data.objects.remove` 删掉相机/光源后，
    **视图层**的对象列表在下一次 depsgraph 更新前可能残留空槽，直接取 `.type`
    会报 `'NoneType' object has no attribute 'type'`（实测第二次点「套用论文观感」
    或点完 4 再点 5 时必触发）。这里改走 scene.objects 并滤掉 None。
    """
    try:
        objs = list(bpy.context.scene.objects)
    except Exception:  # noqa: BLE001
        objs = list(bpy.data.objects)
    return [o for o in objs if o is not None]


# 被论文观感临时隐藏的场景灯光：[(object, hide_viewport, hide_render)]
_HIDDEN_LIGHTS = []


def _hide_other_lights():
    """论文观感要**接管**照明：把场景里其余灯光临时隐藏。

    否则 Blender 自带的 `Light` 或用户自己的灯会继续以原始功率打光，
    金属表面被其中一盏近距离灯打出一条过曝亮带，未受光的部分又沉下去，
    看起来就是"光直接劈到一边、另一边完全没有边界"。
    """
    names = {n for n, *_ in CONFIG["lights"]}
    for obj in _scene_objects():
        if obj.type != "LIGHT" or obj.name in names:
            continue
        _HIDDEN_LIGHTS.append((obj, obj.hide_viewport, obj.hide_render))
        obj.hide_viewport = True
        obj.hide_render = True


def _restore_other_lights():
    """恢复被上一轮论文观感隐藏的灯（重套观感 / 换预设时先还原再隐藏）。"""
    while _HIDDEN_LIGHTS:
        obj, hide_vp, hide_r = _HIDDEN_LIGHTS.pop()
        try:
            obj.hide_viewport = hide_vp
            obj.hide_render = hide_r
        except ReferenceError:
            pass


def _clear_paper_objects():
    """清掉本模块上次建的光源/相机/空物体，保证可重复点击。"""
    _restore_other_lights()
    names = [n for n, *_ in CONFIG["lights"]] + ["PaperCamTrack", "PaperCam"]
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)


def _add_area_light(name, loc, energy, size, color):
    lt = bpy.data.lights.new(name, type="AREA")
    lt.energy = energy
    lt.size = size
    lt.color = color
    obj = bpy.data.objects.new(name, lt)
    obj.location = loc
    obj.rotation_euler = Vector(loc).normalized().to_track_quat("Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(obj)
    return obj


def setup_lights():
    _hide_other_lights()
    for name, loc, energy, size, color in CONFIG["lights"]:
        _add_area_light(name, loc, energy, size, color)


def make_material(name, rgb, metallic, rough):
    """论文配色的金属材质。"""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    # 轻微清漆层提升质感（字段名随版本变化，安全回退）
    for coat in ("Coat Weight", "Clearcoat"):
        try:
            bsdf.inputs[coat].default_value = 0.2
            break
        except KeyError:
            continue
    return mat


def pick_palette_entry(obj_name):
    low = obj_name.lower()
    for key, entry in CONFIG["palette"].items():
        if key != "default" and key in low:
            return key, entry
    return "default", CONFIG["palette"]["default"]


def mesh_objects():
    """场景里的用户网格（滤掉叠加层与可视化布景）。

    `WG_Overlay_` 是观感预设自己的线框 / 剖面 / 点云；`WG_View_` 是 4/5/6 建的
    方向场、折叠扫描、前后对比布景。它们各有自己的材质与相机，既不该被论文配色
    重刷（方向色图会被刷掉），也不该参与包围盒（会把相机拉远到看不清）。
    """
    return [o for o in _scene_objects()
            if o.type == "MESH"
            and not o.name.startswith(_OVERLAY_PREFIX)
            and not o.name.startswith("WG_View_")]


def apply_materials():
    """按论文配色给每个网格换材质（按对象名关键字匹配）。"""
    n = 0
    for obj in mesh_objects():
        key, entry = pick_palette_entry(obj.name)
        mat = make_material(f"Paper_{obj.name}_{key}", entry["rgb"],
                            entry["metallic"], entry["rough"])
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for poly in obj.data.polygons:
            poly.use_smooth = True
        n += 1
    log(f"Materials applied: {n} mesh(es)")
    return n


# ---------------------------------------------------------------------------
# 显示叠加：线框 / 剖面 / 点云
# ---------------------------------------------------------------------------
# 三种都用"能真正进渲染"的修改器实现（视口叠加层是画不进 EEVEE/Cycles 的）：
#   线框 -> Wireframe 修改器（use_replace=False，曲面保留、线叠在上面）
#   剖面 -> 几何节点按位置删掉一半的面
#   点云 -> 几何节点泊松盘撒点 + 实例化小球（详见 _pointcloud_group）
# 统一用 _OVERLAY_PREFIX 命名，切换预设时先清掉上一批，避免叠加出怪东西。
_OVERLAY_PREFIX = "WG_Overlay_"
_GN_GROUP = "WG_PointCloud"
_GN_PTS = "WG_DistributePoints"
_GN_ICO = "WG_IcoSphere"
_GN_SETMAT = "WG_SetMaterial"
_SEC_GROUP = "WG_Section"
_SEC_CMP = "WG_CutCompare"
_SEC_DEL = "WG_DeleteGeometry"


def _clear_overlay():
    """摘掉上一次加的叠加修改器，保证反复切换预设干净可重复。"""
    for obj in _scene_objects():
        for mod in [m for m in obj.modifiers if m.name.startswith(_OVERLAY_PREFIX)]:
            obj.modifiers.remove(mod)


def _group_with_io(name):
    """建一个只有 Geometry 进 / Geometry 出的空节点组。"""
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    return ng


def _section_group(cut_x):
    """建（或复用）一个「按位置切掉一半」的几何节点组。

    不用布尔修改器：BOOLEAN(EXACT) 要求网格基本封闭，对一张开口的位移平面并不可靠
    ——实测同一场景一次完全没切、一次吐出满屏碎面。Blender 也没有 Bisect 修改器
    （`bpy.ops.mesh.bisect` 只是编辑模式算子）。按位置删面不挑网格，稳定可重复。
    """
    ng = _group_with_io(_SEC_GROUP)
    if _SEC_CMP not in ng.nodes:
        n_in = ng.nodes.new("NodeGroupInput")
        n_pos = ng.nodes.new("GeometryNodeInputPosition")
        n_sep = ng.nodes.new("ShaderNodeSeparateXYZ")
        n_cmp = ng.nodes.new("ShaderNodeMath")
        n_cmp.operation = "GREATER_THAN"
        n_cmp.name = _SEC_CMP
        n_del = ng.nodes.new("GeometryNodeDeleteGeometry")
        n_del.name = _SEC_DEL
        n_del.domain = "FACE"      # 按面心判定，切口正好落在网格线上，不会留锯齿
        n_del.mode = "ALL"
        n_out = ng.nodes.new("NodeGroupOutput")
        n_in.location, n_pos.location, n_sep.location = (-420, 0), (-420, -220), (-220, -220)
        n_cmp.location, n_del.location, n_out.location = (0, -220), (240, 0), (480, 0)
        ng.links.new(n_in.outputs["Geometry"], n_del.inputs["Geometry"])
        ng.links.new(n_pos.outputs["Position"], n_sep.inputs["Vector"])
        ng.links.new(n_sep.outputs["X"], n_cmp.inputs[0])
        ng.links.new(n_cmp.outputs["Value"], n_del.inputs["Selection"])
        ng.links.new(n_del.outputs["Geometry"], n_out.inputs["Geometry"])
    # 删掉「面心 X 大于 cut_x」的那一半，即保留 X 较小的一侧
    ng.nodes[_SEC_CMP].inputs[1].default_value = float(cut_x)
    return ng


def _socket(node, *names):
    """按名字取输入口，取不到就退回按位置取（不同 Blender 版本口名可能不同）。"""
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return node.inputs[0]


def _pointcloud_group(spacing, radius, material):
    """建（或复用）一个「Mesh -> 泊松盘撒点 -> 实例化小球 -> 指定材质」的节点组。

    两处都是踩过坑才这么写的：

    1) 不直接出点云、改成实例化真网格小球：EEVEE 渲几何节点生成的点云时
       **完全无视物体材质**——实测给点云黑自发光和红自发光，渲染结果逐位相同，
       都是 EEVEE 默认的灰。换成真网格小球再 Set Material，才走正常材质管线。

    2) 撒点用 `DistributePointsOnFaces`（POISSON）而非按顶点 `MeshToPoints`：
       按顶点撒点的疏密跟着网格细分走，128² 平面上点距 0.0156，而球半径会有
       0.2 量级，全部重叠糊成一整块实心色块。泊松盘由 `Distance Min` 直接定
       点距，与网格细分程度解耦，调一处就能得到"一颗颗分开的小球"。
    """
    ng = _group_with_io(_GN_GROUP)
    if _GN_PTS not in ng.nodes:
        n_in = ng.nodes.new("NodeGroupInput")
        n_pts = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
        n_pts.name = _GN_PTS
        n_pts.distribute_method = "POISSON"
        n_ico = ng.nodes.new("GeometryNodeMeshIcoSphere")
        n_ico.name = _GN_ICO
        n_ico.inputs["Subdivisions"].default_value = 1   # 20 面就够，点很小
        n_inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
        n_set = ng.nodes.new("GeometryNodeSetMaterial")
        n_set.name = _GN_SETMAT
        n_out = ng.nodes.new("NodeGroupOutput")
        n_in.location, n_pts.location = (-520, 0), (-320, 0)
        n_ico.location, n_inst.location = (-320, -260), (-100, 0)
        n_set.location, n_out.location = (140, 0), (380, 0)
        ng.links.new(n_in.outputs["Geometry"], n_pts.inputs["Mesh"])
        ng.links.new(n_pts.outputs["Points"], n_inst.inputs["Points"])
        ng.links.new(n_ico.outputs["Mesh"], n_inst.inputs["Instance"])
        ng.links.new(n_inst.outputs["Instances"], n_set.inputs["Geometry"])
        ng.links.new(n_set.outputs["Geometry"], n_out.inputs["Geometry"])
        # 泊松盘的密度上限：只由 Distance Min 控疏密，密度上限给大值免得先被它卡住
        _socket(n_pts, "Density Max").default_value = 1e6
    _socket(ng.nodes[_GN_PTS], "Distance Min", "Minimum Distance").default_value = \
        max(1e-5, float(spacing))
    ng.nodes[_GN_ICO].inputs["Radius"].default_value = max(1e-5, float(radius))
    if material is not None:
        ng.nodes[_GN_SETMAT].inputs["Material"].default_value = material
    return ng


def apply_overlay(objs, diag):
    """按 CONFIG["overlay"] 给网格加显示叠加。返回实际生效的种类。"""
    _clear_overlay()
    kind = CONFIG.get("overlay", "none")
    if kind == "none" or not objs:
        return "none"

    if kind == "wireframe":
        for obj in objs:
            mod = obj.modifiers.new(_OVERLAY_PREFIX + "Wire", "WIREFRAME")
            mod.thickness = max(1e-4, diag * 0.0035)
            mod.use_replace = False     # 曲面保留，线只是叠在上面
            mod.use_boundary = True
            mod.use_even_offset = True

    elif kind == "section":
        # 在「相机水平轴」上切：正交 3/4 视角下 X 轴就是画面横轴，切面正对镜头
        lo, hi = _bbox(objs)
        center = (lo + hi) * 0.5
        ng = _section_group(center.x)
        for obj in objs:
            mod = obj.modifiers.new(_OVERLAY_PREFIX + "Section", "NODES")
            mod.node_group = ng

    elif kind == "points":
        # 间距与球半径都按包围盒对角线取值，于是"点在画面里多大"只由比例决定、
        # 与物体尺寸和网格细分都无关（正交视图下物体占画面比例是常数）。
        # 像素直径 ≈ 比例 × 画面长边 / (frame_fill × 宽高比)：
        # 球半径 0.0085 → 1080p 上约 16 px，间距 0.030 → 约 30 px，分离可辨。
        mat = next((o.data.materials[0] for o in objs if o.data.materials), None)
        ng = _pointcloud_group(diag * 0.030, diag * 0.0085, mat)
        for obj in objs:
            mod = obj.modifiers.new(_OVERLAY_PREFIX + "Points", "NODES")
            mod.node_group = ng

    return kind


def _bbox(objs):
    lo = Vector((1e18, 1e18, 1e18))
    hi = Vector((-1e18, -1e18, -1e18))
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector((min(lo[i], w[i]) for i in range(3)))
            hi = Vector((max(hi[i], w[i]) for i in range(3)))
    return lo, hi


def bbox_diag_and_center(objs):
    lo, hi = _bbox(objs)
    return (hi - lo).length, (hi + lo) * 0.5


def setup_camera(center, ortho_scale):
    cam_data = bpy.data.cameras.new("PaperCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new("PaperCam", cam_data)
    bpy.context.scene.collection.objects.link(cam)

    target = bpy.data.objects.new("PaperCamTrack", None)
    target.location = center
    bpy.context.scene.collection.objects.link(target)

    cam.location = Vector(CONFIG["view_dir"]).normalized() * (ortho_scale * 3.0) + center
    con = cam.constraints.new(type="TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"

    bpy.context.scene.camera = cam
    return cam


def setup_render_settings():
    sc = bpy.context.scene
    try:
        sc.render.engine = CONFIG["engine"]
    except TypeError:
        sc.render.engine = "BLENDER_EEVEE_NEXT"   # 老版本回退
    if sc.render.engine.startswith("BLENDER_EEVEE"):
        try:
            sc.eevee.taa_render_samples = CONFIG["samples"]
        except AttributeError:
            pass
        for attr in ("use_raytracing", "use_shadows", "use_shadow_jitter_viewport"):
            try:
                setattr(sc.eevee, attr, True)
            except AttributeError:
                pass

    w, h = CONFIG["resolution"]
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.resolution_percentage = 100
    sc.render.fps = CONFIG["fps"]
    sc.render.film_transparent = False

    # 线程固定，避免渲染时挤占整机
    try:
        sc.render.threads_mode = "FIXED"
        sc.render.threads = MAX_CPU_THREADS
    except AttributeError:
        pass

    # 与论文图一致：Standard 视图变换（默认 AgX 会压暗高光、发灰）
    try:
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.look = "None"
        sc.view_settings.exposure = 0.0
    except TypeError as exc:
        log(f"View transform setup failed (keeping default): {exc}")
    return sc


def set_viewport_look():
    """3D 视图切 Rendered 着色、隐藏叠加层（录制前必做）。返回处理的视图数。"""
    screen = getattr(bpy.context, "screen", None)
    if screen is None:
        return 0
    n = 0
    for area in screen.areas:
        if area.type != "VIEW_3D":
            continue
        for space in area.spaces:
            if space.type != "VIEW_3D":
                continue
            space.shading.type = "RENDERED"
            if CONFIG["hide_overlays"]:
                try:
                    space.overlay.show_overlays = False
                    space.show_gizmo = False
                except AttributeError:
                    pass
            n += 1
    return n


def apply_paper_look(look=None):
    """总入口：把当前场景套成论文观感。可重复运行。返回 (cam, center, ortho)。

    look 是 4 个预设的选择（配色 / 视角 / 背景 / 显示叠加），None 表示用默认。
    每次调用都从 BASE_CONFIG 派生一份新的 CONFIG 并重绑到模块全局——因为下面的
    每个函数（世界、灯光、材质、相机、转台、渲染）都是运行时读 `CONFIG`，
    重绑全局即可让整条链路按新预设走，不必逐个改签名。
    """
    global CONFIG
    look = {**DEFAULT_LOOK, **(look or {})}
    CONFIG = build_config(look)

    _clear_paper_objects()
    # 先摘掉上一轮的叠加修改器再量包围盒：带修改器的 `bound_box` 是**求值后**的，
    # 残留的点云/线框修改器会让尺寸失真（实测 ortho_scale 从 5.85 跳到 21.8，
    # 物体被缩到几乎看不见）。
    _clear_overlay()
    setup_world(CONFIG["env_gain"], CONFIG["bg_rgb"])
    setup_lights()

    objs = mesh_objects()
    if objs:
        diag, center = bbox_diag_and_center(objs)
    else:
        log("No mesh in scene; applying world / light / camera settings only")
        diag, center = 3.0, Vector((0.0, 0.0, 0.0))

    # ortho_scale 作用于画面的长边，换算到「短边留白」需乘宽高比
    res_w, res_h = CONFIG["resolution"]
    ortho = max(3.0, diag * CONFIG["frame_fill"] * max(1.0, res_w / res_h))
    cam = setup_camera(center, ortho)
    apply_materials()
    kind = apply_overlay(objs, diag)
    setup_render_settings()
    n_vp = set_viewport_look()

    pal = PALETTES[look["palette"]]["label"]
    view = VIEWS[look["view"]]["label"]
    bg = BACKGROUNDS[look["background"]]["label"]
    ov = OVERLAYS[look["overlay"]]["label"]
    log(f"Paper look applied: palette[{pal}] view[{view}] background[{bg}] overlay[{ov}], "
        f"ortho_scale={ortho:.2f}, viewports in Rendered = {n_vp}")
    log(f"Overlay implementation: {kind} (none / wireframe / section / points)")
    return cam, center, ortho


# ---------------------------------------------------------------------------
# 2. 输出路径 / 转台 / 视频渲染
# ---------------------------------------------------------------------------
def output_dir(create=True):
    """输出目录：CONFIG 指定 > <blend 目录>/outputs/demo_video > 临时目录。

    `create=False` 供 N 面板的 draw() 用 —— draw 不应有建目录这类副作用。
    """
    raw = CONFIG.get("out_dir") or ""
    if raw:
        d = Path(bpy.path.abspath(raw))
    else:
        blend = bpy.data.filepath
        base = Path(blend).parent if blend else Path(tempfile.gettempdir())
        if not blend:
            log("The .blend is not saved; output falls back to a temp dir. "
                "Save the file into the project root first.")
        d = base / "outputs" / "demo_video"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def output_dir_label():
    """N 面板里显示的短路径（只取末三级），避免长路径撑爆面板。"""
    return "/".join(output_dir(create=False).parts[-3:])


def _iter_fcurves(action):
    """遍历 Action 的所有 fcurve。

    4.4 起 Action 改为 slotted 结构（layers / strips / channelbags），5.2 里
    `Action.fcurves` 已被移除，必须走新路径；这里同时兼容旧版。
    """
    legacy = getattr(action, "fcurves", None)
    if legacy is not None:
        for fc in legacy:
            yield fc
        return
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                for fc in bag.fcurves:
                    yield fc


def _orbit_dir(base, deg):
    """把水平方向按 deg 绕 Z 轴旋转，保持仰角。"""
    x, y, z = base
    a = math.radians(deg)
    return Vector((x * math.cos(a) - y * math.sin(a),
                   x * math.sin(a) + y * math.cos(a), z))


def setup_turntable(cam, center, radius):
    """相机绕 Z 轴匀速环绕（每帧打一个关键帧）。

    只打首末两帧的话，360° 的首末方向完全相同 ⇒ 线性插值出的是一条「静止不动」
    的曲线（实测 frame=1 与 frame=24 的相机坐标一模一样）；即便只转 180°，
    两帧之间线性插值走的也是穿过物体的弦线而非圆弧。逐帧打点才等价于圆周运动。
    """
    sc = bpy.context.scene
    frames = max(2, int(round(CONFIG["seconds"] * CONFIG["fps"])))
    sc.frame_start = 1
    sc.frame_end = frames

    base = Vector(CONFIG["view_dir"])
    a0 = CONFIG["turntable_start_deg"]
    a1 = a0 + CONFIG["turntable_degrees"]
    for i in range(frames):
        ang = a0 + (a1 - a0) * i / (frames - 1)
        cam.location = _orbit_dir(base, ang).normalized() * radius + center
        cam.keyframe_insert("location", frame=i + 1)

    n_fc = 0
    for fc in _iter_fcurves(cam.animation_data.action):
        fc.extrapolation = "CONSTANT"
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        n_fc += 1
    log(f"Turntable keyed per frame: {frames} keyframes ({n_fc} channels)")
    log(f"Turntable: {frames} frames / {CONFIG['fps']} fps = {frames / CONFIG['fps']:.1f} s, "
        f"{a0:.0f}° -> {a1:.0f}°")
    return frames


def setup_static():
    sc = bpy.context.scene
    frames = max(2, int(round(CONFIG["seconds"] * CONFIG["fps"])))
    sc.frame_start = 1
    sc.frame_end = frames
    log(f"Static shot: {frames} frames / {CONFIG['fps']} fps = {frames / CONFIG['fps']:.1f} s")
    return frames


def setup_ffmpeg_output(base_no_ext):
    sc = bpy.context.scene
    ims = sc.render.image_settings
    # 关键：`file_format` 枚举被 `media_type` 过滤，media_type 为 IMAGE 时
    # FFMPEG 根本不在可选列表里（实测报 "enum FFMPEG not found"）。必须先切 VIDEO。
    try:
        ims.media_type = "VIDEO"
    except (AttributeError, TypeError):
        pass
    ims.file_format = "FFMPEG"
    sc.render.ffmpeg.format = "MPEG4"
    sc.render.ffmpeg.codec = "H264"
    sc.render.ffmpeg.constant_rate_factor = "HIGH"
    try:
        sc.render.ffmpeg.ffmpeg_preset = "GOOD"
    except TypeError:
        pass
    sc.render.ffmpeg.audio_codec = "NONE"
    sc.render.use_file_extension = True
    sc.render.filepath = str(base_no_ext)


class ResourceGuard:
    """渲染期间的资源监控 + 超阈值硬退出。

    `ResourceMonitor` 的后台线程按 0.5 s 记录五资源峰值；`render_post`
    处理器每渲完一帧检查一次阈值。实测在处理器里 `raise` **不会**中断
    Blender 的 animation 渲染（只打印一行
    `Error in bpy.app.handlers.render_post[0]` 然后照常渲下一帧），
    因此超阈值时只能 `os._exit` 硬退出 —— 这正是项目硬约束要求的
    「超过阈值即终止执行」。退出码 86 表示触发了资源闸。
    """

    def __init__(self):
        self.mon = None
        self._summary = None

    def __enter__(self):
        self.mon = ResourceMonitor(interval=0.5, thresholds=RESOURCE_THRESHOLDS)
        self.mon.__enter__()
        bpy.app.handlers.render_post.append(self._on_frame)
        return self

    def _on_frame(self, scene, *args):
        try:
            self.mon.raise_if_exceeded()
        except Exception as exc:  # noqa: BLE001
            try:
                bpy.app.handlers.render_post.remove(self._on_frame)
            except ValueError:
                pass
            log(f"!! {exc}")
            log(f"!! Render aborted by resource hard limit, exit code {EXIT_CODE_RESOURCE}")
            print(self.mon.summary(), flush=True)
            sys.stdout.flush()
            os._exit(EXIT_CODE_RESOURCE)

    def __exit__(self, *exc_info):
        if self.mon is None:
            return False
        try:
            bpy.app.handlers.render_post.remove(self._on_frame)
        except ValueError:
            pass
        try:
            suppressed = self.mon.__exit__(*exc_info)
        except Exception as exc:  # noqa: BLE001
            log(f"!! Render finished but peaks exceeded thresholds: {exc}")
            suppressed = True
        self._summary = self.mon.summary()   # 峰值在 __exit__ 里算好，这里留存文本
        return suppressed

    def report(self):
        if not CONFIG.get("report_resources") or self._summary is None:
            return
        log(f"Five-resource peaks (sampled 0.5 s; thresholds {RESOURCE_THRESHOLDS}):")
        print(self._summary)


def render_video():
    """按 CONFIG 的输出路径渲染成 MP4，并把帧号后缀归一成干净文件名。"""
    out = output_dir()
    name = CONFIG["video_name"]
    base = out / name

    setup_ffmpeg_output(base)
    sc = bpy.context.scene
    log(f"Rendering: frames {sc.frame_start}..{sc.frame_end}, "
        f"{sc.render.resolution_x}x{sc.render.resolution_y} @ {sc.render.fps}fps")

    guard = ResourceGuard()
    t0 = time.time()
    with guard:
        bpy.ops.render.render(animation=True)
    dt = time.time() - t0
    guard.report()
    # 把这次渲染的峰值交给 N 面板的 Resources 块，和雕刻用同一套读数
    try:
        publish("Render Turntable", guard.mon, False,
                frames=sc.frame_end - sc.frame_start + 1, seconds=round(dt, 1))
    except Exception:  # noqa: BLE001 - 面板显示失败不能影响出片
        pass

    # Blender 对 FFmpeg 输出会写成 "<filepath><start>-<end>.mp4"，这里归一到 name.mp4
    final = out / f"{name}.mp4"
    candidates = sorted(out.glob(f"{name}*.mp4"), key=lambda p: p.stat().st_mtime)
    if candidates:
        produced = candidates[-1]
        if produced != final:
            if final.exists():
                final.unlink()
            produced.replace(final)
    if not final.exists():
        log(f"Render finished but no output file found; check {out}")
        return None
    size = final.stat().st_size
    shown = f"{size / 1024:.0f} KB" if size < 1e6 else f"{size / 1e6:.1f} MB"
    log(f"Done: {final} ({shown}, {dt:.1f} s)")
    return final


# ---------------------------------------------------------------------------
# 3. 预设的下拉框（挂在 Scene 上，供 N 面板选择）
# ---------------------------------------------------------------------------
def _items(table):
    """把预设表变成 EnumProperty 的 items（dict 保序，故下拉顺序即表内顺序）。"""
    return [(k, v["label"], v.get("desc", "")) for k, v in table.items()]


def _on_look_change(self, context):
    """下拉框一改就即时生效。

    只在「观感已经套过一次」时才重套（以场景里有没有 PaperCam 判断）：否则用户刚打开
    文件、只是先把预设挑好，就会被凭空塞进一堆相机和灯，反而碍事。

    回调里只走 bpy.data 接口（建立方体的 `_make_cutter` 也是手搓的），不跑任何
    `bpy.ops.*` —— 属性回调的上下文很不可靠，跑算子容易 poll 失败。
    """
    if bpy.data.objects.get("PaperCam") is None:
        return
    try:
        apply_paper_look(self.as_dict())
    except Exception as exc:  # noqa: BLE001
        log(f"Re-applying look after preset change failed: {exc}")


class WARPEDGPIS_PG_look(PropertyGroup):
    """论文观感的 4 个预设选择。"""

    palette: EnumProperty(name="Palette", items=_items(PALETTES),
                          default=DEFAULT_LOOK["palette"], update=_on_look_change,
                          description="Material palettes used in the paper")
    view: EnumProperty(name="View", items=_items(VIEWS),
                       default=DEFAULT_LOOK["view"], update=_on_look_change,
                       description="Camera direction; same set as VIEWS in blender_render.py")
    background: EnumProperty(name="Background", items=_items(BACKGROUNDS),
                             default=DEFAULT_LOOK["background"], update=_on_look_change,
                             description="Background color seen by camera rays (white by default)")
    overlay: EnumProperty(name="Overlay", items=_items(OVERLAYS),
                          default=DEFAULT_LOOK["overlay"], update=_on_look_change,
                          description="Wireframe / section / point cloud; all render for real")

    def as_dict(self):
        return {"palette": self.palette, "view": self.view,
                "background": self.background, "overlay": self.overlay}


def register_settings():
    """把 4 个下拉框挂到 Scene 上。"""
    if not hasattr(bpy.types.Scene, "warped_gpis_look"):
        bpy.types.Scene.warped_gpis_look = PointerProperty(type=WARPEDGPIS_PG_look)


def unregister_settings():
    if hasattr(bpy.types.Scene, "warped_gpis_look"):
        del bpy.types.Scene.warped_gpis_look


def look_from_context(context):
    """读当前面板选择；没有（如无头脚本）则返回 None，走默认预设。"""
    scene = getattr(context, "scene", None) if context is not None else None
    if scene is None:
        scene = getattr(bpy.context, "scene", None)
    pg = getattr(scene, "warped_gpis_look", None)
    return pg.as_dict() if pg is not None else None


# ---------------------------------------------------------------------------
# 4. Operator
# ---------------------------------------------------------------------------
class OBJECT_OT_warped_gpis_paper_look(Operator):
    """一键把当前场景套成论文插图观感（录制前点这个）。"""

    bl_idname = "object.warped_gpis_paper_look"
    bl_label = "Apply Paper Look (pre-recording)"
    bl_description = ("Apply the presets selected in the N-panel: background + three-point light "
                      "+ paper-color materials + orthographic view + Standard view transform, "
                      "switch the 3D view to Rendered and hide overlays")

    def execute(self, context):
        apply_paper_look(look_from_context(context))
        self.report({"INFO"}, "Paper look applied; 3D view switched to Rendered, ready to record")
        return {"FINISHED"}


class OBJECT_OT_warped_gpis_render_video(Operator):
    """套用观感并按 CONFIG 的路径把场景渲染成 MP4。"""

    bl_idname = "object.warped_gpis_render_video"
    bl_label = "Render Turntable Video"
    bl_description = "EEVEE + FFmpeg H.264, output to <blend dir>/outputs/demo_video/"

    def execute(self, context):
        try:
            cam, center, ortho = apply_paper_look(look_from_context(context))
            if CONFIG["turntable"]:
                setup_turntable(cam, center, ortho * 3.0)
            else:
                setup_static()
            path = render_video()
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, f"Render failed: {exc}")
            return {"CANCELLED"}
        if path:
            self.report({"INFO"}, f"Saved to {path}")
        return {"FINISHED"}


class OBJECT_OT_warped_gpis_viewport_shading(Operator):
    """在 Rendered / Material Preview / Solid 之间切换所有 3D 视口。

    论文的观感（白底、三点光、金属材质）只有 Rendered 才看得到；而雕刻本身在 Solid
    下最跟手。把这个开关放在面板里，就不用每次去右上角找那个小球：
    "7. Apply Paper Look" 之后自动是 Rendered，想退回快一点的着色点 Solid 即可，
    两种着色下都能继续用 3 / 3b 雕刻。
    """

    bl_idname = "object.warped_gpis_viewport_shading"
    bl_label = "Viewport Shading"
    bl_description = ("Switch every 3D viewport between Rendered (paper look), "
                      "Material Preview and Solid")
    bl_options = {"REGISTER"}

    mode: EnumProperty(
        name="Shading",
        items=[
            ("rendered", "Rendered", "Full lighting and materials - required for the paper look"),
            ("material", "Material Preview", "Materials only, studio HDRI, no scene lights"),
            ("solid", "Solid", "Fast solid shading - best sculpting responsiveness"),
        ],
        default="rendered",
    )

    def execute(self, context):
        screen = getattr(context, "screen", None)
        if screen is None:
            self.report({"WARNING"}, "No active screen; shading was not changed")
            return {"CANCELLED"}
        n = 0
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                try:
                    space.shading.type = self.mode.upper()
                    n += 1
                except (AttributeError, TypeError):
                    pass
        if n == 0:
            self.report({"WARNING"}, "No 3D viewport found; shading was not changed")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Viewport shading: {self.mode} ({n} viewport{'s' if n > 1 else ''})")
        return {"FINISHED"}


classes = [
    WARPEDGPIS_PG_look,
    OBJECT_OT_warped_gpis_paper_look,
    OBJECT_OT_warped_gpis_render_video,
    OBJECT_OT_warped_gpis_viewport_shading,
]
