"""
Warped GPIS Blender 工具 - 插件入口

安装方式：
1. 安装包必须是 blender_addon/warped_gpis.zip（根目录内含 warped_gpis/ 文件夹）；
2. 在 Blender 中 Edit -> Preferences -> Add-ons -> Install...；
3. 选择该 zip 并安装（注意：不要选本文件 __init__.py，
   Blender 的安装对话框只收 *.py 和 *.zip，且对单个 .py 只会平铺复制那一个文件，
   多文件插件必须走 zip）；
4. 勾选 "Object: Warped GPIS Tool" 启用。

使用方式：
- 3D Viewport 侧边栏（N 面板）-> "Warped GPIS" 标签
- 1. 生成平面 -> 2. 雕刻 SCNoise（一次性出图）/ 3. 实时雕刻模式（交互）
- 3 的笔刷操作：左键涂抹；滚轮 或 [ ] 或 长按 F 横向拖动 改笔刷大小；
  Ctrl + 左键 反向（下压）；C 切换通道（高度+方向 / 仅方向 / 仅高度）；
  D 开关实时方向叠加；中键仍可转视角；右键 / Esc 退出。
  视口里的橙色光圈 = 笔刷实际影响范围，青色虚线环 = guide 影响半径 R。
  画出来的笔迹本身就是 curve-warp 的引导折线：青色亮线 = 当前笔迹，两侧细线 = 影响边界，
  短刻度 = 该处纹理被拉伸的轴（长度随拉伸比增大）。笔往哪走，纹理就往那个方向拉。
  默认把方向色带实时铺在网格上（hue=方向、亮度=拉伸比），左下角 HUD 同时给出
  s / R / min det / 覆盖面积；录屏时不开旁白也能读。
- 4. 显示方向场（读最后一笔；没有笔迹才退回正弦）-> 5. 折叠扫描 -> 6. 前后对比
  4 会在网格上画色图、引导线、±R 影响边界，并附一行图例。
- 7. 套用论文观感（录制前）-> 用外部工具录屏，或 8. 渲染转台视频直接出 MP4
  7 之前可在面板里挑「配色 / 视角 / 背景 / 叠加」四个预设，组合出论文里不同图的效果；
  套用一次之后再改下拉框会即时重套，方便边看边挑。
"""

import bmesh
import bpy

from . import field_view
from . import modal_operator
from . import paper_look
from . import resource_monitor

bl_info = {
    "name": "Warped GPIS Tool",
    "author": "Warped GPIS Team",
    "version": (0, 4, 7),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Warped GPIS",
    "description": "Interactive sculpting on stochastic GPIS surfaces with warping.",
    "category": "Object",
    "support": "TESTING",
}


EXPECTED_LIGHTING = "studio_v2"


def _op_available(idname):
    """该算子是否已经注册（形如 "object.warped_gpis_viewport_shading"）。

    面板每帧重绘，而重装插件时 Blender 只重载顶层的 __init__.py，子模块往往还是
    旧版。旧版 paper_look 里没有 shading 算子，直接 layout.operator() 会找不到算子
    抛异常，并把**后面所有内容**一起截掉——看起来就像"7/8 和资源块没了"。
    先用这个函数问一句，再把不属于本版的按钮换成一行重启提示。

    注意不能用 `getattr(bpy.ops.object, name)` 判断：bpy.ops 对任何名字都会返回
    一个算子包装器（实测不存在的名字也返回非 None），只能查已注册的 RNA 类。
    """
    mod, _, name = idname.partition(".")
    return hasattr(bpy.types, f"{mod.upper()}_OT_{name}")


class WARPEDGPIS_PT_panel(bpy.types.Panel):
    bl_label = "Warped GPIS"
    bl_idname = "WARPEDGPIS_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Warped GPIS"

    def draw(self, context):
        layout = self.layout
        # 面板绝不能因为某一项出错就整块消失：出问题时至少把错误写出来，
        # 资源块也照常画（它只读采样结果，和上面的按钮无关）。
        try:
            self._draw_body(context)
        except Exception as exc:  # noqa: BLE001
            print(f"[WarpedGPIS] panel draw failed: {exc!r}")
            layout.label(text=f"Panel error: {exc}"[:110], icon="ERROR")
        try:
            _draw_resources(layout)
        except Exception as exc:  # noqa: BLE001
            layout.label(text=f"Resources error: {exc}"[:110], icon="ERROR")

    def _draw_body(self, context):
        layout = self.layout
        # 一行版本自检：装完没重启时，这里会显示旧光照名，一眼就能看出来
        marker = ""
        if isinstance(getattr(paper_look, "CONFIG", None), dict):
            marker = paper_look.CONFIG.get("lighting", "")
        ver = "%d.%d.%d" % bl_info["version"]
        if marker == EXPECTED_LIGHTING:
            layout.label(text=f"v{ver} · lighting {marker}", icon="INFO")
        else:
            layout.label(text=f"v{ver} loaded, but lighting = {marker or 'older build'}",
                         icon="ERROR")
            layout.label(text="Quit Blender completely, then reopen it")

        layout.operator("mesh.warped_gpis_add_plane", text="1. Add Plane")
        layout.operator("object.warped_gpis_sculpt", text="2. Sculpt SCNoise")
        layout.operator("object.warped_gpis_sculpt_modal", text="3. Live Sculpt (height + direction)")
        op = layout.operator("object.warped_gpis_sculpt_modal", text="3b. Direction-Only Brush")
        op.channel = "direction"

        state = modal_operator.BRUSH_STATE
        if state.get("active"):
            ch = {"both": "height+direction", "direction": "direction only",
                  "height": "height only"}.get(state.get("channel", "both"), "?")
            layout.label(
                text=f"Sculpting  R {state['radius']:.3f} / σ {state['sigma']:.4f}", icon="INFO")
            layout.label(text=f"Channel: {ch} · overlay {'on' if state.get('overlay') else 'off'}",
                         icon="ORIENTATION_GIMBAL")
            layout.label(text="C channel · D overlay · right-click / Esc to exit", icon="X")
        else:
            layout.label(text="Brush: scroll / [ ] / hold F to resize · C channel", icon="INFO")
            layout.label(text="Stroke path = warp guide (direction ⟂ stroke)",
                         icon="ORIENTATION_NORMAL")
            layout.label(text="Live overlay: hue = direction, brightness = stretch", icon="COLOR")

        box = self.layout.box()
        box.label(text="Direction & Evidence", icon="ORIENTATION_GIMBAL")
        row = box.row(align=True)
        row.operator("object.warped_gpis_direction_overlay", text="4. Show Direction Field")
        row.operator("object.warped_gpis_direction_overlay", text="Hide").clear = True
        box.label(text="Uses your last stroke · hue = direction, brightness = stretch", icon="COLOR")
        box.label(text="Orange = guide · thin lines = influence boundary R",
                  icon="ORIENTATION_NORMAL")
        box.operator("object.warped_gpis_fold_sweep", text="5. Fold Stress Sweep")
        box.operator("object.warped_gpis_compare_rig", text="6. Before / After Rig")

        box = self.layout.box()
        box.label(text="Viewport Shading", icon="RESTRICT_RENDER_OFF")
        if _op_available("object.warped_gpis_viewport_shading"):
            row = box.row(align=True)
            op = row.operator("object.warped_gpis_viewport_shading", text="Rendered")
            op.mode = "rendered"
            op = row.operator("object.warped_gpis_viewport_shading", text="Material")
            op.mode = "material"
            op = row.operator("object.warped_gpis_viewport_shading", text="Solid")
            op.mode = "solid"
            box.label(text="Sculpt in Rendered to see the paper look while painting", icon="INFO")
        else:
            box.label(text="Quit Blender completely, then reopen it", icon="ERROR")
            box.label(text="The loaded add-on modules are from the previous version")

        box = self.layout.box()
        box.label(text="Paper Look / Recording", icon="MATERIAL")

        # 论文里出现过的几套效果，先在这里挑，再点 7 套用（改下拉框时会即时重套）
        pg = getattr(context.scene, "warped_gpis_look", None)
        if pg is not None:
            box.prop(pg, "palette", text="Palette")
            box.prop(pg, "view", text="View")
            box.prop(pg, "background", text="Background")
            box.prop(pg, "overlay", text="Overlay")

        col = box.column(align=True)
        if _op_available("object.warped_gpis_paper_look"):
            col.operator("object.warped_gpis_paper_look",
                         text="7. Apply Paper Look (pre-recording)")
        if _op_available("object.warped_gpis_render_video"):
            col.operator("object.warped_gpis_render_video", text="8. Render Turntable Video")
        cfg = paper_look.CONFIG
        box.label(text=f"{cfg['resolution'][0]}x{cfg['resolution'][1]} @ {cfg['fps']}fps",
                  icon="FILE_MOVIE")
        box.label(text=f"Output: {paper_look.output_dir_label()}", icon="FILE_FOLDER")


def _mb(value):
    """MB 数值 → 紧凑的 "812 MB" / "14.8 GB"。"""
    if value is None:
        return "-"
    return f"{value:.0f} MB" if value < 1024 else f"{value / 1024:.1f} GB"


def _pair(used, total):
    """已用 / 总量，统一换算到 GB。"""
    if used is None:
        return "-"
    if total is None:
        return _mb(used)
    return f"{used / 1024:.1f}/{total / 1024:.1f} GB"


def _draw_resources(layout):
    """资源占用块：实时值 + 峰值 + 阈值，数据来自后台 20 Hz 采样线程。

    这里只读 `resource_monitor.LIVE` 里已经采好的数，不现场调 psutil/NVML——
    N 面板每帧都会重绘，放在 draw 里采样会明显拖慢 UI。
    """
    rm = resource_monitor.LIVE
    box = layout.box()
    label = rm["label"]
    if label:
        title = f"Resources · {label} · {'running' if rm['running'] else 'final'}"
    else:
        title = "Resources · idle"
    box.label(text=title, icon="TIME")

    if not resource_monitor.HAS_PSUTIL:
        # Blender 自带的 Python 默认没有 psutil，缺了它所有采样都是 None，
        # 面板只会显示一片 "-"。这里直接把修复命令写出来。
        box.label(text="psutil missing - resource sampling disabled", icon="ERROR")
        box.label(text='python.exe -m pip install psutil nvidia-ml-py')

    mon = rm["monitor"]
    if mon is None:
        box.label(text="Run 2 / 3 to collect resource data")
        return

    last, peak, elapsed = mon.live()
    cost = rm["cost"]
    if last is not None:
        box.label(text=f"Elapsed {elapsed:.1f} s   CPU {_pct(last.cpu_percent_total)}"
                       f"   Threads {last.thread_count if last.thread_count is not None else '-'}")
        box.label(text=f"RSS {_mb(last.rss_mb)}   VMS {_mb(last.vms_mb)}")
        box.label(text=f"System RAM {_pair(last.system_ram_used_mb, last.system_ram_total_mb)}"
                       f"   GPU mem {_pair(last.gpu_memory_used_mb, last.gpu_memory_total_mb)}")
        box.label(text=f"GPU util {_pct(last.gpu_utilization)}")

    # 单笔成本：实时雕刻才有；一次性雕刻只有顶点数；转台渲染给帧数与总时长
    if cost.get("frames"):
        secs = max(float(cost.get("seconds") or 0.0), 1e-6)
        box.label(text=f"Frames {cost['frames']}   {secs:.1f} s"
                       f"   {cost['frames'] / secs:.1f} fps")
    elif cost.get("dab_ms") is not None:
        avg = cost.get("dab_avg_ms") or cost["dab_ms"]
        fps = 1000.0 / avg if avg > 0 else 0.0
        box.label(text=f"Dab {cost['dab_ms']:.1f} ms   avg {avg:.1f} ms"
                       f"   {cost.get('dabs', 0)} dabs   {fps:.0f} fps")
    elif cost.get("verts"):
        box.label(text=f"Vertices {cost['verts']}")

    box.label(text=f"Peaks   CPU {_pct(peak.cpu_percent_max, normalized=True)}"
                   f"   RSS {_mb(peak.rss_mb_max)}   SysRAM {_mb(peak.system_ram_used_mb_max)}"
                   f"   VRAM {_mb(peak.gpu_memory_used_mb_max)}")

    th = mon.thresholds
    limit_s = f"   Time {th['duration_s']:.0f} s" if th.get("duration_s") else ""
    box.label(text=f"Limits  RSS {_mb(th.get('rss_mb'))}   VMS {_mb(th.get('vms_mb'))}")
    box.label(text=f"        SysRAM {_mb(th.get('system_ram_used_mb'))}"
                   f"   VRAM {_mb(th.get('gpu_memory_used_mb'))}{limit_s}")
    if mon.exceeded is not None:
        box.label(text=f"EXCEEDED: {mon.exceeded}"[:120], icon="ERROR")


def _pct(value, normalized=False):
    """百分比；normalized 时把多核原始值换算到「占全部逻辑核」。"""
    if value is None:
        return "-"
    if normalized:
        value = value / max(1, resource_monitor.LOGICAL_CORES)
    return f"{value:.1f}%"


class MESH_OT_warped_gpis_add_plane(bpy.types.Operator):
    bl_idname = "mesh.warped_gpis_add_plane"
    bl_label = "Add Warped GPIS Plane"
    bl_options = {"REGISTER", "UNDO"}

    # 128² 顶点间距 0.0156、单笔 2.4ms；256² 间距 0.0078、单笔 9ms（约 110fps）。
    # 默认取 256，细粒度雕刻的笔刷可以做到 128² 的一半大小；想更细可以填 512
    # （间距 0.0039、单笔 34ms，代价是进入模式时要多等约 4 秒算先验噪声）。
    resolution: bpy.props.IntProperty(name="Resolution", default=256, min=16, max=512)

    def execute(self, context):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0, 0, 0))
        obj = context.active_object
        obj.name = "WarpedGPIS_Plane"

        # 细分到目标分辨率。
        # 注意：不能用 bpy.ops.mesh.subdivide —— 它的 number_cuts 硬上限是 100，
        # 传 resolution-1 会被**悄悄截断**（要 128 只会得到 102x102，要 512 还是
        # 102x102），直接卡死雕刻的细粒度上限。改用 bmesh 细分，真正切到
        # resolution x resolution。
        mesh = obj.data
        bm = bmesh.new()
        bm.from_mesh(mesh)
        # bmesh 的 cuts 是"插入的点数"，每条边会被切成 cuts+1 段，于是每边有
        # cuts+2 个顶点；想得到 resolution x resolution 就要 cuts = resolution - 2。
        bmesh.ops.subdivide_edges(
            bm, edges=bm.edges[:], cuts=max(1, self.resolution - 2), use_grid_fill=True
        )
        bm.to_mesh(mesh)
        bm.free()

        # 保证每个顶点有初始 z = 0
        for v in mesh.vertices:
            v.co.z = 0.0
        mesh.update()

        n = len(mesh.vertices)
        side = int(round(n ** 0.5))
        if side * side != n:
            self.report({"WARNING"}, f"Subdivision anomaly: {n} vertices is not a square grid")
        self.report({"INFO"}, f"Created {side}x{side} plane ({n} vertices)")
        return {"FINISHED"}


classes = [
    WARPEDGPIS_PT_panel,
    MESH_OT_warped_gpis_add_plane,
    modal_operator.OBJECT_OT_warped_gpis_sculpt,
    modal_operator.OBJECT_OT_warped_gpis_sculpt_modal,
] + field_view.classes + paper_look.classes


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    # 重装插件时 Blender 只重载顶层的 __init__.py，sys.modules 里往往还留着**旧版**的
    # 子模块。新版面板会引用旧版里不存在的算子（shading / register_settings），
    # 这里统一提示一句"请彻底退出 Blender 再打开"，而不是让面板静默缺项。
    stale = []
    if not hasattr(paper_look, "register_settings"):
        stale.append("look presets")
    if not hasattr(paper_look, "OBJECT_OT_warped_gpis_viewport_shading"):
        stale.append("viewport shading")
    marker = (getattr(paper_look, "CONFIG", None) or {}).get("lighting")
    if marker != EXPECTED_LIGHTING:
        stale.append(f"lighting ({marker or 'older build'})")
    if stale:
        print(f"[WarpedGPIS] The loaded submodules are from a previous version "
              f"(missing: {', '.join(stale)}). Quit Blender completely and reopen it "
              f"so the new files are picked up.")
    if not hasattr(paper_look, "register_settings"):
        return
    paper_look.register_settings()


def unregister():
    if hasattr(paper_look, "unregister_settings"):
        paper_look.unregister_settings()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
