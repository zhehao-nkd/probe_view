import streamlit as st
import numpy as np
import vedo
from vedo import shapes
from brainrender import Scene
from scipy.spatial.transform import Rotation as R
import os

# ------------------ 功能函数 (与之前相同) ------------------

def stereotaxic_to_ccf(ml, ap, dv):
    """将立体定位坐标 (mm) 转换为 CCF 坐标 (µm)。"""
    bregma_ccf = np.array([5400, 0, 5700])
    ml_um, ap_um, dv_um = ml * 1000, ap * 1000, dv * 1000
    ccf_x = bregma_ccf[0] + ap_um
    ccf_y = bregma_ccf[1] - dv_um
    ccf_z = bregma_ccf[2] + ml_um
    return np.array([ccf_x, ccf_y, ccf_z])

def create_multishank_probe(tip_position, entry_position, probe_params):
    """根据参数创建多shank探针的3D模型。"""
    initial_vector = np.array([0, 1, 0])
    target_vector = entry_position - tip_position
    if np.linalg.norm(target_vector) == 0:
        target_vector = initial_vector
    else:
        target_vector = target_vector / np.linalg.norm(target_vector)
    rotation, _ = R.align_vectors([target_vector], [initial_vector])
    
    probe_actors = []
    n_shanks = probe_params['n_shanks']
    shank_spacing = probe_params['shank_spacing']
    shank_width = probe_params['shank_width']
    shank_length = probe_params['shank_length']
    start_x = - (n_shanks - 1) / 2.0 * shank_spacing

    for i in range(n_shanks):
        shank_x_offset = start_x + i * shank_spacing
        local_verts = np.array([
            [-shank_width / 2, 0, 0], [shank_width / 2, 0, 0],
            [shank_width / 2, shank_length, 0], [-shank_width / 2, shank_length, 0],
        ])
        local_verts[:, 0] += shank_x_offset
        faces = [[0, 1, 2], [0, 2, 3]]
        rotated_verts = rotation.apply(local_verts)
        world_verts = rotated_verts + tip_position
        shank_mesh = vedo.Mesh([world_verts, faces]).c("gray").lighting("metallic")
        probe_actors.append(shank_mesh)

        n_sites = probe_params['n_sites_per_shank']
        site_spacing = probe_params['site_spacing']
        site_radius = probe_params['site_radius']
        
        for j in range(n_sites):
            site_y_pos = 30 + j * site_spacing
            local_pos = np.array([shank_x_offset, site_y_pos, 1])
            rotated_pos = rotation.apply(local_pos)
            world_pos = rotated_pos + tip_position
            rotated_normal = rotation.apply(np.array([0,0,1]))
            site_cylinder = shapes.Cylinder(
                pos=world_pos, r=site_radius, height=1, axis=rotated_normal
            ).c("darkred")
            probe_actors.append(site_cylinder)
            
    return vedo.Assembly(probe_actors)

# ------------------ Streamlit 应用界面 ------------------

st.set_page_config(layout="wide")
st.title("🧠 探针植入3D可视化工具")

# --- 侧边栏：用户输入 ---
with st.sidebar:
    st.header("植入参数设置")

    # 目标脑区
    target_region = st.text_input("目标脑区 (官方缩写)", "STR")

    # 探针尖端坐标
    st.subheader("探针尖端坐标 (mm)")
    c1, c2, c3 = st.columns(3)
    with c1:
        probe_tip_ap = st.number_input("AP", value=0.5, step=0.1, format="%.1f")
    with c2:
        probe_tip_ml = st.number_input("ML", value=1.5, step=0.1, format="%.1f")
    with c3:
        probe_tip_dv = st.number_input("DV", value=-3.5, step=0.1, format="%.1f")

    # 植入角度
    st.subheader("植入角度 (°)")
    c1, c2 = st.columns(2)
    with c1:
        ml_angle = st.number_input("冠状面 (ML) 倾角", value=10.0, step=0.5, format="%.1f")
    with c2:
        ap_angle = st.number_input("矢状面 (AP) 倾角", value=0.0, step=0.5, format="%.1f")

    st.subheader("电极几何参数 (µm)")
    # 电极参数
    probe_parameters = {
        "n_shanks": st.slider("Shank 数量", 1, 8, 4),
        "shank_spacing": st.slider("Shank 间距", 50, 500, 250),
        "n_sites_per_shank": st.slider("每 Shank 位点数", 1, 64, 32),
        "site_spacing": st.slider("位点间距", 10, 100, 35),
        "site_radius": 6,
        "shank_width": 70,
        "shank_length": 5000,
    }

# --- 主界面：生成和显示 ---
if st.sidebar.button("生成3D可视化", type="primary"):
    with st.spinner('正在生成3D模型...'):
        # 1. 计算入口点坐标
        probe_length_mm = probe_parameters["shank_length"] / 1000.0
        ml_angle_rad = np.deg2rad(ml_angle)
        ap_angle_rad = np.deg2rad(ap_angle)
        delta_dv = probe_length_mm * np.cos(ml_angle_rad) * np.cos(ap_angle_rad)
        delta_ml = probe_length_mm * np.sin(ml_angle_rad)
        delta_ap = probe_length_mm * np.sin(ap_angle_rad)
        probe_entry_ap = probe_tip_ap + delta_ap
        probe_entry_ml = probe_tip_ml + delta_ml
        probe_entry_dv = probe_tip_dv + delta_dv

        # 2. 转换CCF坐标
        probe_start_ccf = stereotaxic_to_ccf(probe_entry_ml, probe_entry_ap, probe_entry_dv)
        probe_end_ccf = stereotaxic_to_ccf(probe_tip_ml, probe_tip_ap, probe_tip_dv)

        # 3. 创建场景
        #    为了在服务器上运行，必须设置为 offscreen
        vedo.settings.default_backend = 'vtk'
        scene = Scene(title=f"Probe Targeting in {target_region}", plotter=vedo.Plotter(offscreen=True))
        scene.add_brain_region(target_region, alpha=0.2)
        
        # 4. 创建探针模型
        probe_model = create_multishank_probe(probe_end_ccf, probe_start_ccf, probe_parameters)
        scene.add(probe_model)

        # 5. 导出到HTML文件
        html_filepath = "probe_visualization.html"
        scene.export(html_filepath)
        scene.close()

        # 6. 读取HTML文件并显示
        with open(html_filepath, 'r', encoding='utf-8') as f:
            html_string = f.read()
        
        st.success("3D模型生成成功！")
        st.components.v1.html(html_string, height=700, scrolling=False)

else:
    st.info("请在左侧侧边栏设置参数，然后点击“生成3D可视化”按钮。")