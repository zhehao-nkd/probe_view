import streamlit as st
import numpy as np
import plotly.graph_objects as go
from bg_atlasapi import BrainGlobeAtlas
from scipy.spatial.transform import Rotation as R
import pandas as pd # 雖然未使用，但保留以防未來擴展

# ------------------ 功能函数 ------------------
@st.cache_resource
def get_atlas(atlas_name="allen_mouse_25um"):
    st.write(f"正在加载脑图谱 '{atlas_name}'，首次启动或更新后可能需要几分钟...")
    try:
        atlas = BrainGlobeAtlas(atlas_name)
        st.success(f"脑图谱 '{atlas.atlas_name}' 加载成功！")
        return atlas
    except Exception as e:
        st.error(f"加载脑图谱失败: {e}")
        st.stop()

def generate_probe_geometry(tip_position, entry_position, probe_params):
    """计算 probe 的 shank 和电极坐标，单位 µm"""
    initial_vector = np.array([0, 1, 0])
    target_vector = entry_position - tip_position
    
    # 使用实际的 entry 和 tip 距离作为 shank 长度
    shank_length = np.linalg.norm(target_vector)
    probe_params['shank_length'] = shank_length # 更新 shank 长度以供位点计算
    
    if shank_length > 0:
        target_vector /= shank_length
    rotation, _ = R.align_vectors([target_vector], [initial_vector])

    n_shanks = probe_params['n_shanks']
    shank_spacing = probe_params['shank_spacing']
    start_x = - (n_shanks - 1) / 2.0 * shank_spacing

    shank_tracks, all_sites_coords = [], []

    for i in range(n_shanks):
        shank_x_offset = start_x + i * shank_spacing
        
        local_start = np.array([shank_x_offset, shank_length, 0])
        local_end = np.array([shank_x_offset, 0, 0])
        rotated_start = rotation.apply(local_start) + tip_position
        rotated_end = rotation.apply(local_end) + tip_position
        shank_tracks.append((rotated_start, rotated_end))

        n_sites = probe_params['n_sites_per_shank']
        site_spacing = probe_params['site_spacing']
        for j in range(n_sites):
            site_y_pos = 30 + j * site_spacing # 假设位点从距离尖端30µm处开始
            if site_y_pos > shank_length: continue # 避免位点超出shank长度
            local_pos = np.array([shank_x_offset, site_y_pos, 0])
            rotated_pos = rotation.apply(local_pos)
            world_pos = rotated_pos + tip_position
            all_sites_coords.append(world_pos)
    return shank_tracks, np.array(all_sites_coords)

def plot_brain_region(fig, mask, atlas, color="red", opacity=0.3, name="Region"):
    """
    從體積掩碼創建3D模型，並將其從體素坐標轉換為微米坐標。
    """
    from skimage import measure
    if np.max(mask) == np.min(mask):
        return
    try:
        # 1. marching_cubes 生成的 verts 單位是“體素”
        verts, faces, _, _ = measure.marching_cubes(mask, level=0.5)
        
        # 2. 乘以圖譜分辨率，將“體素”坐標轉換為“微米”坐標
        verts = verts * atlas.resolution

        # 3. 用轉換後的微米坐標繪圖
        fig.add_trace(go.Mesh3d(
            x=verts[:, 2], y=verts[:, 0], z=verts[:, 1], # 根據Plotly習慣調整軸序
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=color, opacity=opacity, name=name
        ))
    except Exception as e:
        st.warning(f"绘制 {name} 时出错: {e}")

# ------------------ Streamlit 页面 ------------------
st.set_page_config(layout="wide")
st.title("⚡️ 多脑区 + 多探针可视化工具 (坐标单位: mm)")

atlas = get_atlas()
# 注意：Bregma 坐標的順序應為 [AP, DV, ML]
bregma = np.array([5400, 3800, 5700], dtype=float)

# ------------------ 侧边栏 ------------------
st.sidebar.header("脑区管理")
region_list = atlas.lookup_df['acronym'].tolist()
selected_regions = st.sidebar.multiselect(
    "选择脑区（可多选）", options=region_list, default=["CA1"]
)

st.sidebar.header("探针管理")
if 'probes' not in st.session_state:
    st.session_state.probes = [{
        'tip': np.array([3300.0, 2000.0, 3500.0]),  # µm AP, DV, ML
        'entry': np.array([3300.0, 6000.0, 3500.0]), # µm AP, DV, ML
        'n_shanks': 1,
        'n_sites_per_shank': 16,
        'site_spacing': 35.0,
        'shank_spacing': 250.0,
    }]

if st.sidebar.button("➕ 添加探针"):
    st.session_state.probes.append(st.session_state.probes[-1].copy())

# ------------------ 探针参数 ------------------
for i, probe in enumerate(st.session_state.probes):
    # v v v v v 这是唯一的修改区域 v v v v v
    # 将子标题的单位从 µm 改为 mm
    st.sidebar.subheader(f"探针 {i+1} (坐标单位: mm)")
    
    # 创建三个并排的列用于输入 Tip 坐标
    c1, c2, c3 = st.sidebar.columns(3)
    
    # number_input 现在接收和显示 mm 单位，但在后台将其转换回 µm
    # 1. 标签中添加 (mm)
    # 2. 将 min, max, value, step 参数除以 1000
    # 3. 将 number_input 的输出结果乘以 1000 存回 session_state
    # 4. 添加 format="%.2f" 以获得更好的显示效果
    
    # Tip 坐标 (µm -> mm -> µm)
    tip_ap_mm = probe['tip'][0] / 1000.0
    tip_ml_mm = probe['tip'][2] / 1000.0  # 注意: ML 是索引 2
    tip_dv_mm = probe['tip'][1] / 1000.0  # 注意: DV 是索引 1
    
    probe['tip'][0] = c1.number_input("Tip AP (mm)", -15.0, 15.0, tip_ap_mm, 0.1, key=f"tip_ap_{i}", format="%.2f") * 1000.0
    probe['tip'][2] = c2.number_input("Tip ML (mm)", -15.0, 15.0, tip_ml_mm, 0.1, key=f"tip_ml_{i}", format="%.2f") * 1000.0
    probe['tip'][1] = c3.number_input("Tip DV (mm)", -15.0, 15.0, tip_dv_mm, 0.1, key=f"tip_dv_{i}", format="%.2f") * 1000.0

    # 对 Entry 坐标执行相同的操作
    c4, c5, c6 = st.sidebar.columns(3)
    
    entry_ap_mm = probe['entry'][0] / 1000.0
    entry_ml_mm = probe['entry'][2] / 1000.0 # 注意: ML 是索引 2
    entry_dv_mm = probe['entry'][1] / 1000.0 # 注意: DV 是索引 1
    
    probe['entry'][0] = c4.number_input("Entry AP (mm)", -15.0, 15.0, entry_ap_mm, 0.1, key=f"entry_ap_{i}", format="%.2f") * 1000.0
    probe['entry'][2] = c5.number_input("Entry ML (mm)", -15.0, 15.0, entry_ml_mm, 0.1, key=f"entry_ml_{i}", format="%.2f") * 1000.0
    probe['entry'][1] = c6.number_input("Entry DV (mm)", -15.0, 15.0, entry_dv_mm, 0.1, key=f"entry_dv_{i}", format="%.2f") * 1000.0
    # ^ ^ ^ ^ ^ 修改结束 ^ ^ ^ ^ ^

    # 保持其他滑块不变，因为它们的单位已经是 µm
    probe['n_shanks'] = st.sidebar.slider("Shank 数目", 1, 16, probe['n_shanks'], key=f"nshanks_{i}")
    probe['n_sites_per_shank'] = st.sidebar.slider("每 Shank 电极数", 1, 64, probe['n_sites_per_shank'], key=f"sites_{i}")
    probe['site_spacing'] = st.sidebar.slider("电极间距 µm", 10, 200, int(probe['site_spacing']), key=f"spacing_{i}")
    probe['shank_spacing'] = st.sidebar.slider("Shank间距 µm", 50, 1000, int(probe['shank_spacing']), key=f"shankspace_{i}")


# ------------------ 绘图 ------------------
if st.button("绘制 3D 脑区与探针", type="primary"):
    fig = go.Figure()

    # 绘制整脑灰色半透明
    try:
        root_mask = atlas.get_structure_mask("root")
        plot_brain_region(fig, root_mask, atlas, color="lightgray", opacity=0.1, name="Brain")
    except Exception as e:
        st.warning(f"无法绘制整脑轮廓: {e}")

    # 绘制目标脑区
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta']
    for j, region_acronym in enumerate(selected_regions):
        try:
            mask = atlas.get_structure_mask(region_acronym)
            plot_brain_region(fig, mask, atlas, color=colors[j % len(colors)], opacity=0.3, name=region_acronym)
        except Exception as e:
            st.warning(f"脑区 {region_acronym} 绘制失败: {e}")

    # 绘制探针
    for probe in st.session_state.probes:
        # 直接使用内部存储的 µm 单位坐标进行计算和绘图
        # Plotly: X=AP, Y=DV, Z=ML
        # 代码中的坐标顺序： [AP, DV, ML]
        tip_coords = np.array([probe['tip'][0], probe['tip'][1], probe['tip'][2]])
        entry_coords = np.array([probe['entry'][0], probe['entry'][1], probe['entry'][2]])
        
        shanks, sites = generate_probe_geometry(tip_coords, entry_coords, probe)
        
        for start, end in shanks:
            fig.add_trace(go.Scatter3d(
                x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]],
                mode='lines', line=dict(color='black', width=4), showlegend=False
            ))
        if sites.size > 0:
            fig.add_trace(go.Scatter3d(
                x=sites[:,0], y=sites[:,1], z=sites[:,2],
                mode='markers', marker=dict(size=3, color='black', opacity=0.8), showlegend=False
            ))

    fig.update_layout(
        scene=dict(
            xaxis_title='AP (µm)', 
            yaxis_title='DV (µm)', 
            zaxis_title='ML (µm)',
            aspectmode='data' # 保持正确的长宽高比例
        ),
        margin=dict(l=0,r=0,b=0,t=40)
    )
    st.plotly_chart(fig, use_container_width=True)