import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from transformers import CLIPProcessor, CLIPModel
import os
import re

# ================= 1. 配置与路径 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CURRENT_DIR, 'train', 'mood_palette.pth')
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

st.set_page_config(page_title="MoodPalette Ultimate", layout="centered", page_icon="🎨")

# ================= 2. 模型定义 (Ultimate Version) =================
class CVAE_Ultimate(nn.Module):
    def __init__(self, latent_dim=32):
        super(CVAE_Ultimate, self).__init__()
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.text_dim = 512
        self.color_dim = 15
        self.condition_dim = 15
        self.latent_dim = latent_dim
        
        self.encoder_fc = nn.Sequential(
            nn.Linear(self.color_dim + self.condition_dim + self.text_dim, 512),
            nn.ReLU(), nn.Linear(512, 256), nn.ReLU()
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + self.condition_dim + self.text_dim, 512),
            nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, self.color_dim), nn.Sigmoid()
        )

    def encode_text(self, input_ids, attention_mask):
        with torch.no_grad():
            text_features = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        return text_features / text_features.norm(dim=-1, keepdim=True)

    def inference(self, text_inputs, condition, noise_level=1.0):
        text_emb = self.encode_text(text_inputs['input_ids'], text_inputs['attention_mask'])
        z = torch.randn(1, self.latent_dim).to(DEVICE) * noise_level
        dec_input = torch.cat([z, condition, text_emb], dim=1)
        return self.decoder_fc(dec_input)

# ================= 3. 加载资源 =================
@st.cache_resource
def load_models():
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CVAE_Ultimate(latent_dim=32).to(DEVICE)
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            model.eval()
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None, None
    else:
        st.error(f"Model not found at {MODEL_PATH}")
        return None, None
    return model, processor

model, processor = load_models()

# ================= 4. 辅助函数 =================
def hex_to_rgb_val(hex_code):
    """Hex -> List [0.0-1.0]"""
    h = hex_code.lstrip('#')
    return [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]

def tensor_to_hex(tensor_output):
    vals = tensor_output.squeeze().detach().cpu().numpy()
    hex_codes = []
    for i in range(0, 15, 3):
        rgb = (np.clip(vals[i:i+3], 0, 1) * 255).astype(int)
        hex_codes.append('#{:02x}{:02x}{:02x}'.format(*rgb))
    return hex_codes

def validate_hex(hex_str):
    """简单的 Hex 校验，防止用户乱输入导致崩坏"""
    match = re.search(r'^#(?:[0-9a-fA-F]{3}){1,2}$', hex_str)
    return bool(match)

# ================= 5. 双向同步回调函数 =================
# 这两个函数负责在 session_state 里搬运数据
def update_text_from_picker(idx):
    # 当取色器变了，把取色器的值赋给文本框
    picker_key = f"picker_{idx}"
    text_key = f"hex_{idx}"
    st.session_state[text_key] = st.session_state[picker_key]

def update_picker_from_text(idx):
    # 当文本框变了，先检查格式，对才赋给取色器
    picker_key = f"picker_{idx}"
    text_key = f"hex_{idx}"
    new_hex = st.session_state[text_key]
    if validate_hex(new_hex):
        st.session_state[picker_key] = new_hex

# ================= 6. 前端界面 =================
st.title("🎨 MoodPalette Ultimate")
st.markdown("Customize your palette with **Fixed Colors** + **Vibe Description**.")

# --- 侧边栏：硬性约束 ---
with st.sidebar:
    st.header("🔒 Fixed Colors (Anchors)")
    
    # 1. 选择要固定几个颜色？
    num_anchors = st.number_input("How many colors to fix?", min_value=0, max_value=4, value=0)
    
    manual_anchors = []
    
    # 2. 动态生成对应数量的取色器 (带双向同步)
    if num_anchors > 0:
        st.caption("Define your fixed colors:")
        for i in range(num_anchors):
            # 确保 session_state 初始化
            if f"picker_{i}" not in st.session_state:
                st.session_state[f"picker_{i}"] = "#FF0000"
            if f"hex_{i}" not in st.session_state:
                st.session_state[f"hex_{i}"] = "#FF0000"

            col1, col2 = st.columns([1, 3])
            
            with col1:
                # 取色器: 绑定 on_change 事件
                st.color_picker(
                    f"Color {i+1}", 
                    key=f"picker_{i}", 
                    label_visibility="collapsed",
                    on_change=update_text_from_picker, # 变动时触发
                    args=(i,)
                )
            with col2:
                # 文本框: 绑定 on_change 事件
                st.text_input(
                    f"Hex {i+1}", 
                    key=f"hex_{i}", 
                    label_visibility="collapsed",
                    on_change=update_picker_from_text, # 变动时触发
                    args=(i,)
                )
            
            # 最终我们取 Picker 的值作为准（因为它肯定是合法的 Hex）
            manual_anchors.append(st.session_state[f"picker_{i}"])
            
    st.divider()
    diversity = st.slider("Creativity (Noise)", 0.1, 2.0, 1.0)

# --- 主界面：软性意境 ---
st.subheader("📝 Describe the Vibe")
user_text = st.text_input("Enter style, mood, or theme (e.g. 'Cyberpunk neon', 'Pastel wedding'):", "")

if st.button("✨ Generate Palette", type="primary"):
    if not model: st.stop()
    if not user_text.strip() and num_anchors == 0:
        st.warning("Please enter a description OR pick at least one color.")
        st.stop()

    with st.spinner("AI is completing the palette..."):
        # 1. 构建 Condition Tensor (Inpainting Mask)
        condition_tensor = torch.full((1, 15), -1.0).to(DEVICE)
        
        valid_anchors = []
        for i, hex_code in enumerate(manual_anchors):
            try:
                rgb = hex_to_rgb_val(hex_code)
                condition_tensor[0, i*3 : i*3+3] = torch.tensor(rgb).to(DEVICE)
                valid_anchors.append(hex_code)
            except:
                st.error(f"Invalid Hex Code: {hex_code}")
                st.stop()

        # 2. 准备文本输入
        text_in = processor(text=user_text, return_tensors="pt", padding="max_length", max_length=77, truncation=True).to(DEVICE)
        
        # 3. 推理
        output_tensor = model.inference(text_in, condition_tensor, diversity)
        
        # 4. 解析结果
        palette = tensor_to_hex(output_tensor)
        
        # 5. 后处理 (Hard Constraint)
        for i in range(len(valid_anchors)):
            palette[i] = valid_anchors[i]

        # 6. 显示结果
        st.markdown("### Result")
        
        if len(valid_anchors) > 0:
            st.info(f"Fixed {len(valid_anchors)} colors + AI generated the rest based on '{user_text}'")
        else:
            st.success(f"Fully generated based on '{user_text}'")
            
        cols = st.columns(5)
        for i, color in enumerate(palette):
            with cols[i]:
                label = "🔒 Fixed" if i < len(valid_anchors) else "✨ AI"
                st.markdown(f'<div style="background-color:{color};height:100px;border-radius:10px;margin-bottom:5px;"></div>', unsafe_allow_html=True)
                st.caption(f"{label}\n`{color}`")