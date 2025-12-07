import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from transformers import CLIPProcessor, CLIPModel
import os

# ================= 1. 配置与路径 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 确保这里加载的是 Ultimate 版的模型
MODEL_PATH = os.path.join(CURRENT_DIR, 'train', 'mood_palette_ultimate.pth')
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

st.set_page_config(page_title="MoodPalette AI", layout="centered", page_icon="🎨")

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
        # condition shape: [1, 15] (包含了 -1 的部分)
        text_emb = self.encode_text(text_inputs['input_ids'], text_inputs['attention_mask'])
        z = torch.randn(1, self.latent_dim).to(DEVICE) * noise_level
        dec_input = torch.cat([z, condition, text_emb], dim=1)
        return self.decoder_fc(dec_input)

# ================= 3. 加载资源 =================
@st.cache_resource
def load_models():
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CVAE_Ultimate(latent_dim=32).to(DEVICE) # 注意 latent_dim 要和 train 一致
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

# ================= 5. 前端界面 =================
st.title("🎨 MoodPalette Ultimate")
st.markdown("Customize your palette with **Fixed Colors** + **Vibe Description**.")

# --- 侧边栏：硬性约束 ---
with st.sidebar:
    st.header("🔒 Fixed Colors (Anchors)")
    
    # 1. 选择要固定几个颜色？
    num_anchors = st.number_input("How many colors to fix?", min_value=0, max_value=4, value=0)
    
    manual_anchors = []
    
    # 2. 动态生成对应数量的取色器
    if num_anchors > 0:
        st.caption("Define your fixed colors:")
        for i in range(num_anchors):
            col1, col2 = st.columns([1, 3])
            with col1:
                # 取色器
                picked_color = st.color_picker(f"Color {i+1}", "#FF0000", key=f"picker_{i}", label_visibility="collapsed")
            with col2:
                # Hex 输入框 (支持手动输入精确 Hex)
                hex_input = st.text_input(f"Hex {i+1}", picked_color, key=f"hex_{i}", label_visibility="collapsed")
            
            # 优先使用 Hex 输入框的值 (如果用户手动改了 Hex)
            manual_anchors.append(hex_input)
            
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
        # 初始化一个全是 -1 的 Tensor [1, 15]
        condition_tensor = torch.full((1, 15), -1.0).to(DEVICE)
        
        # 把用户选的颜色填进去
        # 逻辑：用户选了 k 个，我们填入前 k 个位置
        valid_anchors = []
        for i, hex_code in enumerate(manual_anchors):
            try:
                rgb = hex_to_rgb_val(hex_code) # [r, g, b]
                # 填入 Tensor 的对应位置
                condition_tensor[0, i*3 : i*3+3] = torch.tensor(rgb).to(DEVICE)
                valid_anchors.append(hex_code) # 记录下来用于后处理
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
        # 既然是填空题，前 N 个位置必须就是用户填的那个颜色，不能有误差
        for i in range(len(valid_anchors)):
            palette[i] = valid_anchors[i]

        # 6. 显示结果
        st.markdown("### Result")
        
        # 显示当前模式
        if len(valid_anchors) > 0:
            st.info(f"Fixed {len(valid_anchors)} colors + AI generated the rest based on '{user_text}'")
        else:
            st.success(f"Fully generated based on '{user_text}'")
            
        cols = st.columns(5)
        for i, color in enumerate(palette):
            with cols[i]:
                # 标记哪些是用户固定的，哪些是生成的
                label = "🔒 Fixed" if i < len(valid_anchors) else "✨ AI"
                st.markdown(f'<div style="background-color:{color};height:100px;border-radius:10px;margin-bottom:5px;"></div>', unsafe_allow_html=True)
                st.caption(f"{label}\n`{color}`")