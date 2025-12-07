import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
import random
import numpy as np
from tqdm import tqdm
import os

# ================= 配置 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, '..', 'data', 'palettes_ready_all.json')

CONFIG = {
    "DATA_FILE": DATA_PATH,
    "MODEL_SAVE_PATH": os.path.join(CURRENT_DIR, "mood_palette_ultimate.pth"), # 终极版
    "BATCH_SIZE": 64,
    "LEARNING_RATE": 1e-3,
    "EPOCHS": 80,           # 任务变难了，多练几轮
    "LATENT_DIM": 32        # 潜在空间稍微大一点
}

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🔥 Training Ultimate Model on: {DEVICE}")

# ================= Dataset (随机遮挡逻辑) =================
def hex_to_rgb(hex_list):
    rgb_values = []
    for h in hex_list:
        h = h.lstrip('#')
        rgb = [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
        rgb_values.extend(rgb)
    return torch.tensor(rgb_values, dtype=torch.float32) # [15]

class InpaintingDataset(Dataset):
    def __init__(self, json_file):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        target_colors = hex_to_rgb(item['colors']) # [15]
        text = item['final_text']
        
        # === 终极 Masking 策略 ===
        # 我们有 5 个颜色位置。我们随机保留 k 个位置是已知的，剩下涂黑。
        # k 的范围是 0 到 4 (如果保留5个就不用预测了，没意义)
        
        # 将 15维 变成 [5, 3] 方便操作
        reshaped_colors = target_colors.view(5, 3).clone()
        
        # 随机决定保留几个颜色？
        # 20% 概率: 保留 0 个 (纯文生图)
        # 20% 概率: 保留 1 个
        # 20% 概率: 保留 2 个
        # 20% 概率: 保留 3 个 (你的需求！)
        # 20% 概率: 保留 4 个
        num_visible = random.randint(0, 4)
        
        # 随机选哪几个位置是可见的
        visible_indices = random.sample(range(5), num_visible)
        
        # 构建 Input Anchors (初始全为 -1)
        input_anchors = torch.full((5, 3), -1.0)
        
        # 填入可见颜色
        for i in visible_indices:
            input_anchors[i] = reshaped_colors[i]
            
        # 展平回 15 维
        input_anchors = input_anchors.view(15)
        
        # 处理文本
        text_inputs = self.processor(text=text, return_tensors="pt", padding="max_length", max_length=77, truncation=True)
        
        return {
            "target": target_colors,  # 真值 [15]
            "condition": input_anchors, # 包含 Mask 的输入 [15]
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0)
        }

# ================= 模型架构 (CVAE) =================
class CVAE_Ultimate(nn.Module):
    def __init__(self, latent_dim=32):
        super(CVAE_Ultimate, self).__init__()
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        for param in self.clip.parameters(): param.requires_grad = False
            
        self.text_dim = 512
        self.color_dim = 15
        self.condition_dim = 15  # 输入也是 15 (包含 -1)
        self.latent_dim = latent_dim
        
        # Encoder: 看着完整的答案 + 题目 + 文字 -> 学习特征
        self.encoder_fc = nn.Sequential(
            nn.Linear(self.color_dim + self.condition_dim + self.text_dim, 512),
            nn.ReLU(), nn.Linear(512, 256), nn.ReLU()
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        
        # Decoder: 看着 题目(Condition) + 文字 + 噪音 -> 恢复答案
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + self.condition_dim + self.text_dim, 512),
            nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, self.color_dim), nn.Sigmoid()
        )

    def encode_text(self, input_ids, attention_mask):
        with torch.no_grad():
            text_features = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        return text_features / text_features.norm(dim=-1, keepdim=True)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, target, condition, input_ids, attention_mask):
        text_emb = self.encode_text(input_ids, attention_mask)
        
        # Encoder Input: Target(15) + Condition(15) + Text(512)
        enc_input = torch.cat([target, condition, text_emb], dim=1)
        hidden = self.encoder_fc(enc_input)
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        
        z = self.reparameterize(mu, logvar)
        
        # Decoder Input: Z + Condition + Text
        dec_input = torch.cat([z, condition, text_emb], dim=1)
        recon = self.decoder_fc(dec_input)
        
        return recon, mu, logvar

def loss_function(recon_x, x, mu, logvar):
    MSE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + 0.05 * KLD

# ================= 训练循环 =================
def train():
    dataset = InpaintingDataset(CONFIG["DATA_FILE"])
    dataloader = DataLoader(dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    
    model = CVAE_Ultimate(latent_dim=CONFIG["LATENT_DIM"]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])
    
    print("🚀 Starting Ultimate Training...")
    
    for epoch in range(CONFIG["EPOCHS"]):
        model.train()
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        
        for batch in pbar:
            target = batch['target'].to(DEVICE)
            cond = batch['condition'].to(DEVICE)
            input_ids = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            
            optimizer.zero_grad()
            recon, mu, logvar = model(target, cond, input_ids, mask)
            loss = loss_function(recon, target, mu, logvar)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"Loss": loss.item() / len(target)})
            
    torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
    print(f"🎉 Saved to {CONFIG['MODEL_SAVE_PATH']}")

if __name__ == "__main__":
    train()