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

# ================= Configuration =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, '..', 'data', 'palettes_ready_all.json')

CONFIG = {
    "DATA_FILE": DATA_PATH,
    "MODEL_SAVE_PATH": os.path.join(CURRENT_DIR, "mood_palette.pth"), # Final version
    "BATCH_SIZE": 64,
    "LEARNING_RATE": 1e-3,
    "EPOCHS": 80,           # Harder task, more epochs
    "LATENT_DIM": 32        # Larger latent space
}

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🔥 Training Ultimate Model on: {DEVICE}")

# ================= Dataset (Random Masking Logic) =================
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
        
        # === Ultimate Masking Strategy ===
        # We have 5 color positions. Randomly keep k positions known, mask the rest.
        # k ranges from 0 to 4 (if 5 are kept, no prediction needed)
        
        # Reshape 15D to [5, 3]
        reshaped_colors = target_colors.view(5, 3).clone()
        
        # Randomly decide how many colors to keep
        # 20% prob: Keep 0 (Text-to-Image)
        # 20% prob: Keep 1
        # 20% prob: Keep 2
        # 20% prob: Keep 3 (Your requirement!)
        # 20% prob: Keep 4
        num_visible = random.randint(0, 4)
        
        # Randomly select visible positions
        visible_indices = random.sample(range(5), num_visible)
        
        # Build Input Anchors (initially -1)
        input_anchors = torch.full((5, 3), -1.0)
        
        # Fill in visible colors
        for i in visible_indices:
            input_anchors[i] = reshaped_colors[i]
            
        # Flatten back to 15D
        input_anchors = input_anchors.view(15)
        
        # Process text
        text_inputs = self.processor(text=text, return_tensors="pt", padding="max_length", max_length=77, truncation=True)
        
        return {
            "target": target_colors,  # Ground truth [15]
            "condition": input_anchors, # Masked input [15]
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0)
        }

# ================= Model Architecture (CVAE) =================
class CVAE_Ultimate(nn.Module):
    def __init__(self, latent_dim=32):
        super(CVAE_Ultimate, self).__init__()
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        for param in self.clip.parameters(): param.requires_grad = False
            
        self.text_dim = 512
        self.color_dim = 15
        self.condition_dim = 15  # Input is also 15 (including -1)
        self.latent_dim = latent_dim
        
        # Encoder: Answer + Condition + Text -> Features
        self.encoder_fc = nn.Sequential(
            nn.Linear(self.color_dim + self.condition_dim + self.text_dim, 512),
            nn.ReLU(), nn.Linear(512, 256), nn.ReLU()
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        
        # Decoder: Condition + Text + Noise -> Recover Answer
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

# ================= Training Loop =================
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