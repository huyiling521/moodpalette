import json
import re
import os
import sys
import numpy as np
from scipy.spatial import KDTree

# ================= 1. Configuration (配置区) =================
CONFIG = {
    "INPUT_FILE": "palettes_dataset.json",       # 原始数据
    "OUTPUT_FILE": "palettes_ready_all.json",    # 结果数据
    "DB_FILES": {
        "XKCD": "xkcd_rgb.txt",                  # 视觉锚点库 (txt)
        "MASSIVE": "colornames.json",            # 30k大库 (json)
        "AUTHOR": "colourlovers_names.json"      # 作者原名库 (json)
    }
}

# ================= 2. Helper Functions (辅助函数) =================
def hex_to_rgb(hex_str):
    """将 Hex 字符串 (#aabbcc) 转换为 RGB Tuple (170, 187, 204)"""
    try:
        hex_str = hex_str.strip().lstrip('#')
        if len(hex_str) != 6: return None
        return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))
    except:
        return None

def normalize_hex(hex_str):
    """标准化 Hex 字符串: 统一小写，确保带 #"""
    clean = hex_str.strip().lower().lstrip('#')
    return f"#{clean}" if len(clean) == 6 else None

# ================= 3. Data Loading Logic (数据加载逻辑) =================
def load_xkcd_library(filename):
    """
    加载 XKCD 库，构建 KDTree。
    使用正则表达式解析，兼容 Tab、空格等各种分隔符。
    """
    print(f"🎨 [1/3] Loading XKCD Library ({filename})...")
    names, rgbs = [], []
    
    if not os.path.exists(filename):
        print(f"❌ Error: File not found: {filename}")
        sys.exit(1) # 核心库缺失直接退出

    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # 跳过空行和注释
            if not line or line.startswith('#') and len(line) < 10: continue
            
            # 使用正则寻找 Hex 码 (兼容性最强)
            match = re.search(r'(#[0-9a-fA-F]{6})', line)
            if match:
                hex_val = match.group(1)
                # 名字是除去 hex 码之外的部分
                name = line.replace(hex_val, '').strip()
                rgb = hex_to_rgb(hex_val)
                if rgb and name:
                    names.append(name)
                    rgbs.append(rgb)

    if not rgbs:
        print("❌ Error: XKCD library is empty or parsing failed.")
        sys.exit(1)
        
    tree = KDTree(rgbs)
    print(f"   ✅ Loaded {len(names)} colors. KDTree shape: {tree.data.shape}")
    return names, tree

def load_json_library(filename, library_name):
    """通用的 JSON 颜色库加载器 (Key=Hex, Value=Name)"""
    print(f"📚 Loading {library_name} Library ({filename})...")
    color_map = {}
    
    if not os.path.exists(filename):
        print(f"⚠️ Warning: {filename} not found. Skipping.")
        return color_map

    try:
        with open(filename, 'r', encoding='utf-8') as f:
            # 尝试读取，处理可能的空文件
            content = f.read().strip()
            if not content:
                print(f"⚠️ Warning: {filename} is empty.")
                return color_map
                
            data = json.loads(content)
            
            # 兼容两种格式: 
            # 1. 列表: [{"hex": "#xxx", "name": "xxx"}] (Massive库)
            # 2. 字典: {"#xxx": "xxx"} (Author库)
            
            if isinstance(data, list):
                for item in data:
                    h, n = item.get('hex'), item.get('name')
                    if h and n:
                        color_map[normalize_hex(h)] = n
            elif isinstance(data, dict):
                for h, n in data.items():
                    norm_h = normalize_hex(h)
                    if norm_h:
                        color_map[norm_h] = n
                        
        print(f"   ✅ Loaded {len(color_map)} entries.")
    except json.JSONDecodeError:
        print(f"⚠️ Warning: Failed to parse JSON from {filename}. Skipping.")
        
    return color_map

# ================= 4. Core Naming Logic (核心命名策略) =================
class ColorNamer:
    def __init__(self, xkcd_names, xkcd_tree, massive_map, author_map):
        self.xkcd_names = xkcd_names
        self.xkcd_tree = xkcd_tree
        self.massive_map = massive_map
        self.author_map = author_map

    def get_name(self, hex_code):
        norm_hex = normalize_hex(hex_code)
        if not norm_hex: return "unknown"

        # 1. 视觉锚点 (Visual Anchor) - XKCD Nearest Neighbor
        rgb = hex_to_rgb(norm_hex)
        if not rgb: return "unknown"
        
        # KDTree 查询最近邻
        dist, idx = self.xkcd_tree.query(rgb)
        visual_name = self.xkcd_names[idx]

        # 2. 具体名称 (Specific Name) - Author First, then Massive
        specific_name = self.author_map.get(norm_hex)
        if not specific_name:
            specific_name = self.massive_map.get(norm_hex)

        # 3. 融合策略 (Fusion)
        if specific_name:
            # 归一化比较：忽略大小写和空格
            s_clean = specific_name.lower().replace(" ", "")
            v_clean = visual_name.lower().replace(" ", "")
            
            # 如果名字意境相差很大，则保留两者。如果很像，只留 Specific
            if s_clean != v_clean:
                return f"{specific_name} ({visual_name})"
            return specific_name
        
        return visual_name

# ================= 5. Main Execution (主程序) =================
def main():
    print("🚀 Starting Data Processing Pipeline...\n")

    # --- Step 1: Load Libraries ---
    xkcd_names, xkcd_tree = load_xkcd_library(CONFIG["DB_FILES"]["XKCD"])
    massive_map = load_json_library(CONFIG["DB_FILES"]["MASSIVE"], "Massive 30k")
    author_map = load_json_library(CONFIG["DB_FILES"]["AUTHOR"], "Author Names")
    # Initialize Namer
    namer = ColorNamer(xkcd_names, xkcd_tree, massive_map, author_map)

    # --- Step 2: Process Dataset ---
    print(f"\n🔄 Processing Dataset: {CONFIG['INPUT_FILE']} ...")
    
    if not os.path.exists(CONFIG["INPUT_FILE"]):
        print("❌ Error: Input dataset not found!")
        return

    with open(CONFIG["INPUT_FILE"], 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    processed_data = []
    
    # 简单的进度打印
    total = len(raw_data)
    print(f"   Total items to process: {total}")

    for i, item in enumerate(raw_data):
        colors = item.get('colors', [])
        if len(colors) != 5: continue

        # 生成 5 个颜色的描述
        names = [namer.get_name(c) for c in colors]
        color_desc = ", ".join(names)

        # 处理 Title
        title = item.get('title', 'Untitled')
        if "(???)" in title or not title.strip():
            title = "Untitled Palette"
        
        # 组合 Final Text
        final_text = f"{title}. Colors: {color_desc}"
        
        processed_data.append({
            "colors": colors,
            "final_text": final_text
        })
        
        # 每处理 1000 条打印一次进度
        if (i + 1) % 1000 == 0:
            print(f"   ... Processed {i + 1}/{total}")

    # --- Step 3: Save Output ---
    print(f"\n💾 Saving to {CONFIG['OUTPUT_FILE']} ...")
    with open(CONFIG["OUTPUT_FILE"], 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)

    print(f"🎉 Success! Processed {len(processed_data)} valid palettes.")
    
    if processed_data:
        print("\n👀 Example Output:")
        example = processed_data[0]
        print(f"   Hex: {example['colors']}")
        print(f"   Txt: {example['final_text']}")

if __name__ == "__main__":
    main()