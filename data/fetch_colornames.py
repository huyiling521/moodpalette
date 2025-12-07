from curl_cffi import requests
import json
import time
import random

# ================= 配置 =================
# 抓取 5000 个热门颜色（越多越好，5000 是个不错的起点）
TARGET_COUNT = 5000  
OUTPUT_FILE = "colourlovers_names.json"
BASE_URL = "https://www.colourlovers.com/api/colors/top"
# =======================================

def fetch_top_colors():
    color_db = {}
    offset = 0
    num_results = 100

    print(f"🚀 开始构建‘作者原名’颜色库 (目标: {TARGET_COUNT} 个)...")
    
    while len(color_db) < TARGET_COUNT:
        try:
            print(f"📡 正在抓取颜色 Offset {offset}...")
            
            # 使用 chrome110 伪装，跟之前一样
            response = requests.get(
                BASE_URL,
                params={
                    'format': 'json',
                    'numResults': num_results,
                    'resultOffset': offset
                },
                impersonate="chrome110",
                timeout=20
            )

            if response.status_code != 200:
                print(f"⚠️ 状态码: {response.status_code}")
                # 如果被限流，多睡一会
                time.sleep(5)
                continue

            data = response.json()
            if not data: 
                print("🏁 数据抓取完毕")
                break

            batch_count = 0
            for item in data:
                hex_code = item.get("hex")
                title = item.get("title")
                
                if hex_code and title:
                    # ColourLovers 的 hex 都是大写，我们统一存大写
                    # 存入字典: {"FE4365": "Sugar Hearts You"}
                    color_db[hex_code] = title
                    batch_count += 1
            
            print(f"✅ 本批获取 {batch_count} 个名字 | 总库容量: {len(color_db)}")
            
            offset += num_results
            # 礼貌爬虫: 随机休息 1-2 秒
            time.sleep(random.uniform(1.0, 2.0))

        except Exception as e:
            print(f"❌ 错误: {e}")
            time.sleep(5)

    # 保存
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(color_db, f, ensure_ascii=False, indent=2)
    print(f"🎉 颜色库构建完成！已保存到 {OUTPUT_FILE}")
    print(f"   (包含了 {len(color_db)} 个作者命名的颜色)")

if __name__ == "__main__":
    fetch_top_colors()