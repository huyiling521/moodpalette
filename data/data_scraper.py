from curl_cffi import requests
import json
import time
import random

# ================= 配置 =================
TARGET_COUNT = 2000  # 想要多少条
OUTPUT_FILE = "palettes_dataset.json"
# 注意：一定要用 HTTPS
BASE_URL = "https://www.colourlovers.com/api/palettes/top"
# =======================================

def scrape_with_browser_impersonation():
    all_palettes = []
    offset = 0
    num_results = 100

    print(f"🚀 启动模拟浏览器爬虫 (Chrome Impersonation)...")
    
    while len(all_palettes) < TARGET_COUNT:
        print(f"📡 正在抓取 Offset {offset}...")
        
        try:
            # 这里的 impersonate="chrome110" 是关键！
            # 它让 Python 拥有和真实 Chrome 浏览器一模一样的指纹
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

            # 调试：看看返回了什么
            if response.status_code != 200:
                print(f"⚠️ 状态码: {response.status_code}")
                # 如果是403，说明还是被拦了，但用 curl_cffi 一般不会
                print(response.text[:200]) 
                break

            data = response.json()
            
            if not data:
                print("🏁 API 返回空列表，抓取结束")
                break
                
            # 数据清洗
            batch_valid = 0
            for item in data:
                # 必须有 5 个颜色
                if 'colors' in item and len(item['colors']) == 5:
                    all_palettes.append({
                        "id": item.get("id"),
                        "title": item.get("title"),
                        "colors": item.get("colors"),
                        "tags": item.get("description")
                    })
                    batch_valid += 1
            
            print(f"✅ 本页有效: {batch_valid} 条 | 总进度: {len(all_palettes)}/{TARGET_COUNT}")
            
            offset += num_results
            time.sleep(1) # 稍微休息一下

        except Exception as e:
            print(f"❌ 发生错误: {e}")
            break

    # 保存
    if all_palettes:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_palettes, f, ensure_ascii=False, indent=2)
        print(f"🎉 成功！数据已保存到 {OUTPUT_FILE}")
    else:
        print("❌ 没有抓取到任何数据。")

if __name__ == "__main__":
    scrape_with_browser_impersonation()