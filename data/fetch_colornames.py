from curl_cffi import requests
import json
import time
import random

# ================= Configuration =================
# Fetch 5000 top colors (more is better)
TARGET_COUNT = 5000  
OUTPUT_FILE = "colourlovers_names.json"
BASE_URL = "https://www.colourlovers.com/api/colors/top"
# =======================================

def fetch_top_colors():
    color_db = {}
    offset = 0
    num_results = 100

    print(f"🚀 Building 'Author Original Names' Library (Target: {TARGET_COUNT})...")
    
    while len(color_db) < TARGET_COUNT:
        try:
            print(f"📡 Scraping colors Offset {offset}...")
            
            # Use chrome110 impersonation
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
                print(f"⚠️ Status Code: {response.status_code}")
                # Sleep longer if rate limited
                time.sleep(5)
                continue

            data = response.json()
            if not data: 
                print("🏁 Data scraping finished")
                break

            batch_count = 0
            for item in data:
                hex_code = item.get("hex")
                title = item.get("title")
                
                if hex_code and title:
                if hex_code and title:
                    # ColourLovers hex is uppercase, store as uppercase
                    # Store in dict: {"FE4365": "Sugar Hearts You"}
                    color_db[hex_code] = title
                    batch_count += 1
            
            print(f"✅ Batch: {batch_count} names | Total: {len(color_db)}")
            
            offset += num_results
            # Polite crawler: random sleep 1-2s
            time.sleep(random.uniform(1.0, 2.0))

        except Exception as e:
            print(f"❌ Error: {e}")
            time.sleep(5)

    # Save
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(color_db, f, ensure_ascii=False, indent=2)
    print(f"🎉 Color library built! Saved to {OUTPUT_FILE}")
    print(f"   (Contains {len(color_db)} author-named colors)")

if __name__ == "__main__":
    fetch_top_colors()