from curl_cffi import requests
import json
import time
import random

# ================= Configuration =================
TARGET_COUNT = 2000  # Target count
OUTPUT_FILE = "palettes_dataset.json"
# Note: Must use HTTPS
BASE_URL = "https://www.colourlovers.com/api/palettes/top"
# =======================================

def scrape_with_browser_impersonation():
    all_palettes = []
    offset = 0
    num_results = 100

    print(f"🚀 Starting Browser Impersonation Scraper...")
    
    while len(all_palettes) < TARGET_COUNT:
        print(f"📡 Scraping Offset {offset}...")
        
        try:
            # impersonate="chrome110" is key!
            # It gives Python the same fingerprint as a real Chrome browser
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

            # Debug: Check response
            if response.status_code != 200:
                print(f"⚠️ Status Code: {response.status_code}")
                # 403 means blocked, but curl_cffi usually avoids this
                print(response.text[:200]) 
                break

            data = response.json()
            
            if not data:
                print("🏁 API returned empty list, finished.")
                break
                
            # Data cleaning
            batch_valid = 0
            for item in data:
                # Must have 5 colors
                if 'colors' in item and len(item['colors']) == 5:
                    all_palettes.append({
                        "id": item.get("id"),
                        "title": item.get("title"),
                        "colors": item.get("colors"),
                        "tags": item.get("description")
                    })
                    batch_valid += 1
            
            print(f"✅ Valid this page: {batch_valid} | Total: {len(all_palettes)}/{TARGET_COUNT}")
            
            offset += num_results
            time.sleep(1) # Short pause

        except Exception as e:
            print(f"❌ Error: {e}")
            break

    # Save
    if all_palettes:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_palettes, f, ensure_ascii=False, indent=2)
        print(f"🎉 Success! Data saved to {OUTPUT_FILE}")
    else:
        print("❌ No data scraped.")

if __name__ == "__main__":
    scrape_with_browser_impersonation()