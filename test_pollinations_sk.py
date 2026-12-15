
import os
import requests

from pathlib import Path
from urllib.parse import quote
from dotenv import load_dotenv


# =====================================
# 1. 讀取 Secret Key
# =====================================

load_dotenv()

API_KEY = os.getenv("POLLINATIONS_API_KEY", "").strip()

MODEL = os.getenv(
    "POLLINATIONS_IMAGE_MODEL",
    "flux"
)

if not API_KEY.startswith("sk_"):
    raise ValueError(
        "請確認 .env 中的 POLLINATIONS_API_KEY 是 sk_ 開頭。"
    )

print("已讀取 Pollinations Secret Key")
print("金鑰前綴：", API_KEY[:3])
print("金鑰長度：", len(API_KEY))
print("使用模型：", MODEL)


# =====================================
# 2. 圖片提示詞
# =====================================

prompt = """
Photorealistic cinematic scene.

One adult male wearing grey clothes.

He is holding a clearly visible garbage bag
and walking toward an outdoor garbage bin.

The garbage bin must be visible.

Show the man preparing to dispose of the garbage.

Clearly male appearance, not female.
Grey clothing.
Realistic residential outdoor environment.

Full body composition.
Natural lighting.
Professional cinematic photography.
No unrelated characters.
"""


# =====================================
# 3. 呼叫 Pollinations API
# =====================================

url = (
    "https://gen.pollinations.ai/image/"
    + quote(prompt, safe="")
)

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

params = {
    "model": MODEL,
    "width": 768,
    "height": 1024,
    "seed": 42
}


# =====================================
# 4. 開始生成
# =====================================

print("\n正在呼叫 Pollinations...")

try:

    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=(20, 180)
    )

    print("HTTP 狀態碼：", response.status_code)

    if response.status_code != 200:

        print("錯誤內容：", response.text[:1000])

        if response.status_code == 401:
            print("請檢查 Secret Key 是否正確、完整或已撤銷。")

        elif response.status_code == 402:
            print("金鑰已被辨識，但帳戶餘額或金鑰預算可能不足。")

        elif response.status_code == 403:
            print("請檢查金鑰是否具有此圖片模型的使用權限。")

        response.raise_for_status()

    # =================================
    # 5. 檢查圖片
    # =================================

    content_type = response.headers.get(
        "Content-Type", ""
    ).split(";")[0].lower()

    extensions = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp"
    }

    extension = extensions.get(content_type)

    if not extension:
        raise ValueError(
            f"不是支援的圖片格式：{content_type}"
        )

    # =================================
    # 6. 保存圖片
    # =================================

    output_dir = Path("outputs/pollinations_sk_test")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / f"male_garbage_scene{extension}"
    )

    output_path.write_bytes(response.content)

    print("\n✅ 圖片生成成功！")
    print("圖片位置：", output_path.resolve())

    print(
        "圖片大小：",
        round(len(response.content) / 1024, 2),
        "KB"
    )

except requests.exceptions.Timeout:
    print("❌ API 請求逾時。")

except requests.exceptions.HTTPError as e:
    print("❌ API 請求失敗：", e)

except Exception as e:
    print("❌ 發生錯誤：", type(e).__name__, e)
