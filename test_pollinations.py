
import os
import requests

from pathlib import Path
from urllib.parse import quote
from dotenv import load_dotenv


# ==================================================
# 1. 載入環境變數
# ==================================================

load_dotenv()

API_KEY = os.getenv("POLLINATIONS_API_KEY")

MODEL = os.getenv(
    "POLLINATIONS_IMAGE_MODEL",
    "black-forest-labs/flux.1-schnell"
)

if not API_KEY:
    raise ValueError(
        "找不到 POLLINATIONS_API_KEY，請檢查 .env"
    )


# ==================================================
# 2. 設定人物圖片提示詞
# ==================================================

prompt = """
Photorealistic full-body character reference
of a fictional young woman.

She is wearing a white shirt and black trousers.

Show the entire body from head to toe.
Natural standing pose, facing the camera.
Plain light gray studio background.
Soft professional studio lighting.

Keep the white shirt and black trousers
clearly visible.

Realistic human proportions.
Professional cinematic character design.

Only one person.
No additional people.
No text, no watermark, no logo.
"""


# ==================================================
# 3. 建立 API 請求
# ==================================================

url = (
    "https://gen.pollinations.ai/image/"
    + quote(prompt, safe="")
)

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

params = {
    "model": MODEL
}


# ==================================================
# 4. 呼叫 Pollinations
# ==================================================

print("=" * 45)
print("Pollinations 人物參考圖測試")
print("=" * 45)

print("使用模型：", MODEL)
print("\n正在生成圖片，請稍候...")


try:

    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=(20, 180)
    )

    print("HTTP 狀態碼：", response.status_code)

    if response.status_code != 200:

        print("\n圖片生成失敗！")
        print("錯誤內容：")
        print(response.text[:1500])

        response.raise_for_status()

    # ==================================================
    # 5. 檢查圖片格式
    # ==================================================

    content_type = response.headers.get(
        "Content-Type",
        ""
    ).split(";")[0].lower()

    extensions = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/svg+xml": ".svg"
    }

    extension = extensions.get(content_type)

    if extension is None:

        raise ValueError(
            f"API 回傳的不是支援的圖片格式：{content_type}"
        )

    if not response.content:

        raise ValueError("收到空白圖片資料。")

    # ==================================================
    # 6. 保存圖片
    # ==================================================

    output_dir = Path(
        "outputs/pollinations_test"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / f"character_reference{extension}"
    )

    output_path.write_bytes(
        response.content
    )

    print("\n✅ 圖片生成成功！")

    print("圖片格式：", content_type)

    print(
        "圖片大小：",
        round(len(response.content) / 1024, 2),
        "KB"
    )

    print("儲存位置：", output_path.resolve())

    print("\n請到 VS Code 左側 Explorer 打開圖片。")


except requests.exceptions.Timeout:

    print("\n❌ API 請求逾時，請稍後再測試。")

except requests.exceptions.HTTPError as e:

    print("\n❌ HTTP 錯誤：", e)

except requests.exceptions.RequestException as e:

    print("\n❌ 網路請求失敗：", e)

except Exception as e:

    print("\n❌ 發生錯誤：")
    print(type(e).__name__)
    print(e)
