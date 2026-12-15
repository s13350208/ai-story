
import os
import base64
import time

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types


# 讀取設定
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_IMAGE_MODEL",
    "gemini-3.1-flash-image"
)

if not API_KEY:
    raise ValueError("找不到 GEMINI_API_KEY")


# 建立 Client
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        timeout=120000
    )
)

print("========== Gemini 圖片 API 測試 ==========")
print("圖片模型：", MODEL_NAME)

try:

    start_time = time.time()

    print("\n正在呼叫圖片生成 API...")

    # 使用官方基本圖片生成呼叫方式
    interaction = client.interactions.create(
        model=MODEL_NAME,
        input=(
            "Create a photorealistic full-body fictional "
            "female character reference image. "
            "She wears a white shirt and black trousers. "
            "Plain light gray studio background, "
            "neutral standing pose, no text."
        )
    )

    image_result = interaction.output_image

    if image_result is None or not image_result.data:
        raise RuntimeError("API 沒有回傳圖片資料。")

    image_bytes = base64.b64decode(
        image_result.data
    )

    output_path = Path("outputs/test_character.png")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_bytes(image_bytes)

    elapsed = time.time() - start_time

    print("\n✅ 圖片生成成功！")
    print("圖片位置：", output_path)
    print("圖片大小：", len(image_bytes), "bytes")
    print(f"花費時間：{elapsed:.2f} 秒")

except Exception as e:

    print("\n❌ 圖片生成失敗")
    print("錯誤類型：", type(e).__name__)
    print("錯誤內容：", repr(e))

