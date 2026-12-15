
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

# 讀取 .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not API_KEY:
    raise ValueError("找不到 GEMINI_API_KEY，請檢查 .env")

# 建立 Gemini Client
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        timeout=90000
    )
)

print("Gemini API 簡單連線測試")
print("使用模型：", MODEL_NAME)

try:
    start = time.time()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents="請只回答：Gemini 測試成功",
        config=types.GenerateContentConfig(
            temperature=0.1
        )
    )

    elapsed = time.time() - start

    print("\n連線成功！")
    print("Gemini 回覆：", response.text)
    print(f"回應時間：{elapsed:.2f} 秒")

except Exception as e:
    print("\n連線失敗")
    print("錯誤類型：", type(e).__name__)
    print("錯誤內容：", e)
