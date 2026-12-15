import os
from pathlib import Path
from dotenv import load_dotenv

from src.asset_generator import CloudflareImageClient

load_dotenv()

# 用你刚才那一次 run 的参考图
RUN_DIR = Path("outputs/run_20261208_101715")

REF_CHAR = RUN_DIR / "ref_char_char_1.png"
REF_DOG = RUN_DIR / "ref_prop_prop_1.png"
REF_SCENE = RUN_DIR / "ref_scene_001.png"

for p in [REF_CHAR, REF_DOG, REF_SCENE]:
    if not p.exists():
        raise FileNotFoundError(
            f"找不到參考圖：{p}\n"
            f"請確認 RUN_DIR 是正確的 run 資料夾名稱。"
        )

# 三張圖共用同一段「內容描述」，只差風格塊
BASE_PROMPT = """
Create ONE photorealistic live-action cinematic storyboard keyframe.

ORIGINAL USER STORY:
黑色衣服的男生與白色小狗在公園結束散步

SHOT:
Shot 1 of 3

LOCATION:
公園

ACTION THAT MUST BE SHOWN:
黑色衣服的男生與白色小狗在公園散步

CHARACTERS:
- 男生; gender=男; appearance=未指定; clothing=黑色衣服
- 白色小狗; appearance=白色毛色的小狗

CAMERA:
Medium Shot
Eye-level
Tracking

Show the man walking the white dog on a park path.
Do not add unrelated people, objects or events.
No text, logo or watermark.
"""

# 只有 STYLE 塊不同
STYLES = {
    "01_default": "",


"04_premium_short_drama": """
STYLE:
High-end commercial photography, 8k resolution, extremely detailed.
Bright and clean natural daylight, soft and perfect skin texture.
Vibrant but natural colors, crisp focus, cinematic depth of field.
Looks like a frame from a high-budget Korean drama.
""",
}

output_dir = Path("outputs/style_test")
output_dir.mkdir(parents=True, exist_ok=True)

client = CloudflareImageClient()

refs = [REF_CHAR, REF_DOG, REF_SCENE]

for name, style_block in STYLES.items():

    prompt = BASE_PROMPT + "\n" + style_block

    out_path = output_dir / f"{name}.png"

    print(f"\n=== 生成 {name} ===")

    client.generate_image(
        prompt,
        out_path,
        width=768,
        height=512,
        reference_paths=refs
    )

    print(f"完成：{out_path}")

print("\n三張圖都在：", output_dir.resolve())