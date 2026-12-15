
import requests
import json

from pathlib import Path
from urllib.parse import quote


# ==================================================
# 1. 讀取最新 Drama IR
# ==================================================

output_root = Path("outputs")

run_dirs = [
    folder
    for folder in output_root.glob("run_*")
    if (folder / "drama_ir.json").exists()
]

if not run_dirs:
    raise FileNotFoundError(
        "找不到 Drama IR，請先執行 python main.py"
    )

latest_run = max(
    run_dirs,
    key=lambda folder: folder.stat().st_mtime
)

ir_path = latest_run / "drama_ir.json"

with open(ir_path, "r", encoding="utf-8") as f:
    ir = json.load(f)

print("讀取 Drama IR：", ir_path)


# ==================================================
# 2. 讀取第一個鏡頭
# ==================================================

shots = ir.get("shots", [])

if not shots:
    raise ValueError("Drama IR 沒有鏡頭資料")

shot = shots[0]

characters = ir.get("characters", {})

props = ir.get("props", {})

character_descriptions = []

gender_descriptions = []


# ==================================================
# 3. 人物性別及服裝描述
# ==================================================

for char_id in shot.get("character_ids", []):

    character = characters.get(char_id)

    if not character:
        continue

    name = character.get("name", "未指定")

    appearance = character.get(
        "appearance", "未指定"
    )

    clothing = character.get(
        "current_clothing", "未指定"
    )

    # 根據人物原始名稱判斷性別
    name_text = str(name)

    if any(word in name_text for word in [
        "男生", "男主", "男孩", "男人", "男性"
    ]):

        gender = "adult male man"

    elif any(word in name_text for word in [
        "女生", "女主", "女孩", "女人", "女性"
    ]):

        gender = "adult female woman"

    else:

        gender = "gender not specified"

    gender_descriptions.append(gender)

    character_descriptions.append(
        f"""
Character name: {name}
Character gender: {gender}
Appearance: {appearance}
Required clothing: {clothing}
"""
    )

character_text = "\n".join(
    character_descriptions
)

if not character_text:
    character_text = "Character information unspecified."


# ==================================================
# 4. 讀取場景、動作及畫面資訊
# ==================================================

location = shot.get(
    "location", "未指定"
)

action = shot.get(
    "action", "未指定"
)

visual_description = shot.get(
    "visual_description", "未指定"
)

shot_type = shot.get(
    "shot_type", "Medium Shot"
)

camera_angle = shot.get(
    "camera_angle", "Eye-level"
)


# ==================================================
# 5. 讀取道具
# ==================================================

prop_descriptions = []

for prop_id in shot.get("prop_ids", []):

    prop = props.get(prop_id)

    if not prop:
        continue

    prop_descriptions.append(
        f"""
Prop name: {prop.get('name', prop_id)}
Prop description: {prop.get('description', '未指定')}
Current holder: {prop.get('current_holder', '未指定')}
Current location: {prop.get('current_location', '未指定')}
Status: {prop.get('status', '未指定')}
"""
    )

prop_text = "\n".join(prop_descriptions)


# ==================================================
# 6. 加強垃圾處理動作
# ==================================================

garbage_keywords = [
    "垃圾",
    "丟垃圾",
    "垃圾袋",
    "trash",
    "garbage"
]

is_garbage_story = any(
    keyword in str(action) + str(visual_description)
    for keyword in garbage_keywords
)

if is_garbage_story:

    action_prompt = """
The male character is carrying one clearly visible,
tied household garbage bag in his hands.

He is walking toward an outdoor garbage collection
area to dispose of the garbage.

A clearly recognizable outdoor trash bin must
be visible in the scene.

Show the man approaching the bin while holding
the garbage bag, preparing to throw it away.

The garbage bag must be clearly visible.
Do not replace the garbage bag with shopping bags,
luggage, a suitcase, or other objects.
"""

    if location == "未指定":

        location_prompt = (
            "Outdoor residential garbage collection area "
            "near an apartment building."
        )

    else:

        location_prompt = location

else:

    action_prompt = f"""
Original story action:
{action}

Visual description:
{visual_description}

Preserve the original action accurately.
"""

    location_prompt = location


# ==================================================
# 7. 建立強化版圖片提示詞
# ==================================================

prompt = f"""
Create a photorealistic cinematic still frame
for a multi-shot AI short drama.

====================================
MAIN CHARACTER - HIGHEST PRIORITY
====================================

{character_text}

The main character must strictly match
the gender and clothing specified above.

IMPORTANT GENDER CONSTRAINT:

The character specified as 男生 must be depicted
as an adult male man.

Show clearly masculine adult male appearance.

The main subject must NOT be a woman,
NOT a girl, and NOT a female character.

Only depict the specified male main character.

====================================
CLOTHING CONSTRAINT
====================================

Preserve the specified grey clothing.

The clothing must remain visibly grey.

Do not change the clothing color.

====================================
SCENE
====================================

Location:
{location_prompt}

Original action:
{action}

====================================
ACTION REQUIREMENTS
====================================

{action_prompt}

====================================
PROP INFORMATION
====================================

{prop_text if prop_text else "The main story prop is a visible garbage bag."}

====================================
CAMERA
====================================

Shot type:
{shot_type}

Camera angle:
{camera_angle}

Full-body cinematic composition.

The main character and the garbage bag
must both be clearly visible.

====================================
STRICT REQUIREMENTS
====================================

1. One adult male main character.
2. Clearly male, not female.
3. Grey clothing.
4. A clearly visible garbage bag.
5. A recognizable garbage bin.
6. The man must be taking the garbage
   to the garbage bin.
7. Do not replace the garbage with luggage.
8. Do not add unrelated main characters.
9. Do not change the main action.

====================================
VISUAL STYLE
====================================

Photorealistic live-action photography.
Natural human proportions.
Realistic outdoor environment.
Professional cinematic lighting.
Clear subject and action.
High visual detail.

Generate one coherent cinematic image.
"""


# ==================================================
# 8. 顯示實際提示詞
# ==================================================

print("\n========== 強化版 Image Prompt ==========")

print("人物：", character_text)

print("場景：", location_prompt)

print("原始動作：", action)

print("垃圾情境：", is_garbage_story)

print("\n完整提示詞：")

print(prompt)


# ==================================================
# 9. Pollinations 免費 Classic API
# ==================================================

url = (
    "https://image.pollinations.ai/prompt/"
    + quote(prompt, safe="")
)

params = {
    "width": 768,
    "height": 1024,
    "seed": 42,
    "safe": "true",
    "model": "flux"
}

print("\n========== Pollinations ==========")

print("正在生成符合劇情的圖片...")


try:

    response = requests.get(
        url,
        params=params,
        timeout=(20, 180)
    )

    print("HTTP 狀態碼：", response.status_code)

    response.raise_for_status()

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
            f"不支援的圖片格式：{content_type}"
        )

    if not response.content:

        raise ValueError("收到空白圖片資料。")

    # 儲存圖片
    output_path = (
        latest_run /
        f"shot_{shot['shot_id']}_scene_reference_v2{extension}"
    )

    output_path.write_bytes(response.content)

    print("\n✅ 圖片生成成功！")

    print("人物：", gender_descriptions)

    print("動作：", action_prompt)

    print("圖片位置：", output_path.resolve())

    print(
        "圖片大小：",
        round(len(response.content) / 1024, 2),
        "KB"
    )


except requests.exceptions.HTTPError:

    print("\n❌ API 請求失敗")

    print("錯誤內容：", response.text[:1000])

except requests.exceptions.Timeout:

    print("\n❌ 生成逾時，請稍後再試。")

except Exception as e:

    print("\n❌ 發生錯誤")

    print(type(e).__name__)

    print(e)
