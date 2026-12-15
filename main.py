import os
import json
import time

from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

from src.schema import DramaIR
from src.continuity import check_continuity
from src.compiler import compile_to_tool
from src.asset_generator import generate_reference_assets


# ==================================================
# 1. 載入環境變數
# ==================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not API_KEY:
    raise ValueError("找不到 GEMINI_API_KEY，請檢查 .env 檔案。")


# ==================================================
# 2. 建立 Gemini Client
# ==================================================

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=90000)
)


# ==================================================
# 3. 影片工具能力設定
# ==================================================

TARGET_VIDEO_TOOL = {
    "tool_name": "Veo_Mock",
    "supports_reference_image": True,
    "max_reference_images": 3
}


# ==================================================
# 4. Story Planner 系統提示詞
# ==================================================

SYSTEM_PROMPT = """
你是專業的 AI 短劇分鏡編劇。請將使用者的原始劇情轉換成符合 Drama IR Schema 的 JSON。

最重要原則：完整保留原始劇情中明確提到的人物、物件、場景線索與動作，不可只抽取「手上拿著的物件」而漏掉動作的目標物。

【人物抽取】
1. 每個明確出現的人物都要建立 CharacterState。
2. 保留原始稱呼、性別及明確服裝。
3. 沒有提供的外貌不得自行編造，填「未指定」。
4. 同一人物在所有鏡頭使用同一個 character_id。

【物件抽取：非常重要】
1. 必須抽取劇情中所有明確提到、且畫面需要看見的實體物件。
2. 物件即使只出現在動作、目的地或介系詞片語中，也不能漏掉。
3. 必須區分「內容物」和「容器／接收物」。例如「垃圾」與「垃圾桶」是兩個不同物件，必須建立兩個不同 prop。
4. 動作需要某個物件才能完成時，該物件必須建立 prop，不能只留在 action 文字中。
5. 固定在場景中的物件，例如垃圾桶、桌子、椅子、門、路燈，is_fixed_in_scene=true。
6. 可移動物件，例如垃圾袋、手機、雨傘，is_fixed_in_scene=false。
7. 每個 prop 必須包含 prop_id、name、description、original_owner、current_holder、current_wearer、current_location、status、is_fixed_in_scene。
8. 不清楚物件外觀時，description 說明用途與已知狀態，並標示外觀未指定；不可把垃圾桶和垃圾袋混為一談。
9. 每個鏡頭的 prop_ids 必須列出該鏡頭實際可見、且完成動作所需的物件。若垃圾桶在畫面中，prop_ids 必須包含垃圾桶的 prop_id。
10. 動物（狗、貓、鳥、兔子、馬等）一律建立為 prop，不可建立為 character。character 只放人物。動物 prop 的 name 寫動物名稱，description 描述毛色、體型等外觀。

【場景抽取】
1. 每個 shot 都要有 location、scene_description、environment_elements。
2. location 只有在使用者明確提供地點時才填具體地點；否則填「未指定」，不可自行編造古街、寺廟、山區、城市或國家。
3. 即使地點未指定，scene_description 仍要描述完成劇情動作所需的中性環境。
4. environment_elements 列出場景中必須清楚看見的固定環境物件，例如公共垃圾桶。
5. 場景資訊不足時，使用不具特色的中性環境，不要生成與劇情無關的特色建築或地標。
6. 如果不同鏡頭描述的是同一個連續空間的不同位置（例如「辦公室門外」與「辦公室內部」），請盡量將它們統整為同一個 location（例如統一填寫「辦公室」），避免系統生成多張不一致的場景圖。

【三個鏡頭】
必須恰好產生三個鏡頭：
Shot 1：建立人物、初始狀態及必要環境／物件。
Shot 2：呈現主要動作發展。
Shot 3：呈現動作完成及結果。
不得增加無關人物、事件或物件。

【每個 shot 必須包含】
shot_id、location、scene_description、environment_elements、
character_ids、prop_ids、action、visual_description、shot_type、
camera_angle、camera_movement、duration_seconds、expressions、
lighting、state_before、state_after。

【連續性】
1. Shot 1 state_after 必須等於 Shot 2 state_before。
2. Shot 2 state_after 必須等於 Shot 3 state_before。
3. 同一人物服裝與外觀保持一致。
4. 道具的持有人、位置與狀態依動作合理改變。
5. 只有在動作實際發生時才改變狀態。

【語言與輸出】
人物、物件名稱及服裝保留中文。
JSON key 使用英文。
只輸出合法 JSON，不要 Markdown，不要解釋。

【輸出結構】
DramaIR：
{
  "story_id": "short_story",
  "characters": {},
  "props": {},
  "shots": [
    {
      "shot_id": 1,
      "location": "未指定",
      "scene_description": "未指定",
      "environment_elements": [],
      "character_ids": [],
      "prop_ids": [],
      "action": "...",
      "visual_description": "...",
      "shot_type": "Wide Shot",
      "camera_angle": "Eye-level",
      "camera_movement": "Static",
      "duration_seconds": 5,
      "expressions": {},
      "lighting": "Natural daylight",
      "state_before": {},
      "state_after": {}
    }
  ]
}
shots 必須恰好有三個元素。
"""

SEMANTIC_AUDIT_PROMPT = """
你是嚴格的劇情覆蓋率審核員。比較「使用者原始劇情」與「候選 Drama IR」，找出被漏掉的明確人物、實體物件、動作目標、容器、接收物、場景必要元素及動作結果。

請修正候選 Drama IR，輸出完整且修正後的 Drama IR JSON，不要輸出說明。

規則：
1. 原始劇情明確提到的物件，即使只出現在動作或目的地，也必須出現在 props。
2. 內容物與容器必須分開。例如「把垃圾丟進垃圾桶」至少要有「垃圾」和「垃圾桶」兩個不同 prop；垃圾桶不能只寫在 action 或 visual_description。
3. 如果某個物件是完成動作不可缺少的目標物，必須在相關鏡頭 prop_ids 中。
4. 固定環境物件的 is_fixed_in_scene 設為 true，並加入相關鏡頭的 environment_elements。
5. 不可因為地點未指定就自行添加具體城市、古街、寺廟、山景或其他特色地標。
6. 不可添加原始劇情沒有的人物或重大事件。
7. 保留恰好三個鏡頭，shot_id 依序為 1、2、3。
8. 每個鏡頭必須有 schema 所需欄位。
9. 相鄰鏡頭 state_after / state_before 必須一致。
10. 只輸出完整合法 JSON。
11. 動物（狗、貓、鳥等）必須放在 props，不可放在 characters。characters 只保留人物。若發現動物被誤放在 characters，請搬到 props 並修正相關鏡頭的 prop_ids / character_ids。
"""


# ==================================================
# 5. Gemini API 呼叫
# ==================================================

def call_gemini(contents: str, system_instruction: str = SYSTEM_PROMPT) -> str:
    max_retries = 3

    for attempt in range(max_retries):
        try:
            print(
                f"正在呼叫 Gemini... "
                f"（嘗試 {attempt + 1}/{max_retries}）"
            )

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    temperature=0.15
                )
            )

            if not response.text:
                raise ValueError("Gemini 回傳內容為空。")

            return response.text

        except errors.APIError as e:
            code = getattr(e, "code", None)

            if code not in [429, 500, 502, 503, 504]:
                raise

            if attempt == max_retries - 1:
                raise

            wait_time = 5 * (2 ** attempt)
            print(f"Gemini 暫時無法回應 ({code})，等待 {wait_time} 秒後重試...")
            time.sleep(wait_time)

    raise RuntimeError("Gemini API 呼叫失敗。")


# ==================================================
# 6. Drama IR 驗證與 Story Planner
# ==================================================

def _parse_and_validate_ir(raw_json: str) -> DramaIR:
    data = json.loads(raw_json)
    ir = DramaIR.model_validate(data)

    if len(ir.shots) != 3:
        raise ValueError(
            f"目前有 {len(ir.shots)} 個鏡頭，必須恰好為 3 個。"
        )

    actual_ids = [shot.shot_id for shot in ir.shots]
    if actual_ids != [1, 2, 3]:
        raise ValueError(f"鏡頭編號錯誤：{actual_ids}")

    for shot in ir.shots:
        for char_id in shot.character_ids:
            if char_id not in ir.characters:
                raise ValueError(
                    f"Shot {shot.shot_id} 使用不存在的人物 ID：{char_id}"
                )

        for prop_id in shot.prop_ids:
            if prop_id not in ir.props:
                raise ValueError(
                    f"Shot {shot.shot_id} 使用不存在的道具 ID：{prop_id}"
                )

    return ir


def generate_drama_ir(story_text: str) -> DramaIR:
    contents = f"""
請依照系統規則，把以下原始劇情轉換成 Drama IR。
請特別檢查每個動作的目標物、容器、接收物及目的地，不可只抽取人物手上拿的東西。

【使用者原始劇情】
{story_text}
"""

    raw_json = call_gemini(contents)

    # 格式錯誤時最多修正一次
    ir = None
    for repair_attempt in range(2):
        try:
            ir = _parse_and_validate_ir(raw_json)
            break
        except Exception as e:
            if repair_attempt == 1:
                raise ValueError(
                    f"Drama IR 格式修正後仍不符合要求：{e}"
                ) from e

            print("\n⚠️ Drama IR 格式不符合要求，要求 Gemini 修正...")
            repair_contents = f"""
請修正以下 Drama IR。原始劇情不可改變。

原始劇情：
{story_text}

目前 JSON：
{raw_json}

格式錯誤：
{e}

請修正所有欄位、人物／道具 ID、三個鏡頭數量及狀態連續性。
同時再次檢查原始劇情中明確提到的所有實體物件，包括動作目標物及容器。
只輸出完整合法 JSON。
"""
            raw_json = call_gemini(repair_contents)

    # 第二階段：語意覆蓋率審核，避免只通過 JSON 格式卻漏掉劇情物件
    print("\n========== Story Coverage Audit ==========")
    audit_contents = f"""
【使用者原始劇情】
{story_text}

【候選 Drama IR】
{ir.model_dump_json(indent=2)}

請逐項比對原始劇情，修正遺漏的明確物件、動作目標及場景必要元素。
例如，若原始劇情提到把某物放進／丟進某容器，容器必須獨立建立 prop，不能只出現在動作文字。
請輸出修正後的完整 Drama IR JSON。
"""

    try:
        audited_raw = call_gemini(
            audit_contents,
            system_instruction=SEMANTIC_AUDIT_PROMPT
        )
        audited_ir = _parse_and_validate_ir(audited_raw)
        print("✅ 劇情物件與動作目標覆蓋率審核完成。")
        return audited_ir

    except Exception as e:
        # 語意審核失敗時不丟棄原本可用的 IR，但清楚告知使用者。
        print("\n⚠️ 語意審核未能完成，暫時沿用第一版 Drama IR。")
        print("原因：", type(e).__name__, e)
        return ir


# ==================================================
# 7. Continuity Checker
# ==================================================

def run_continuity(ir: DramaIR):
    print("\n========== Continuity Checker ==========")
    violations = check_continuity(ir)

    if violations:
        print("⚠️ 發現連續性問題：")
        for item in violations:
            print("-", item)
    else:
        print("✅ 三個鏡頭的基本連續性檢查通過！")

    return violations


# ==================================================
# 8. Prompt Compiler
# ==================================================

def run_compiler(ir: DramaIR):
    print("\n========== Prompt Compiler ==========")
    compiled_shots = compile_to_tool(ir, TARGET_VIDEO_TOOL)

    for shot in compiled_shots:
        print(f"\n========== Shot {shot.shot_id} ==========")
        print("控制模式：", shot.control_mode)
        print("所需參考素材：")

        for asset in shot.required_assets:
            print(" -", asset)

        if shot.unsatisfiable_constraints:
            print("\n⚠️ 工具限制：")
            for warning in shot.unsatisfiable_constraints:
                print(" -", warning)

        print("\n完整影片生成提示詞：")
        print(shot.prompt_text)

    return compiled_shots


# ==================================================
# 9. 儲存輸出結果
# ==================================================

def save_outputs(ir: DramaIR, compiled_shots: list):
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_dir / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "drama_ir.json").write_text(
        ir.model_dump_json(indent=2),
        encoding="utf-8"
    )

    prompt_content = "\n\n".join(
        f"========== SHOT {shot.shot_id} ==========\n{shot.prompt_text}"
        for shot in compiled_shots
    )
    (run_dir / "compiled_prompts.txt").write_text(
        prompt_content,
        encoding="utf-8"
    )

    (run_dir / "compiled_shots.json").write_text(
        json.dumps(
            [shot.model_dump() for shot in compiled_shots],
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n========== 輸出檔案已儲存 ==========")
    print("Drama IR：", run_dir / "drama_ir.json")
    print("影片提示詞：", run_dir / "compiled_prompts.txt")
    print("編譯資料：", run_dir / "compiled_shots.json")

    return run_dir


# ==================================================
# 10. 主程式
# ==================================================

def main():
    print("=" * 55)
    print("AI MULTI-SHOT DRAMA GENERATION SYSTEM V2.2")
    print("=" * 55)
    print("目前 Gemini 模型：", MODEL_NAME)

    story_input = input("\n請輸入你的短劇劇情：\n").strip()
    if not story_input:
        print("劇情不能為空！")
        return

    print("\n========== Story Planner ==========")
    drama_ir = generate_drama_ir(story_input)

    print("\n✅ Drama IR 生成成功！")
    print("實際鏡頭數量：", len(drama_ir.shots))

    print("\n========== Drama IR ==========")
    print(drama_ir.model_dump_json(indent=2))

    violations = run_continuity(drama_ir)
    compiled_shots = run_compiler(drama_ir)
    run_dir = save_outputs(drama_ir, compiled_shots)

    print("\n========== Pollinations Classic 三鏡頭圖片生成 ==========")
    asset_records = []

    try:
        asset_records = generate_reference_assets(
            ir=drama_ir,
            output_dir=run_dir,
            only_first_character=False,
            generate_props=True,
            overwrite=False,
            story_text=story_input,
            review=True
        )

        print("\n========== 三鏡頭圖片審核結果 ==========")
        for asset in asset_records:
            print("\n素材類型：", asset["asset_type"])
            print("素材名稱：", asset["name"])
            print("生成狀態：", asset["status"])
            print("審核狀態：", asset.get("review_status"))

            if asset.get("reason"):
                print("暫停原因：", asset["reason"])
            if asset.get("error"):
                print("錯誤：", asset["error"])

    except Exception as e:
        print("\n⚠️ Classic API 三鏡頭圖片生成流程失敗。")
        print("錯誤類型：", type(e).__name__)
        print("錯誤內容：", e)

    success_count = sum(
        1 for asset in asset_records
        if asset["status"] in ["generated", "existing"]
    )
    failed_count = sum(
        1 for asset in asset_records
        if asset["status"] == "failed"
    )
    blocked_count = sum(
        1 for asset in asset_records
        if asset["status"] == "blocked"
    )
    approved_count = sum(
        1 for asset in asset_records
        if asset.get("review_status") == "approved"
    )
    pending_count = sum(
        1 for asset in asset_records
        if asset.get("review_status") == "pending_review"
    )
    rejected_count = sum(
        1 for asset in asset_records
        if asset.get("review_status") == "rejected"
    )

    all_assets_approved = (
        len(asset_records) == len(drama_ir.shots)
        and all(
            asset["status"] in ["generated", "existing"]
            and asset.get("review_status") == "approved"
            for asset in asset_records
        )
    )

    print("\n========== Pipeline 完成 ==========")
    print("原始劇情：", story_input)
    print("Story Planner：成功")
    print("Drama IR：成功")
    print("鏡頭數量：", len(drama_ir.shots), "/ 3")
    print("Continuity Checker：", "發現問題" if violations else "PASS")
    print("Prompt Compiler：成功")
    print("編譯鏡頭：", len(compiled_shots))
    print("分鏡圖片生成成功：", success_count)
    print("分鏡圖片生成失敗：", failed_count)
    print("因必要圖片失敗而暫停：", blocked_count)
    print("人工審核通過：", approved_count)
    print("等待人工審核：", pending_count)
    print("人工拒絕：", rejected_count)
    print("輸出資料夾：", run_dir)

    if all_assets_approved:
        print("三鏡頭圖片審核關卡：PASS")
    else:
        print("三鏡頭圖片審核關卡：BLOCKED，尚不能進入影片生成")

    print("影片生成：尚未連接真實影片 API")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n使用者中止程式。")
    except Exception as e:
        print("\n❌ 系統執行失敗。")
        print("錯誤類型：", type(e).__name__)
        print("錯誤內容：", e)
