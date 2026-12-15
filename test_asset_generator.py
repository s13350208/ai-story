
from pathlib import Path

from src.schema import DramaIR
from src.asset_generator import generate_reference_assets


# ==================================================
# 1. 找到最新一次執行結果
# ==================================================

output_root = Path("outputs")

if not output_root.exists():

    raise FileNotFoundError(
        "找不到 outputs 資料夾，請先執行 python main.py。"
    )


run_dirs = [

    folder

    for folder in output_root.glob("run_*")

    if (folder / "drama_ir.json").exists()

]

if not run_dirs:

    raise FileNotFoundError(
        "找不到 Drama IR，請先執行 python main.py。"
    )


latest_run = max(

    run_dirs,

    key=lambda folder: (
        folder / "drama_ir.json"
    ).stat().st_mtime

)


print("找到最新 Drama IR：", latest_run)


# ==================================================
# 2. 讀取 Drama IR
# ==================================================

ir_path = latest_run / "drama_ir.json"

ir = DramaIR.model_validate_json(

    ir_path.read_text(
        encoding="utf-8"
    )

)

print("\nDrama IR 讀取成功！")

print("人物數量：", len(ir.characters))

print("道具數量：", len(ir.props))


# ==================================================
# 3. 設定本次測試
# ==================================================

# 第一次只生成一個人物
ONLY_FIRST_CHARACTER = True

# 第一次先不生成道具
GENERATE_PROPS = False

# 如果圖片已存在，不重新生成
OVERWRITE = False


# ==================================================
# 4. 執行 AI Horde 圖片生成器
# ==================================================

assets = generate_reference_assets(

    ir=ir,

    output_dir=latest_run,

    only_first_character=ONLY_FIRST_CHARACTER,

    generate_props=GENERATE_PROPS,

    overwrite=OVERWRITE

)


# ==================================================
# 5. 顯示測試結果
# ==================================================

print("\n========== 測試完成 ==========")

for asset in assets:

    print("\n類型：", asset["asset_type"])

    print("名稱：", asset["name"])

    print("檔案：", asset["file"])

    print("狀態：", asset["status"])


print("\n輸出資料夾：", latest_run)

print("\n請到 VS Code 左側 Explorer 查看圖片。")
