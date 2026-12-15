
from src.schema import DramaIR


def check_continuity(ir: DramaIR) -> list[str]:

    violations = []

    shots = ir.shots

    # ==================================================
    # 1. 強制檢查鏡頭數量
    # ==================================================

    if len(shots) != 3:

        violations.append(
            f"鏡頭數量錯誤：目前有 {len(shots)} 個，必須是 3 個。"
        )

    # ==================================================
    # 2. 檢查鏡頭編號
    # ==================================================

    for index, shot in enumerate(shots, start=1):

        if shot.shot_id != index:

            violations.append(
                f"鏡頭編號錯誤：預期 Shot {index}，"
                f"實際為 Shot {shot.shot_id}。"
            )

    # ==================================================
    # 3. 檢查人物是否存在
    # ==================================================

    for shot in shots:

        for character_id in shot.character_ids:

            if character_id not in ir.characters:

                violations.append(
                    f"Shot {shot.shot_id}："
                    f"人物 {character_id} 不存在於人物資料中。"
                )

    # ==================================================
    # 4. 檢查道具是否存在
    # ==================================================

    for shot in shots:

        for prop_id in shot.prop_ids:

            if prop_id not in ir.props:

                violations.append(
                    f"Shot {shot.shot_id}："
                    f"道具 {prop_id} 不存在於道具資料中。"
                )

    # ==================================================
    # 5. 檢查每個鏡頭是否具有完整狀態資料
    # ==================================================

    for shot in shots:

        before_state = shot.state_before

        after_state = shot.state_after

        before_keys = set(before_state.keys())

        after_keys = set(after_state.keys())

        # 開始狀態不能為空
        if not before_keys:

            violations.append(
                f"Shot {shot.shot_id}："
                "缺少 state_before 開始狀態資料。"
            )

        # 結束狀態不能為空
        if not after_keys:

            violations.append(
                f"Shot {shot.shot_id}："
                "缺少 state_after 結束狀態資料。"
            )

        # 開始狀態與結束狀態必須追蹤相同欄位
        missing_before = after_keys - before_keys

        missing_after = before_keys - after_keys

        for key in missing_before:

            violations.append(
                f"Shot {shot.shot_id}："
                f"開始狀態缺少 {key}。"
            )

        for key in missing_after:

            violations.append(
                f"Shot {shot.shot_id}："
                f"結束狀態缺少 {key}。"
            )

    # ==================================================
    # 6. 檢查相鄰鏡頭狀態是否連續
    # ==================================================

    for index in range(len(shots) - 1):

        current_shot = shots[index]

        next_shot = shots[index + 1]

        current_state = current_shot.state_after

        next_state = next_shot.state_before

        all_keys = (
            set(current_state.keys())
            | set(next_state.keys())
        )

        for key in all_keys:

            # 前一鏡頭缺少狀態欄位
            if key not in current_state:

                violations.append(
                    f"Shot {current_shot.shot_id} 結束狀態"
                    f"缺少 {key}。"
                )

                continue

            # 下一鏡頭缺少狀態欄位
            if key not in next_state:

                violations.append(
                    f"Shot {next_shot.shot_id} 開始狀態"
                    f"缺少 {key}。"
                )

                continue

            current_value = current_state[key]

            next_value = next_state[key]

            # 比較前一鏡頭結束與下一鏡頭開始的狀態
            if current_value != next_value:

                violations.append(
                    f"Shot {current_shot.shot_id} → "
                    f"Shot {next_shot.shot_id}："
                    f"{key} 不一致。"
                    f"前一鏡頭：{current_value}；"
                    f"下一鏡頭：{next_value}"
                )

    return violations
