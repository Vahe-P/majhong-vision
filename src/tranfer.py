
if __name__ == "__main__":

    import os
    import json

    base_dir = r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data\output\training_data\main_outputs"

    # 1️⃣ 找所有子文件夹
    sub_dirs = [
        os.path.join(base_dir, d)
        for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]

    if not sub_dirs:
        raise FileNotFoundError("main_outputs 下没有任何子文件夹")

    # 2️⃣ 取“最新”的文件夹（按修改时间）
    latest_dir = max(sub_dirs, key=os.path.getmtime)

    print("使用的最新目录：", latest_dir)

    # 3️⃣ 找这个目录里的 json 文件（你可以按需要筛选）
    json_files = [
        os.path.join(latest_dir, f)
        for f in os.listdir(latest_dir)
        if f.endswith(".json")
    ]

    if not json_files:
        raise FileNotFoundError("最新目录下没有 json 文件")

    # 4️⃣ 如果有多个 json，再取最新的那个
    latest_json = max(json_files, key=os.path.getmtime)

    print("使用的 json 文件：", latest_json)

    # 5️⃣ 读取
    with open(latest_json, "r", encoding="utf-8") as f:
        old_data = json.load(f)


    new_event = convert_event(old_data)
    api_inputs_dir = r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data\output\training_data\api_inputs"
    os.makedirs(api_inputs_dir, exist_ok=True)

    # ✅ 用文件夹名作为 run_id：包含 时间戳 + 序列号
    run_id = "_".join(os.path.basename(latest_dir).split("_")[:2])  # 例如：20260209_102143_521938

    new_json_path = os.path.join(api_inputs_dir, f"{run_id}.new.json")

    with open(new_json_path, "w", encoding="utf-8") as f:
        json.dump(new_event, f, ensure_ascii=False, indent=2)

    print("✅ 写入：", new_json_path)