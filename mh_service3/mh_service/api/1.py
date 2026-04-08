import os
import sys
import requests
import time
import json
import glob
import queue
from pathlib import Path
import threading
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from collections import deque
from datetime import datetime, timezone
import subprocess
import signal
import pyttsx3
from transformer import can_win_hand_flexible
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 180)   # 语速
tts_engine.setProperty("volume", 1.0) # 音量 0-1

# 最近 5 帧检测缓冲（自动覆盖最旧的）
FRAME_BUF = deque(maxlen=3)

# 帧序号（sample_index）递增
FRAME_INDEX = 0

import tkinter as tk
from tkinter import ttk

from PIL import ImageGrab
from PIL import Image
from ultralytics import YOLO
from typing import Optional, Dict, Any

# ======================
# 配置区：你只需要改这里
# ======================
@dataclass
class AppConfig:
    # 你的 YOLO .pt 文件路径
    yolo_pt_path: str = r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data\src\best.pt"

    # 你的 main 所在包的“包根目录”
    # 例如你之前：C:\Users\Admin\Desktop\123\mahjong_data\mahjong_data
    project_root: str = r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data"

    # 用 -m 启动的模块路径（解决你之前相对导入报错）
    # 如果你的 main.py 在 project_root\src\main.py
    main_module: str = "src.main"

    # main 的可选参数
    regions_yaml: str = r"config\regions.yaml"
    formats: str = "json"       # 只要 json 更方便读
    verbose: bool = False
    per_game: bool = False
    no_split: bool = False

    # 流式间隔（秒）
    interval_sec: float = 1

    # 临时目录：截图、检测json、main输出
    work_dir: str = r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data\output\training_data"


CFG = AppConfig()


# ======================
# 工具函数
# ======================
def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")
import time, json
from pathlib import Path

def t_ms(t0: float, t1: float) -> float:
    return (t1 - t0) * 1000.0

def wait_for_json_ready_strict(path: Path, timeout: float = 5.0) -> bool:
    """
    更稳：文件存在 + size稳定 + json可解析
    """
    start = time.perf_counter()
    last_size = -1
    stable = 0
    while time.perf_counter() - start < timeout:
        if path.exists():
            size = path.stat().st_size
            if size > 0 and size == last_size:
                stable += 1
            else:
                stable = 0
            last_size = size

            if stable >= 2:  # 连续两次稳定
                try:
                    json.loads(path.read_text(encoding="utf-8"))
                    return True
                except Exception:
                    pass
        time.sleep(0.05)
    return False


def setup_style(root: tk.Tk):
    style = ttk.Style(root)
    # 必须用 clam，不然按钮颜色改不动
    style.theme_use("clam")

    # 浅蓝色按钮
    style.configure(
        "Blue.TButton",
        background="#6EC1FF",  # 浅蓝
        foreground="#003366",  # 深蓝字
        padding=(12, 6),
        borderwidth=1
    )

    # 鼠标悬停效果
    style.map(
        "Blue.TButton",
        background=[
            ("active", "#4DA6FF"),  # 悬停时更深一点
            ("pressed", "#3399FF")
        ],
        foreground=[
            ("active", "white")
        ]
    )
    # 尽量用系统原生主题（win: vista / xpnative, mac: aqua, linux: clam）
    # 如果主题不存在就忽略
    for t in ("vista", "xpnative", "aqua", "clam"):
        try:
            style.theme_use(t)
            break
        except:
            pass

    default_font = ("Microsoft YaHei UI", 10)  # mac 可换 ("PingFang SC", 11)
    root.option_add("*Font", default_font)

    # 一些通用样式
    style.configure("TFrame", padding=0)
    style.configure("Card.TFrame", padding=10, relief="solid", borderwidth=1)
    style.configure("Title.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
    style.configure("Subtle.TLabel", foreground="#666666")
    style.configure("Blue.TFrame", background="#003366")
    style.configure("Primary.TButton", padding=(12, 6))
    style.configure("Danger.TButton", padding=(12, 6))

    # Separator 更细一点
    style.configure("TSeparator", background="#DDDDDD")


# StreamApp.__init__ 里最前面调用

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

from typing import Optional
from pathlib import Path

def speak(text: str):
    tts_engine.say(text)
    tts_engine.runAndWait()

def latest_json_under(dir_path: Path) -> Optional[Path]:
    # 找 dir 下最新修改的 .json
    files = list(dir_path.rglob("*.json"))
    if not files:
        return None
    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return files[0]


import os, sys, subprocess
from pathlib import Path

def run_main_on_json(input_json: Path, out_dir: Path):
    CFG.python_exe = r"D:\conda\python.exe"
    cmd = [
        CFG.python_exe,           # ✅ 强制 tf python（别用 sys.executable）
        "-m", CFG.main_module,
        "-i", str(input_json),
        "-o", str(out_dir),
        "-f", CFG.formats,
        "--no-split",             # ✅ 默认禁分局
    ]

    config_path = (Path(CFG.project_root) / CFG.regions_yaml)
    if config_path.exists():
        cmd += ["-c", str(config_path)]

    if CFG.verbose:
        cmd += ["-v"]
    if CFG.per_game:
        cmd += ["--per-game"]

    env = os.environ.copy()
    env["PYTHONPATH"] = CFG.project_root + os.pathsep + env.get("PYTHONPATH", "")

    # ✅ 强烈建议：把命令打出来
    print("CMD:", cmd)
    print("CWD:", CFG.project_root)
    print("PYTHONPATH:", env["PYTHONPATH"])

    p = subprocess.run(
        cmd,
        cwd=CFG.project_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    print("MAIN rc:", p.returncode)
    if p.stdout and p.stdout.strip():
        print("MAIN stdout:\n", p.stdout)
    if p.stderr and p.stderr.strip():
        print("MAIN stderr:\n", p.stderr)
    return p.returncode, p.stdout, p.stderr


def screenshot_fullscreen_to(png_path):
    img = ImageGrab.grab()   # 全屏
    img.save(png_path)
from PIL import ImageGrab

def screenshot_fullscreen():
    """
    返回 PIL.Image，不保存文件
    """
    img = ImageGrab.grab(all_screens=True)  # 多屏
    return img

round_no = 1
win_count = 0
total_score = 0.0
def format_overlay_from_all_records(data: Any) -> str:
    if not isinstance(data, list) or not data:
        return "No records"

    # --- 局数：函数内持久化 ---
    global round_no, win_count, total_score

    rec = data[-1]
    prev = data[-2] if len(data) >= 2 else None

    discards = rec.get("discards") or {}
    prev_discards = (prev.get("discards") or {}) if prev else {}

    def n(d: dict, key: str) -> int:
        return len(d.get(key, []) or [])

    # ✅ 任意玩家触发：上一条>2，当前<=1
    if prev:
        for key in ("player_0", "player_1", "player_2"):
            if n(prev_discards, key) > 2 and n(discards, key) <= 1:
                round_no += 1
                # ------------------------
                # 判断是否胡牌
                # ------------------------
                last_hand = prev.get("hand", [])
                last_type = prev.get("action_type")

                win_result = can_win_hand_flexible(last_hand)

                if win_result.get("ok", False):

                    win_count += 1

                    # ------------------------
                    # 1️⃣ 胡牌基础分
                    # ------------------------
                    if last_type == "draw":
                        base_score = 15 * 2  # 自摸
                    else:
                        base_score = 15  # 点炮

                    # ------------------------
                    # 2️⃣ 副露加分
                    # ------------------------
                    melds = prev.get("melds", [])
                    meld_tile_count = 0

                    if isinstance(melds, list):
                        for m in melds:
                            if isinstance(m, dict):
                                tiles = m.get("tiles", [])
                                meld_tile_count += len(tiles)
                            elif isinstance(m, list):
                                meld_tile_count += len(m)

                    meld_score = meld_tile_count * 2.5

                    # ------------------------
                    # 累加总分
                    # ------------------------
                    total_score += base_score + meld_score

                break


    win_rate = win_count / round_no if round_no > 0 else 0
    # ===== 你原来的字段 =====
    gameid = rec.get("gameid", "NA")
    step = rec.get("step", "NA")
    pid = rec.get("player_id", "NA")

    hand = rec.get("hand") or []
    melds = rec.get("melds") or {}
    godtile = rec.get("godtile", "NA")
    action_type = rec.get("action_type", "NA")

    # --- 中文转换 ---
    def cn(tile):
        if tile is None:
            return "无"
        return mahjong_to_chinese(tile)

    def cn_list(lst):
        return [cn(t) for t in (lst or [])]

    # 三家弃牌
    d0 = cn_list(discards.get("player_0", []))
    d1 = cn_list(discards.get("player_1", []))
    d2 = cn_list(discards.get("player_2", []))

    # 副露
    m0 = cn_list(melds.get("player_0", []))
    m1 = cn_list(melds.get("player_1", []))
    m2 = cn_list(melds.get("player_2", []))
    hand_cn = cn_list(hand)

    godtile_cn = cn(godtile)

    text = (
        f"第{round_no}局 | game: {gameid} | step: {step} | pid: {pid}\n"
        f"胜利: {win_count} | "
        f"胜率: {win_rate:.2%} | "
        f"总分: {total_score:.1f} | "
        f"action: {action_type} | 财神: {godtile_cn}\n"
        f"手牌({len(hand_cn)}): {' '.join(hand_cn)}\n"
        f"弃牌:\n"
        f"  P0[{len(d0)}]: {' '.join(d0)}\n"
        f"  P1[{len(d1)}]: {' '.join(d1)}\n"
        f"  P2[{len(d2)}]: {' '.join(d2)}\n"
        f"副露:\n"
        f"  P0[{len(m0)}]: {' '.join(m0)}\n"
        f"  P1[{len(m1)}]: {' '.join(m1)}\n"
        f"  P2[{len(m2)}]: {' '.join(m2)}"
    )
    return text
from pathlib import Path
from typing import Dict, Any, Optional, Union
import json, time
from datetime import datetime, timezone

# 可选：如果你项目里已引入就不用重复 import
try:
    import numpy as np
except Exception:
    np = None

try:
    from PIL import Image
except Exception:
    Image = None


def yolo_infer_to_detection_json(
    model,
    image_path: Union[Path, str, "np.ndarray", "Image.Image"],  # ✅ 兼容内存输入
    out_json: Path,
    *,
    input_id: str = "screen_stream",
    input_dir: str = "",
    recursive: bool = False,
    video_count: int = 1,
    start_sec: float = 0.0,
    interval_sec: float = 1.0,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 2560,
    scale_width: int = 2560,
    device: str = "0",
    model_name: str = "",
    annotated_images_enabled: bool = False,
    annotated_output_dir: str = "",
    save_only_if_detected: bool = False,
    image_ext: str = ".jpg",
    jpeg_quality: int = 90,
    orig_width: Optional[int] = 2560,
    orig_height: Optional[int] = 1600,
    scaled_width: Optional[int] = 2560,
    scaled_height: Optional[int] = 1600,
    fps_reported: Optional[float] = 1.0,
    duration_sec: Optional[float] = None,
    ffmpeg_vf: str = ""
) -> Dict[str, Any]:
    """
    每次调用：
    1) YOLO 推理得到 dets
    2) 把这一帧加入 FRAME_BUF（最多保留 5 帧）
    3) 写 out_json：payload.videos[0].frames = 最近 5 帧
    4) 返回 payload
    """
    global FRAME_INDEX, FRAME_BUF

    # ========= 0) 兼容：输入可能是 Path / str / numpy / PIL =========
    source = None
    path_for_meta = None

    # Path / str -> 仍然走文件
    if isinstance(image_path, (Path, str)):
        path_for_meta = str(image_path)
        source = path_for_meta

    # numpy -> 直接喂给 yolo
    elif np is not None and isinstance(image_path, np.ndarray):
        source = image_path
        path_for_meta = "<memory>"

        # 自动补 orig size（H,W,C）
        try:
            orig_height = int(image_path.shape[0])
            orig_width = int(image_path.shape[1])
            scaled_height = orig_height if scaled_height is None else scaled_height
            scaled_width = orig_width if scaled_width is None else scaled_width
        except Exception:
            pass

    # PIL.Image -> 转 numpy
    elif Image is not None and isinstance(image_path, Image.Image):
        if np is None:
            raise RuntimeError("numpy 未安装，无法处理 PIL.Image 输入")
        source = np.array(image_path)
        path_for_meta = "<memory>"
        try:
            orig_width, orig_height = image_path.size
            scaled_width = orig_width if scaled_width is None else scaled_width
            scaled_height = orig_height if scaled_height is None else scaled_height
        except Exception:
            pass

    else:
        raise TypeError(f"Unsupported image_path type: {type(image_path)}")

    # ========= 1) YOLO 推理 =========
    results = model.predict(
        source=source,
        verbose=False,
        imgsz=1440,   # 你原来写死 1440，我保留；需要就改成 imgsz=imgsz
        conf=0.2,     # 你原来写死 0.2，我保留；需要就改成 conf=conf
        iou=iou
    )
    r0 = results[0]

    # ========= 2) 解析 detections =========
    dets = []
    if r0.boxes is not None:
        boxes = r0.boxes
        names_map = getattr(r0, "names", None) or getattr(model, "names", None) or {}
        for i in range(len(boxes)):
            b = boxes[i]
            xyxy = b.xyxy[0].tolist()
            conf_v = float(b.conf[0].item()) if b.conf is not None else None
            cls_id = int(b.cls[0].item()) if b.cls is not None else None
            name = names_map.get(cls_id, str(cls_id))
            dets.append({
                "class_id": cls_id,
                "class_name": name,
                "confidence": conf_v,
                "bbox_xyxy": xyxy
            })

    # ========= 3) 生成“这一帧” =========
    FRAME_INDEX += 1
    frame = {
        "sample_index": FRAME_INDEX,
        "timestamp_sec": float(time.time()),
        "detections": dets
    }

    # ========= 4) 加入 5 帧窗口 =========
    FRAME_BUF.append(frame)

    # ========= 5) run_meta =========
    run_meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
        "input_dir": input_dir,
        "recursive": recursive,
        "video_count": video_count,
        "start_sec": start_sec,
        "interval_sec": interval_sec,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "scale_width": scale_width,
        "device": device,
        "model": model_name or "yolo_model",
        "annotated_images": {
            "enabled": annotated_images_enabled,
            "output_dir": annotated_output_dir,
            "save_only_if_detected": save_only_if_detected,
            "image_ext": image_ext,
            "jpeg_quality": jpeg_quality
        }
    }

    # ========= 6) video_meta + frames =========
    video_meta = {
        "id": input_id,
        "path": path_for_meta,   # ✅ 内存输入时就是 "<memory>"
        "orig_width": orig_width,
        "orig_height": orig_height,
        "scaled_width": scaled_width,
        "scaled_height": scaled_height,
        "fps_reported": fps_reported,
        "duration_sec": duration_sec,
        "start_sec": start_sec,
        "interval_sec": interval_sec,
        "ffmpeg_vf": ffmpeg_vf,
        "annotated_images": {
            "enabled": annotated_images_enabled,
            "output_dir": annotated_output_dir,
            "save_only_if_detected": save_only_if_detected,
            "image_ext": image_ext,
            "jpeg_quality": jpeg_quality
        }
    }

    payload = {
        "run_meta": run_meta,
        "videos": [
            {
                "video_meta": video_meta,
                "frames": list(FRAME_BUF)
            }
        ]
    }

    # ========= 7) 写 rolling.det.json =========
    ensure_dir(out_json.parent)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


import json
from typing import Any, Dict, List, Optional
from pathlib import Path
from typing import Optional

def find_all_records_json(out_dir: Path) -> Optional[Path]:
    files = sorted(
        out_dir.glob("all_records_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )
    return files[0] if files else None


# 创建麻将代号到中文的映射字典
# 先建立数字代号到中文的主映射
mahjong_num_to_cn = {
    # 万子 0-8
    0: "一万", 1: "二万", 2: "三万", 3: "四万", 4: "五万",
    5: "六万", 6: "七万", 7: "八万", 8: "九万",
    # 条子 9-17
    9: "一条", 10: "二条", 11: "三条", 12: "四条", 13: "五条",
    14: "六条", 15: "七条", 16: "八条", 17: "九条",
    # 筒子 18-26
    18: "一筒", 19: "二筒", 20: "三筒", 21: "四筒", 22: "五筒",
    23: "六筒", 24: "七筒", 25: "八筒", 26: "九筒",
    # 风牌 27-30
    27: "东风", 28: "南风", 29: "西风", 30: "北风",
    # 箭牌 31-33
    31: "红中", 32: "发财", 33: "白板"
}

# 建立字母代号到数字代号的映射（方便反向查找）
mahjong_code_to_num = {
    # 万子
    "1C": 0, "2C": 1, "3C": 2, "4C": 3, "5C": 4,
    "6C": 5, "7C": 6, "8C": 7, "9C": 8,
    # 条子
    "1B": 9, "2B": 10, "3B": 11, "4B": 12, "5B": 13,
    "6B": 14, "7B": 15, "8B": 16, "9B": 17,
    # 筒子
    "1D": 18, "2D": 19, "3D": 20, "4D": 21, "5D": 22,
    "6D": 23, "7D": 24, "8D": 25, "9D": 26,
    # 风牌
    "EW": 27, "SW": 28, "WW": 29, "NW": 30,
    # 箭牌
    "RD": 31, "GD": 32, "WD": 33
}


def mahjong_to_chinese(code):
    """
    将麻将代号（数字或字母）转换为中文名称
    :param code: 输入的代号，可以是int类型（如0）或str类型（如"1D"）
    :return: 对应的中文名称，若不存在则返回"未知牌型"
    """
    # 如果输入是数字，直接查找
    if isinstance(code, int):
        return mahjong_num_to_cn.get(code, "未知牌型")
    # 如果输入是字符串（字母代号），先转数字再查找
    elif isinstance(code, str):
        num = mahjong_code_to_num.get(code.upper(), -1)  # 统一转为大写，避免大小写问题
        return mahjong_num_to_cn.get(num, "未知牌型")
    # 其他类型返回未知
    else:
        return "未知牌型"

def cn(tile):
    if tile is None:
        return "无"
    return mahjong_to_chinese(tile)



def build_main_input_json_from_detection(det_json: dict, out_json: Path):
    """
    这里是“桥接层”：把 YOLO 检测结果组织成你 main.py 能吃的输入格式。
    你现在没把 main 需要的确切 schema 给全，我先给一个“通用可扩展”结构：

    - 如果你的 main 其实只需要某个字段（比如 regions / tiles / hand），你就在这里映射。
    - 先跑通流水线，再逐步把字段补齐成你想要的麻将状态。
    """
    # 示例：把检测结果原样包一层，main 侧你再解析
    # 你也可以改成你之前那种：
    # {"gameid": "...", "step": ..., "player_id": ..., "hand": [...], ...}
    main_input = {
        "gameid": "stream_game",
        "step": int(det_json.get("timestamp", 0)) % 1000000,
        "player_id": 0,
        "yolo": det_json,  # 把检测结果挂进去
    }

    out_json.write_text(json.dumps(main_input, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_result_json(result_json_path: Path) -> str:
    """
    把 main 输出结果 json 变成一段短文本展示。
    不知道你结果结构，我做“自适应摘要”：
    - 如果有 key: "summary"/"metrics"/"winrate" 等优先取
    - 否则展示前几个顶层 key
    """
    try:
        data = json.loads(result_json_path.read_text(encoding="utf-8"))
    except Exception as e:
        return f"结果 JSON 解析失败: {e}\n{result_json_path}"

    # 常见优先字段（你可按你项目改）
    for k in ["summary", "metrics", "result", "analysis", "score", "winrate"]:
        if isinstance(data, dict) and k in data:
            return f"{result_json_path.name}\n{k}: {data[k]}"

    if isinstance(data, dict):
        keys = list(data.keys())
        head = keys[:10]
        return f"{result_json_path.name}\nkeys: {head}"

    return f"{result_json_path.name}\n(type={type(data)})"





def run_transformer(all_records_json: Path, new_json: Path) -> int:
    """
    调用你自己的 transformer，把 all_records_*.json -> new.json
    你只要改 CMD 里 transformer.py 的路径和参数即可
    """
    transformer_py = Path(CFG.project_root) / "src/transformer.py"   # <- 改成你的真实路径
    cmd = [
        CFG.python_exe,               # 用同一个 tf python
        str(transformer_py),
        "-i", str(all_records_json),
        "-o", str(new_json),
    ]
    p = subprocess.run(
        cmd,
        cwd=str(transformer_py.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if p.returncode != 0:
        print("TRANSFORM rc:", p.returncode)
        print("TRANSFORM stdout:\n", p.stdout)
        print("TRANSFORM stderr:\n", p.stderr)
    return p.returncode


def run_api_main(new_json: Path) -> int:
    """
    python -m api.main --input new.json
    """
    # 你的 mh_service 根目录（包含 api/ 的那一层）
    service_root = Path(r"C:\Users\Administrator\Desktop\mahjong\mh_service3\mh_service")  # <- 改成你实际路径

    cmd = [
        CFG.python_exe,
        "-m", "api.main",
        "--input", str(new_json),
    ]

    # 关键：确保 api 包能被找到
    env = os.environ.copy()
    env["PYTHONPATH"] = str(service_root) + os.pathsep + env.get("PYTHONPATH", "")

    p = subprocess.run(
        cmd,
        cwd=str(service_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if p.returncode != 0:
        print("API rc:", p.returncode)
        print("API stdout:\n", p.stdout)
        print("API stderr:\n", p.stderr)
    return p.returncode



"""
def call_api_service(new_json: Path, url: str) -> dict:
    payload = json.loads(new_json.read_text(encoding="utf-8"))
    headers = {
        "Content-Type": "application/json"
    }
    r = requests.post(url, json=payload,  headers=headers,  timeout=10)
    r.raise_for_status()
    return r.json()
"""
def call_api_service(path_or_dict, url: str, session=None, timeout=(1.0, 3.5)):
    import json, time, requests
    session = session or requests.Session()

    if isinstance(path_or_dict, (str, Path)):
        payload = json.loads(Path(path_or_dict).read_text(encoding="utf-8"))
    else:
        payload = path_or_dict

    t0 = time.perf_counter()
    r = session.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    print(f"[API_CALL] {(time.perf_counter()-t0)*1000:.1f}ms")
    return r.json()

def format_api_decision(resp: dict) -> str:
    decision = resp.get("decision") or {}

    action_raw = decision.get("action", "NA")

    # 兼容 action 可能是 dict 的情况
    if isinstance(action_raw, dict):
        action = action_raw.get("type", "NA")
        tile = action_raw.get("tile", "NA")
    else:
        action = action_raw
        tile = decision.get("tile", "NA")

    conf = decision.get("confidence", None)
    conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "NA"

    return f"AI: {action} {tile} (conf={conf_s})"


import time
import json
from pathlib import Path

def wait_for_json_ready(path: Path, timeout: float = 2.0, interval: float = 0.05) -> bool:
    """
    等待 JSON 文件真正写完并且可解析：
    - 存在
    - size > 0
    - json.load 成功（避免半截文件）
    """
    start = time.time()
    last_size = -1

    while time.time() - start < timeout:
        if path.exists():
            try:
                size = path.stat().st_size
                if size > 0 and size == last_size:  # size 连续两次不变，基本写完
                    with open(path, "r", encoding="utf-8") as f:
                        json.load(f)
                    return True
                last_size = size
            except Exception:
                # 文件可能正在写，继续等
                pass

        time.sleep(interval)

    return False

def format_api_decision_multi_cn(resp: dict, top_k: int = 5) -> str:
    decision = resp.get("decision") or {}
    print("decision.action=", type(decision.get("action")), decision.get("action"))
    # ---- 兼容：action 可能是 str 或 dict ----
    action_raw = decision.get("action", "NA")
    tile = decision.get("tile", None)

    if isinstance(action_raw, dict):
        action = action_raw.get("type", "NA")
        # 有些后端把 tile 放 action 里
        tile = tile or action_raw.get("tile", None)
    else:
        action = action_raw

    conf = decision.get("confidence", None)
    conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "NA"

    def cn_tile(t):
        if not t:
            return "无"
        return mahjong_to_chinese(t)

    def cn_action(a) -> str:
        # ✅ 强制转成字符串再 lower，避免 dict 报错
        if isinstance(a, dict):
            a = a.get("type", "NA")
        a = str(a or "NA").lower()

        mapping = {
            "discard": "打出",
            "play": "打出",
            "drop": "打出",
            "chi": "吃",
            "peng": "碰",
            "pon": "碰",
            "gang": "杠",
            "kong": "杠",
            "hu": "胡",
            "win": "胡",
            "pass": "过",
            "draw": "摸牌",
            "ready": "听牌",
        }
        return mapping.get(a, a if a else "未知")

    # 主决策（全中文）
    main_line = f"主决策：{cn_action(action)} {cn_tile(tile)}   置信度：{conf_s}"

    # 候选（至少 top_k 行，不足补齐）
    cands = resp.get("candidates") or []
    cand_lines = []



    for i in range(1, top_k + 1):
        if i <= len(cands):
            c = cands[i - 1] or {}

            ca_raw = c.get("action", "NA")
            ct = c.get("tile", None)

            # ✅ 候选 action 也可能是 dict
            if isinstance(ca_raw, dict):
                ca = ca_raw.get("type", "NA")
                ct = ct or ca_raw.get("tile", None)
            else:
                ca = ca_raw

            score = c.get("score", None)
            score_s = f"{score:.3f}" if isinstance(score, (int, float)) else "NA"
            cand_lines.append(f"{i}. {cn_action(ca)} {cn_tile(ct)}   分数：{score_s}")


        else:
            cand_lines.append(f"{i}. 无")

    return main_line + "\n候选：\n" + "\n".join(cand_lines)




# ======================
# UI：主窗口 + 悬浮窗
# ======================
class FloatingWindow(tk.Toplevel):
    def __init__(self, master=None):
        super().__init__(master)

        self.attributes("-topmost", True)
        self.overrideredirect(True)

        try:
            self.attributes("-alpha", 0.98)
        except:
            pass

        # ===== 全局绿色系（你想更亮/更深就改这里）=====
        GREEN_BG = "#0B3D2E"     # 窗体大底色（深绿）
        GREEN_PANEL = "#0F5A41"  # 面板底色（中绿）
        GREEN_BAR = "#148A5A"    # 标题栏（亮一点的绿）
        GREEN_BORDER = "#0F5A41" # 边框/强调色（亮绿）
        TEXT_FG = "#FFFFFF"

        self.configure(bg=GREEN_BG)

        # ===== 外框 =====
        outer = tk.Frame(
            self,
            bg=GREEN_BG,
            highlightthickness=2,
            highlightbackground=GREEN_BORDER
        )
        outer.pack(fill="both", expand=True)

        # ===== 标题栏 =====
        titlebar = tk.Frame(outer, bg=GREEN_BAR, height=36)
        titlebar.pack(fill="x")

        title_label = tk.Label(
            titlebar,
            text="🀄 麻将 AI 实时分析",
            bg=GREEN_BAR,
            fg=TEXT_FG,
            font=("Microsoft YaHei UI", 10, "bold")
        )
        title_label.pack(side="left", padx=12)
        clear_btn = tk.Label(
            titlebar,
            text="清空",
            bg=GREEN_BAR,
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9),
            cursor="hand2"
        )
        clear_btn.pack(side="right", padx=(0, 8))
        clear_btn.bind("<Button-1>", lambda e: self.clear_text())

        close_btn = tk.Label(
            titlebar,
            text="✕",
            bg=GREEN_BAR,
            fg=TEXT_FG,
            font=("Microsoft YaHei UI", 12),
            cursor="hand2"
        )
        close_btn.pack(side="right", padx=12)
        close_btn.bind("<Button-1>", lambda e: self.withdraw())

        # 拖动
        titlebar.bind("<ButtonPress-1>", self._start_move)
        titlebar.bind("<B1-Motion>", self._do_move)
        title_label.bind("<ButtonPress-1>", self._start_move)
        title_label.bind("<B1-Motion>", self._do_move)

        # ===== 内容区域 =====
        content = tk.Frame(outer, bg=GREEN_BG)
        content.pack(fill="both", expand=True, padx=14, pady=12)

        # 当前牌局
        tk.Label(
            content,
            text="当前牌局",
            bg=GREEN_BG,
            fg=TEXT_FG,
            font=("Microsoft YaHei UI", 10, "bold")
        ).pack(anchor="w")

        self.overlay_text = tk.Text(
            content,
            height=12,
            wrap="word",
            bg=GREEN_PANEL,         # ✅ 变绿
            fg=TEXT_FG,
            insertbackground=TEXT_FG,
            bd=0,
            highlightthickness=2,
            highlightbackground=GREEN_BORDER,
            highlightcolor=GREEN_BORDER,
            padx=10,
            pady=8
        )
        self.overlay_text.pack(fill="both", expand=True, pady=(6, 12))
        self.overlay_text.configure(state="disabled")

        # 分隔线
        tk.Frame(content, bg=GREEN_BORDER, height=2).pack(fill="x", pady=(0, 10))

        # AI 决策
        tk.Label(
            content,
            text="AI 决策",
            bg=GREEN_BG,
            fg=TEXT_FG,
            font=("Microsoft YaHei UI", 10, "bold")
        ).pack(anchor="w")

        self.ai_text = tk.Text(
            content,
            height=8 ,
            wrap="word",
            bg=GREEN_PANEL,         # ✅ 变绿
            fg=TEXT_FG,
            insertbackground=TEXT_FG,
            bd=0,
            highlightthickness=2,
            highlightbackground=GREEN_BORDER,
            highlightcolor=GREEN_BORDER,
            padx=10,
            pady=8
        )
        self.ai_text.pack(fill="x", pady=(6, 0))
        self.ai_text.configure(state="disabled")

        #self.label = self.ai_text

        self._last_overlay = ""
        self._last_ai = ""

        self._drag_x = 0
        self._drag_y = 0

    def set_overlay_text(self, text: str):
        self._last_overlay = text
        self.overlay_text.configure(state="normal")
        self.overlay_text.delete("1.0", "end")
        self.overlay_text.insert("1.0", text)
        self.overlay_text.configure(state="disabled")

    def clear_text(self):
        self.overlay_text.configure(state="normal")
        self.overlay_text.delete("1.0", "end")
        self.overlay_text.configure(state="disabled")

        self.ai_text.configure(state="normal")
        self.ai_text.delete("1.0", "end")
        self.ai_text.configure(state="disabled")

    def set_ai_text(self, text: str):
        self._last_ai = text
        self.ai_text.configure(state="normal")
        self.ai_text.delete("1.0", "end")
        self.ai_text.insert("1.0", text)
        lines = text.splitlines()
        first = lines[0] if lines else ""
        rest = "\n".join(lines[1:]) if len(lines) > 1 else ""

        # 定义字体tag（只需要定义一次也行，这里重复定义也没事）
        self.ai_text.tag_config("main", font=("Microsoft YaHei UI", 14, "bold"))
        self.ai_text.tag_config("body", font=("Microsoft YaHei UI", 10))

        # 插入：第一行大字
        self.ai_text.insert("1.0", first + ("\n" if rest else ""), ("main",))

        # 插入：后面正常字号
        if rest:
            self.ai_text.insert("end", rest, ("body",))

        self.ai_text.configure(state="disabled")
        # 高亮“建议”
        self.ai_text.tag_config(
            "highlight",
            foreground="#B8FFCF",  # 亮浅绿字
            font=("Microsoft YaHei UI", 11, "bold")
        )
        start = self.ai_text.search("建议", "1.0", "end")
        if start:
            end = f"{start}+2c"
            self.ai_text.tag_add("highlight", start, end)

        self.ai_text.configure(state="disabled")

    def _start_move(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_move(self, event):
        x = self.winfo_x() + (event.x - self._drag_x)
        y = self.winfo_y() + (event.y - self._drag_y)
        self.geometry(f"+{x}+{y}")


class StreamApp(tk.Tk):
    def __init__(self):
        super().__init__()
        setup_style(self)
        self.title("Mahjong Stream Pipeline")
        self.geometry("850x260")
        self.http = requests.Session()





        self.status_var = tk.StringVar(value="Idle")
        self.running = False
        self.worker_thread = None
        self.ui_queue: queue.Queue[str] = queue.Queue()

        # YOLO model
        self.model = YOLO(CFG.yolo_pt_path)

        # dirs
        self.work_dir = Path(CFG.work_dir)
        self.img_dir = self.work_dir / "screens"
        self.det_dir = self.work_dir / "detections"
        self.in_dir = self.work_dir / "main_inputs"
        self.out_dir = self.work_dir / "main_outputs"

        for d in [self.img_dir, self.det_dir, self.in_dir, self.out_dir]:
            ensure_dir(d)

        # UI
        pad = 10
        main = ttk.Frame(self, padding=pad,style="Blue.TFrame")
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="流式管道：每秒 截图 → YOLO → 生成JSON → 调用 main → 显示结果").pack(anchor="w")

        btns = ttk.Frame(main, style="Blue.TButton")
        btns.pack(fill="x", pady=(10, 0))

        self.start_btn = ttk.Button(btns, text="开始", command=self.start_stream, style="Blue.TButton" )
        self.start_btn.pack(side="left")

        self.stop_btn = ttk.Button(btns, text="结束", command=self.stop_stream, state="disabled")
        self.stop_btn.pack(side="left", padx=(10, 0))

        self.float_btn = ttk.Button(btns, text="显示/隐藏悬浮窗", command=self.toggle_float)
        self.float_btn.pack(side="left", padx=(10, 0))

        ttk.Label(main, textvariable=self.status_var, foreground="gray").pack(anchor="w", pady=(10, 0))

        self.log = tk.Text(main, height=8, wrap="word")
        self.log.pack(fill="both", expand=True, pady=(10, 0))

        # floating window
        self.float_win = FloatingWindow(self)
        self.float_win.geometry("+60+60")

        # UI poll
        self.after(100, self._poll_queue)

        # --- scrcpy buttons ---
        self.scrcpy_proc = None

        self.scrcpy_start_btn = ttk.Button(btns, text="启动手机镜像", command=self.start_scrcpy)
        self.scrcpy_start_btn.pack(side="left", padx=(10, 0))

        self.scrcpy_stop_btn = ttk.Button(btns, text="停止镜像", command=self.stop_scrcpy, state="disabled")
        self.scrcpy_stop_btn.pack(side="left", padx=(10, 0))


        # --- API service buttons ---
        self.api_proc = None

        self.api_start_btn = ttk.Button(btns, text="启动API", command=self.start_api_service)
        self.api_start_btn.pack(side="left", padx=(10, 0))

        self.api_stop_btn = ttk.Button(btns, text="停止API", command=self.stop_api_service, state="disabled")
        self.api_stop_btn.pack(side="left", padx=(10, 0))

    def toggle_float(self):
        if self.float_win.state() == "withdrawn":
            self.float_win.deiconify()
        else:
            self.float_win.withdraw()

    def start_scrcpy(self):
        if self.scrcpy_proc and self.scrcpy_proc.poll() is None:
            self.ui_queue.put("scrcpy 已在运行中")
            return

        scrcpy_dir = Path(r"C:\Users\Administrator\Desktop\scrcpy-win64-v3.3.3")
        scrcpy_path = scrcpy_dir / "scrcpy.exe"

        # ✅ 先检查，给出明确提示
        if not scrcpy_dir.exists():
            self.ui_queue.put(f"启动 scrcpy 失败：目录不存在 -> {scrcpy_dir}")
            return
        if not scrcpy_path.exists():
            # 顺便列出目录下有哪些 exe，方便你一眼看出名字/位置
            exes = [p.name for p in scrcpy_dir.glob("*.exe")]
            self.ui_queue.put(f"启动 scrcpy 失败：找不到 {scrcpy_path}\n该目录下 exe: {exes}")
            return

        try:
            self.scrcpy_proc = subprocess.Popen(
                [str(scrcpy_path)],              # ✅ 用绝对路径
                cwd=str(scrcpy_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )
        except Exception as e:
            self.ui_queue.put(f"启动 scrcpy 失败: {e}")
            return

        self.ui_queue.put("已启动 scrcpy（手机镜像）")
        self.scrcpy_start_btn.configure(state="disabled")
        self.scrcpy_stop_btn.configure(state="normal")

        threading.Thread(target=self._pump_scrcpy_output, daemon=True).start()
    def _pump_scrcpy_output(self):
        try:
            for line in self.scrcpy_proc.stdout:
                line = line.rstrip("\n")
                if line:
                    self.ui_queue.put("[SCRCPY] " + line)
        except Exception as e:
            self.ui_queue.put(f"[SCRCPY] 读取输出异常: {e}")
        finally:
            self._on_scrcpy_exit()

    def _on_scrcpy_exit(self):
        rc = None
        if self.scrcpy_proc:
            rc = self.scrcpy_proc.poll()
        self.ui_queue.put(f"[SCRCPY] 进程已退出 rc={rc}")
        self.after(0, lambda: self.scrcpy_start_btn.configure(state="normal"))
        self.after(0, lambda: self.scrcpy_stop_btn.configure(state="disabled"))

    def stop_scrcpy(self):
        if not self.scrcpy_proc or self.scrcpy_proc.poll() is not None:
            self.ui_queue.put("scrcpy 未运行")
            self.scrcpy_start_btn.configure(state="normal")
            self.scrcpy_stop_btn.configure(state="disabled")
            return

        self.ui_queue.put("正在停止 scrcpy...")
        try:
            self.scrcpy_proc.terminate()
        except Exception as e:
            self.ui_queue.put(f"停止 scrcpy 失败: {e}")

    def start_api_service(self):
        # 已在运行
        if self.api_proc and self.api_proc.poll() is None:
            self.ui_queue.put("API 服务已在运行中")
            return

        service_root = r"C:\Users\Administrator\Desktop\mahjong\mh_service3\mh_service"
        cmd = [CFG.python_exe if hasattr(CFG, "python_exe") else sys.executable, "-m", "api.main"]

        try:
            self.api_proc = subprocess.Popen(
                cmd,
                cwd=service_root,                 # ✅ 等价于先 cd 到目录
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )
        except Exception as e:
            self.ui_queue.put(f"启动 API 失败: {e}")
            return

        self.ui_queue.put(f"启动 API: {' '.join(cmd)}  (cwd={service_root})")
        self.api_start_btn.configure(state="disabled")
        self.api_stop_btn.configure(state="normal")

        threading.Thread(target=self._pump_api_output, daemon=True).start()

    def _pump_api_output(self):
        try:
            for line in self.api_proc.stdout:
                line = line.rstrip("\n")
                if line:
                    self.ui_queue.put("[API] " + line)
        except Exception as e:
            self.ui_queue.put(f"[API] 读取输出异常: {e}")
        finally:
            self._on_api_exit()

    def _on_api_exit(self):
        rc = None
        if self.api_proc:
            rc = self.api_proc.poll()
        self.ui_queue.put(f"[API] 进程已退出 rc={rc}")
        # 恢复按钮（用 after，避免线程直接操作 UI）
        self.after(0, lambda: self.api_start_btn.configure(state="normal"))
        self.after(0, lambda: self.api_stop_btn.configure(state="disabled"))

    def stop_api_service(self):
        if not self.api_proc or self.api_proc.poll() is not None:
            self.ui_queue.put("API 服务未运行")
            self.api_start_btn.configure(state="normal")
            self.api_stop_btn.configure(state="disabled")
            return

        self.ui_queue.put("正在停止 API 服务...")
        try:
            # Windows terminate 足够；如果你需要更温柔可以再扩展
            self.api_proc.terminate()
        except Exception as e:
            self.ui_queue.put(f"停止 API 失败: {e}")

    def start_stream(self):
        if self.running:
            return
        self.running = True
        self.status_var.set("Running...")
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def stop_stream(self):
        self.running = False
        self.status_var.set("Stopping...")
        self.stop_btn.configure(state="disabled")
        self.start_btn.configure(state="normal")

    def _poll_queue(self):
        try:
            while True:
                msg = self.ui_queue.get_nowait()
                self.log.insert("end", msg + "\n")
                self.log.see("end")
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _worker_loop(self):
        import time, json, re, pathlib
        import numpy as np

        while self.running:
            stamp = now_stamp()
            t_all0 = time.perf_counter()

            # 每次一个独立输出目录，方便找最新结果
            main_out_dir = Path(CFG.work_dir) / "main_outputs" / stamp
            det_json_path = Path(CFG.work_dir) / "detections" / "rolling.det.json"

            try:
                ensure_dir(main_out_dir)
                ensure_dir(det_json_path.parent)

                # ========= 1) 截图（不落盘） =========
                t0 = time.perf_counter()
                # 你需要一个“返回PIL.Image”的截图函数：
                # 如果你只有 screenshot_fullscreen_to(...)，建议你写一个 screenshot_fullscreen() 返回 PIL Image
                img_pil = screenshot_fullscreen()  # ← 你补一个内存截图函数
                img_np = np.array(img_pil)
                t1 = time.perf_counter()

                # ========= 2) YOLO（不读png） =========
                payload = yolo_infer_to_detection_json(self.model, img_pil, det_json_path)
                t2 = time.perf_counter()

                latest_frame = payload["videos"][0]["frames"][-1]
                latest_dets = latest_frame.get("detections", [])
                latest_ts = latest_frame.get("timestamp_sec", None)
                print(f"[FRAME] ts={latest_ts} dets={len(latest_dets)} out={det_json_path}")

                # ========= 3) run main =========
                rc, out, err = run_main_on_json(det_json_path, main_out_dir)
                t3 = time.perf_counter()

                if rc != 0:
                    text = f"[{stamp}] main 失败 rc={rc}\nSTDERR:\n{err.strip()}"
                    self.ui_queue.put(text)
                    # 继续下一轮
                    continue

                # ========= 4) 找输出 json =========
                latest = latest_json_under(main_out_dir)
                if latest is None:
                    text = f"[{stamp}] main 成功，但没找到输出 json\nSTDOUT:\n{out.strip()}"
                    self.ui_queue.put(text)
                    continue

                summary = summarize_result_json(latest)
                self.ui_queue.put(f"[{stamp}] OK | {summary}")
                t4 = time.perf_counter()

                records_path = find_all_records_json(main_out_dir)
                if not records_path:
                    self.ui_queue.put(f"[{stamp}] main 完成，但未生成 all_records_*.json（跳过 transformer）")
                    continue

                # ========= 5) overlay =========
                data = json.loads(Path(records_path).read_text(encoding="utf-8"))
                overlay_text = format_overlay_from_all_records(data)
                self.float_win.set_overlay_text(overlay_text)
                t5 = time.perf_counter()
                # ✅ 仅 player_id == 0 才继续 transformer + api
                rec = data[-1] if isinstance(data, list) and data else {}

                pid = rec.get("player_id")
                action_type = rec.get("action_type")

                if pid != 0 or action_type != "draw":
                    continue

                # ========= 6) transformer =========
                records_path = pathlib.Path(records_path)
                m = re.search(r"all_records_(\d{8}_\d{6})", records_path.name)
                if not m:
                    self.ui_queue.put(
                        f"[{stamp}] 警告：all_records 文件名不符合规范，跳过 transformer: {records_path.name}")
                    continue

                base_id = m.group(1)
                new_json = pathlib.Path(CFG.work_dir) / "api_inputs" / f"{base_id}.new.json"
                ensure_dir(new_json.parent)

                trc = run_transformer(records_path, new_json)
                t6 = time.perf_counter()
                if trc != 0:
                    raise RuntimeError("transformer failed")

                # 等 new_json 真正写完（更稳）
                if not wait_for_json_ready_strict(Path(new_json), timeout=6.0):
                    raise FileNotFoundError(f"new_json not ready: {new_json}")
                t7 = time.perf_counter()

                t_api0 = time.perf_counter()
                resp = call_api_service(new_json, url="http://127.0.0.1:8000/v1/mahjong/decision",
                                        session=self.http, timeout=(1.0, 3.5))
                t_api1 = time.perf_counter()

                t_fmt0 = time.perf_counter()
                ai_text = format_api_decision_multi_cn(resp, top_k=5)
                t_fmt1 = time.perf_counter()

                t_ui0 = time.perf_counter()
                self.float_win.set_ai_text(ai_text)
                t_ui1 = time.perf_counter()

                t_q0 = time.perf_counter()
                self.ui_queue.put(f"[{stamp}] {ai_text}")
                t_q1 = time.perf_counter()

                t8 = time.perf_counter()

                print(f"api={t_api1 - t_api0:.3f}s fmt={t_fmt1 - t_fmt0:.3f}s "
                      f"ui={t_ui1 - t_ui0:.3f}s queue={t_q1 - t_q0:.3f}s total={t8 - t7:.3f}s")

                # ========= 打印每步耗时 =========
                print(
                    f"[TIME {stamp}] "
                    f"shot={t_ms(t0, t1):.1f}ms | "
                    f"yolo={t_ms(t1, t2):.1f}ms | "
                    f"main={t_ms(t2, t3):.1f}ms | "
                    f"latest/summary={t_ms(t3, t4):.1f}ms | "
                    f"overlay={t_ms(t4, t5):.1f}ms | "
                    f"transformer={t_ms(t5, t6):.1f}ms | "
                    f"wait_json={t_ms(t6, t7):.1f}ms | "
                    f"api={t_ms(t7, t8):.1f}ms | "
                    f"total={t_ms(t_all0, t8):.1f}ms"
                )

            except Exception as e:
                self.ui_queue.put(f"[{stamp}] pipeline 异常: {e}")

            # 控制每秒一次
            cost = time.perf_counter() - t_all0
            sleep_t = max(0.0, CFG.interval_sec - cost)
            time.sleep(sleep_t)

        self.status_var.set("Idle")
        self.ui_queue.put("Stopped.")


if __name__ == "__main__":
    # 基本校验
    import pathlib
    if not pathlib.Path(CFG.yolo_pt_path).exists():
        print("YOLO 模型路径不存在：", CFG.yolo_pt_path)
        sys.exit(1)
    if not pathlib.Path(CFG.project_root).exists():
        print("project_root 不存在：", CFG.project_root)
        sys.exit(1)

    app = StreamApp()
    app.mainloop()
