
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

# 最近 5 帧检测缓冲（自动覆盖最旧的）
FRAME_BUF = deque(maxlen=5)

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
    interval_sec: float = 1.0

    # 临时目录：截图、检测json、main输出
    work_dir: str = r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data\output\training_data"


CFG = AppConfig()


# ======================
# 工具函数
# ======================
def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

from typing import Optional
from pathlib import Path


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



def yolo_infer_to_detection_json(
    model,
    image_path: Path,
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
    2) 把这一帧加入 FRAME_BUF（最多保留 5 帧，自动覆盖最旧）
    3) 写 out_json：payload.videos[0].frames = 最近 5 帧
    4) 返回 payload（同时你也能拿到最新帧 FRAME_BUF[-1]）
    """
    global FRAME_INDEX, FRAME_BUF

    # 1) YOLO 推理
    results = model.predict(
        source=str(image_path),
        verbose=False,
        imgsz=1440,     # 你这里原来写死 1440，我保留；要用 imgsz 参数可改成 imgsz=imgsz
        conf=0.2,
        iou=iou
    )
    r0 = results[0]

    # 2) 解析 detections
    dets = []
    if r0.boxes is not None:
        boxes = r0.boxes
        for i in range(len(boxes)):
            b = boxes[i]
            xyxy = b.xyxy[0].tolist()
            conf_v = float(b.conf[0].item()) if b.conf is not None else None
            cls_id = int(b.cls[0].item()) if b.cls is not None else None

            names_map = getattr(r0, "names", None) or getattr(model, "names", None) or {}
            name = names_map.get(cls_id, str(cls_id))

            dets.append({
                "class_id": cls_id,
                "class_name": name,
                "confidence": conf_v,
                "bbox_xyxy": xyxy
            })

    # 3) 生成“这一帧”
    FRAME_INDEX += 1
    frame = {
        "sample_index": FRAME_INDEX,
        # 这里建议用实际时间（秒），你的 main 如果按 interval 做分局也能用
        "timestamp_sec": float(time.time()),
        "detections": dets
    }

    # 4) 加入 5 帧窗口（超过 5 自动丢最旧）
    FRAME_BUF.append(frame)

    # 5) 组装 run_meta（timezone-aware，避免 utcnow 警告）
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

    # 6) video_meta + frames(最近5帧)
    video_meta = {
        "id": input_id,
        "path": str(image_path),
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
                # ✅ 关键：这里一次写最近 5 帧
                "frames": list(FRAME_BUF)
            }
        ]
    }

    # 7) 写文件（每次覆盖同一个 out_json 更稳，避免“找不到文件/写入未完成”）

    ensure_dir(out_json.parent)
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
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

def format_overlay_from_all_records(data: Any) -> str:
    if not isinstance(data, list) or not data:
        return "No records"

    # 👉 取最后一条，代表“当前状态”
    rec = data[-1]

    gameid = rec.get("gameid", "NA")
    step = rec.get("step", "NA")
    pid = rec.get("player_id", "NA")

    hand = rec.get("hand") or []
    discards = rec.get("discards") or {}
    melds = rec.get("melds") or {}
    godtile = rec.get("godtile", "NA")
    action_type = rec.get("action_type", "NA")

    # 三家
    d0 = discards.get("player_0", [])
    d1 = discards.get("player_1", [])
    d2 = discards.get("player_2", [])

    m0 = melds.get("player_0", [])
    m1 = melds.get("player_1", [])
    m2 = melds.get("player_2", [])

    text = (
        f"game: {gameid} | step: {step} | pid: {pid}\n"
        f"action: {action_type} | godtile: {godtile}\n"
        f"hand({len(hand)}): {' '.join(hand)}\n"
        f"discards:\n"
        f"  P0[{len(d0)}]: {' '.join(d0)}\n"
        f"  P1[{len(d1)}]: {' '.join(d1)}\n"
        f"  P2[{len(d2)}]: {' '.join(d2)}\n"
        f"melds:\n"
        f"  P0[{len(m0)}]: {m0}\n"
        f"  P1[{len(m1)}]: {m1}\n"
        f"  P2[{len(m2)}]: {m2}"
    )
    return text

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




def call_api_service(new_json: Path, url: str) -> dict:
    payload = json.loads(new_json.read_text(encoding="utf-8"))
    headers = {
        "Content-Type": "application/json"
    }
    r = requests.post(url, json=payload,  headers=headers,  timeout=10)
    r.raise_for_status()
    return r.json()
def format_api_decision(resp: dict) -> str:
    decision = resp.get("decision") or {}
    action = decision.get("action", "NA")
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




# ======================
# UI：主窗口 + 悬浮窗
# ======================
class FloatingWindow(tk.Toplevel):
    def __init__(self, master=None):
        super().__init__(master)
        self.title("Overlay + AI")
        self.attributes("-topmost", True)

        # 你想要可拖动/无边框也行，这里先保持普通窗口
        # self.overrideredirect(True)

        container = ttk.Frame(self, padding=6)
        container.pack(fill="both", expand=True)

        # ===== 上半区：牌局状态 =====
        ttk.Label(container, text="当前牌局", anchor="w").pack(fill="x")

        self.overlay_text = tk.Text(container, height=10, wrap="word")
        self.overlay_text.pack(fill="both", expand=True, pady=(2, 8))
        self.overlay_text.configure(state="disabled")

        # 分隔线
        ttk.Separator(container, orient="horizontal").pack(fill="x", pady=(0, 6))

        # ===== 下半区：AI 决策 =====
        ttk.Label(container, text="AI 决策", anchor="w").pack(fill="x")

        self.ai_var = tk.StringVar(value="AI: -")
        self.ai_label = ttk.Label(container, textvariable=self.ai_var, anchor="w")
        self.ai_label.pack(fill="x", pady=(2, 0))
        self.label = self.ai_label
        # 缓存（可选）
        self._last_overlay = ""
        self._last_ai = ""
        # 可拖动
        self._drag_x = 0
        self._drag_y = 0
        self.bind("<ButtonPress-1>", self._start_move)
        self.bind("<B1-Motion>", self._do_move)

        # 右键关闭悬浮窗（仅隐藏）
        self.bind("<Button-3>", lambda e: self.withdraw())
    def set_overlay_text(self, text: str):
        self._last_overlay = text
        self.overlay_text.configure(state="normal")
        self.overlay_text.delete("1.0", "end")
        self.overlay_text.insert("1.0", text)
        self.overlay_text.configure(state="disabled")

    def set_ai_text(self, text: str):
        self._last_ai = text
        self.ai_var.set(text)


    def _start_move(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_move(self, event):
        x = self.winfo_x() + (event.x - self._drag_x)
        y = self.winfo_y() + (event.y - self._drag_y)
        self.geometry(f"+{x}+{y}")

    def set_text(self, text: str):
        self.label.configure(text=text)


class StreamApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mahjong Stream Pipeline")
        self.geometry("850x260")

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
        main = ttk.Frame(self, padding=pad)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="流式管道：每秒 截图 → YOLO → 生成JSON → 调用 main → 显示结果").pack(anchor="w")

        btns = ttk.Frame(main)
        btns.pack(fill="x", pady=(10, 0))

        self.start_btn = ttk.Button(btns, text="开始", command=self.start_stream)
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
        while self.running:
            t0 = time.time()
            stamp = now_stamp()

            img_path = self.img_dir / f"{stamp}.png"
            det_path = self.det_dir / f"{stamp}.det.json"

            main_out_dir = self.out_dir / stamp  # 每次一个独立输出目录，方便找最新结果

            try:
                ensure_dir(main_out_dir)

                # 1) screenshot
                screenshot_fullscreen_to(img_path)

                # 2) yolo infer -> det json

                det_json_path = Path(CFG.work_dir) / "detections" / "rolling.det.json"
                ensure_dir(det_json_path.parent)

                # 3) build main input json

                det_json_path = Path(CFG.work_dir) / "detections" / "rolling.det.json"
                main_out_dir = Path(CFG.work_dir) / "main_outputs" / now_stamp()
                ensure_dir(main_out_dir)

                # 每秒：截图->yolo->写rolling.det.json
                payload = yolo_infer_to_detection_json(
                    self.model,
                    img_path,
                    det_json_path,

                )

                # 你要的“最新进来的一帧信息”
                latest_frame = payload["videos"][0]["frames"][-1]
                latest_dets = latest_frame.get("detections", [])
                latest_ts = latest_frame.get("timestamp_sec", None)

                # （可选）调试：看看是否真有 detections
                print(f"[FRAME] ts={latest_ts} dets={len(latest_dets)} out={det_json_path}")

                # 然后 main 读取 rolling.det.json（包含最近5帧）
                rc, out, err = run_main_on_json(det_json_path, main_out_dir)

                # 4) run main

                if rc != 0:
                    text = f"[{stamp}] main 失败 rc={rc}\nSTDERR:\n{err.strip()}"
                    self.ui_queue.put(text)
                    self.float_win.set_text(text)
                else:
                    # 5) load latest result json
                    latest = latest_json_under(main_out_dir)
                    if latest is None:
                        text = f"[{stamp}] main 成功，但没找到输出 json\nSTDOUT:\n{out.strip()}"
                        self.ui_queue.put(text)
                        self.float_win.set_text(text)
                    else:
                        summary = summarize_result_json(latest)
                        text = f"[{stamp}] OK | {summary}"
                        self.ui_queue.put(text)
                        self.float_win.set_text(text)

                records_path = find_all_records_json(main_out_dir)

                if not records_path:
                    # 本轮 main 没有有效输出：不跑 transformer，不抛异常
                    self.float_win.set_text("No all_records_*.json")
                    self.ui_queue.put(f"[{stamp}] main 完成，但未生成 all_records_*.json（跳过 transformer）")
                    continue  # ← 在 worker loop 里非常关键

                # ---------- overlay ----------
                data = json.loads(records_path.read_text(encoding="utf-8"))
                overlay_text = format_overlay_from_all_records(data)
                self.float_win.set_overlay_text(overlay_text)

                # ---------- transformer 输入准备 ----------
                import re
                import pathlib

                records_path = pathlib.Path(records_path)

                m = re.search(r"all_records_(\d{8}_\d{6})", records_path.name)
                if not m:
                    self.ui_queue.put(
                        f"[{stamp}] 警告：all_records 文件名不符合规范，跳过 transformer: {records_path.name}")
                    continue

                base_id = m.group(1)

                new_json = pathlib.Path(CFG.work_dir) / "api_inputs" / f"{base_id}.new.json"
                ensure_dir(new_json.parent)

                # 这里才是 transformer 的入口（示意）
                # rc2 = run_transformer(records_path, new_json)
                # if rc2 != 0:
                #     self.ui_queue.put(f"[{stamp}] transformer 失败")
                #     continue

                # 1) 调 transformer
                trc = run_transformer(records_path, new_json)
                if trc != 0:
                    raise RuntimeError("transformer failed")
                # before call_api_service
                if not wait_for_json_ready(Path(new_json), timeout=2.0):
                    raise FileNotFoundError(f"new_json not ready: {new_json}")

                # 2) 调 api.main
                resp = call_api_service(new_json, url="http://127.0.0.1:8000/v1/mahjong/decision")
                ai_text = format_api_decision(resp)
                self.ui_queue.put(f"[{stamp}] {ai_text}")
                self.float_win.set_ai_text(ai_text)


            except Exception as e:
                text = f"[{stamp}] pipeline 异常: {e}"
                self.ui_queue.put(text)
                self.float_win.set_text(text)

            # 控制每秒一次
            cost = time.time() - t0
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
