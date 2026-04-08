"""
麻将 AI 演示系统 — Web 版（scrcpy 投屏实时截屏版）
FastAPI 后端 + SSE 实时推送 + 双线程架构（截屏 + AI 分离）
通过 scrcpy 将安卓手机投屏到电脑，实时截取 scrcpy 窗口画面进行分析。
"""

import sys
import json
import time
import uuid
import base64
import asyncio
import tempfile
import threading
import subprocess
import io
import contextlib
from pathlib import Path
from collections import deque, Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple

import cv2
import numpy as np
import httpx
from PIL import Image, ImageGrab
from ultralytics import YOLO
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from transformer import convert_event, can_win_hand_flexible, can_chi_peng_gang
from src.tts_service import TTSService


# ====================== 配置 ======================

@dataclass
class AppConfig:
    yolo_pt_path: str = r"/Users/jinfan/Desktop/pj3/best.pt"
    project_root: str = r"/Users/jinfan/Desktop/pj3"
    regions_yaml: str = r"config/regions.yaml"
    ai_api_url: str = "http://127.0.0.1:8000/v1/mahjong/decision"
    work_dir: str = r"/Users/jinfan/Desktop/pj3/out"
    yolo_conf: float = 0.2
    yolo_iou: float = 0.45
    yolo_imgsz: int = 1440
    stabilizer_window: int = 3
    ai_timeout: float = 3.5

    # scrcpy 相关配置
    scrcpy_path: str = "scrcpy"
    scrcpy_window_title: str = ""
    scrcpy_max_size: int = 0
    scrcpy_bitrate: str = "8M"
    scrcpy_max_fps: int = 30
    capture_fps: float = 5.0
    scrcpy_extra_args: List[str] = field(default_factory=list)


CFG = AppConfig()


# ====================== 麻将牌映射 ======================

TILE_NUM_TO_CN = {
    0: "一万", 1: "二万", 2: "三万", 3: "四万", 4: "五万",
    5: "六万", 6: "七万", 7: "八万", 8: "九万",
    9: "一条", 10: "二条", 11: "三条", 12: "四条", 13: "五条",
    14: "六条", 15: "七条", 16: "八条", 17: "九条",
    18: "一筒", 19: "二筒", 20: "三筒", 21: "四筒", 22: "五筒",
    23: "六筒", 24: "七筒", 25: "八筒", 26: "九筒",
    27: "东风", 28: "南风", 29: "西风", 30: "北风",
    31: "红中", 32: "发财", 33: "白板",
}

TILE_CODE_TO_NUM = {
    "1C": 0, "2C": 1, "3C": 2, "4C": 3, "5C": 4,
    "6C": 5, "7C": 6, "8C": 7, "9C": 8,
    "1B": 9, "2B": 10, "3B": 11, "4B": 12, "5B": 13,
    "6B": 14, "7B": 15, "8B": 16, "9B": 17,
    "1D": 18, "2D": 19, "3D": 20, "4D": 21, "5D": 22,
    "6D": 23, "7D": 24, "8D": 25, "9D": 26,
    "EW": 27, "SW": 28, "WW": 29, "NW": 30,
    "RD": 31, "GD": 32, "WD": 33,
}


def tile_to_cn(code) -> str:
    if isinstance(code, int):
        return TILE_NUM_TO_CN.get(code, "未知")
    if isinstance(code, str):
        return TILE_NUM_TO_CN.get(TILE_CODE_TO_NUM.get(code.upper(), -1), "未知")
    return "未知"


def cn(tile) -> str:
    return "无" if tile is None else tile_to_cn(tile)


def cn_list(lst) -> List[str]:
    return [cn(t) for t in (lst or [])]


def format_melds(player_melds) -> List[str]:
    """
    格式化副露数据，处理嵌套结构和一维列表，避免重复显示
    副露数据可能是：
    - [{"tiles": ["1C","1C","1C"]}, {"tiles": ["2B","2B","2B"]}] - 已分组的字典
    - [["1C","1C","1C"], ["2B","2B","2B"]] - 已分组的列表
    - ["1C","1C","1C","2B","2B","2B"] - 未分组的一维列表（需要智能分组）
    """
    if not player_melds:
        return []

    # 情况1：已经是嵌套结构（字典或列表的列表）
    if player_melds and isinstance(player_melds[0], (dict, list)):
        result = []
        for meld in player_melds:
            if isinstance(meld, dict):
                tiles = meld.get("tiles", [])
                if tiles:
                    meld_str = "(" + ",".join([cn(t) for t in tiles]) + ")"
                    result.append(meld_str)
            elif isinstance(meld, list):
                if meld:
                    meld_str = "(" + ",".join([cn(t) for t in meld]) + ")"
                    result.append(meld_str)
        return result

    # 情况2：一维列表，需要智能分组
    # 副露通常是3张（碰/吃）或4张（杠）相同或连续的牌
    from collections import Counter

    tiles = player_melds
    if not tiles:
        return []

    result = []
    i = 0
    while i < len(tiles):
        current_tile = tiles[i]

        # 尝试找到相同的牌（碰/杠）
        same_count = 1
        j = i + 1
        while j < len(tiles) and tiles[j] == current_tile:
            same_count += 1
            j += 1

        if same_count >= 3:
            # 找到碰或杠（3-4张相同）
            group = tiles[i:i+same_count]
            meld_str = "(" + ",".join([cn(t) for t in group]) + ")"
            result.append(meld_str)
            i += same_count
        else:
            # 尝试找到顺子（吃）- 3张连续的牌
            if i + 2 < len(tiles):
                # 检查是否是顺子
                try:
                    tile1_num = TILE_CODE_TO_NUM.get(tiles[i])
                    tile2_num = TILE_CODE_TO_NUM.get(tiles[i+1])
                    tile3_num = TILE_CODE_TO_NUM.get(tiles[i+2])

                    if (tile1_num is not None and tile2_num is not None and tile3_num is not None):
                        # 检查是否是同花色且连续
                        if (tile1_num // 9 == tile2_num // 9 == tile3_num // 9 and
                            tile2_num == tile1_num + 1 and tile3_num == tile2_num + 1):
                            # 是顺子
                            group = tiles[i:i+3]
                            meld_str = "(" + ",".join([cn(t) for t in group]) + ")"
                            result.append(meld_str)
                            i += 3
                            continue
                except:
                    pass

            # 无法分组，单独显示
            result.append(cn(current_tile))
            i += 1

    return result


# ====================== 决策稳定器（多帧投票去抖动）======================

class DecisionStabilizer:
    """
    滑动窗口投票机制：
    - 连续 N 帧检测到相同手牌+action_tile 才视为"稳定"
    - 同一稳定状态不会重复触发
    """

    def __init__(self, window_size: int = 3):
        self.window_size = window_size
        self.history: deque = deque(maxlen=window_size)
        self._last_stable_key: Optional[tuple] = None

    def submit(self, hand_tiles: List[str], action_tile: Optional[str]) -> Optional[tuple]:
        key = (tuple(sorted(hand_tiles)), action_tile)
        self.history.append(key)

        if len(self.history) < 2:
            return None

        most_common_key, count = Counter(self.history).most_common(1)[0]
        if count < 2:
            return None

        if most_common_key == self._last_stable_key:
            return None

        self._last_stable_key = most_common_key
        return most_common_key

    def reset(self):
        self.history.clear()
        self._last_stable_key = None


# ====================== 决策触发判断（修复版）======================

DRAW_RANGES = [(13, 15), (10, 12), (7, 9), (4, 6)]


def count_meld_tiles(player_melds) -> int:
    """正确统计副露中的实际牌数（而非组数）"""
    if not player_melds:
        return 0
    total = 0
    for m in player_melds:
        if isinstance(m, dict):
            total += len(m.get("tiles", []))
        elif isinstance(m, list):
            total += len(m)
        elif isinstance(m, str):
            total += 1
        else:
            total += 3
    return total


def should_trigger_decision(hand_count: int, meld_tile_count: int) -> bool:
    """使用范围判断替代精确匹配，容忍 YOLO 检测 +/-1 的误差"""
    total = hand_count + meld_tile_count
    if 13 <= total <= 15:
        return True
    for lo, hi in DRAW_RANGES:
        if lo <= hand_count <= hi:
            return True
    return False


# ====================== 硬拆检测 ======================

def is_hard_break(hand_nums, tile_num):
    cnt = Counter(hand_nums)
    if cnt[tile_num] >= 3:
        return True, "拆刻子/杠"
    if tile_num <= 26:
        suit = tile_num // 9
        rank = tile_num % 9
        for a, b, c in [(rank - 2, rank - 1, rank), (rank - 1, rank, rank + 1), (rank, rank + 1, rank + 2)]:
            if not (0 <= a <= 8 and 0 <= b <= 8 and 0 <= c <= 8):
                continue
            seq = [suit * 9 + a, suit * 9 + b, suit * 9 + c]
            if all(cnt[t] > 0 for t in seq):
                return True, f"拆顺子 {seq}"
    return False, None


# ====================== MahjongProcessor ======================

class MahjongProcessor:
    """内存调用 process_all，避免子进程启动开销"""

    def __init__(self, config_path=None, verbose=False):
        from src.main import process_all
        self._process_all = process_all
        self.config_path = config_path
        self.verbose = verbose

    def process_payload(self, payload: dict) -> List[dict]:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as tmp:
                json.dump(payload, tmp, ensure_ascii=False)
                tmp_path = Path(tmp.name)

            tmp_out = Path(tempfile.mkdtemp(prefix="mj_out_"))
            captured = io.StringIO()
            try:
                with contextlib.redirect_stdout(captured):
                    self._process_all(
                        input_path=str(tmp_path),
                        output_dir=str(tmp_out),
                        config_path=self.config_path,
                        formats=["json"],
                        verbose=self.verbose,
                        export_per_game=False,
                        split_games=False,
                    )
            except SystemExit:
                pass
            except Exception as e:
                print(f"[MahjongProcessor] error: {e}")
                return []

            files = sorted(
                tmp_out.glob("all_records_*.json"),
                key=lambda p: p.stat().st_mtime, reverse=True
            )
            if not files:
                return []
            return json.loads(files[0].read_text(encoding="utf-8"))
        finally:
            if tmp_path:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass


# ====================== YOLO 检测 ======================

FRAME_BUF: deque = deque(maxlen=3)
FRAME_INDEX = 0


def yolo_infer(model, img: Image.Image, *, conf=0.2, iou=0.45, imgsz=1440) -> dict:
    global FRAME_INDEX, FRAME_BUF

    arr = np.array(img)
    orig_h, orig_w = arr.shape[:2]

    results = model.predict(source=arr, verbose=False, imgsz=imgsz, conf=conf, iou=iou)
    r0 = results[0]

    dets = []
    if r0.boxes is not None:
        names_map = getattr(r0, "names", None) or getattr(model, "names", None) or {}
        for i in range(len(r0.boxes)):
            b = r0.boxes[i]
            cls_id = int(b.cls[0].item()) if b.cls is not None else None
            dets.append({
                "class_id": cls_id,
                "class_name": names_map.get(cls_id, str(cls_id)),
                "confidence": float(b.conf[0].item()) if b.conf is not None else None,
                "bbox_xyxy": b.xyxy[0].tolist(),
            })

    FRAME_INDEX += 1
    frame = {"sample_index": FRAME_INDEX, "timestamp_sec": time.time(), "detections": dets}
    FRAME_BUF.append(frame)

    now_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    ann_cfg = {"enabled": False, "output_dir": "", "save_only_if_detected": False, "image_ext": ".jpg", "jpeg_quality": 90}

    return {
        "run_meta": {
            "created_at": now_utc, "input_dir": "", "recursive": False, "video_count": 1,
            "start_sec": 0.0, "interval_sec": 1.0, "conf": conf, "iou": iou, "imgsz": imgsz,
            "scale_width": orig_w, "device": "0", "model": "yolo_model", "annotated_images": ann_cfg,
        },
        "videos": [{
            "video_meta": {
                "id": "web_stream", "path": "<memory>",
                "orig_width": orig_w, "orig_height": orig_h,
                "scaled_width": orig_w, "scaled_height": orig_h,
                "fps_reported": 1.0, "duration_sec": None,
                "start_sec": 0.0, "interval_sec": 1.0, "ffmpeg_vf": "",
                "annotated_images": ann_cfg,
            },
            "frames": list(FRAME_BUF),
        }],
    }


# ====================== AI 决策格式化 ======================

ACTION_CN = {
    "discard": "打出", "play": "打出", "drop": "打出",
    "chi": "吃", "peng": "碰", "pon": "碰",
    "gang": "杠", "kong": "杠",
    "hu": "胡", "win": "胡",
    "pass": "过", "draw": "摸牌", "ready": "听牌",
}


def _cn_action(a) -> str:
    if isinstance(a, dict):
        a = a.get("type", "NA")
    return ACTION_CN.get(str(a or "").lower(), str(a or "未知"))


def format_ai_decision(resp: dict, new_event=None, top_k: int = 5) -> dict:
    decision = resp.get("decision") or {}
    action_raw = decision.get("action", "NA")
    tile = decision.get("tile")
    if isinstance(action_raw, dict):
        action = action_raw.get("type", "NA")
        tile = tile or action_raw.get("tile")
    else:
        action = action_raw

    conf = decision.get("confidence")

    hand_tiles = (((new_event or {}).get("state") or {}).get("hand")) or []
    hand_nums = [TILE_CODE_TO_NUM[c] for c in hand_tiles if c in TILE_CODE_TO_NUM]
    discard_num = TILE_CODE_TO_NUM.get(tile)

    hard_break, break_reason = (False, "")
    if discard_num is not None:
        hard_break, break_reason = is_hard_break(hand_nums, discard_num)
        break_reason = break_reason or ""

    cands = []
    for c in (resp.get("candidates") or [])[:top_k]:
        if not c:
            continue
        ca_raw = c.get("action", "NA")
        ct = c.get("tile")
        if isinstance(ca_raw, dict):
            ca = ca_raw.get("type", "NA")
            ct = ct or ca_raw.get("tile")
        else:
            ca = ca_raw
        score = c.get("score")
        cands.append({
            "action": _cn_action(ca),
            "tile": cn(ct),
            "score": f"{score:.3f}" if isinstance(score, (int, float)) else "NA",
        })

    return {
        "action": _cn_action(action),
        "tile": cn(tile),
        "confidence": f"{conf:.2f}" if isinstance(conf, (int, float)) else "NA",
        "hard_break": hard_break,
        "break_reason": break_reason,
        "candidates": cands,
    }


# ====================== 牌局信息格式化 ======================

class GameStats:
    """可变牌局统计，每次 start 时重置"""

    def __init__(self):
        self.round_no = 1
        self.win_count = 0
        self.total_score = 0.0

    def reset(self):
        self.round_no = 1
        self.win_count = 0
        self.total_score = 0.0


game_stats = GameStats()


def format_game_state(data: List[dict]) -> dict:
    if not data:
        return {}

    gs = game_stats
    rec = data[-1]
    prev = data[-2] if len(data) >= 2 else None

    discards = rec.get("discards") or {}
    prev_discards = (prev.get("discards") or {}) if prev else {}

    if prev:
        for key in ("player_0", "player_1", "player_2"):
            pd = len((prev_discards.get(key) or []))
            cd = len((discards.get(key) or []))
            if pd > 2 and cd <= 1:
                gs.round_no += 1
                last_hand = prev.get("hand", [])
                win_result = can_win_hand_flexible(last_hand)
                if win_result.get("ok", False):
                    gs.win_count += 1
                    last_type = prev.get("action_type")
                    base_score = 30 if last_type == "draw" else 15
                    melds = prev.get("melds", [])
                    meld_cnt = 0
                    if isinstance(melds, list):
                        for m in melds:
                            if isinstance(m, dict):
                                meld_cnt += len(m.get("tiles", []))
                            elif isinstance(m, list):
                                meld_cnt += len(m)
                    gs.total_score += base_score + meld_cnt * 2.5
                break

    hand = rec.get("hand") or []
    melds = rec.get("melds") or {}
    godtile = rec.get("godtile")
    action_type = rec.get("action_type", "NA")
    last_tile = rec.get("actiontile")

    return {
        "round": gs.round_no,
        "game_id": rec.get("gameid", "NA"),
        "step": rec.get("step", "NA"),
        "player_id": rec.get("player_id", "NA"),
        "win_count": gs.win_count,
        "win_rate": f"{gs.win_count / max(gs.round_no, 1):.1%}",
        "total_score": round(gs.total_score, 1),
        "action_type": action_type,
        "last_tile": cn(last_tile),
        "godtile": cn(godtile),
        "hand": cn_list(hand),
        "hand_count": len(hand),
        "discards": {
            "P0": cn_list(discards.get("player_0", [])),
            "P1": cn_list(discards.get("player_1", [])),
            "P2": cn_list(discards.get("player_2", [])),
        },
        "melds": {
            "P0": format_melds(melds.get("player_0", [])),
            "P1": format_melds(melds.get("player_1", [])),
            "P2": format_melds(melds.get("player_2", [])),
        },
    }


# ====================== Pipeline 管理 ======================

class PipelineState:
    def __init__(self):
        self.running = False
        self.paused = False
        self.progress: float = 0.0
        self.time_str: str = "0:00"
        self.subscribers: List[asyncio.Queue] = []
        self.model: Optional[YOLO] = None
        self.processor: Optional[MahjongProcessor] = None
        self.stabilizer = DecisionStabilizer(window_size=CFG.stabilizer_window)
        self._capture_thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None

        # scrcpy 进程
        self._scrcpy_proc: Optional[subprocess.Popen] = None
        self._scrcpy_window_title: str = ""

        # 最新帧槽位：截屏线程写入，AI 线程读取（自动丢弃旧帧）
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[Image.Image] = None
        self._latest_frame_idx: int = 0
        self._ai_processed_idx: int = 0

        # 最新帧 JPEG 用于 SSE 推送
        self._display_lock = threading.Lock()
        self._latest_b64: Optional[str] = None

        # TTS 语音播报
        self.tts_service: Optional[TTSService] = None
        self.tts_enabled: bool = True

    def init_models(self):
        if self.model is None:
            print("[Pipeline] Loading YOLO model...")
            self.model = YOLO(CFG.yolo_pt_path)
            print("[Pipeline] YOLO model loaded.")
        if self.processor is None:
            config_path = Path(CFG.project_root) / CFG.regions_yaml
            self.processor = MahjongProcessor(
                config_path=str(config_path) if config_path.exists() else None,
            )
            print("[Pipeline] MahjongProcessor initialized.")
        if self.tts_service is None:
            tts_output = Path(CFG.work_dir) / "tts_audio"
            self.tts_service = TTSService(output_dir=str(tts_output), enable_cache=True)
            print("[Pipeline] TTS service initialized.")

    async def broadcast(self, event_type: str, data: dict):
        msg = f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        dead = []
        for q in self.subscribers:
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self.subscribers.remove(q)

    def _send(self, event_type: str, data: dict):
        if self._event_loop and self._event_loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(event_type, data), self._event_loop)


pipeline = PipelineState()


# ====================== scrcpy 窗口截取工具 ======================

def _find_scrcpy_window():
    """
    跨平台查找 scrcpy 窗口，返回窗口句柄/标识。
    Windows 使用 pygetwindow，macOS 使用 Quartz，Linux 使用 Xlib。
    """
    import platform
    os_name = platform.system()

    if os_name == "Windows":
        try:
            import pygetwindow as gw
            title_filter = CFG.scrcpy_window_title or "scrcpy"
            wins = [w for w in gw.getAllWindows()
                    if title_filter.lower() in w.title.lower() and w.visible]
            if not wins:
                return None
            win = wins[0]
            return {"platform": "windows", "handle": win._hWnd,
                    "bbox": (win.left, win.top, win.right, win.bottom),
                    "title": win.title}
        except ImportError:
            return None

    elif os_name == "Darwin":
        try:
            import Quartz
            title_filter = (CFG.scrcpy_window_title or "scrcpy").lower()
            window_list = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID
            )
            for win in window_list:
                name = win.get(Quartz.kCGWindowName, "") or ""
                owner = win.get(Quartz.kCGWindowOwnerName, "") or ""
                if title_filter in name.lower() or title_filter in owner.lower():
                    bounds = win.get(Quartz.kCGWindowBounds, {})
                    x = int(bounds.get("X", 0))
                    y = int(bounds.get("Y", 0))
                    w = int(bounds.get("Width", 0))
                    h = int(bounds.get("Height", 0))
                    if w > 0 and h > 0:
                        wid = win.get(Quartz.kCGWindowNumber, 0)
                        return {"platform": "darwin", "window_id": wid,
                                "bbox": (x, y, x + w, y + h),
                                "title": name or owner}
            return None
        except ImportError:
            return None

    else:
        return None


def _capture_scrcpy_window(win_info: dict) -> Optional[Image.Image]:
    """截取 scrcpy 窗口画面，返回 PIL Image"""
    if win_info is None:
        return None

    plat = win_info["platform"]

    if plat == "windows":
        try:
            img = ImageGrab.grab(bbox=win_info["bbox"])
            return img
        except Exception:
            return None

    elif plat == "darwin":
        try:
            import Quartz
            wid = win_info["window_id"]
            cg_image = Quartz.CGWindowListCreateImage(
                Quartz.CGRectNull,
                Quartz.kCGWindowListOptionIncludingWindow,
                wid,
                Quartz.kCGWindowImageBoundsIgnoreFraming
            )
            if cg_image is None:
                return None
            w = Quartz.CGImageGetWidth(cg_image)
            h = Quartz.CGImageGetHeight(cg_image)
            bpr = Quartz.CGImageGetBytesPerRow(cg_image)
            data_provider = Quartz.CGImageGetDataProvider(cg_image)
            raw_data = Quartz.CGDataProviderCopyData(data_provider)
            arr = np.frombuffer(raw_data, dtype=np.uint8).reshape(h, bpr // 4, 4)
            arr = arr[:, :w, :]
            img = Image.fromarray(arr[:, :, [2, 1, 0]], "RGB")
            return img
        except Exception:
            return None

    return None


# ====================== 截屏线程（替代原播放线程）======================

def _capture_loop():
    """
    持续截取 scrcpy 窗口画面 → 编码 JPEG → 推送到前端。
    同时将最新帧写入槽位供 AI 线程取用（旧帧自动丢弃）。
    """
    frame_delay = 1.0 / CFG.capture_fps
    current_frame = 0
    start_time = time.time()

    # 等待 scrcpy 窗口出现
    pipeline._send("status", {"message": "正在等待 scrcpy 窗口出现..."})
    win_info = None
    for _ in range(60):
        if not pipeline.running:
            return
        win_info = _find_scrcpy_window()
        if win_info:
            break
        time.sleep(1.0)

    if not win_info:
        pipeline._send("error", {"message": "未找到 scrcpy 窗口，请确认 scrcpy 已启动并连接手机"})
        pipeline.running = False
        return

    pipeline._scrcpy_window_title = win_info.get("title", "scrcpy")
    pipeline._send("status", {
        "message": f"已捕获 scrcpy 窗口: {win_info['title']}, 截屏帧率: {CFG.capture_fps}fps",
    })

    def fmt_time(s):
        m, ss = divmod(int(s), 60)
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{ss:02d}" if h else f"{m}:{ss:02d}"

    consecutive_failures = 0

    while pipeline.running:
        if pipeline.paused:
            time.sleep(0.05)
            continue

        t0 = time.perf_counter()

        pil_img = _capture_scrcpy_window(win_info)
        if pil_img is None:
            consecutive_failures += 1
            if consecutive_failures > 10:
                # 窗口可能已关闭，尝试重新查找
                win_info = _find_scrcpy_window()
                if win_info is None:
                    pipeline._send("error", {"message": "scrcpy 窗口已关闭"})
                    break
                consecutive_failures = 0
            time.sleep(0.1)
            continue

        consecutive_failures = 0
        current_frame += 1
        elapsed_secs = time.time() - start_time
        pipeline.time_str = fmt_time(elapsed_secs)

        # 将最新帧写入槽位供 AI 线程取用
        with pipeline._frame_lock:
            pipeline._latest_frame = pil_img
            pipeline._latest_frame_idx = current_frame

        # 编码缩略图 JPEG 推送到前端显示
        w, h = pil_img.size
        scale = min(960 / w, 540 / h, 1.0)
        if scale < 1.0:
            display_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        else:
            display_img = pil_img

        buf = io.BytesIO()
        display_img.save(buf, format="JPEG", quality=70)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        pipeline._send("frame", {
            "image": b64,
            "progress": 0,
            "time": pipeline.time_str,
            "frame_no": current_frame,
        })

        elapsed = time.perf_counter() - t0
        sleep_t = max(0.0, frame_delay - elapsed)
        if sleep_t > 0:
            time.sleep(sleep_t)

    pipeline.running = False
    pipeline._send("status", {"message": "截屏已停止"})
    pipeline._send("playback_done", {"total_frames": current_frame})


# ====================== AI 决策线程 ======================

def _ai_loop():
    """
    独立 AI 分析线程，从槽位取最新帧进行推理。
    跳过已处理的帧（丢帧），保证决策始终基于最新画面，不阻塞播放。
    """
    global FRAME_INDEX, FRAME_BUF
    FRAME_BUF.clear()
    FRAME_INDEX = 0

    game_stats.reset()
    pipeline.stabilizer.reset()

    ai_frame_count = 0
    last_decision_key = None
    prev_hand_count = 0  # 跟踪上一帧的手牌数量

    http_sync = httpx.Client(timeout=httpx.Timeout(CFG.ai_timeout, connect=1.0))

    while pipeline.running:
        if pipeline.paused:
            time.sleep(0.01)
            continue

        # 从槽位取最新帧（非阻塞）
        with pipeline._frame_lock:
            current_idx = pipeline._latest_frame_idx
            img_pil = pipeline._latest_frame

        if img_pil is None or current_idx <= pipeline._ai_processed_idx:
            time.sleep(0.01)
            continue

        pipeline._ai_processed_idx = current_idx
        ai_frame_count += 1

        try:
            # 1) YOLO 检测
            t1 = time.perf_counter()
            payload = yolo_infer(
                pipeline.model, img_pil,
                conf=CFG.yolo_conf, iou=CFG.yolo_iou, imgsz=CFG.yolo_imgsz
            )
            t2 = time.perf_counter()

            # 2) 牌局信息生成
            data = pipeline.processor.process_payload(payload)
            t3 = time.perf_counter()

            if not data:
                continue

            game_state = format_game_state(data)
            pipeline._send("game_state", game_state)

            # 3) P0 进牌检测和决策触发判断
            rec = data[-1]
            hand = rec.get("hand") or []
            melds = rec.get("melds") or {}
            player_melds = melds.get("player_0") or []
            last_tile = rec.get("actiontile")
            meld_tile_count = count_meld_tiles(player_melds)
            current_hand_count = len(hand)

            # 检测 P0 进牌：手牌数从 13 变为 14
            is_p0_draw = (prev_hand_count == 13 and current_hand_count == 14)

            # 详细日志：每帧都记录手牌数量变化
            print(f"[DEBUG] Frame {current_idx}: prev_hand={prev_hand_count}, current_hand={current_hand_count}, "
                  f"meld_tiles={meld_tile_count}, is_p0_draw={is_p0_draw}, last_tile={last_tile}")

            prev_hand_count = current_hand_count  # 更新手牌数量

            if is_p0_draw:
                print(f"[P0 进牌检测] ✓ 检测到 P0 进牌！手牌数: 13 -> {current_hand_count}, 强制触发决策")
                print(f"[P0 进牌检测] 当前手牌: {hand}")
                print(f"[P0 进牌检测] 最后动作牌: {last_tile}")

            # 判断是否触发 AI 决策：只对 P0 进牌做决策
            if not is_p0_draw:
                print(f"[DEBUG] 跳过：不是 P0 进牌（is_p0_draw=False）")
                continue

            # P0 进牌，强制触发 AI 决策
            print(f"[P0 进牌检测] force_trigger=True, 将调用 AI API")

            # 4) 转换 + 调用 AI API
            print(f"[DEBUG] 准备调用 AI API...")
            t4 = time.perf_counter()
            new_event = convert_event(data[-1])
            t5 = time.perf_counter()

            print(f"[DEBUG] 调用 AI API: {CFG.ai_api_url}")
            resp = http_sync.post(CFG.ai_api_url, json=new_event, timeout=CFG.ai_timeout).json()
            t6 = time.perf_counter()

            ai_result = format_ai_decision(resp, new_event=new_event, top_k=5)
            ai_result["timing"] = {
                "yolo_ms": round((t2 - t1) * 1000, 1),
                "process_ms": round((t3 - t2) * 1000, 1),
                "transform_ms": round((t5 - t4) * 1000, 1),
                "api_ms": round((t6 - t5) * 1000, 1),
                "total_ms": round((t6 - t1) * 1000, 1),
            }
            ai_result["frame_no"] = current_idx
            ai_result["is_p0_draw"] = True  # 现在只有 P0 进牌才会执行到这里
            pipeline._send("ai_decision", ai_result)

            print(
                f"[AI #{ai_frame_count}] frame={current_idx} [P0进牌] "
                f"yolo={ai_result['timing']['yolo_ms']}ms "
                f"proc={ai_result['timing']['process_ms']}ms "
                f"api={ai_result['timing']['api_ms']}ms "
                f"total={ai_result['timing']['total_ms']}ms "
                f"=> {ai_result['action']} {ai_result['tile']}"
            )

            print(f"[P0 进牌检测] ✓ AI 决策完成！动作={ai_result['action']}, 牌={ai_result['tile']}")

            # 5) 语音播报 AI 决策（只播报"打出"动作）
            if pipeline.tts_enabled and pipeline.tts_service:
                action = ai_result.get("action", "")
                tile = ai_result.get("tile", "")

                # 只播报"打出"动作的牌
                if action == "打出" and tile and tile != "无":
                    print(f"[TTS] 准备播报 AI 决策: {tile}")
                    try:
                        audio_file = pipeline.tts_service.generate_speech(tile, rate=250, volume=1.0)
                        if audio_file and Path(audio_file).exists():
                            audio_filename = Path(audio_file).name
                            file_size = Path(audio_file).stat().st_size
                            pipeline._send("tts_audio", {
                                "text": tile,
                                "url": f"/audio/{audio_filename}"
                            })
                            print(f"[TTS] ✓ 语音已推送: {audio_filename} ({file_size} bytes)")
                        else:
                            print(f"[TTS] ✗ 语音文件生成失败: {audio_file}")
                    except Exception as e:
                        print(f"[TTS] ✗ 播报异常: {e}")

        except httpx.ConnectError:
            pipeline._send("error", {"message": "AI API 连接失败，请确认服务已启动"})
            time.sleep(2.0)
        except Exception as e:
            pipeline._send("error", {"message": f"AI pipeline 异常: {e}"})
            print(f"[AI Error] {e}")

    http_sync.close()
    pipeline._send("done", {"ai_frames": ai_frame_count})
    print(f"[AI] 分析完成，共处理 {ai_frame_count} 帧")


# ====================== FastAPI App ======================

app = FastAPI(title="麻将 AI 演示系统")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


@app.on_event("startup")
async def startup():
    pipeline._event_loop = asyncio.get_event_loop()
    pipeline.init_models()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/connect")
async def connect_scrcpy(request: Request):
    """启动 scrcpy 并开始投屏截取"""
    if pipeline.running:
        return JSONResponse({"ok": False, "message": "已有任务在运行，请先停止"}, status_code=400)

    body = {}
    try:
        body = await request.json()
    except Exception:
        pass

    auto_launch = body.get("auto_launch", True)
    serial = body.get("serial", "")

    if auto_launch:
        cmd = [CFG.scrcpy_path]
        if serial:
            cmd.extend(["-s", serial])
        if CFG.scrcpy_max_size > 0:
            cmd.extend(["--max-size", str(CFG.scrcpy_max_size)])
        if CFG.scrcpy_bitrate:
            cmd.extend(["--video-bit-rate", CFG.scrcpy_bitrate])
        if CFG.scrcpy_max_fps > 0:
            cmd.extend(["--max-fps", str(CFG.scrcpy_max_fps)])
        if CFG.scrcpy_window_title:
            cmd.extend(["--window-title", CFG.scrcpy_window_title])
        cmd.extend(CFG.scrcpy_extra_args)

        try:
            pipeline._scrcpy_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"[scrcpy] 已启动: {' '.join(cmd)}, PID={pipeline._scrcpy_proc.pid}")
        except FileNotFoundError:
            return JSONResponse(
                {"ok": False, "message": f"找不到 scrcpy，请确认已安装并在 PATH 中：{CFG.scrcpy_path}"},
                status_code=500,
            )
        except Exception as e:
            return JSONResponse(
                {"ok": False, "message": f"启动 scrcpy 失败: {e}"},
                status_code=500,
            )
    else:
        print("[scrcpy] 手动模式，不自动启动 scrcpy，需用户自行启动")

    return {"ok": True, "auto_launch": auto_launch, "message": "scrcpy 已启动" if auto_launch else "请手动启动 scrcpy"}


@app.post("/start")
async def start_pipeline():
    """开始截屏分析流程"""
    if pipeline.running:
        return JSONResponse({"ok": False, "message": "已在运行"}, status_code=400)

    pipeline.running = True
    pipeline.paused = False
    pipeline.progress = 0.0
    pipeline._latest_frame = None
    pipeline._latest_frame_idx = 0
    pipeline._ai_processed_idx = 0

    pipeline._capture_thread = threading.Thread(target=_capture_loop, daemon=True)
    pipeline._capture_thread.start()

    pipeline._ai_thread = threading.Thread(target=_ai_loop, daemon=True)
    pipeline._ai_thread.start()

    return {"ok": True}


@app.post("/pause")
async def toggle_pause():
    pipeline.paused = not pipeline.paused
    return {"ok": True, "paused": pipeline.paused}


@app.post("/stop")
async def stop_pipeline():
    pipeline.running = False
    if pipeline._scrcpy_proc and pipeline._scrcpy_proc.poll() is None:
        pipeline._scrcpy_proc.terminate()
        print("[scrcpy] 进程已终止")
        pipeline._scrcpy_proc = None
    return {"ok": True}


@app.post("/tts/toggle")
async def toggle_tts():
    """切换语音播报开关"""
    pipeline.tts_enabled = not pipeline.tts_enabled
    return {"ok": True, "enabled": pipeline.tts_enabled}


@app.get("/audio/{filename}")
async def get_audio(filename: str):
    """获取音频文件"""
    from fastapi.responses import FileResponse

    tts_output = Path(CFG.work_dir) / "tts_audio"
    file_path = tts_output / filename

    print(f"[Audio] 请求文件: {filename}")
    print(f"[Audio] 完整路径: {file_path}")
    print(f"[Audio] 文件存在: {file_path.exists()}")

    if file_path.exists():
        print(f"[Audio] 文件大小: {file_path.stat().st_size} bytes")

    if not file_path.exists():
        return JSONResponse({"ok": False, "message": f"文件不存在: {filename}"}, status_code=404)

    return FileResponse(
        file_path,
        media_type="audio/wav",
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*"
        }
    )


@app.get("/events")
async def sse_endpoint(request: Request):
    q: asyncio.Queue = asyncio.Queue(maxsize=200)
    pipeline.subscribers.append(q)

    async def event_generator():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield msg
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            if q in pipeline.subscribers:
                pipeline.subscribers.remove(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ====================== 入口 ======================

if __name__ == "__main__":
    import uvicorn

    if not Path(CFG.yolo_pt_path).exists():
        print(f"YOLO 模型不存在: {CFG.yolo_pt_path}")
        sys.exit(1)

    uvicorn.run(app, host="0.0.0.0", port=8081, log_level="info")
