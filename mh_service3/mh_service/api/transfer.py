import json
import uuid
from typing import Any, Dict, List, Optional, Union


def convert_tile(tile: Optional[str]) -> Optional[str]:
    if tile is None:
        return None

    suit_map = {
        "C": "C",  # 万
        "B": "B",  # 索
        "D": "D"   # 饼
    }

    honor_map = {
        "EW": "EW",
        "SW": "SW",
        "WW": "WW",
        "NW": "NW",
        "RD": "RD",
        "GD": "GD",
        "WD": "WD"
    }

    if tile in honor_map:
        return honor_map[tile]

    # 兜底：避免异常格式导致崩溃
    if len(tile) < 2:
        return tile

    number = tile[0]
    suit = tile[1]
    if suit not in suit_map:
        return tile

    return f"{number}{suit_map[suit]}"


def convert_tiles(tiles: Any) -> List[Optional[str]]:
    if not tiles:
        return []
    return [convert_tile(t) for t in tiles]


def pid_to_player(pid: Any) -> str:
    player_map = {0: "P0", 1: "P1", 2: "P2"}
    try:
        pid_int = int(pid)
    except Exception:
        pid_int = 0
    return player_map.get(pid_int, "P{}".format(pid_int))


def convert_melds(melds: Any) -> List[Dict[str, Any]]:
    """
    兼容两种输入：
    1) ["9B","9B","1C", ...] 这种“牌列表”  -> 当作 unknown meld
    2) [{"type": "...", "tiles": [...], ...}, ...] 这种“对象列表”
    """
    if not melds:
        return []

    # 情况1：是“牌字符串列表”
    if isinstance(melds, list) and len(melds) > 0 and isinstance(melds[0], str):
        return [{
            "type": "unknown",
            "tiles": convert_tiles(melds),
            "from_player": None,
            "exposed_tile": None
        }]

    # 情况2：是“对象列表”
    result: List[Dict[str, Any]] = []
    if isinstance(melds, list):
        for m in melds:
            if not isinstance(m, dict):
                continue
            result.append({
                "type": m.get("type", "unknown"),
                "tiles": convert_tiles(m.get("tiles", [])),
                "from_player": m.get("from_player"),
                "exposed_tile": convert_tile(m.get("exposed_tile"))
            })
    return result


def normalize_old_event(old_event: Any) -> Dict[str, Any]:
    """把 old_event 统一成 dict（如果是 [dict] 则拆包）"""
    if isinstance(old_event, list):
        if len(old_event) == 0:
            raise ValueError("old_event is an empty list")
        # 最常见： [ {event_dict} ]
        if len(old_event) == 1 and isinstance(old_event[0], dict):
            return old_event[0]
        # 次常见： 多个事件 list，先取第一个（保持不报错）
        if isinstance(old_event[0], dict):
            return old_event[0]
        raise TypeError("old_event list format not supported, first element type: {}".format(type(old_event[0])))

    if isinstance(old_event, dict):
        return old_event

    raise TypeError("old_event must be dict or list, got {}".format(type(old_event)))



def tiles_to_unknown_melds(tiles: Any, from_player: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    你的老数据 melds 是一坨“牌列表”，没有 chi/peng/gang 语义。
    为了对齐你期望 schema：melds 必须是 list[dict]，
    所以把牌列表包装成一个 unknown meld。
    """
    if not tiles:
        return []
    return [{
        "type": "unknown",
        "tiles": convert_tiles(tiles),
        "from_player": from_player,
        "exposed_tile": None
    }]
from typing import Any, Dict, List, Optional, Tuple

def _parse_suit_num(t: str) -> Tuple[Optional[int], Optional[str]]:
    """
    输入是 convert_tile 之后的牌，如 '3p','9s','1m','E'
    返回 (num, suit)；字牌返回 (None, None)
    """
    if not t or len(t) < 2:
        return (None, None)
    # 字牌：E/S/W/N/C/F/P
    if len(t) == 1 and t.isalpha():
        return (None, None)
    # 数牌
    try:
        num = int(t[0])
        suit = t[1]
        if suit in ("m", "p", "s"):
            return (num, suit)
    except Exception:
        pass
    return (None, None)

def is_chi(tiles_conv):
    # 必须 3 张
    if len(tiles_conv) != 3:
        return False

    # 解析成 (num, suit)
    parsed = []
    for t in tiles_conv:
        num, suit = _parse_suit_num(t)   # 例如 "3p" -> (3,"p")
        if num is None or suit is None:
            return False
        parsed.append((num, suit))

    # 花色必须相同
    suit0 = parsed[0][1]
    if any(s != suit0 for _, s in parsed):
        return False

    # 数字必须连续
    nums = sorted(num for num, _ in parsed)
    return nums == [nums[0], nums[0] + 1, nums[0] + 2]


def tiles_to_melds(tiles_raw: Any, from_player: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    输入：旧数据里 melds 的“牌列表”（可能是一坨平铺的牌）
    输出：按 4/3 分块并自动判型的 melds list

    规则优先级：
      4张相同 -> gang
      3张相同 -> peng
      连续3张 -> chi
      否则 unknown
    """
    if not tiles_raw:
        return []
    if not isinstance(tiles_raw, list):
        return []

    # 先把所有牌转成你需要的格式（3p/4p/E...）
    tiles_conv = [convert_tile(t) for t in tiles_raw]
    # convert_tile 可能返回 None，过滤掉
    tiles_conv = [t for t in tiles_conv if isinstance(t, str) and t]

    melds: List[Dict[str, Any]] = []
    i = 0
    n = len(tiles_conv)

    while i < n:
        # 优先尝试杠：4张相同
        if i + 4 <= n and len({tiles_conv[i], tiles_conv[i+1], tiles_conv[i+2], tiles_conv[i+3]}) == 1:
            meld_tiles = tiles_conv[i:i+4]
            melds.append({
                "type": "gang",
                "tiles": meld_tiles,
                "from_player": from_player,
                "exposed_tile": None
            })
            i += 4
            continue

        # 尝试取 3 张
        if i + 3 <= n:
            tri = tiles_conv[i:i+3]

            # 碰：3张相同
            if len(set(tri)) == 1:
                melds.append({
                    "type": "peng",
                    "tiles": tri,
                    "from_player": from_player,
                    "exposed_tile": None
                })
                i += 3
                continue

            # 吃：连续三张
            if is_chi(tri):
                melds.append({
                    "type": "chi",
                    "tiles": tri,
                    "from_player": from_player,
                    "exposed_tile": None
                })
                i += 3
                continue

            # 不符合：unknown（三张一组）
            melds.append({
                "type": "unknown",
                "tiles": tri,
                "from_player": from_player,
                "exposed_tile": None
            })
            i += 3
            continue

        # 剩余不足3张：打包成 unknown
        rest = tiles_conv[i:]
        melds.append({
            "type": "unknown",
            "tiles": rest,
            "from_player": from_player,
            "exposed_tile": None
        })
        break

    return melds


def convert_melds_to_schema(melds_any: Any, *, from_player: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    输出永远对齐你要的 meld schema:
    [
      {"type": "...", "tiles": [...], "from_player": "P1"/None, "exposed_tile": None}
    ]

    兼容两种输入：
    A) ["9B","9B",...]  -> 自动判型 melds（chi/peng/gang/unknown）
    B) [{"type":"chi","tiles":[...],...}] -> 结构化 meld 原样转
    """
    if not melds_any:
        return []

    # A) 牌字符串列表 -> 自动判型
    if isinstance(melds_any, list) and (len(melds_any) == 0 or isinstance(melds_any[0], str)):
        return tiles_to_melds(melds_any, from_player=from_player)

    # B) 结构化 meld 列表
    out: List[Dict[str, Any]] = []
    if isinstance(melds_any, list):
        for m in melds_any:
            if not isinstance(m, dict):
                continue
            out.append({
                "type": m.get("type", "unknown"),
                "tiles": convert_tiles(m.get("tiles", [])),
                "from_player": m.get("from_player"),
                "exposed_tile": convert_tile(m.get("exposed_tile"))
            })
    return out



def convert_event(old_event: Dict[str, Any]) -> Dict[str, Any]:
    # 兼容：如果传进来是 [ {event} ]，这里也能拆包（可选）
    if isinstance(old_event, list):
        old_event = old_event[0] if old_event else {}

    pid = old_event.get("player_id", 0)
    try:
        pid_int = int(pid)
    except Exception:
        pid_int = 0

    current_player = pid_to_player(pid_int)

    discards_raw = old_event.get("discards") or {}
    melds_raw = old_event.get("melds") or {}

    # 当前玩家 melds 原始数据
    my_melds_raw = melds_raw.get(f"player_{pid_int}", [])

    # ---- 关键：按你要求的 schema 组装 state ----
    state_melds = convert_melds_to_schema(my_melds_raw, from_player=None)


    state_discards = {
        pid_to_player(int(k.split("_")[-1])): convert_tiles(v)
        for k, v in discards_raw.items()
    }

    # other_melds：只放“其他两家”，key 是 P1/P2，value 是 meld
    other_melds: Dict[str, List[Dict[str, Any]]] = {}
    for k, v in melds_raw.items():
        if k == f"player_{pid_int}":
            continue
        other_pid = int(k.split("_")[-1])
        other_p = pid_to_player(other_pid)
        other_melds[other_p] = convert_melds_to_schema(v, from_player=other_p)








    new_event: Dict[str, Any] = {
        "request_id": str(uuid.uuid4()),
        "game_id": old_event.get("gameid"),
        "turn_id": old_event.get("step"),

        "rule": {
            "variant": "shenzhou",
            "mode": "3p"
        },

        "phase": "discarding" if old_event.get("action_type") == "discard" else "unknown",

        "current_player": current_player,

        "last_event": {
            "type": old_event.get("action_type"),
            "tile": convert_tile(old_event.get("actiontile")),
            "source": "player"
        },

        "state": {
            "hand": convert_tiles(old_event.get("hand", [])),

            # ✅ 对齐你给的：melds 是 list[dict]
            "melds": state_melds,

            # ✅ 对齐你给的：discards 的 key 是 "P0"/"P1"/"P2"
            "discards": state_discards,

            # ✅ 对齐你给的：other_melds 的 key 是 "P1"/"P2"，value 是 list[dict]
            "other_melds": other_melds,

            "caisheng": convert_tile(old_event.get("godtile")),
            "remaining_tiles": 10,
            "dealer": "P0",
            "dealer_streak": 0,
            "scores": {"P0": 0, "P1": 0, "P2": 0}

        },

        "options": {
            "return_candidates": True,
            "max_candidates": 5
        }
    }

    return new_event
if __name__ == "__main__":
    import os, json
    from pathlib import Path

    base_dir = Path(r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data\output\training_data\main_outputs")
    api_inputs_dir = Path(r"C:\Users\Administrator\Desktop\mahjong\mahjong_data\mahjong_data\output\training_data\api_inputs")
    api_inputs_dir.mkdir(parents=True, exist_ok=True)

    # 1) 最新输出目录
    sub_dirs = [p for p in base_dir.iterdir() if p.is_dir()]
    if not sub_dirs:
        raise FileNotFoundError("main_outputs 下没有任何子文件夹")
    latest_dir = max(sub_dirs, key=lambda p: p.stat().st_mtime)
    print("使用的最新目录：", latest_dir)

    # ✅ 2) 只找 all_records_*.json
    all_records = sorted(latest_dir.glob("all_records_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not all_records:
        raise FileNotFoundError(f"{latest_dir} 下没有 all_records_*.json（只有 report 的话 transformer/主流程没产出记录）")

    records_path = all_records[0]
    print("使用的 all_records：", records_path)

    # 3) 读取 all_records（list），取最后一条作为 old_event
    data = json.loads(records_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("all_records 不是非空 list，无法转换")
    old_event = data[-1]

    new_event = convert_event(old_event)

    # ✅ 4) new_json 用 “目录名” 做 run_id（永远跟 main_out_dir 对齐）
    # 原始目录名，例如：20260209_183020_123456
    raw_id = latest_dir.name

    # ✅ 去掉最后的序号段
    run_id = "_".join(raw_id.split("_")[:2])  # 20260209_183020

    new_json_path = api_inputs_dir / f"{run_id}.new.json"

    # ✅ 5) 原子写入：先写 tmp 再替换（避免半截文件）
    tmp_path = new_json_path.with_suffix(".new.json.tmp")
    tmp_path.write_text(json.dumps(new_event, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(new_json_path)

    print("✅ 写入：", new_json_path, "size=", new_json_path.stat().st_size)
