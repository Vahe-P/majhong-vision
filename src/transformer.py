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


def convert_event(old_event: Any) -> Dict[str, Any]:
    old_event = normalize_old_event(old_event)

    pid = old_event.get("player_id", 0)
    current_player = pid_to_player(pid)

    discards_raw = old_event.get("discards") or {}
    melds_raw = old_event.get("melds") or {}

    # 当前玩家的 melds
    try:
        pid_int = int(pid)
    except Exception:
        pid_int = 0
    my_melds_raw = melds_raw.get("player_{}".format(pid_int), [])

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

            "melds": convert_melds(my_melds_raw),

            "discards": {
                pid_to_player(int(k.split("_")[-1])): convert_tiles(v)
                for k, v in discards_raw.items()
            },

            "other_melds": {
                pid_to_player(int(k.split("_")[-1])): convert_melds(v)
                for k, v in melds_raw.items()
                if k != "player_{}".format(pid_int)
            },

            "caisheng": convert_tile(old_event.get("godtile")),
            "remaining_tiles": None,
            "dealer": "P0",
            "dealer_streak": 0,
            "scores": None
        },

        "options": {
            "return_candidates": True,
            "max_candidates": 5
        }
    }

    return new_event


if __name__ == "__main__":
    with open("old.json", "r", encoding="utf-8") as f:
        old_data = json.load(f)

    new_event = convert_event(old_data)

    with open("new.json", "w", encoding="utf-8") as f:
        json.dump(new_event, f, ensure_ascii=False, indent=2)
