"""
scrcpy 投屏实时显示 Demo
自动启动 scrcpy 将安卓手机投屏，并通过 OpenCV 窗口实时显示截取的画面。
支持 macOS (Quartz) 和 Windows (pygetwindow + PIL)。
"""

import sys
import time
import platform
import subprocess
from typing import Optional

import cv2
import numpy as np
from PIL import Image

OS_NAME = platform.system()


# ==================== 配置 ====================

SCRCPY_PATH = "scrcpy"
SCRCPY_WINDOW_TITLE = "scrcpy"
SCRCPY_MAX_SIZE = 0           # 0=不限制分辨率
SCRCPY_BITRATE = "8M"
SCRCPY_MAX_FPS = 30
CAPTURE_FPS = 10.0            # 截屏帧率
AUTO_LAUNCH_SCRCPY = True     # 自动启动 scrcpy


# ==================== 窗口查找 ====================

def find_scrcpy_window(title_filter: str = "scrcpy") -> Optional[dict]:
    """跨平台查找 scrcpy 窗口"""
    title_filter = title_filter.lower()

    if OS_NAME == "Windows":
        try:
            import pygetwindow as gw
            wins = [w for w in gw.getAllWindows()
                    if title_filter in w.title.lower() and w.visible]
            if not wins:
                return None
            win = wins[0]
            return {
                "platform": "windows",
                "handle": win._hWnd,
                "bbox": (win.left, win.top, win.right, win.bottom),
                "title": win.title,
            }
        except ImportError:
            print("[错误] Windows 需安装 pygetwindow: pip install pygetwindow")
            return None

    elif OS_NAME == "Darwin":
        try:
            import Quartz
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
                        return {
                            "platform": "darwin",
                            "window_id": wid,
                            "bbox": (x, y, x + w, y + h),
                            "title": name or owner,
                        }
            return None
        except ImportError:
            print("[错误] macOS 需安装 pyobjc-framework-Quartz: pip install pyobjc-framework-Quartz")
            return None

    else:
        print(f"[错误] 暂不支持 {OS_NAME}")
        return None


# ==================== 窗口截取 ====================

def capture_window(win_info: dict) -> Optional[np.ndarray]:
    """截取 scrcpy 窗口画面，返回 BGR numpy 数组（OpenCV 格式）"""
    if win_info is None:
        return None

    plat = win_info["platform"]

    if plat == "windows":
        try:
            from PIL import ImageGrab
            img = ImageGrab.grab(bbox=win_info["bbox"])
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"[截屏失败] {e}")
            return None

    elif plat == "darwin":
        try:
            import Quartz
            wid = win_info["window_id"]
            cg_image = Quartz.CGWindowListCreateImage(
                Quartz.CGRectNull,
                Quartz.kCGWindowListOptionIncludingWindow,
                wid,
                Quartz.kCGWindowImageBoundsIgnoreFraming,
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
            bgr = arr[:, :, [2, 1, 0]].copy()
            return bgr
        except Exception as e:
            print(f"[截屏失败] {e}")
            return None

    return None


# ==================== 主流程 ====================

def launch_scrcpy() -> Optional[subprocess.Popen]:
    """启动 scrcpy 进程"""
    cmd = [SCRCPY_PATH]
    if SCRCPY_MAX_SIZE > 0:
        cmd.extend(["--max-size", str(SCRCPY_MAX_SIZE)])
    if SCRCPY_BITRATE:
        cmd.extend(["--video-bit-rate", SCRCPY_BITRATE])
    if SCRCPY_MAX_FPS > 0:
        cmd.extend(["--max-fps", str(SCRCPY_MAX_FPS)])

    print(f"[scrcpy] 启动命令: {' '.join(cmd)}")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[scrcpy] PID: {proc.pid}")
        return proc
    except FileNotFoundError:
        print(f"[错误] 找不到 scrcpy，请确认已安装并添加到 PATH")
        return None
    except Exception as e:
        print(f"[错误] 启动 scrcpy 失败: {e}")
        return None


def main():
    scrcpy_proc = None

    if AUTO_LAUNCH_SCRCPY:
        scrcpy_proc = launch_scrcpy()
        if scrcpy_proc is None:
            sys.exit(1)
        print("[scrcpy] 等待窗口出现...")
        time.sleep(3)

    # 查找窗口
    win_info = None
    for attempt in range(30):
        win_info = find_scrcpy_window(SCRCPY_WINDOW_TITLE)
        if win_info:
            break
        print(f"[等待] 第 {attempt + 1} 次查找 scrcpy 窗口...")
        time.sleep(1)

    if not win_info:
        print("[错误] 未找到 scrcpy 窗口，请确认：")
        print("  1. scrcpy 已正确安装")
        print("  2. 安卓手机已通过 USB 或无线连接")
        print("  3. 手机已开启 USB 调试")
        if scrcpy_proc:
            scrcpy_proc.terminate()
        sys.exit(1)

    print(f"[成功] 已捕获窗口: {win_info['title']}")
    print(f"[信息] 截屏帧率: {CAPTURE_FPS} fps")
    print(f"[信息] 按 'q' 退出, 's' 截图保存")

    frame_delay = 1.0 / CAPTURE_FPS
    frame_count = 0
    start_time = time.time()

    try:
        while True:
            t0 = time.perf_counter()

            frame = capture_window(win_info)

            if frame is None:
                # 窗口可能已关闭，尝试重新查找
                win_info = find_scrcpy_window(SCRCPY_WINDOW_TITLE)
                if win_info is None:
                    print("[信息] scrcpy 窗口已关闭，退出")
                    break
                continue

            frame_count += 1
            elapsed = time.time() - start_time
            actual_fps = frame_count / elapsed if elapsed > 0 else 0

            # 显示画面和帧率信息
            display = frame.copy()
            h, w = display.shape[:2]
            info_text = f"FPS: {actual_fps:.1f} | Frame: {frame_count} | {w}x{h}"
            cv2.putText(display, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 缩放显示（窗口可能很大）
            max_display_w = 1280
            if w > max_display_w:
                scale = max_display_w / w
                display = cv2.resize(display, (int(w * scale), int(h * scale)))

            cv2.imshow("scrcpy Live View", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[信息] 用户退出")
                break
            elif key == ord("s"):
                filename = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(filename, frame)
                print(f"[截图] 已保存: {filename}")

            elapsed_frame = time.perf_counter() - t0
            sleep_t = max(0.0, frame_delay - elapsed_frame)
            if sleep_t > 0:
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\n[信息] 用户中断")
    finally:
        cv2.destroyAllWindows()
        if scrcpy_proc and scrcpy_proc.poll() is None:
            scrcpy_proc.terminate()
            print("[scrcpy] 进程已终止")

    print(f"[统计] 共截取 {frame_count} 帧, 运行 {time.time() - start_time:.1f} 秒")


if __name__ == "__main__":
    main()
