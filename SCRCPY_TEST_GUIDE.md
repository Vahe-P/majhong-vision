# scrcpy 投屏实时截屏 —— 测试文档

## 1. 环境准备

### 1.1 安装 scrcpy

**macOS:**

```bash
brew install scrcpy
```

**Windows:**

从 [scrcpy GitHub Releases](https://github.com/Genymobile/scrcpy/releases) 下载最新版本，解压后将目录添加到 `PATH` 环境变量。

或使用 Chocolatey:

```bash
choco install scrcpy
```

**Linux (Ubuntu/Debian):**

```bash
sudo apt install scrcpy
```

### 1.2 安装 Python 依赖

```bash
pip install opencv-python numpy Pillow
```

**macOS 额外依赖（窗口截取）：**

```bash
pip install pyobjc-framework-Quartz
```

**Windows 额外依赖（窗口截取）：**

```bash
pip install pygetwindow
```

### 1.3 安卓手机配置

1. 进入 **设置 → 关于手机**，连续点击 **版本号** 7 次开启开发者模式
2. 进入 **设置 → 开发者选项**，开启 **USB 调试**
3. 用 USB 数据线将手机连接到电脑
4. 手机上弹出授权对话框时，选择 **始终允许**

### 1.4 验证连接

```bash
# 检查 adb 是否识别到设备
adb devices

# 预期输出示例：
# List of devices attached
# XXXXX123456    device
```

如果显示 `unauthorized`，请在手机上重新授权。

---

## 2. 测试 scrcpy Demo（独立投屏显示）

### 2.1 运行

```bash
cd /Users/jinfan/Desktop/pj2
python scrcpy_demo.py
```

### 2.2 预期行为

| 步骤 | 预期结果 |
|------|----------|
| 启动脚本 | 终端显示 `[scrcpy] 启动命令: scrcpy ...` |
| 等待窗口 | 终端显示 `[等待] 第 N 次查找 scrcpy 窗口...` |
| 窗口出现 | 终端显示 `[成功] 已捕获窗口: xxx`，弹出 OpenCV 窗口 |
| 实时画面 | OpenCV 窗口中实时显示手机画面，左上角显示 FPS 和分辨率 |
| 按 `s` | 当前帧保存为 `screenshot_xxx.png` |
| 按 `q` | 程序退出，终端显示统计信息 |

### 2.3 配置调整

打开 `scrcpy_demo.py`，可修改顶部配置：

```python
SCRCPY_PATH = "scrcpy"            # scrcpy 可执行文件路径
SCRCPY_WINDOW_TITLE = "scrcpy"    # 窗口标题关键字
CAPTURE_FPS = 10.0                # 截屏帧率（建议 5-15）
AUTO_LAUNCH_SCRCPY = True         # False=手动启动 scrcpy
```

### 2.4 常见问题

| 问题 | 解决方案 |
|------|----------|
| `找不到 scrcpy` | 确认 scrcpy 已安装并在 PATH 中，运行 `scrcpy --version` 验证 |
| `未找到 scrcpy 窗口` | 确认手机已通过 USB 连接并开启 USB 调试 |
| macOS 截屏权限 | 系统设置 → 隐私与安全 → 屏幕录制 → 勾选终端/Python |
| Windows 截屏黑屏 | 尝试以管理员权限运行 |
| 帧率低 | 降低 `CAPTURE_FPS` 或 `SCRCPY_MAX_SIZE` |

---

## 3. 测试主程序（麻将 AI + scrcpy 投屏）

### 3.1 启动服务

```bash
cd /Users/jinfan/Desktop/pj2
python web_demo_realtime.py
```

浏览器访问 `http://localhost:8081`

### 3.2 API 测试

#### 3.2.1 启动 scrcpy 连接（自动启动 scrcpy）

```bash
curl -X POST http://localhost:8081/connect \
  -H "Content-Type: application/json" \
  -d '{"auto_launch": true}'
```

预期响应：

```json
{"ok": true, "auto_launch": true, "message": "scrcpy 已启动"}
```

#### 3.2.2 启动 scrcpy 连接（手动模式，需自行启动 scrcpy）

```bash
# 先在另一个终端启动 scrcpy
scrcpy

# 然后调用 API
curl -X POST http://localhost:8081/connect \
  -H "Content-Type: application/json" \
  -d '{"auto_launch": false}'
```

#### 3.2.3 开始截屏分析

```bash
curl -X POST http://localhost:8081/start
```

预期响应：

```json
{"ok": true}
```

#### 3.2.4 暂停/继续

```bash
curl -X POST http://localhost:8081/pause
```

#### 3.2.5 停止

```bash
curl -X POST http://localhost:8081/stop
```

### 3.3 SSE 事件流测试

```bash
curl -N http://localhost:8081/events
```

预期会持续收到以下事件类型：

| 事件类型 | 说明 |
|----------|------|
| `status` | 状态变更通知（窗口捕获、截屏停止等） |
| `frame` | 截屏帧数据（base64 JPEG） |
| `game_state` | 牌局状态更新 |
| `ai_decision` | AI 决策结果 |
| `tts_audio` | 语音播报音频 |
| `error` | 错误信息 |

### 3.4 完整流程测试

1. 启动 `web_demo_realtime.py`
2. 浏览器打开 `http://localhost:8081`
3. 手机打开麻将游戏
4. 通过前端界面或 API 调用 `/connect` 启动 scrcpy
5. 调用 `/start` 开始截屏分析
6. 观察前端是否实时显示手机画面
7. 观察 AI 决策是否在检测到 P0 进牌时触发
8. 测试暂停/继续功能
9. 测试停止功能，确认 scrcpy 进程也被终止

---

## 4. 配置说明

`web_demo_realtime.py` 中 `AppConfig` 新增的 scrcpy 配置项：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `scrcpy_path` | `"scrcpy"` | scrcpy 可执行文件路径 |
| `scrcpy_window_title` | `""` | 窗口标题过滤关键字（空=默认"scrcpy"） |
| `scrcpy_max_size` | `0` | 投屏最大分辨率（0=不限制） |
| `scrcpy_bitrate` | `"8M"` | 视频码率 |
| `scrcpy_max_fps` | `30` | scrcpy 最大帧率 |
| `capture_fps` | `5.0` | 截屏帧率（影响 AI 分析频率） |
| `scrcpy_extra_args` | `[]` | scrcpy 额外命令行参数 |

---

## 5. 架构变更说明

### 原架构（视频输入）

```
上传视频 → 视频播放线程(读帧) → AI分析线程 → SSE推送前端
```

### 新架构（scrcpy 投屏）

```
scrcpy投屏 → 截屏线程(窗口截取) → AI分析线程 → SSE推送前端
```

主要改动点：

| 模块 | 变更 |
|------|------|
| 输入源 | `cv2.VideoCapture` → 窗口截屏 (`Quartz` / `pygetwindow`) |
| API | `/upload` (上传视频) → `/connect` (启动 scrcpy) |
| 播放线程 | `_playback_loop` → `_capture_loop` |
| 进度 | 视频百分比进度 → 运行时长 |
| 进程管理 | 无 → scrcpy 子进程生命周期管理 |
| 窗口重连 | 无 → 自动重新查找丢失的窗口 |
