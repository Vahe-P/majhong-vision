import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置中文字体（避免中文乱码）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 定义所有麻将识别区域的配置（复制你的配置并整理成字典）
regions_config = {
    "hand": {"x_min": 0, "x_max": 2560, "y_min": 1100, "y_max": 1340, "description": "当前玩家的手牌区域"},
    "meld": {"x_min": 0, "x_max": 100, "y_min": 1150, "y_max": 1340, "description": "当前玩家的明牌区域"},
    "meld_tmp": {"x_min": 0, "x_max": 1440, "y_min": 1100, "y_max": 1340, "description": "杠牌临时检测区域"},
    "discard_self": {"x_min": 500, "x_max": 2000, "y_min": 1025, "y_max": 1100, "min_threshold": 0.5,
                     "description": "当前玩家的弃牌区域"},
    "discard_left": {"x_min": 295, "x_max": 380, "y_min": 350, "y_max": 1000, "min_confidence": 0.5,
                     "description": "左家玩家的弃牌区域"},
    "meld_left": {"x_min": 180, "x_max": 280, "y_min": 200, "y_max": 1000, "description": "左家的明牌区域"},
    "discard_right": {"x_min": 2150, "x_max": 2270, "y_min": 350, "y_max": 1000, "min_confidence": 0.5,
                      "description": "右家玩家的弃牌区域"},
    "meld_right": {"x_min": 2285, "x_max": 2380, "y_min": 600, "y_max": 1400, "description": "右家的明牌区域"},
    "godtile": {"x_min": 35, "x_max": 105, "y_min": 238, "y_max": 330, "description": "财神牌标识区域"},
    "center": {"x_min": 450, "x_max": 989, "y_min": 200, "y_max": 420, "min_confidence": 0.7,
               "description": "中央区域，显示刚打出的牌"},
    "next_self": {"x_min": 1205, "x_max": 1355, "y_min": 895, "y_max": 1105, "min_confidence": 0.6,
                  "description": "自己的下一张牌区域"},
    "next_right": {"x_min": 2050, "x_max": 2230, "y_min": 675, "y_max": 890, "min_confidence": 0.6,
                   "description": "右家的下一张牌区域"},
    "next_left": {"x_min": 320, "x_max": 490, "y_min": 670, "y_max": 890, "min_confidence": 0.6,
                  "description": "左家的下一张牌区域"},
}

# 定义不同类型区域的颜色（方便区分）
color_map = {
    "hand": "#FFE4E1", "meld": "#FFB6C1", "meld_tmp": "#FFA07A",
    "discard_self": "#87CEEB", "discard_left": "#00BFFF", "discard_right": "#1E90FF",
    "meld_left": "#98FB98", "meld_right": "#90EE90",
    "godtile": "#DDA0DD", "center": "#F0E68C",
    "next_self": "#FFD700", "next_right": "#FFC125", "next_left": "#FFB90F"
}

# 创建画布（模拟 2560x1440 屏幕分辨率）
fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
ax.set_xlim(0, 2560)
ax.set_ylim(0, 1440)
# 反转y轴（因为屏幕坐标y=0在顶部，matplotlib默认y=0在底部）
ax.invert_yaxis()

# 绘制每个识别区域
for region_name, config in regions_config.items():
    # 计算矩形的位置和尺寸
    x = config["x_min"]
    y = config["y_min"]
    width = config["x_max"] - config["x_min"]
    height = config["y_max"] - config["y_min"]

    # 创建矩形补丁
    rect = patches.Rectangle(
        (x, y), width, height,
        linewidth=2,
        edgecolor=color_map.get(region_name, "black"),
        facecolor=color_map.get(region_name, "lightgray"),
        alpha=0.3,  # 透明度（方便看重叠区域）
        label=f"{region_name}: {config['description']}"
    )
    ax.add_patch(rect)

    # 在区域中心添加文字标注（区域名称）
    center_x = x + width / 2
    center_y = y + height / 2
    ax.text(
        center_x, center_y, region_name,
        ha="center", va="center", fontsize=8, weight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
    )

# 设置图表样式
ax.set_title("麻将游戏识别区域可视化 (2560x1440)", fontsize=16, pad=20)
ax.set_xlabel("屏幕X坐标 (像素)", fontsize=12)
ax.set_ylabel("屏幕Y坐标 (像素)", fontsize=12)
ax.grid(True, alpha=0.2)

# 添加图例（放在画布外侧，避免遮挡）
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.25, 1), fontsize=8)

# 调整布局防止文字被截断
plt.tight_layout()

# 显示图像
plt.show()

# 可选：保存图片到本地
# plt.savefig("mahjong_regions.png", dpi=300, bbox_inches="tight")