#!/bin/bash

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 默认配置
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-10080}"
WORKERS="${WORKERS:-1}"
RELOAD="${RELOAD:-false}"
LOG_LEVEL="${LOG_LEVEL:-info}"

# 帮助信息
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --host HOST       绑定的主机地址 (默认: 0.0.0.0)"
    echo "  --port PORT       绑定的端口号 (默认: 8000)"
    echo "  --workers N       工作进程数 (默认: 1)"
    echo "  --reload          开启热重载 (开发模式)"
    echo "  --log-level LEVEL 日志级别 (默认: info)"
    echo "  --help            显示此帮助信息"
    echo ""
    echo "Examples:"
    echo "  $0                           # 使用默认配置启动"
    echo "  $0 --port 8080               # 指定端口"
    echo "  $0 --reload                  # 开发模式（热重载）"
    echo "  $0 --workers 4               # 生产模式（4个工作进程）"
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --host)
            HOST="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --reload)
            RELOAD="true"
            shift
            ;;
        --log-level)
            LOG_LEVEL="$2"
            shift 2
            ;;
        --help)
            show_help
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3 not found"
    exit 1
fi

# 检查依赖
echo "检查依赖..."
python3 -c "import fastapi, uvicorn, torch" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Warning: 部分依赖可能未安装，请运行: pip install -r requirements.txt"
fi

# 构建启动命令
CMD="uvicorn api.main:app --host $HOST --port $PORT --log-level $LOG_LEVEL"

if [ "$RELOAD" = "true" ]; then
    CMD="$CMD --reload"
else
    CMD="$CMD --workers $WORKERS"
fi

# 显示启动信息
echo "========================================"
echo "  麻将决策API服务"
echo "========================================"
echo "  Host:      $HOST"
echo "  Port:      $PORT"
echo "  Workers:   $WORKERS"
echo "  Reload:    $RELOAD"
echo "  Log Level: $LOG_LEVEL"
echo "========================================"
echo ""
echo "API文档: http://$HOST:$PORT/docs"
echo ""
echo "启动命令: $CMD"
echo ""

# 启动服务
exec $CMD
