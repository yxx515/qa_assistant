#!/usr/bin/env bash
# qa_assistant_admin 服务控制脚本（管理后台，默认 8870）
# 用法: ./service.sh {start|stop|restart|status}
# 可用环境变量覆盖: HOST / PORT / WORKERS（如 PORT=8888 ./service.sh start）
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

APP_NAME="qa_assistant_admin"
LOG_FILE="qa_assistant_admin.log"
PID_FILE="qa_assistant_admin.pid"
CMD=(uv run uvicorn admin_app:app
     --workers "${WORKERS:-1}"
     --host "${HOST:-0.0.0.0}"
     --port "${PORT:-8870}")
# PID 文件缺失/过期时按命令行兜底清理
PATTERN='uvicorn admin_app:app'

get_pid() {
    [ -f "$PID_FILE" ] || return 1
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || return 1
    echo "$pid"
}

kill_tree() {
    local pid="$1" sig="${2:-TERM}"
    pkill "-$sig" -P "$pid" 2>/dev/null || true   # 先处理 uv 拉起的子进程
    kill "-$sig" "$pid" 2>/dev/null || true
}

do_start() {
    local pid
    if pid="$(get_pid)"; then
        echo "[$APP_NAME] 已在运行 (PID=$pid)，无需重复启动"
        return 0
    fi
    rm -f "$PID_FILE"

    echo "[$APP_NAME] 启动: ${CMD[*]}"
    nohup "${CMD[@]}" >> "$LOG_FILE" 2>&1 &
    local new_pid=$!
    echo "$new_pid" > "$PID_FILE"

    sleep 2
    if kill -0 "$new_pid" 2>/dev/null; then
        echo "[$APP_NAME] 启动成功 (PID=$new_pid)，端口 ${PORT:-8870}"
        echo "日志: $SCRIPT_DIR/$LOG_FILE"
        return 0
    fi
    echo "[$APP_NAME] 启动失败，请查看日志: $SCRIPT_DIR/$LOG_FILE"
    rm -f "$PID_FILE"
    return 1
}

do_stop() {
    local stopped=0 pid
    if pid="$(get_pid)"; then
        echo "[$APP_NAME] 停止中 (PID=$pid) ..."
        kill_tree "$pid" TERM
        for _ in $(seq 1 20); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.5
        done
        kill -0 "$pid" 2>/dev/null && kill_tree "$pid" KILL
        stopped=1
    fi
    rm -f "$PID_FILE"

    if pgrep -f "$PATTERN" >/dev/null 2>&1; then
        echo "[$APP_NAME] 发现残留进程，按命令行清理 ..."
        pkill -TERM -f "$PATTERN" 2>/dev/null || true
        sleep 2
        pkill -KILL -f "$PATTERN" 2>/dev/null || true
        stopped=1
    fi

    if [ "$stopped" -eq 1 ]; then
        echo "[$APP_NAME] 已停止"
    else
        echo "[$APP_NAME] 未运行"
    fi
    return 0
}

do_status() {
    local pid
    if pid="$(get_pid)"; then
        echo "[$APP_NAME] 运行中 (PID=$pid)"
        return 0
    fi
    echo "[$APP_NAME] 未运行"
    return 1
}

case "${1:-}" in
    start)   do_start ;;
    stop)    do_stop ;;
    restart) do_stop; sleep 1; do_start ;;
    status)  do_status ;;
    *)
        echo "用法: $0 {start|stop|restart|status}"
        exit 1
        ;;
esac
