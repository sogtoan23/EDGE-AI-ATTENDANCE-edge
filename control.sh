#!/bin/bash
APP_DIR="/home/admin/EDGE-AI-ATTENDANCE-edge"
PYTHON_BIN="$APP_DIR/.venv/bin/python"
LOG_FILE="$APP_DIR/edge.log"
PID_FILE="$APP_DIR/watchdog.pid"

stop_edge() {
    /sbin/start-stop-daemon --stop --pidfile "$PID_FILE" --retry 3 2>/dev/null || true
    rm -f "$PID_FILE"
    pkill -9 -f "control.sh _watchdog" 2>/dev/null || true
    pkill -9 -f "edge_agent.py" 2>/dev/null || true
    fuser -k 8080/tcp 2>/dev/null || true
}

start_edge() {
    stop_edge
    /sbin/start-stop-daemon --start --background \
        --make-pidfile --pidfile "$PID_FILE" \
        --chdir "$APP_DIR" \
        --startas /bin/bash -- -c "exec $APP_DIR/control.sh _watchdog >> $LOG_FILE 2>&1"
    sleep 2
    echo "✅ Đã kích hoạt Edge AI chạy ngầm ĐỘC LẬP!"
    for ip in $(hostname -I); do
        echo "🌐 Xem camera trực tiếp tại: http://$ip:8080"
    done
}

case "$1" in
    _watchdog)
        cd "$APP_DIR"
        while true; do
            echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Khởi động Edge AI ==="
            "$PYTHON_BIN" -u edge_agent.py
            sleep 3
        done
        ;;
    start)
        start_edge
        ;;
    stop)
        stop_edge
        echo "⏹️ Đã dừng toàn bộ tiến trình Edge AI."
        ;;
    update)
        echo "⬇️ Đang kéo code mới từ GitHub..."
        cd "$APP_DIR" && git pull origin main
        start_edge
        ;;
    menu)
        stop_edge
        cd "$APP_DIR"
        "$PYTHON_BIN" edge_agent.py --menu
        ;;
    status)
        if pgrep -f "edge_agent.py" > /dev/null; then
            echo "🟢 TRẠNG THÁI: ĐANG CHẠY ĐỘC LẬP (PID: $(pgrep -f edge_agent.py))"
            tail -n 12 "$LOG_FILE"
        else
            echo "🔴 TRẠNG THÁI: ĐANG DỪNG"
            tail -n 12 "$LOG_FILE"
        fi
        ;;
    *)
        echo "Cách dùng: ./control.sh {start|stop|update|menu|status}"
        ;;
esac
