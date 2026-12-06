#!/usr/bin/env bash
# 在手机上起 / 停温言引擎。引擎文件放在 /data/local/tmp/wenyan/。
#
# 用法：
#   tools/device_engine.sh start [模型文件名] [引擎参数...]   默认 0.8B、--tcp 8799 --threads 6
#   tools/device_engine.sh stop
#   tools/device_engine.sh restart [同 start]
#   tools/device_engine.sh log [行数]
#   tools/device_engine.sh stats
#   tools/device_engine.sh temps
#
# 环境变量：SERIAL（adb 序列号；只有一台设备时可以省略）、ROOT=1（以 root 身份起引擎）
set -euo pipefail

# 没指定序列号就用 ANDROID_SERIAL；只有一台设备时 adb 会自己选。
SERIAL="${SERIAL:-${ANDROID_SERIAL:-}}"
if [ -n "$SERIAL" ]; then
  ADB=(adb -s "$SERIAL")
else
  ADB=(adb)
fi
DIR=/data/local/tmp/wenyan
PORT=8799

adb_() { "${ADB[@]}" "$@"; }

is_running() {
  adb_ shell "pidof wenyan-engine" 2>/dev/null | tr -d '\r' | grep -q '[0-9]'
}

start() {
  local model="${1:-Qwen3.5-0.8B-Q4_K_M.gguf}"
  shift || true
  local extra=("$@")
  if [ ${#extra[@]} -eq 0 ]; then
    extra=(--tcp "$PORT" --threads 6)
  fi
  if is_running; then
    echo "引擎已经在运行（pid $(adb_ shell pidof wenyan-engine | tr -d '\r')），先 stop 再 start"
    return 1
  fi
  local prefix=""
  if [ "${ROOT:-0}" = "1" ]; then
    prefix="su -c "
  fi
  # 重定向要落在 nohup 这一条命令上，且不能写成 "cd … && nohup … &"：
  # 那样后台的是整个 && 列表，子壳进程握着原来的标准流，adb shell 会一直挂着。
  adb_ shell "cd $DIR; ${prefix}nohup ./wenyan-engine --model models/$model --styles styles ${extra[*]} </dev/null >engine.log 2>&1 &"
  for _ in $(seq 1 120); do
    if adb_ shell "grep -q '就绪' $DIR/engine.log" 2>/dev/null; then
      echo "引擎就绪：$model ${extra[*]}"
      adb_ shell "grep -E '^\[engine\]' $DIR/engine.log"
      adb_ forward "tcp:$PORT" "tcp:$PORT" >/dev/null
      return 0
    fi
    if adb_ shell "grep -q -E '失败|ERROR|error loading model' $DIR/engine.log" 2>/dev/null; then
      echo "引擎启动出错："
      adb_ shell "tail -n 20 $DIR/engine.log"
      return 1
    fi
    sleep 0.5
  done
  echo "引擎 60 秒内没有就绪："
  adb_ shell "tail -n 20 $DIR/engine.log"
  return 1
}

stop() {
  if is_running; then
    adb_ shell "pkill -TERM wenyan-engine" || true
    sleep 0.5
    is_running && adb_ shell "pkill -KILL wenyan-engine" || true
    echo "已停止"
  else
    echo "引擎没在运行"
  fi
}

case "${1:-}" in
  start) start "${@:2}" ;;
  stop) stop ;;
  restart) stop; sleep 1; start "${@:2}" ;;
  log) adb_ shell "tail -n ${2:-40} $DIR/engine.log" ;;
  stats) curl -s --max-time 5 -X POST "http://127.0.0.1:$PORT/" 2>/dev/null || true; python3 - <<'PY'
import json, socket
s = socket.create_connection(("127.0.0.1", 8799), timeout=10)
s.sendall((json.dumps({"id": 1, "op": "stats"}) + "\n").encode())
f = s.makefile("r", encoding="utf-8")
print(f.readline().strip())
PY
    ;;
  temps) adb_ shell "for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type); v=\$(cat \$z/temp); echo \"\$t \$v\"; done | grep -E '^(cpu-0-0-0|cpu-0-1-0|cpu-1-0-0|cpu-1-1-0|gpuss-0|quiet_therm|battery|shell_front|shell_back) '" ;;
  pid) adb_ shell "pidof wenyan-engine" | tr -d '\r' ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
