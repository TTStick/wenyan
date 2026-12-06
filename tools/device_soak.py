#!/usr/bin/env python3
"""连续请求压测：看引擎在持续负载下的延迟漂移和温度。

用法：
    python3 tools/device_soak.py --seconds 120 --every 1.5
    python3 tools/device_soak.py --seconds 60 --task rewrite_last --text "不行"
"""
import argparse
import os
import json
import socket
import subprocess
import sys
import time


def adb_args(serial):
    return ["adb"] + (["-s", serial] if serial else [])


def adb_temps(serial):
    out = subprocess.run(adb_args(serial) + ["shell",
                          "for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type); v=$(cat $z/temp); "
                          "echo \"$t $v\"; done | grep -E '^(cpu-0-0-0|cpu-1-0-0|gpuss-0|quiet_therm|shell_front|battery)'"],
                         capture_output=True, text=True).stdout
    vals = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                vals[parts[0]] = int(parts[1]) / 1000.0
            except ValueError:
                pass
    fr = subprocess.run(adb_args(serial) + ["shell",
                         "for c in 6 7; do echo -n \"$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq) \"; done"],
                        capture_output=True, text=True).stdout.split()
    freqs = [int(x) // 1000 for x in fr if x.isdigit()]
    return vals, freqs


def request(port, req, timeout=120):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.sendall((json.dumps(req, ensure_ascii=False) + "\n").encode())
    f = s.makefile("r", encoding="utf-8")
    while True:
        line = f.readline()
        if not line:
            raise RuntimeError("引擎断开了")
        ev = json.loads(line)
        if ev.get("type") in ("done", "error"):
            s.close()
            return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL", ""))
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--every", type=float, default=1.5, help="两条请求之间歇多久")
    ap.add_argument("--task", default="predict")
    ap.add_argument("--style", default="wenrou")
    ap.add_argument("--text", default="今天下班以后")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=24)
    args = ap.parse_args()

    rows = []
    t_end = time.time() + args.seconds
    i = 0
    while time.time() < t_end:
        i += 1
        t0 = time.time()
        ev = request(args.port, {"id": i, "op": "run", "task": args.task, "style": args.style,
                                 "text": args.text, "n": args.n, "max_tokens": args.max_tokens})
        wall = (time.time() - t0) * 1000
        usage = ev.get("usage") or {}
        temps, freqs = adb_temps(args.serial)
        rows.append((i, wall, usage.get("decode_ms", 0), usage.get("generated_tokens", 0), temps, freqs))
        print(f"#{i:3d} 往返 {wall:6.0f} ms  解码 {usage.get('decode_ms', 0):6.0f} ms  "
              f"{usage.get('generated_tokens', 0):3d} token  "
              f"cpu0 {temps.get('cpu-0-0-0', 0):.1f}° cpu1 {temps.get('cpu-1-0-0', 0):.1f}° "
              f"gpu {temps.get('gpuss-0', 0):.1f}° 大核 {freqs} MHz", flush=True)
        time.sleep(args.every)
    if not rows:
        return 0
    first = rows[:5]
    last = rows[-5:]
    avg = lambda xs: sum(xs) / len(xs)
    print(f"\n前 5 条平均往返 {avg([r[1] for r in first]):.0f} ms，"
          f"后 5 条平均往返 {avg([r[1] for r in last]):.0f} ms")
    print(f"最高温度：cpu {max(r[4].get('cpu-0-0-0', 0) for r in rows):.1f}°，"
          f"gpu {max(r[4].get('gpuss-0', 0) for r in rows):.1f}°，"
          f"后盖 {max(r[4].get('shell_front', 0) for r in rows):.1f}°")
    return 0


if __name__ == "__main__":
    sys.exit(main())
