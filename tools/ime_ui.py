#!/usr/bin/env python3
"""用 uiautomator 的控件坐标点按，避免手量像素。

ANDROID_SERIAL 指定设备（不设就用 adb 的默认设备）。输入法窗口不在 uiautomator 的
控件树里，所以键盘按键用按键坐标表（KEYS，按 1200×2608 的屏幕量的）。

用法：
    python3 tools/ime_ui.py open wenyan        # 打开设置里的「温言」页
    python3 tools/ime_ui.py tap 连接引擎        # 按文字点按
    python3 tools/ime_ui.py text               # 列出屏幕上的所有文字
    python3 tools/ime_ui.py keys jin tian       # 依次点按键盘上的字母
    python3 tools/ime_ui.py key space          # 点一个特殊键（见 KEYS）
    python3 tools/ime_ui.py xy 600 2004        # 点一个物理像素坐标
    python3 tools/ime_ui.py shot 名字          # 截图存到 shots/名字.png
    python3 tools/ime_ui.py run                # 打开温言页、连接、补全、打印结果
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 中文 26 键的按键中心（物理像素）。四行字母的 y：2004 / 2172 / 2341 / 2507。
_ROWS = [
    (2004, "qwertyuiop", 87, 114.6),
    (2172, "asdfghjkl", 146, 113.5),
    (2341, "zxcvbnm", 260, 114.6),
]
KEYS = {}
for _y, _letters, _x0, _pitch in _ROWS:
    for _i, _ch in enumerate(_letters):
        KEYS[_ch] = (round(_x0 + _pitch * _i), _y)
KEYS.update({
    "shift": (111, 2341), "backspace": (1091, 2341),
    "sym": (83, 2507), "num": (235, 2507), "comma": (352, 2507), "space": (600, 2507),
    "period": (802, 2507), "globe": (921, 2507), "enter": (1080, 2507),
    "hide": (1112, 1847), "mic": (959, 1847),
})


def adb(*args, check=True):
    env = dict(os.environ)
    return subprocess.run(["adb", *args], capture_output=True, text=True, check=False, env=env)


def dump():
    adb("shell", "uiautomator", "dump", "/sdcard/ui.xml")
    out = adb("shell", "cat", "/sdcard/ui.xml").stdout
    nodes = []
    for m in re.finditer(r'<node [^>]*?text="([^"]*)"[^>]*?bounds="(\[[^"]*\])"', out):
        text, bounds = m.group(1), m.group(2)
        nums = [int(x) for x in re.findall(r"-?\d+", bounds)]
        if len(nums) == 4 and text:
            x1, y1, x2, y2 = nums
            nodes.append((text, (x1 + x2) // 2, (y1 + y2) // 2))
    return nodes


def find(text, exact=False):
    for t, x, y in dump():
        if (t == text) if exact else (text in t):
            return x, y
    return None


def tap_text(text):
    pos = find(text)
    if not pos:
        print(f"找不到「{text}」")
        return False
    adb("shell", "input", "tap", str(pos[0]), str(pos[1]))
    return True


def tap_xy(x, y, settle=0.12):
    adb("shell", "input", "tap", str(int(x)), str(int(y)))
    time.sleep(settle)


def tap_key(name):
    if name in KEYS:
        tap_xy(*KEYS[name])
        return True
    print(f"不认识的按键：{name}")
    return False


def screenshot(name):
    path = ROOT / "shots" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        subprocess.run(["adb", "exec-out", "screencap", "-p"], stdout=f, check=True)
    print(path)
    return path


def open_wenyan():
    adb("shell", "am", "start", "-n", "com.cyletix.cyime/com.kingzcheung.xime.MainActivity")
    time.sleep(3)
    for _ in range(4):
        if find("温言"):
            break
        adb("shell", "input", "swipe", "600", "1800", "600", "700", "250")
        time.sleep(0.8)
    return tap_text("温言")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    cmd = sys.argv[1]
    if cmd == "open":
        print("打开温言页:", open_wenyan())
    elif cmd == "tap":
        print("点按:", tap_text(sys.argv[2]))
    elif cmd == "text":
        for t, x, y in dump():
            print(f"{t!r} @({x},{y})")
    elif cmd == "key":
        for name in sys.argv[2:]:
            tap_key(name)
            time.sleep(0.25)
    elif cmd == "keys":
        # 参数里用空格分词；每个词内部的字母逐个点，词与词之间停一下。
        for word in " ".join(sys.argv[2:]).split():
            for ch in word:
                tap_key(ch)
                time.sleep(0.09)
            time.sleep(0.3)
    elif cmd == "xy":
        tap_xy(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "shot":
        screenshot(sys.argv[2])
    elif cmd == "run":
        if not open_wenyan():
            return 1
        time.sleep(2)
        if find("引擎状态：已连接"):
            print("已经连着")
        else:
            print("连接:", tap_text("连接引擎"))
            time.sleep(5)
        print("补全:", tap_text("补全"))
        for _ in range(40):
            time.sleep(1)
            texts = [t for t, _, _ in dump()]
            if any("输入" in t and "token" in t for t in texts):
                break
        print("\n结果：")
        for t, _, _ in dump():
            print(" ", t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
