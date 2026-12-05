#!/usr/bin/env python3
"""用 uiautomator 的控件坐标点按，避免手量像素。

用法：
    python3 tools/ime_ui.py open wenyan        # 打开设置里的「温言」页
    python3 tools/ime_ui.py tap 连接引擎        # 按文字点按
    python3 tools/ime_ui.py text               # 列出屏幕上的所有文字
    python3 tools/ime_ui.py run                # 打开温言页、连接、补全、打印结果
"""
import re
import subprocess
import sys
import time

ADB = "adb"
PKG = "com.cyletix.cyime/com.kingzcheung.xime.MainActivity"


def adb(*args, check=True):
    return subprocess.run([ADB, *args], capture_output=True, text=True, check=False)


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


def open_wenyan():
    adb("shell", "am", "start", "-n", PKG)
    time.sleep(3)
    for _ in range(4):
        if find("温言"):
            break
        adb("shell", "input", "swipe", "540", "1800", "540", "700", "250")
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
