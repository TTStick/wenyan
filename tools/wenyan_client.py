#!/usr/bin/env python3
"""温言引擎的小客户端。

起一个 stdio 模式的引擎进程，发请求、收事件。日常用 --demo 做冒烟测试，
用 --cases 跑一份 JSONL 评测集。

用法：
    python3 tools/wenyan_client.py --model models/Qwen3.5-0.8B-Q4_K_M.gguf --demo
    python3 tools/wenyan_client.py --model models/Qwen3.5-0.8B-Q4_K_M.gguf --cases tools/cases.jsonl --out out.jsonl

驱动手机上的引擎（先 adb forward tcp:8799 tcp:8799）：
    python3 tools/wenyan_client.py --model x --tcp 8799 --demo
    python3 tools/wenyan_client.py --model x --tcp 8799 --cases engine/eval/cases.jsonl --out out.jsonl
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEMO = [
    {"id": 1, "task": "complete", "style": "wenrou", "text": "今天有点累"},
    {"id": 2, "task": "predict", "style": "wenrou", "text": "我今天下班想"},
    {"id": 3, "task": "predict", "style": "zhichang", "text": "这个方案我再"},
    {"id": 4, "task": "rewrite_last", "style": "wenrou", "text": "不行"},
    {"id": 5, "task": "rewrite_last", "style": "zhichang", "text": "不行"},
    {"id": 6, "task": "action", "style": "wenrou", "text": "你怎么又这样", "action": "更坚定一点，但不要指责对方"},
    {"id": 7, "task": "rewrite_paragraph", "style": "zhichang", "strength": "medium",
     "text": "这个方案我觉得不太好，很多地方都有问题，你重新弄一下"},
    {"id": 8, "task": "rewrite_last", "style": "wenrou", "text": "我们18:30在老地方见吧"},
    {"id": 9, "task": "rewrite_last", "style": "jianding", "text": "对不起对不起真的不好意思打扰你了，就是想问一下那个东西好了没"},
    {"id": 10, "task": "complete", "style": "wenrou", "text": "谢谢你陪我聊这么久"},
]


class Engine:
    """按行读写的传输层：可以是本机 stdio，也可以是已经 adb forward 到本机的 TCP 端口。"""

    def __init__(self, binary, model, styles=None, extra_args=(), stderr=None, tcp=None):
        styles = styles or str(ROOT / "engine" / "styles")
        self.proc = None
        self.sock = None
        if tcp:
            import socket
            self.sock = socket.create_connection(("127.0.0.1", tcp), timeout=600)
            self.sock.settimeout(600)
            self.out = self.sock.makefile("w", encoding="utf-8", newline="\n")
            self.inp = self.sock.makefile("r", encoding="utf-8")
            return
        args = [str(binary), "--model", str(model), "--styles", str(styles), "--stdio"] + list(extra_args)
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True,
                                     encoding="utf-8", bufsize=1)
        self.out = self.proc.stdin
        self.inp = self.proc.stdout

    def send(self, req):
        self.out.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.out.flush()

    def read_event(self, timeout=None):
        # readline 不带超时；超时靠外层计时，生成卡死时由调用方 kill。
        line = self.inp.readline()
        if not line:
            raise RuntimeError("引擎关闭了输出")
        return json.loads(line)

    def wait_ready(self, timeout=120.0):
        deadline = time.time() + timeout
        self.send({"id": 0, "op": "ping"})
        while time.time() < deadline:
            ev = self.read_event()
            if ev.get("type") == "pong":
                return True
        return False

    def request(self, req, on_delta=None, timeout=300.0):
        """发一条请求，一直读到 done / error（或其他终止事件）为止。"""
        self.send(req)
        deadline = time.time() + timeout
        final_types = {"done", "error", "pong", "stats", "prompt", "style_loaded", "style_dropped"}
        deltas = []
        while True:
            if time.time() > deadline:
                return {"type": "error", "message": "客户端等待超时"}
            ev = self.read_event()
            if ev.get("type") == "delta":
                deltas.append(ev.get("text", ""))
                if on_delta:
                    on_delta(ev.get("text", ""))
                continue
            if ev.get("type") in final_types:
                ev["_stream_text"] = "".join(deltas)
                return ev

    def close(self):
        if self.sock is not None:
            try:
                self.out.close()
                self.inp.close()
                self.sock.close()
            except OSError:
                pass
            return
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def fmt_items(ev):
    flags = []
    for it in ev.get("items") or []:
        marks = []
        if it.get("unsafe"):
            marks.append("记号丢失")
        if it.get("banned"):
            marks.append("含禁词")
        if it.get("unchanged"):
            marks.append("与原句相同")
        flags.append((it.get("text", ""), marks))
    return flags


def run_demo(engine):
    total = 0.0
    for req in DEMO:
        t0 = time.time()
        ev = engine.request(dict(req, op="run"))
        wall = (time.time() - t0) * 1000
        total += wall
        if ev.get("type") == "error":
            print(f"#{req['id']} {req['task']}/{req['style']} 错误：{ev.get('message')}")
            continue
        usage = ev.get("usage", {})
        print(f"#{req['id']} {req['task']}/{req['style']}  原文：{req.get('text', '')}")
        for text, marks in fmt_items(ev):
            suffix = f"   ← {'、'.join(marks)}" if marks else ""
            print(f"      · {text}{suffix}")
        print(f"      输入 {usage.get('prompt_tokens')} token {usage.get('prefill_ms', 0):.0f} ms，"
              f"{usage.get('samples')} 个样本共 {usage.get('generated_tokens')} token {usage.get('decode_ms', 0):.0f} ms，"
              f"引擎 {usage.get('total_ms', 0):.0f} ms，往返 {wall:.0f} ms")
    print(f"\n合计 {total:.0f} ms，平均 {total / len(DEMO):.0f} ms/条")


def run_cases(engine, cases, out_path):
    with open(out_path, "w", encoding="utf-8") as out:
        for case in cases:
            req = dict(case)
            req.setdefault("id", 1)
            req["op"] = "run"
            t0 = time.time()
            ev = engine.request(req)
            record = dict(case)
            record["result"] = ev
            record["wall_ms"] = (time.time() - t0) * 1000
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(".", end="", flush=True)
    print(f"\n结果写到 {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="GGUF 模型；--tcp 模式下模型由手机上的引擎自己加载，这里随便填")
    ap.add_argument("--tcp", type=int, default=None,
                    help="不启动本机引擎，改为连接这个本机端口（配合 adb forward tcp:端口 tcp:端口）")
    ap.add_argument("--binary", default=str(ROOT / "engine" / "build-macos" / "wenyan-engine"))
    ap.add_argument("--styles", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--cases", help="JSONL 评测集，每行一个 run 请求的字段")
    ap.add_argument("--out", help="--cases 的结果输出路径")
    ap.add_argument("--prompt", nargs=3, metavar=("TASK", "STYLE", "TEXT"), help="只看提示词，不生成")
    args = ap.parse_args()

    if args.tcp:
        engine = Engine(args.binary, args.model, args.styles, tcp=args.tcp)
    else:
        if not args.model:
            ap.error("--model 是必需的（除非用 --tcp 连接手机上的引擎）")
        extra = ["--threads", str(args.threads), "--ctx", str(args.ctx)]
        if args.trace:
            extra.append("--trace")
        kwargs = {}
        if not args.trace:
            kwargs["stderr"] = subprocess.DEVNULL
        engine = Engine(args.binary, args.model, args.styles, extra, **kwargs)
    try:
        if not engine.wait_ready():
            print("引擎没有在限定时间内就绪", file=sys.stderr)
            return 1
        if args.prompt:
            task, style, text = args.prompt
            ev = engine.request({"id": 1, "op": "prompt", "task": task, "style": style, "text": text})
            if "error" in ev:
                print("错误：", ev["error"])
                return 1
            print("====== 任务说明 ======")
            print(ev.get("instruction", ""))
            print("\n====== 前缀的末尾（前 600 字省略）======")
            prefix = ev.get("prefix", "")
            print(prefix[-600:] if len(prefix) > 600 else prefix)
            print("\n====== 输入之后的尾部 ======")
            print(repr(ev.get("tail", "")))
            return 0
        if args.demo:
            run_demo(engine)
            return 0
        if args.cases:
            cases = [json.loads(line) for line in Path(args.cases).read_text(encoding="utf-8").splitlines() if line.strip()]
            run_cases(engine, cases, args.out or "eval-out.jsonl")
            return 0
        ap.print_help()
        return 1
    finally:
        engine.close()


if __name__ == "__main__":
    sys.exit(main())
