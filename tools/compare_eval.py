#!/usr/bin/env python3
"""把两份评测结果并排打印，顺便统计延迟。"""
import json
import sys
from pathlib import Path


def load(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def items_of(rec):
    res = rec.get("result") or {}
    if res.get("type") == "error":
        return [f"错误：{res.get('message')}"]
    out = []
    for it in res.get("items") or []:
        text = it.get("text", "")
        marks = []
        if it.get("unsafe"):
            marks.append("记号丢失")
        if it.get("banned"):
            marks.append("禁词")
        if it.get("unchanged"):
            marks.append("照抄")
        out.append(text + (f"  [{','.join(marks)}]" if marks else ""))
    return out


def stats(rows):
    lat = [(r["result"].get("usage") or {}).get("total_ms", 0) for r in rows.values()]
    lat = [x for x in lat if x]
    if not lat:
        return "无数据"
    lat.sort()
    return f"中位 {lat[len(lat)//2]:.0f} ms，最长 {lat[-1]:.0f} ms"


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    a, b = load(a_path), load(b_path)
    for cid in sorted(a):
        ra, rb = a[cid], b.get(cid)
        head = f"#{cid} {ra.get('task')}/{ra.get('style')}" + (f" · {ra.get('action')}" if ra.get("action") else "")
        print(f"\n{head}")
        print(f"  原文：{ra.get('text')}")
        for text in items_of(ra):
            print(f"  A·0.8B  {text}")
        if rb:
            for text in items_of(rb):
                print(f"  B·2B    {text}")
    print(f"\n延迟：0.8B {stats(a)}；2B {stats(b)}")


if __name__ == "__main__":
    main()
