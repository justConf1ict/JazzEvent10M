"""Inspectable MIDI semantics. These tables describe existing events and never change them."""

from __future__ import annotations

import csv
from bisect import bisect_right
from pathlib import Path

ACTIONS = {
    "CHORD": "和弦标记",
    "TEMPO": "速度 BPM",
    "EXPR": "表情 CC11",
    "PEDAL": "延音 CC64",
    "bass": "低音",
    "shell": "内声",
    "upper": "上内声",
    "color": "色彩音",
    "line": "旋律",
    "WAIT": "前进",
    "EOS": "结束",
}
COLUMNS = (
    "索引",
    "小节",
    "拍",
    "秒",
    "位置 tick",
    "动作",
    "含义",
    "段落",
    "交错",
    "当前和弦",
    "输出数值",
    "键号",
    "音名",
    "力度",
    "微时差 tick",
    "请求时值 拍",
    "实际松键 tick",
    "键长 秒",
    "前进类型",
)


def rows(score, form=None):
    starts = [s["beat"] for s in form] if form else []
    chord = ""
    for i, e in enumerate(score["events"]):
        if e["i"] != i:
            raise ValueError("Sequence indices must be contiguous")
        beat = e["beat"]
        idx = bisect_right(starts, beat + 1e-8) - 1
        section = form[idx] if idx >= 0 and e["kind"] != "EOS" else {}
        if e["kind"] == "CHORD":
            chord = e["label"]
        d = score["meter"]
        bar, pos = divmod(round(beat, 7), d)
        yield (
            i,
            int(bar) + 1,
            round(pos + 1, 6),
            round(e["time"], 6),
            e["tick"],
            e["action"],
            ACTIONS[e["action"]],
            section.get("label", ""),
            section.get("ratio", ""),
            chord,
            e.get("value", ""),
            e.get("pitch", ""),
            e["label"] if e["kind"] == "NOTE" else "",
            e.get("velocity", ""),
            e.get("offset", ""),
            round(e["duration"], 6) if "duration" in e else "",
            e.get("end", ""),
            round(e["off"] - e["time"], 6) if "off" in e else "",
            e.get("target", ""),
        )


def write_csv(path: Path, score, form=None):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows(score, form))


ROWS = [
    ("0:11", "事件类型", "CHORD TEMPO EXPR PEDAL bass shell upper color line WAIT EOS"),
    ("11:20", "前进方式", "beat swing triplet1 triplet2 sixteen1 sixteen3 skip space free"),
    ("20", "相对速度", "基准 BPM × (1 + y[20] / 100)"),
    ("21", "表情", "CC11"),
    ("22", "延音踏板", "CC64"),
    ("23:25", "摇摆和自由时值", "swing, free"),
    ("25:30", "力度", "bass shell upper color line"),
    ("30:35", "时值", "同上"),
    ("35:40", "微时差", "同上"),
    ("40:184", "和弦分数", "12 个相对根音 × 12 类和弦"),
    ("184:624", "键位分数", "五声部 × 88 键，从 MIDI 21 开始"),
]
