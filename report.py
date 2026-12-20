"""The shift safety report: one page that can be printed, made from the alerts by plain rules (no AI text)."""
import base64
from collections import defaultdict
from html import escape
from pathlib import Path

from rules import SEVERITY_NAME

STATIC = Path(__file__).parent / "static"

# What a supervisor can do about each kind of problem.
ADVICE = {
    "robot": "Check the fence and the gate of the robot zone. Nobody should be able to walk in while the robot runs.",
    "approach": "Mark the floor earlier, before the robot zone starts, so that people stop in time.",
    "forklift": "Separate the forklift lane from the walking lane, or use fixed crossing times.",
    "helmet": "Put a helmet rack at the entrance of this zone.",
    "vest": "Put a rack with safety vests at the entrance of this zone.",
    "camera": "Clean the lens or move what blocks it. Nobody is protected by this camera while it is blind.",
}
NAME = {"robot": "Person in running robot zone", "approach": "Person heading for robot zone", "forklift": "Too close to forklift",
        "helmet": "No helmet", "vest": "No safety vest", "camera": "Camera cannot see"}


def place(alert):
    """Where it happened. Zones of different cameras can have the same name, so the camera is always there."""
    return alert.camera if alert.kind == "camera" else f"{alert.zone[:1].upper()}{alert.zone[1:]}, {alert.camera}"


def seconds_of(alert, shift_end):
    return (shift_end if alert.end is None else alert.end) - alert.start


def unsafe_seconds(alerts, shift_end, key):
    """Add up the alert seconds per zone, kind or both. The biggest number comes first."""
    total = defaultdict(float)
    for a in alerts:
        total[key(a)] += seconds_of(a, shift_end)
    return dict(sorted(total.items(), key=lambda item: -item[1]))


def priorities(alerts, shift_end, most=3):
    """What to fix first: the highest severity first, then the longest time."""
    time = unsafe_seconds(alerts, shift_end, lambda a: (a.severity, a.kind, place(a)))
    ranked = sorted(time.items(), key=lambda item: (-item[0][0], -item[1]))
    return [{"kind": kind, "severity": severity, "what": NAME[kind], "where": where, "seconds": seconds, "advice": ADVICE[kind]}
            for (severity, kind, where), seconds in ranked[:most]]


def seconds_ahead(alerts, entry):
    """How long before this robot-zone alert the early warning for the same person came, or None."""
    earlier = [a.start for a in alerts if a.kind == "approach" and (a.who, a.camera) == (entry.who, entry.camera) and a.start < entry.start]
    return entry.start - max(earlier) if entry.kind == "robot" and earlier else None


def report_html(alerts, shift_end, clock, note, mark=lambda alert: "not checked"):
    """A printable page. It names places and problems, never people. Signs and letters are inside the file."""
    sign = lambda kind: (STATIC / "signs" / f"{kind}.svg").read_text()
    font = lambda name: base64.b64encode((STATIC / "fonts" / f"{name}.ttf").read_bytes()).decode()
    letters = "".join(f"@font-face{{font-family:{family};font-weight:{weight};src:url(data:font/ttf;base64,{font(name)})}}" for family, weight, name in
                      (("Barlow", 400, "Barlow-Regular"), ("Barlow", 600, "Barlow-SemiBold"), ("Sign", 600, "BarlowCondensed-SemiBold")))
    real = [a for a in alerts if mark(a) != "false alarm"]
    checked, wrong = sum(mark(a) != "not checked" for a in alerts), len(alerts) - len(real)
    zones = unsafe_seconds(real, shift_end, place)
    longest = max(zones.values(), default=1)
    fixes = "".join(f"<li>{sign(p['kind'])}<div><h3>{escape(p['what'])}</h3>{escape(p['where'])}<p>{escape(p['advice'])}</p></div><b>{p['seconds']:.1f} s</b>"
                    for p in priorities(real, shift_end))
    bars = "".join(f"<tr><td>{escape(zone)}<td class=bar><i style='width:{100 * s / longest:.1f}%'></i><td>{s:.1f} s" for zone, s in zones.items())
    rows = "".join(f"<tr><td>{clock(a.start)}<td class=what>{sign(a.kind)}{escape(NAME[a.kind])}<td>{escape(place(a))}<td>{SEVERITY_NAME[a.severity].capitalize()}"
                   f"<td>{seconds_of(a, shift_end):.1f} s<td>{escape(mark(a))}" for a in sorted(alerts, key=lambda a: a.start))
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Shift safety report</title>
<style>{letters}
@page{{size:A4;margin:13mm 15mm}}body{{font:15px/1.4 Barlow,sans-serif;max-width:700px;margin:32px auto;padding:0 20px;color:#14181b}}
h1,h2,h3,li>b{{font-family:Sign,sans-serif;font-weight:600;line-height:1.15;margin:0}}h1{{font-size:38px}}h2{{font-size:23px;margin:24px 0 8px}}h3{{font-size:21px}}p{{margin:4px 0 0}}
ol{{margin:0;padding:0;list-style:none}}li{{display:flex;gap:16px;align-items:center;padding:10px 0;border-top:1px solid #c5ccd1}}li>svg{{width:52px;height:52px;flex:none}}li>div{{flex:1}}li>b{{font-size:28px}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:5px 8px 5px 0;border-top:1px solid #c5ccd1}}th{{font-weight:600}}td:last-child{{white-space:nowrap}}
.bar{{width:50%}}.bar i{{display:block;height:14px;background:#14181b;print-color-adjust:exact;-webkit-print-color-adjust:exact}}.what svg{{width:22px;height:22px;margin-right:8px;vertical-align:-6px}}
footer{{margin-top:20px;font-size:13px;color:#4b555c}}button{{float:right;font:600 16px Barlow,sans-serif;min-height:44px;padding:0 20px;color:#fff;background:#14181b;border:0;border-radius:4px}}
@media print{{body{{margin:0;padding:0;max-width:none}}button{{display:none}}}}</style>
<button onclick="print()">Print</button><h1>Shift safety report</h1>
<p>{clock(0)} to {clock(shift_end)}. {len(alerts)} alerts, {checked} checked by a supervisor{f", {wrong} false and not counted" if wrong else ""}.</p>
<h2>Fix these first</h2><ol>{fixes or ("<li>Every alert is marked as a false alarm." if alerts else "<li>No problem was found.")}</ol>
<h2>Unsafe seconds per zone</h2><p>Alerts at the same time are added together.</p><table>{bars}</table>
<h2>All alerts</h2><table><tr><th>Time<th>Problem<th>Place<th>Severity<th>Length<th>Supervisor</tr>{rows}</table>
<footer>Made from simulated sample clips by fixed rules. People are not named or scored. {escape(note)}</footer></html>"""
