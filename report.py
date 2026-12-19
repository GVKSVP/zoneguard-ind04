"""The shift safety report: one page that can be printed, made from the alerts by plain rules (no AI text)."""
from collections import defaultdict
from html import escape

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


def unsafe_seconds(alerts, shift_end, key):
    """Add up the alert seconds per zone, kind or both. The biggest number comes first."""
    total = defaultdict(float)
    for a in alerts:
        total[key(a)] += (shift_end if a.end is None else a.end) - a.start
    return dict(sorted(total.items(), key=lambda item: -item[1]))


def priorities(alerts, shift_end, most=3):
    """What to fix first: the highest severity first, then the longest time."""
    time = unsafe_seconds(alerts, shift_end, lambda a: (a.severity, a.kind, a.zone, a.camera))
    ranked = sorted(time.items(), key=lambda item: (-item[0][0], -item[1]))
    return [{"what": NAME[kind], "where": f"{zone}, {camera}", "seconds": seconds, "advice": ADVICE[kind]}
            for (_, kind, zone, camera), seconds in ranked[:most]]


def seconds_ahead(alerts, entry):
    """How long before this robot-zone alert the early warning for the same person came, or None."""
    earlier = [a.start for a in alerts if a.kind == "approach" and (a.who, a.camera) == (entry.who, entry.camera) and a.start < entry.start]
    return entry.start - max(earlier) if entry.kind == "robot" and earlier else None


def report_html(alerts, shift_end, clock, note):
    """A printable page. It names places and problems, never people."""
    zones = unsafe_seconds(alerts, shift_end, lambda a: f"{a.zone}, {a.camera}")
    longest = max(zones.values(), default=1)
    fixes = "".join(f"<li><b>{escape(p['what'])}</b> · {escape(p['where'])} · {p['seconds']:.0f} s<br>{escape(p['advice'])}</li>"
                    for p in priorities(alerts, shift_end))
    bars = "".join(f"<tr><td>{escape(zone)}<td class=bar><i style='width:{100 * s / longest:.0f}%'></i><td>{s:.0f} s" for zone, s in zones.items())
    rows = "".join(f"<tr><td>{clock(a.start)}<td>{escape(NAME[a.kind])}<td>{escape(a.zone)}<td>{escape(a.camera)}"
                   f"<td>{(shift_end if a.end is None else a.end) - a.start:.0f} s" for a in sorted(alerts, key=lambda a: a.start))
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Shift safety report</title>
<style>body{{font:16px/1.5 "Segoe UI",sans-serif;max-width:820px;margin:32px auto;padding:0 20px;color:#18232c}}h1{{margin:0}}h2{{margin:28px 0 8px;font-size:20px}}
li{{margin-bottom:12px}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:7px 8px;border-bottom:1px solid #d5dde3}}
.bar{{width:45%}}.bar i{{display:block;height:14px;background:#1d7a86;border-radius:3px;print-color-adjust:exact;-webkit-print-color-adjust:exact}}small{{color:#52626e}}</style>
<h1>Shift safety report</h1><p>{clock(0)} to {clock(shift_end)} · {len(alerts)} alerts · {sum(zones.values()):.0f} unsafe seconds in total</p>
<h2>Fix these first</h2><ol>{fixes or "<li>No problem was found.</li>"}</ol>
<h2>Unsafe seconds per zone</h2><table>{bars}</table>
<h2>All alerts</h2><table><tr><th>Time<th>Problem<th>Zone<th>Camera<th>Length</tr>{rows}</table>
<p><small>Made from simulated sample clips by fixed rules. People are not named or scored. {escape(note)}</small></p></html>"""
