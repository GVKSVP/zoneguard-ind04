"""Simulate several cameras that share one small computer (an "edge device")."""
from collections import deque

SAFETY_QUEUE = 4  # pictures that may wait; when it is full, the oldest one is thrown away


def simulate_queue(cameras, fps, ms_per_frame, seconds=60, queue_size=SAFETY_QUEUE):
    """Cameras send pictures; one worker handles them one by one. Returns what happened."""
    arrivals = sorted((f + c / cameras) / fps for c in range(cameras) for f in range(int(seconds * fps)))
    work = ms_per_frame / 1000
    waiting, delays, dropped, free_at = deque(), [], 0, 0.0

    def handle_until(now):
        nonlocal free_at
        while waiting and max(free_at, waiting[0]) <= now:
            arrived = waiting.popleft()
            free_at = max(free_at, arrived) + work
            delays.append(free_at - arrived)

    for now in arrivals:
        handle_until(now)
        if len(waiting) == queue_size:
            waiting.popleft()
            dropped += 1
        waiting.append(now)
    handle_until(float("inf"))

    delays.sort()
    return {
        "sent": len(arrivals),
        "handled": len(delays),
        "dropped_percent": 100 * dropped / len(arrivals),
        "delay_ms": 1000 * delays[len(delays) // 2],
        "busy_percent": min(100 * len(delays) * work / seconds, 100),
    }


def most_cameras(fps, ms_per_frame):
    """The most cameras that this speed can handle without falling behind."""
    return int(1000 / ms_per_frame / fps)


def data_per_day(cameras, video_mbps, alerts_per_camera, alert_bytes):
    """(gigabytes for full video, megabytes for alerts only) that leave the factory per day."""
    video_gb = cameras * video_mbps * 86400 / 8 / 1000
    alerts_mb = cameras * alerts_per_camera * alert_bytes / 1e6
    return video_gb, alerts_mb
