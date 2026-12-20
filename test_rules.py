"""Tests with exact positions and known answers. No AI model is needed. Run: pytest"""
import cv2
import numpy as np

from detector import letterbox, remove_doubles
from edge import data_per_day, most_cameras, simulate_queue
from monitor import CameraMonitor, camera_problem
from report import priorities, report_html, seconds_ahead
from rules import (MISSING, UNCLEAR, UNKNOWN_ZONE, WEARING, WHOLE_PICTURE, Alert, AlertLog, Detection, Person, Zone, check_scene,
                   heading_into, inside, judge_gear, scene_problems)
from tracker import STILL, Tracker, camera_move, overlap
from video import number_people, people_at, steady_answer

SIZE = (1000, 1000)
PERSON = (400, 200, 500, 600)      # 100 wide, 400 tall, feet at (450, 600)
HELMET_ON = (420, 195, 480, 245)
VEST_ON = (405, 270, 495, 420)
FLOOR = [(0.3, 0.5), (0.6, 0.5), (0.6, 0.7), (0.3, 0.7)]   # contains the feet
AWAY = [(0.7, 0.7), (0.9, 0.7), (0.9, 0.9), (0.7, 0.9)]


def d(label, box, score=0.9):
    return Detection(label, score, box)


def scene(*extra, zone=None, running=True, person=PERSON):
    zones = [zone] if zone else []
    return check_scene([d("person", person), *extra], zones, SIZE, running)[0]


def kinds(person):
    return [k for k, _ in person.problems]


# --- gear belongs to the right person ---
def test_worn_gear_counts():
    p = scene(d("helmet", HELMET_ON), d("vest", VEST_ON))
    assert (p.helmet, p.vest) == (WEARING, WEARING)


def test_helmet_in_hand_does_not_count():
    assert scene(d("helmet", (470, 390, 520, 430))).helmet == UNCLEAR


def test_helmet_in_hand_with_bare_head_is_missing():
    p = scene(d("helmet", (440, 390, 490, 430)), d("no_helmet", HELMET_ON))
    assert p.helmet == MISSING


def test_helmet_on_table_does_not_count():
    assert scene(d("helmet", (700, 210, 760, 260))).helmet == UNCLEAR


def test_vest_on_the_floor_does_not_count():
    assert scene(d("vest", (410, 560, 490, 610))).vest == UNCLEAR


def test_each_helmet_goes_to_its_own_wearer():
    other = (480, 200, 580, 600)
    people = judge_gear([d("person", PERSON), d("person", other), d("helmet", HELMET_ON),
                         d("no_helmet", (500, 195, 560, 245))])
    assert [p.helmet for p in people] == [WEARING, MISSING]


# --- "can't tell" ---
def test_hidden_head_is_cant_tell_and_not_a_violation():
    p = scene(zone=Zone("Walkway", FLOOR, ("helmet",)))
    assert p.helmet == UNCLEAR and p.problems == [] and p.unclear == ["helmet"]


def test_tiny_person_is_cant_tell():
    p = scene(d("no_helmet", (450, 200, 458, 206)), person=(448, 200, 460, 235))
    assert p.helmet == UNCLEAR


def test_two_equal_answers_are_cant_tell():
    p = scene(d("helmet", HELMET_ON, 0.60), d("no_helmet", HELMET_ON, 0.55))
    assert p.helmet == UNCLEAR


# --- zones ---
def test_point_in_polygon():
    assert inside((0.45, 0.6), FLOOR) and not inside((0.1, 0.6), FLOOR)


def test_zone_uses_feet_not_middle_of_body():
    around_body = [(0.3, 0.3), (0.6, 0.3), (0.6, 0.5), (0.3, 0.5)]
    assert scene(zone=Zone("A", around_body)).zone is None
    assert scene(zone=Zone("A", FLOOR)).zone == "A"


def test_feet_cut_off_by_picture_is_cant_tell():
    p = scene(zone=Zone("Robot", FLOOR, robot=True), person=(400, 600, 500, 1000))
    assert p.zone == UNKNOWN_ZONE and p.problems == [] and p.unclear


def test_feet_behind_another_person_is_cant_tell():
    people = check_scene([d("person", PERSON), d("person", (380, 400, 520, 800))],
                         [Zone("A", FLOOR)], SIZE, True)
    assert people[0].zone == UNKNOWN_ZONE


# --- rules per zone ---
def test_each_zone_has_its_own_rules():
    bare = d("no_helmet", HELMET_ON), d("no_vest", VEST_ON)
    assert kinds(scene(*bare, zone=Zone("Walkway", FLOOR, ("helmet",)))) == ["helmet"]
    assert kinds(scene(*bare, zone=Zone("Assembly", FLOOR, ("helmet", "vest")))) == ["helmet", "vest"]
    assert kinds(scene(*bare, zone=Zone("Assembly", AWAY, ("helmet", "vest")))) == []


def test_robot_zone_running_and_stopped():
    zone = Zone("Robot cell", FLOOR, ("helmet",), robot=True)
    assert kinds(scene(d("helmet", HELMET_ON), zone=zone)) == ["robot"]
    assert kinds(scene(d("helmet", HELMET_ON), zone=zone, running=False)) == []
    assert kinds(scene(d("no_helmet", HELMET_ON), zone=zone, running=False)) == ["helmet"]


def test_robot_zone_wins_when_zones_overlap():
    zones = [Zone("Walkway", FLOOR), Zone("Robot", FLOOR, robot=True)]
    assert check_scene([d("person", PERSON)], zones, SIZE, True)[0].zone == "Robot"


def test_forklift_distance():
    assert kinds(scene(d("forklift", (600, 250, 900, 620)))) == ["forklift"]
    assert kinds(scene(d("forklift", (750, 250, 950, 620)))) == []
    driver = d("forklift", (300, 150, 700, 800))
    assert kinds(scene(driver)) == []


# --- early warning before the robot zone ---
def test_warns_before_a_person_walks_into_the_robot_zone():
    robot = [Zone("Robot cell", FLOOR, robot=True)]                         # starts at x = 0.3
    walk = lambda speed: [(t / 8, 0.15 + speed * t / 8, 0.6) for t in range(9)]
    assert heading_into(walk(0.05), robot) == "Robot cell"                  # reaches it in 2 s
    assert heading_into(walk(0.02), robot) is None                          # too slow to reach it soon
    assert heading_into(walk(-0.05), robot) is None                         # walks away
    assert heading_into(walk(0.05), [Zone("Walkway", FLOOR)]) is None       # not a robot zone
    assert heading_into(walk(0.05)[:2], robot) is None                      # seen too briefly


def test_early_warning_comes_before_the_critical_alert_and_only_while_running():
    for running, expected in ((True, ["approach", "robot"]), (False, [])):
        monitor = CameraMonitor("Camera 3", [Zone("Robot cell", FLOOR, robot=True)], 8)
        for n in range(40):
            x = 50 + 8 * n                                                  # walks to the right
            monitor.step(n / 8, [d("person", (x, 200, x + 100, 600))], SIZE, running)
        assert [a.kind for a in monitor.log.alerts] == expected


# --- alerts ---
def run(frames, need=3, window=5):
    log = AlertLog("Camera 1", need, window)
    for t, bad in enumerate(frames):
        log.update(t, [("Person 1", "helmet", "no helmet", "Walkway")] if bad else [])
    return log.alerts


def test_one_wrong_frame_gives_no_alert():
    assert run([0, 0, 1, 0, 0, 0, 1, 0, 0]) == []


def test_flicker_gives_one_alert_not_many():
    alerts = run([1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1])
    assert len(alerts) == 1 and alerts[0].start == 3 and alerts[0].end is None


def test_alert_ends_and_a_new_event_gives_a_new_alert():
    alerts = run([1, 1, 1] + [0] * 5 + [1, 1, 1])
    assert [(a.start, a.end) for a in alerts] == [(2, 7), (10, None)]


def test_robot_alert_is_the_most_serious():
    zone = Zone("Robot cell", FLOOR, robot=True)
    log = AlertLog("Camera 3", need=1, window=1)
    log.update(0, scene_problems([scene(zone=zone)]))
    log.update(0, [("Person 2", "helmet", "no helmet", "Walkway")])
    assert max(log.alerts, key=lambda a: a.severity).kind == "robot"


# --- following people ---
def test_overlap():
    assert overlap((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert overlap((0, 0, 10, 10), (20, 20, 30, 30)) == 0


def follow(*pictures, moves=None):
    """The numbers of the people in each picture. A person is given by the left edge of the box."""
    tracker, move = Tracker(8), iter(moves or [STILL] * len(pictures))
    return [tracker.update([d("person", (x, 0, x + 100, 300)) for x in xs], next(move))[1] for xs in pictures]


def test_numbers_stay_when_people_move_and_vanish():
    assert follow([0], [], [20], [20, 600]) == [[1], [], [1], [1, 2]]


def test_hidden_person_who_walks_on_keeps_the_number():
    assert follow([0], [10], [20], *[[]] * 8, [180])[-1] == [1]      # 1 second hidden, 160 pixels further
    assert follow([0], [10], [20], [180])[-1] == [2]                  # nobody is that fast


def test_number_is_free_again_after_a_while_only_if_the_find_was_very_short():
    assert follow([0], *[[]] * 21, [600])[-1] == [1]
    assert follow([0], [0], [0], *[[]] * 21, [600])[-1] == [2]


def test_moving_camera_does_not_change_numbers():
    jump = (1, 250, 0)
    assert follow([0, 150], [250, 400], moves=[STILL, jump]) == [[1, 2], [1, 2]]
    assert follow([0, 150], [250, 400])[-1] != [1, 2]


def test_lost_person_is_carried_by_the_helmet_for_a_short_time():
    tracker = Tracker(8)
    tracker.update([d("person", PERSON), d("helmet", HELMET_ON)])
    only_helmet = [d("helmet", (430, 195, 490, 245))]
    found, numbers = tracker.update(only_helmet)
    assert numbers == [1] and found[-1].box == (410, 200, 510, 600)
    for _ in range(21):
        found, numbers = tracker.update(only_helmet)
    assert numbers == []                                              # a helmet on a table is not a person


def test_camera_movement_is_measured():
    big = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (600, 1000, 3), np.uint8), (0, 0), 4)
    big = cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX)
    zoom, right, down = camera_move(big[50:530, 50:898], big[60:540, 80:928])
    assert abs(zoom - 1) < 0.01 and abs(right + 30) < 2 and abs(down + 10) < 2
    assert type(right) is float                                       # boxes must stay plain numbers
    assert camera_move(np.zeros((480, 848, 3), np.uint8), np.zeros((480, 848, 3), np.uint8)) == STILL


# --- looking back over an uploaded video ---
def test_video_counts_each_person_once_and_leaves_out_short_and_small_finds():
    def at(n):
        people = [Person(PERSON, id=4, helmet=MISSING if n % 5 else WEARING)]
        people += [Person((0, 0, 10, 20), id=5)] + [Person((700, 200, 800, 600), id=9, helmet=WEARING)] * (n > 4)
        return people + [Person((600, 200, 700, 600), id=7)] * (n == 2)
    checks = [(n / 6, at(n), []) for n in range(12)]
    alerts = [Alert("helmet", "no helmet", who, "Whole picture", "Your video", 0.5) for who in ("Person 4", "Person 7")]
    paths, alerts = number_people(checks, alerts, 6)
    assert [n for n in paths if isinstance(n, int)] == [1, 2]
    assert [a.who for a in alerts] == ["Person 1"]
    assert (steady_answer(1, "helmet", paths[1], alerts), steady_answer(2, "helmet", paths[2], alerts)) == (MISSING, WEARING)
    assert steady_answer(1, "helmet", paths[1], []) == UNCLEAR                       # seen without it, but never long enough for an alert
    assert [(p.id, kinds(p)) for p in people_at(1.9, paths, alerts, 1 / 6)] == [(1, ["helmet"]), (0, []), (2, [])]


def test_box_slides_between_two_checks():
    paths = {1: [(0, Person((0, 0, 10, 100))), (0.5, Person((20, 0, 30, 100)))]}
    assert people_at(0.25, paths, [], 1 / 6)[0].box == (10, 0, 20, 100)


def test_hidden_feet_do_not_matter_when_one_zone_covers_everything():
    p = scene(d("no_vest", (405, 670, 495, 820)), zone=Zone("All", WHOLE_PICTURE, ("vest",)), person=(400, 600, 500, 1000))
    assert kinds(p) == ["vest"] and p.unclear == []


# --- cleaning the model output ---
def test_double_box_on_one_person_is_removed_but_neighbours_stay():
    found = [d("person", (400, 200, 500, 600), 0.6), d("person", (401, 201, 500, 600), 0.9),
             d("person", (450, 200, 550, 600), 0.8), d("helmet", (400, 200, 500, 600), 0.5)]
    kept = remove_doubles(found)
    assert sorted((k.label, k.score) for k in kept) == [("helmet", 0.5), ("person", 0.8), ("person", 0.9)]


def test_letterbox_keeps_the_shape_of_the_picture():
    canvas, scale, left, top = letterbox(np.zeros((500, 1000, 3), np.uint8), 640)
    assert canvas.shape == (640, 640, 3) and (scale, left, top) == (0.64, 0, 160)


# --- camera health and the edge simulation ---
def test_covered_camera_raises_its_own_alert_and_judges_nobody():
    monitor = CameraMonitor("Camera 4", [], 8)
    black = np.zeros((640, 960, 3), np.uint8)
    for t in range(8):
        people, _ = monitor.step(t, [d("person", PERSON)], SIZE, True, camera_problem(black))
        assert people == []
    assert [a.kind for a in monitor.log.alerts] == ["camera"]


def test_queue_drops_pictures_only_when_overloaded():
    assert simulate_queue(2, 5, 50)["dropped_percent"] == 0          # 10 pictures/s, can do 20
    assert 45 < simulate_queue(8, 5, 50)["dropped_percent"] < 52     # 40 pictures/s, can do 20
    assert most_cameras(5, 50) == 4


def test_data_per_day():
    assert data_per_day(1, 2, 100, 250) == (21.6, 0.025)


# --- shift report ---
def test_report_puts_the_most_serious_problem_first_and_names_no_person():
    robot = Alert("robot", "in zone", "Person 7", "Robot cell", "Camera 3", 8.0, 10.0)
    early = Alert("approach", "heading", "Person 7", "Walkway", "Camera 3", 6.5, 8.0)
    vest = Alert("vest", "no vest", "Person 2", "Assembly", "Camera 2", 2.0)  # not ended
    alerts = [vest, early, robot]
    assert [p["seconds"] for p in priorities(alerts, 14)] == [2.0, 1.5, 12.0]
    assert seconds_ahead(alerts, robot) == 1.5 and seconds_ahead(alerts, vest) is None
    page = report_html(alerts, 14, str, "note")
    assert "Robot cell" in page and "Person 7" not in page


def test_false_alarms_are_not_counted_but_stay_in_the_list():
    robot = Alert("robot", "in zone", "Person 7", "Robot cell", "Camera 3", 8.0, 10.0)
    blind = Alert("camera", "dark", "Camera", "whole camera", "Camera 4", 9.0)   # not ended
    page = report_html([robot, blind], 14, str, "note", lambda a: "false alarm" if a is robot else "correct")
    fixes, alerts = page.split("All alerts")
    assert "Robot cell" not in fixes and "5.0 s" in fixes and "Clean the lens" in fixes
    assert "Robot cell, Camera 3" in alerts and "false alarm" in alerts
    assert "src=" not in page.replace("src=\"data:", "")  # the file needs nothing from outside
