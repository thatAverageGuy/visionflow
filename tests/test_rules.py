from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from pydantic import ValidationError

from visionflow.cache import Box
from visionflow.config import Config, Gate, Polygon
from visionflow.core import Event, Observation
from visionflow.engine import Engine, Step
from visionflow.rules import PATH_POINTS, Rule, RuleEngine, Schedule, check_rules

IN, OUT, EDGE = (50, 50), (150, 50), (100, 50)
NOON = datetime(2026, 12, 21, 12, tzinfo=ZoneInfo("UTC")).timestamp()  # a Monday


def config(**changes):
    return Config(**{"camera": "cam", "method": "bytetrack", "fps": 10,
                     "zones": [Polygon(name="yard", vertices=((0, 0), (100, 0), (100, 100), (0, 100)))],
                     "gates": [Gate(name="exit", start=(0, 50), end=(100, 50))]} | changes)


def rule(kind="restricted_area", number=1, **fields):
    place = {"gate": "exit"} if kind == "wrong_way" else {"zone": "yard"}
    return Rule(**{"id": f"{number:032x}", "name": kind, "kind": kind} | place | fields)


def step(points=None, *, sample=True, continuous=True, events=(), category=0, height=40):
    """``points`` maps track to anchor point."""
    points = points or {}
    return Step(list(events), (), tuple(Observation(t, p, 1.0, category) for t, p in points.items()),
                {t: (x-10, y-height/2, x+10, y+height/2) for t, (x, y) in points.items()},
                None, sample, "fixed", continuous, (0, 0, 0, 0))


def play(engine, frames, *, start=0.0, wall=NOON, fps=10):
    """Feed one step (or a points dict) per frame and return every alert."""
    alerts = []
    for index, item in enumerate(frames):
        stamp = start+index/fps
        alerts += engine.evaluate(stamp, wall+index/fps, item if isinstance(item, Step) else step(item),
                                  frame=index)
    return alerts


def engine(*rules, **changes):
    return RuleEngine(rules, config(**changes))


# Validation

@pytest.mark.parametrize("fields", [
    {"kind": "restricted_area", "zone": None}, {"kind": "loitering"}, {"kind": "loitering", "seconds": 0},
    {"kind": "wrong_way"}, {"kind": "occupancy_limit"}, {"kind": "occupancy_limit", "limit": -1},
    {"kind": "restricted_area", "seconds": 3}, {"kind": "loitering", "seconds": 3, "gate": "exit"},
    {"kind": "loitering", "seconds": float("nan")}, {"kind": "stopped", "seconds": 5, "limit": 1},
    {"kind": "restricted_area", "classes": set()}, {"kind": "restricted_area", "classes": {4}},
    {"kind": "restricted_area", "id": "x"}, {"kind": "restricted_area", "extra": 1},
])
def test_rule_fields_must_fit_the_kind(fields):
    with pytest.raises(ValidationError):
        rule(**fields)


def test_defaults_and_json_round_trip():
    assert rule("stopped", seconds=5).max_move == .25
    original = rule("occupancy_limit", limit=0, classes={80},
                    schedule=Schedule(start="22:00", end="06:00", timezone="Asia/Kolkata"))
    assert original.seconds == 1 and original.cooldown_s == 30
    assert Rule.model_validate_json(original.model_dump_json()) == original


def test_check_rules_rejects_rules_that_could_never_fire():
    good = rule(classes={0})
    check_rules([good], config())
    for bad, changes, message in [
            ([rule(zone="gone")], {}, "missing zone"),
            ([rule("wrong_way", gate="gone", direction="negative_to_positive")], {}, "missing gate"),
            ([good, good], {}, "unique"),
            ([rule(number=n) for n in range(65)], {}, "at most"),
            ([rule(classes={0})], {"classes": {2}}, "does not report"),
            ([rule(classes={2})], {"group_enclosed_vehicles": True}, "does not report"),
            ([rule(classes={80})], {}, "does not report"),
            ([rule("stopped", seconds=1)], {"method": "motion"}, "box tracking")]:
        with pytest.raises(ValueError, match=message):
            check_rules(bad, config(**changes))
    check_rules([rule(classes={80})], config(group_enclosed_vehicles=True))
    check_rules([rule(number=n) for n in range(64)], config())


# Rule kinds

def test_restricted_area_needs_two_observations_and_alerts_once_per_visit():
    e = engine(rule(cooldown_s=0))
    alerts = play(e, [{7: OUT}, {7: IN}, {7: IN}, {7: IN}, {7: IN}])
    assert [(a.track, a.frame, a.place, a.category, a.kind) for a in alerts] == [
        (7, 2, "yard", 0, "restricted_area")]
    assert play(e, [{7: OUT}, {7: IN}, {7: IN}], start=.5) != []
    assert play(engine(rule()), [{7: OUT}]*20) == []
    assert play(engine(rule()), [{7: OUT}, {7: IN}]+[{}]*20) == []


def test_deadband_keeps_a_visit_but_never_starts_one():
    assert play(engine(rule()), [{1: EDGE}]*20) == []
    alerts = play(engine(rule("loitering", seconds=1)), [{1: IN}]+[{1: EDGE}]*10)
    assert len(alerts) == 1 and alerts[0].detail == {"dwell_s": 1.0}


def test_loitering_fires_at_the_duration_and_not_for_passers_by():
    alerts = play(engine(rule("loitering", seconds=2)), [{1: IN}]*40)
    assert [(a.stamp, a.detail["dwell_s"]) for a in alerts] == [(2.0, 2.0)]
    # Two short visits must not add up to a long one.
    visits = ([{1: IN}]*15+[{1: OUT}])*3
    assert play(engine(rule("loitering", seconds=2)), visits) == []


def test_wrong_way_uses_direction_gate_and_class():
    def crossing(direction, category=0, line="exit"):
        return step(events=[Event("cam", 0, 3, line, direction, 0, 0.0, .9, category, 0.0)])

    wrong = rule("wrong_way", direction="positive_to_negative", classes={0})
    alert, = play(engine(wrong), [crossing("positive_to_negative")])
    assert (alert.track, alert.place, alert.detail["direction"]) == (3, "exit", "positive_to_negative")
    assert play(engine(wrong), [crossing("negative_to_positive"), crossing("positive_to_negative", 2),
                                crossing("positive_to_negative", line="other")]) == []


def test_stopped_survives_jitter_and_box_jumps():
    rng = np.random.default_rng(4)
    path = [{1: (50+dx, 50+dy)} for dx, dy in rng.uniform(-2, 2, (60, 2))]
    path[20] = {1: (80, 50)}  # one bad box
    alerts = play(engine(rule("stopped", seconds=5)), path)
    assert len(alerts) == 1 and 5 <= alerts[0].stamp <= 5.2
    assert alerts[0].detail["moved"] <= .25


def test_stopped_ignores_slow_drift_and_moving_objects():
    # 3 px/s never looks like motion between frames but covers 15 px in 5 s.
    drift = [{1: (10+.3*n, 50)} for n in range(200)]
    assert play(engine(rule("stopped", seconds=5)), drift) == []
    # The same drift is small for a much larger object.
    big = [step(points, height=100) for points in drift]
    assert len(play(engine(rule("stopped", seconds=5)), big)) == 1


def test_stopped_is_timed_from_the_stop_and_its_window_is_bounded():
    arriving = [{1: (10+2*n, 50)} for n in range(20)]+[{1: (50, 50)}]*100
    alert, = play(engine(rule("stopped", seconds=5)), arriving)
    # Up to max_move of travel (10 px, half a second) belongs to the stop.
    assert 6.2 <= alert.stamp <= 7.2
    e = engine(rule("stopped", seconds=600), fps=30)
    play(e, [{1: (n % 90+5, 50)} for n in range(30*700)], fps=30)
    path = e.visits["yard", 1].paths[f"{1:032x}"]
    assert len(path) <= PATH_POINTS+2 and path[-1][0]-path[0][0] >= 595


def test_occupancy_limit_needs_a_held_excess_and_rearms():
    two, one = {1: IN, 2: (60, 50)}, {1: IN, 2: OUT}
    limit = rule("occupancy_limit", limit=1, cooldown_s=0)
    alert, = play(engine(limit), [one]*5+[two]*30)
    assert alert.stamp == 1.5 and alert.track is None and alert.category is None
    assert alert.detail == {"count": 2, "limit": 1, "excess_s": 1.0}
    assert play(engine(limit), ([two]*8+[one]*2)*4) == []
    assert len(play(engine(limit), ([two]*15+[one])*2)) == 2
    assert play(engine(limit), [one]*50) == []


def test_class_filter_applies_to_presence_and_occupancy():
    cars = [step({1: IN, 2: (60, 50)}, category=2)]*30
    people = {"classes": {0}}
    assert play(engine(rule(**people), rule("occupancy_limit", 2, limit=0, **people)), cars) == []
    assert len(play(engine(rule(classes={2})), cars)) == 1


def test_disabled_rule_is_quiet():
    assert play(engine(rule(enabled=False)), [{1: IN}]*10) == []


# Evidence

def test_skipped_frames_are_not_exits():
    skipped = step(sample=False)
    frames = [step({1: IN}) if n % 4 == 0 else skipped for n in range(41)]
    e = engine(rule("loitering", seconds=3), rule("occupancy_limit", 2, limit=0, seconds=3),
               rule("stopped", 3, seconds=3), detect_every=4)
    assert [(a.kind, a.stamp) for a in play(e, frames)] == [
        ("loitering", 3.2), ("occupancy_limit", 3.2), ("stopped", 3.2)]


def test_samples_further_apart_than_the_gap_still_join():
    e = engine(rule("loitering", seconds=2))
    alerts = [a for n in range(5) for a in e.evaluate(n*.6, NOON, step({1: IN}))]
    assert len(alerts) == 1


@pytest.mark.parametrize("missing,expected", [(4, 1), (6, 0)])
def test_short_gaps_are_bridged_and_long_ones_restart_dwell(missing, expected):
    frames = [{1: IN}]*10+[{}]*missing+[{1: IN}]*10
    assert len(play(engine(rule("loitering", seconds=1.9)), frames)) == expected


def test_gap_does_not_alert_while_the_track_is_unseen():
    assert play(engine(rule("loitering", seconds=1)), [{1: IN}]*8+[{}]*5) == []


def test_state_is_bounded_by_visible_tracks():
    e = engine(rule())
    play(e, [{n: IN} for n in range(500)])
    assert len(e.visits) <= 7


# Cooldown

def test_cooldown_holds_other_tracks_counts_them_and_releases_those_still_inside():
    r = rule(cooldown_s=2)
    e = engine(r)
    # Track 2 leaves during the cooldown; track 3 stays.
    frames = [{1: IN, 2: IN, 3: IN}]*10+[{1: IN, 2: OUT, 3: IN}]*30
    alerts = play(e, frames)
    assert [(a.track, a.stamp) for a in alerts] == [(1, .1), (3, 2.1)]
    assert e.suppressed == {r.id: 1}


def test_cooldown_counts_instant_events_and_is_per_rule():
    crossing = [Event("cam", 0, t, "exit", "positive_to_negative", 0, 0.0, .9, 0, 0.0) for t in (1, 2, 3)]
    a, b = (rule("wrong_way", n, direction="positive_to_negative", cooldown_s=c) for n, c in ((1, 30), (2, 0)))
    e = engine(a, b)
    assert len(play(e, [step(events=crossing)])) == 1+3
    assert e.suppressed == {a.id: 2, b.id: 0}


def test_cooldown_survives_reconnect_but_not_a_backwards_clock():
    e = engine(rule())
    assert len(play(e, [{1: IN}]*3)) == 1
    e.restart()
    assert play(e, [{1: IN}]*3, wall=NOON+5) == []
    assert sum(e.suppressed.values()) == 1
    e.restart()
    assert len(play(e, [{1: IN}]*3, wall=NOON+60)) == 1
    e.restart()
    assert len(play(e, [{1: IN}]*3, wall=NOON-3600)) == 1


def test_restart_and_discontinuity_drop_dwell():
    e = engine(rule("loitering", seconds=1))
    assert play(e, [{1: IN}]*9) == []
    e.restart()
    assert play(e, [{1: IN}]*9) == []
    # Also when the discontinuity lands on a skipped frame.
    for broken in (step({1: IN}, continuous=False), step(sample=False, continuous=False)):
        assert play(engine(rule("loitering", seconds=1)), [{1: IN}]*9+[broken]+[{1: IN}]*9) == []


# Schedules

def wall(text, zone="Asia/Kolkata", fold=0):
    return datetime.fromisoformat(text).replace(tzinfo=ZoneInfo(zone), fold=fold).timestamp()


def test_overnight_window_belongs_to_its_start_day():
    friday = Schedule(days={4}, start="22:00", end="06:00", timezone="Asia/Kolkata")
    expected = {"2026-12-25T21:59": False, "2026-12-25T22:00": True, "2026-12-26T05:59": True,
                "2026-12-26T06:00": False, "2026-12-26T23:00": False, "2026-12-25T03:00": False}
    assert {text: friday.active(wall(text)) for text in expected} == expected
    sunday = Schedule(days={6}, start="22:00", end="06:00", timezone="Asia/Kolkata")
    assert sunday.active(wall("2026-12-28T01:00"))


def test_day_window_and_full_day():
    office = Schedule(days={0}, start="09:00", end="17:00", timezone="Asia/Kolkata")
    assert [office.active(wall(f"2026-12-21T{t}")) for t in ("08:59", "09:00", "16:59", "17:00")] == [
        False, True, True, False]
    assert not office.active(wall("2026-12-22T10:00"))
    full = Schedule(days={0}, start="00:00", end="00:00", timezone="Asia/Kolkata")
    assert full.active(wall("2026-12-21T23:59")) and not full.active(wall("2026-12-22T00:00"))


def test_schedule_follows_local_time_across_dst():
    zone = "America/New_York"
    nine = Schedule(start="09:00", end="10:00", timezone=zone)
    before, after = wall("2026-03-07T09:30", zone), wall("2026-03-08T09:30", zone)
    assert after-before == 23*3600 and nine.active(before) and nine.active(after)
    # 02:30 does not exist on March 8; the window opens at the next real minute.
    skipped = Schedule(start="02:30", end="04:00", timezone=zone)
    jump = wall("2026-03-08T03:00", zone)
    assert not skipped.active(jump-1) and skipped.active(jump)
    # 01:15 happens twice on November 1 and is inside both times.
    repeated = Schedule(start="01:00", end="01:30", timezone=zone)
    assert repeated.active(wall("2026-11-01T01:15", zone)) and repeated.active(wall("2026-11-01T01:15", zone, 1))


@pytest.mark.parametrize("fields", [
    {"timezone": "Mars/Base"}, {"timezone": "../etc/passwd"}, {"timezone": "America"},
    {"start": "24:00"}, {"end": "9:00"}, {"days": {7}}, {"days": set()}])
def test_invalid_schedules(fields):
    with pytest.raises(ValidationError):
        Schedule(**{"start": "09:00", "end": "10:00", "timezone": "UTC"} | fields)


def test_schedule_opening_alerts_for_someone_already_inside():
    opening = datetime(2026, 12, 21, 18, tzinfo=ZoneInfo("UTC"))
    timed = Schedule(start="18:00", end="06:00", timezone="UTC")
    rules = [rule(schedule=timed), rule("loitering", 2, seconds=3, schedule=timed),
             rule("occupancy_limit", 3, limit=0, seconds=3, schedule=timed)]
    alerts = play(engine(*rules), [{1: IN}]*100, wall=(opening-timedelta(seconds=5)).timestamp())
    assert {a.kind for a in alerts} == {"restricted_area", "loitering", "occupancy_limit"}
    assert {a.wall_time for a in alerts} == {opening.timestamp()}
    e = engine(*rules)
    assert play(e, [{1: IN}]*50, wall=(opening-timedelta(hours=2)).timestamp()) == []
    assert not any(e.suppressed.values())


def test_rules_over_the_real_engine_with_stride():
    cfg = config(detect_every=2)
    analytics = Engine(cfg, lambda _: (Box(40, 30, 20, 40, .9, 0),))
    rules = RuleEngine([rule(), rule("stopped", 2, seconds=2)], cfg)
    alerts = [a for n in range(40)
              for a in rules.evaluate(n/10, NOON+n/10, analytics.step(n, n/10, None), frame=n)]
    assert [a.kind for a in alerts] == ["restricted_area", "stopped"]


def standing(track, x=50):
    return {track: (float(x), 60.0)}


def test_waiting_object_that_changes_id_is_reported_once():
    e = engine(rule(cooldown_s=0))
    assert len(play(e, [standing(1)]*15+[{}]*3+[standing(2)]*5)) == 1
    loiter = engine(rule("loitering", seconds=2, cooldown_s=0))
    alerts = play(loiter, [standing(1)]*15+[{}]*3+[standing(2)]*5)
    assert [a.track for a in alerts] == [2] and alerts[0].detail == {"dwell_s": 2.0}


@pytest.mark.parametrize("frames", [
    # a moving object, then a new one where it was last seen
    [{1: (10.0+4*i, 60.0)} for i in range(15)]+[{}]*3+[{2: (66.0, 60.0)}]*5,
    # a second object elsewhere while the first has gone
    [standing(1, 20)]*15+[{}]*3+[standing(2, 80)]*5,
    # too long after the first left
    [standing(1)]*15+[{}]*25+[standing(2)]*5,
    # both in view at once
    [standing(1)]*15+[standing(1) | standing(2)]*5,
])
def test_other_new_objects_are_still_reported(frames):
    assert [a.track for a in play(engine(rule(cooldown_s=0)), frames)] == [1, 2]
