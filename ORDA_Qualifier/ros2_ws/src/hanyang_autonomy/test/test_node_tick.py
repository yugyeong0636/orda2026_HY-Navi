"""The whole node, ticked through the fake course in harness.py.

Two kinds of check:

  invariants  things that must be true of any version of this node - the
              command stays inside the simulator's limits, the wheel never
              jumps further than the rate limit allows, the car does not
              move before a green, a latched red is not crossed, and a dead
              stop breaks itself.
  golden      the exact commands this code produces, recorded in golden.csv.
              A diff here is not automatically a bug: it means behaviour
              changed. Read the diff, and if the change was intended,
              re-record with

                  python test/record_golden.py

Both run without ROS: conftest.py installs a fake rclpy before the import.
"""
import math
import os

import pytest

import harness
from hanyang_autonomy import tuning

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'golden.csv')
SPEED_TOL = 0.05      # m/s
STEER_TOL = 0.50      # units out of 200


@pytest.fixture(scope='module')
def driven():
    """The node taken once round the whole scenario, with a per-phase log.

    Module-scoped: the scenario is ~270 frames of real OpenCV work, so it
    is driven once and every test below reads the same run. Nothing here
    mutates it.
    """
    from hanyang_autonomy.main_node import HanyangAutonomy
    seen = {}

    def watch(tick, phase, live):
        record = seen.setdefault(phase, {
            'speeds': [], 'rows': [], 'launched': [], 'at_line': [],
            'hold': [], 'clear': [], 'lateral': [], 'held': [],
        })
        record['speeds'].append(live.target_speed)
        record['rows'].append(live.steer.rows_seen)
        record['launched'].append(live.lights.launched)
        record['at_line'].append(live.lights.at_line)
        record['hold'].append(live.lights.hold)
        record['clear'].append(live.obs.distance)
        record['lateral'].append(live.obs.pass_lateral)
        record['held'].append(live.obs.held)

    clock = harness.Clock()
    try:
        node = HanyangAutonomy()
        rows = harness.run(node, clock, watch)
    finally:
        clock.restore()
    return node, rows, seen


# ------------------------------------------------------------- invariants
def test_the_node_subscribes_and_publishes_what_the_rules_ask_for(node):
    topics = [topic for topic, _ in node.subscriptions_made]
    assert topics == ['/orda/camera/front/image_raw', '/orda/scan',
                      '/orda/vehicle/speed']
    # The rules allow several nodes but only one publisher of the vehicle
    # command, and this node is it.
    assert node.publisher is not None
    periods = sorted(period for period, _ in node.timers_made)
    assert periods == [0.05, tuning.TELEMETRY_PERIOD]   # 20 Hz commands


def test_no_tick_raises(driven):
    """control() swallows exceptions, so the log is where a throw shows up."""
    node, rows, _ = driven
    failures = [text for level, text in node._logger.lines
                if 'failed' in text or 'Traceback' in text]
    assert failures == []
    assert len(rows) == harness.LAST_TICK + 1


def test_every_command_is_inside_the_simulator_limits(driven):
    node, rows, _ = driven
    previous_wheel = 0.0
    for i, (tick, phase, speed, wheel, sequence) in enumerate(rows):
        assert sequence == i + 1, 'sequence must increase by one per tick'
        assert math.isfinite(speed) and math.isfinite(wheel)
        assert 0.0 <= speed <= tuning.BASE_SPEED + 1e-6, (tick, phase, speed)
        assert -100.0 <= wheel <= 100.0, (tick, phase, wheel)
        # 200 units/s at 20 Hz. The stuck recovery adds lock to the target,
        # not to the wheel, so this has to hold through that too.
        assert abs(wheel - previous_wheel) <= tuning.STEER_SLEW + 1e-6, (tick, phase)
        previous_wheel = wheel
    for message in node.publisher.sent:
        assert message.header.frame_id == 'base_link'
        assert message.header.stamp is not None


def test_nothing_moves_before_a_green(driven):
    """v2 penalises leaving early by +10 s."""
    _, _, seen = driven
    before = seen['red_before_launch']
    assert max(before['speeds']) == 0.0
    assert not any(before['launched'])


def test_a_green_releases_us(driven):
    _, _, seen = driven
    assert seen['green_launch']['launched'][-1]
    assert max(seen['green_launch']['speeds']) > 0.0


def test_a_far_red_is_rolled_up_to_rather_than_stopped_at(driven):
    """trace20 stopped 12.6 s short of the line where it first saw the lamp."""
    _, _, seen = driven
    far = seen['red_far']
    assert all(far['hold'])
    assert max(far['speeds']) > 0.0, 'should keep rolling toward the line'


def test_a_red_on_the_line_stops_and_stays_stopped(driven):
    """Losing sight of a red is not permission to cross it."""
    _, _, seen = driven
    assert seen['red_at_line']['at_line'][-1]
    assert seen['red_at_line']['speeds'][-1] == 0.0
    gone = seen['red_out_of_view']
    assert all(gone['at_line']) and all(gone['hold'])
    assert max(gone['speeds']) == 0.0


def test_a_second_green_clears_the_latch(driven):
    _, _, seen = driven
    assert not seen['green_again']['at_line'][-1]
    assert max(seen['green_again']['speeds']) > 0.0


def test_the_open_road_is_actually_driven(driven):
    _, _, seen = driven
    road = seen['open_road']
    assert max(road['rows']) == len(tuning.SCAN_ROWS), 'the road should be seen'
    assert max(road['speeds']) > 2 * tuning.MIN_SPEED, 'it should get moving'
    assert any(lateral is not None for lateral in road['lateral']), \
        'something should have been passed'


def test_a_wall_is_braked_for_and_then_escaped(driven):
    """A stopped car reads the same range for ever, so the stop must break itself."""
    _, _, seen = driven
    wall = seen['wall']
    # Not "no way round is ever offered": ObstacleTracker matches the wall to
    # whatever it was tracking before (the ranges are within TRACK_MATCH) and
    # keeps that body's latched pass side, since it only overwrites 'lateral'
    # on a reading that has one. So a stale way round can ride into the wall
    # for up to TRACK_HOLD. That the wall itself offers none is checked on
    # path_obstacle directly, in test_path_obstacle_brakes_when_neither_side_fits.
    assert min(wall['speeds']) == 0.0, 'it must brake to a stop'
    # The creep used to appear whole on the tick it was asked for, so this
    # read `any(speed == CRAWL_SPEED)`. smooth_speed() filters the target
    # now, and the escape is a ramp towards CRAWL_SPEED instead of a step
    # onto it - which is also why the brake above still lands on one tick:
    # a drop that big goes through SPEED_DROP_NOW's hatch untouched. What
    # the test is for is unchanged: the stop has to break itself.
    speeds = wall['speeds']
    last_stop = max(i for i, v in enumerate(speeds) if v == 0.0)
    escape = speeds[last_stop + 1:]
    assert len(escape) >= 10, 'the stop should break before the phase ends'
    assert escape[0] == pytest.approx(tuning.SPEED_SLEW), \
        'and pull away at the rate limit, not at a step'
    assert max(escape) > 2 * tuning.MIN_SPEED, 'and reach a speed that is moving'
    # Deliberately not "it climbs every tick": how far it gets before the
    # corridor trims it again depends on BASE_SPEED and the brake ramp,
    # which are tuned between runs. Getting away from the stop is the
    # invariant; the shape of the pull-away is not.


@pytest.mark.xfail(strict=True, reason=(
    'Same defect as test_path_obstacle_threads_a_cone_gate in test_units.py: '
    'two cones abreast at one range merge into a single wide body, so no way '
    'through is offered and the gate is braked for. This is the node-level '
    'cost of it - the car stops in front of the gate instead of driving '
    'through. Fix path_obstacle and both tests go green together.'))
def test_a_gate_is_threaded_rather_than_braked_for(driven):
    """In trace14 the brake was the only answer left and lap 1 crawled the gate."""
    _, _, seen = driven
    gate = seen['gate']
    aims = [lateral for lateral in gate['lateral'] if lateral is not None]
    assert aims, 'the gate should offer a way through'
    assert min(abs(aim) for aim in aims) < 0.5, 'and it is the middle of it'


def test_the_report_line_never_throws(driven):
    node, _, _ = driven
    node.report()
    assert any('rows=' in text for _, text in node._logger.lines)


def test_tracing_is_off_unless_the_environment_asks_for_it(node, tmp_path):
    """The grading environment must never have a file written under it."""
    from hanyang_autonomy.telemetry import Tracer
    assert node.trace.file is None, 'ORDA_TRACE is unset in a test run'

    path = tmp_path / 'trace.csv'
    tracer = Tracer(str(path), harness.FakeLogger())
    tracer.write(7, 0.1, 0.2, 0.3, 4.0, 5.0, 6.0, math.inf, 'red', float('nan'),
                 0.0, True)
    tracer.file.flush()
    lines = path.read_text().splitlines()
    assert lines[0] == Tracer.COLUMNS
    assert lines[1].split(',')[9] == 'red'
    assert lines[1].split(',')[8] == '999.0'      # inf is written as 999


# ----------------------------------------------------------------- golden
def _read_golden():
    assert os.path.exists(GOLDEN), (
        'golden.csv is missing - regenerate it with "python test/record_golden.py"')
    rows = []
    with open(GOLDEN) as handle:
        header = handle.readline().strip()
        assert header == 'tick,phase,speed,steering'
        for line in handle:
            tick, phase, speed, steering = line.strip().split(',')
            rows.append((int(tick), phase, float(speed), float(steering)))
    return rows


def test_commands_match_the_recorded_run(driven):
    """Pins the behaviour the split was verified against.

    A difference here means the commands changed. If that was the point of
    your change, read the diff and re-record:  python test/record_golden.py
    """
    _, rows, _ = driven
    golden = _read_golden()
    assert len(rows) == len(golden), 'the scenario itself changed'

    drift = []
    for (tick, phase, speed, wheel, _), (g_tick, g_phase, g_speed, g_wheel) in zip(rows, golden):
        assert (tick, phase) == (g_tick, g_phase), 'the scenario itself changed'
        if abs(speed - g_speed) > SPEED_TOL or abs(wheel - g_wheel) > STEER_TOL:
            drift.append('tick {:3d} {:18s} speed {:7.3f} -> {:7.3f}   wheel {:+8.3f} -> {:+8.3f}'
                         .format(tick, phase, g_speed, speed, g_wheel, wheel))
    assert not drift, 'commands changed on {} of {} ticks:\n{}'.format(
        len(drift), len(rows), '\n'.join(drift[:20]))


# ------------------------------------------------------------- cone entry
def test_the_cone_post_is_only_looked_for_on_lap_2(node, clock):
    """Lap 1 drives past a closed boom; asking there is work for nothing."""
    import numpy as np
    from hanyang_autonomy import tuning
    from hanyang_autonomy.vision import NO_BOOM
    from test_units import _striped_post

    rgb = _striped_post(x=300, top=40, band=18)
    node.image = harness.ImageMsg(rgb, harness.Stamp(1, 0))
    node.sensor_stamp = node.image.header.stamp

    node.laps.lap = 1
    node.control()
    assert node.boom == NO_BOOM, 'the post was read on lap 1'

    node.laps.lap = tuning.CONE_LAP
    node.control()
    assert node.boom.bands >= tuning.BOOM_BANDS, 'the post was missed on lap 2'
    assert 299 <= node.boom.x <= 303
