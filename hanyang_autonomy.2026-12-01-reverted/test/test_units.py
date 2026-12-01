"""The pieces on their own: run finding, the speed caps, the lamp gate.

Each test pins a decision that cost a run to get right, so the comment in
tuning.py and the assert here say the same thing in two places.
"""
import math

import numpy as np
import pytest

from hanyang_autonomy import control, lidar, lights, tuning, vision
from hanyang_autonomy.vision import mask_runs, pick_run


# --------------------------------------------------------------- mask runs
def test_mask_runs_bridges_small_gaps():
    """Lane paint cuts the asphalt; a gap under GAP_MERGE is not an end."""
    mask = np.zeros(200, bool)
    mask[10:60] = True
    mask[65:120] = True                      # 5 px of paint in the middle
    assert mask_runs(mask, 10, gap=0) == [(10, 59), (65, 119)]
    assert mask_runs(mask, 10, gap=tuning.GAP_MERGE) == [(10, 119)]


def test_mask_runs_drops_short_runs():
    mask = np.zeros(100, bool)
    mask[10:15] = True
    assert mask_runs(mask, 10) == []
    assert mask_runs(np.zeros(100, bool), 1) == []


def test_pick_run_prefers_the_run_we_are_in():
    runs = [(0, 100), (200, 400)]
    assert pick_run(runs, 50) == (0, 100)
    assert pick_run(runs, 300) == (200, 400)


def test_pick_run_refuses_a_distant_sliver():
    """The failure that kept throwing the car off: y=230 jumped 345 px."""
    runs = [(0, 56)]
    assert pick_run(runs, 400, max_dist=None) == (0, 56)
    assert pick_run(runs, 400, max_dist=tuning.RUN_MAX_DIST) is None
    assert pick_run([], 400) is None


# -------------------------------------------------------------- road mask
def _hsv_row(h, s, v, width=640):
    band = np.zeros((1, width, 3), np.uint8)
    band[..., 0], band[..., 1], band[..., 2] = h, s, v
    return band


def test_road_mask_takes_sunlit_and_shadowed_asphalt():
    """Shadowed asphalt is dark but blue; dropping it drove into a building."""
    assert vision.road_mask(_hsv_row(120, 16, 46)).all()      # sunlit
    assert vision.road_mask(_hsv_row(107, 95, 32)).all()      # in shadow
    assert not vision.road_mask(_hsv_row(58, 200, 150)).any()  # grass
    assert not vision.road_mask(_hsv_row(105, 121, 230)).any()  # sky
    assert not vision.road_mask(_hsv_row(15, 220, 200)).any()  # cone


def test_road_offset_centres_on_the_drivable_run():
    """A band of asphalt offset to the right reads as a positive error."""
    rng = np.random.default_rng(1)
    import harness
    rgb = harness.road_frame(rng, 0, shadowed=False, paint=False)
    reading = vision.road_offset(rgb)
    assert reading.rows == len(tuning.SCAN_ROWS)
    assert abs(reading.error) <= tuning.ERROR_CLAMP

    blank = np.zeros((360, 640, 3), np.uint8)
    blank[:, :] = harness.GRASS
    empty = vision.road_offset(blank)
    assert empty.rows == 0 and empty.error == 0.0
    assert math.isnan(empty.yellow_x)


def test_decode_rgb_honours_stride_and_rejects_other_encodings():
    import harness
    rgb = np.arange(360 * 640 * 3, dtype=np.uint8).reshape(360, 640, 3)
    assert np.array_equal(vision.decode_rgb(harness.ImageMsg(rgb, None, pad=4)), rgb)
    assert vision.decode_rgb(harness.ImageMsg(rgb, None, 'bgr8')) is None


# ------------------------------------------------------------------ lamps
def _lamp_frame(colour, row, size):
    import harness
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[:, :] = harness.GRASS
    rgb[:190] = harness.SKY
    return harness.add_lamp(rgb, colour, row, size)


@pytest.mark.parametrize('colour', ['red', 'yellow', 'green'])
def test_light_state_reads_each_colour(colour):
    lamp = vision.light_state(_lamp_frame(colour, 120, 18))
    assert lamp.state == colour
    assert lamp.row == 120 and lamp.area > 0


def test_light_state_ignores_a_painted_wall():
    """Shape alone passes; the near-black housing is what makes it a lamp."""
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[:, :] = (200, 200, 200)
    rgb[100:118, 440:458] = (230, 20, 20)     # red patch, no housing
    assert vision.light_state(rgb).state is None


def test_light_state_without_a_lamp():
    rgb = np.zeros((360, 640, 3), np.uint8)
    assert vision.light_state(rgb) == vision.NO_LAMP


# ----------------------------------------------------------------- lidar
def _scan(ranges):
    import harness
    return harness.ScanMsg(ranges, None)


def test_path_obstacle_clear_road():
    import harness
    answer = lidar.path_obstacle(_scan(harness.clear_scan()), 0.0)
    assert math.isinf(answer.distance) and answer.pass_lateral is None
    assert lidar.path_obstacle(None, 0.0) == lidar.CLEAR


def test_path_obstacle_ignores_things_beside_the_corridor():
    """The old +/-15 degree sector braked for kerbs 5 m off our line."""
    import harness
    ranges = harness.clear_scan()
    ranges[harness.ray_at(60.0)] = 20.0       # 60 degrees off the nose
    assert math.isinf(lidar.path_obstacle(_scan(ranges), 0.0).distance)


def test_path_obstacle_aims_clear_of_a_body_dead_ahead():
    """PASS_CLEARANCE off its own edge, on whichever side the sort picks.

    Note: with open road either side both gaps come back at SIDE_LIMIT, so
    the width tie-break cannot decide it and the choice falls to the
    smaller |target| - which for a symmetric body is float noise in the two
    edges. The "left first" ordering in path_obstacle only decides an exact
    tie, which this is not. See test_path_obstacle_takes_the_roomier_side
    for the case where the choice is actually meaningful.
    """
    import harness
    ranges = harness.clear_scan()
    ranges[harness.ray_at(-1.5):harness.ray_at(1.5) + 1] = 12.0   # dead ahead
    answer = lidar.path_obstacle(_scan(ranges), 0.0)
    assert answer.distance == pytest.approx(12.0, abs=0.1)
    assert answer.pass_lateral is not None
    edge = 12.0 * math.sin(math.radians(1.5))
    assert abs(answer.pass_lateral) == pytest.approx(edge + tuning.PASS_CLEARANCE, abs=0.05)


def test_path_obstacle_takes_the_roomier_side():
    """A body off to our right is passed on the left, and the other way round."""
    import harness
    on_the_right = harness.clear_scan()
    on_the_right[harness.ray_at(-21.0):harness.ray_at(-3.0) + 1] = 12.0
    assert lidar.path_obstacle(_scan(on_the_right), 0.0).pass_lateral > 0

    on_the_left = harness.clear_scan()
    on_the_left[harness.ray_at(3.0):harness.ray_at(21.0) + 1] = 12.0
    assert lidar.path_obstacle(_scan(on_the_left), 0.0).pass_lateral < 0


def test_path_obstacle_brakes_when_neither_side_fits():
    import harness
    answer = lidar.path_obstacle(_scan(harness.wall_scan(8.0)), 0.0)
    assert math.isfinite(answer.distance) and answer.pass_lateral is None


def test_gate_logic_finds_the_middle_when_the_bodies_are_separable():
    """_gate() itself works - as long as the two bodies read as two bodies.

    Here they sit at different ranges, so the object walk stops between
    them. Compare the xfail below, where they are at the same range.
    """
    import harness
    ranges = harness.clear_scan()
    lateral = 9.0 * np.sin(harness.RAY_ANGLES)
    ranges[(lateral >= 1.05) & (lateral <= 1.90)] = 9.0        # left body
    near = 7.0 * np.sin(harness.RAY_ANGLES)
    ranges[(near <= -1.05) & (near >= -1.90)] = 7.0            # right body, closer
    answer = lidar.path_obstacle(_scan(ranges), 0.0)
    assert math.isfinite(answer.distance)
    assert answer.pass_lateral is not None
    assert abs(answer.pass_lateral) < 1.0     # between the two, not round them


@pytest.mark.xfail(strict=True, reason=(
    'Two bodies at the same range merge into one. path_obstacle drops the '
    'inf rays before walking neighbours, so the clear sky between the cones '
    'disappears from the array and the range step across the gap is ~0, '
    'well inside SAME_OBJECT. left_edge/right_edge then span the whole gate, '
    'both pass targets land outside SIDE_LIMIT, and _gate() cannot fire '
    'because outer_left/outer_right are empty. The cone gate the GATE_WIDTH '
    'logic was written for is exactly this case, so on this sensor it is '
    'answered with the brake. Separating bodies by angle gap as well as '
    'range step would fix it.'))
def test_path_obstacle_threads_a_cone_gate():
    """The real cone gate: two cones abreast, 2.1 m of road between them."""
    import harness
    answer = lidar.path_obstacle(_scan(harness.gate_scan(10.0)), 0.0)
    assert math.isfinite(answer.distance)
    assert answer.pass_lateral is not None
    assert abs(answer.pass_lateral) < 0.5     # the middle of the two


def test_corridor_swing_has_a_deadband():
    """Curvature wanders by ~0.1 on a straight; below the deadband, point ahead."""
    forward = np.array([20.0])
    assert lidar.corridor_centre(forward, 0.05)[0] == 0.0
    assert lidar.corridor_centre(forward, 0.5)[0] < 0.0      # road bends right
    assert lidar.corridor_centre(forward, -0.5)[0] > 0.0
    far = lidar.corridor_centre(np.array([30.0]), 5.0)[0]
    assert abs(far) <= 30.0 * math.tan(tuning.CORRIDOR_SWING_MAX) + 1e-6


def test_path_obstacle_clear_road():
    import harness
    answer = lidar.path_obstacle(_scan(harness.clear_scan()), 0.0)
    assert math.isinf(answer.distance) and answer.pass_lateral is None
    assert lidar.path_obstacle(None, 0.0) == lidar.CLEAR


def test_path_obstacle_ignores_things_beside_the_corridor():
    """The old +/-15 degree sector braked for kerbs 5 m off our line."""
    import harness
    ranges = harness.clear_scan()
    ranges[harness.ray_at(60.0)] = 20.0       # 60 degrees off the nose
    assert math.isinf(lidar.path_obstacle(_scan(ranges), 0.0).distance)


def test_path_obstacle_aims_clear_of_a_body_dead_ahead():
    """PASS_CLEARANCE off its own edge, on whichever side the sort picks.

    Note: with open road either side both gaps come back at SIDE_LIMIT, so
    the width tie-break cannot decide it and the choice falls to the
    smaller |target| - which for a symmetric body is float noise in the two
    edges. The "left first" ordering in path_obstacle only decides an exact
    tie, which this is not. See test_path_obstacle_takes_the_roomier_side
    for the case where the choice is actually meaningful.
    """
    import harness
    ranges = harness.clear_scan()
    ranges[harness.ray_at(-1.5):harness.ray_at(1.5) + 1] = 12.0   # dead ahead
    answer = lidar.path_obstacle(_scan(ranges), 0.0)
    assert answer.distance == pytest.approx(12.0, abs=0.1)
    assert answer.pass_lateral is not None
    edge = 12.0 * math.sin(math.radians(1.5))
    assert abs(answer.pass_lateral) == pytest.approx(edge + tuning.PASS_CLEARANCE, abs=0.05)


def test_path_obstacle_takes_the_roomier_side():
    """A body off to our right is passed on the left, and the other way round."""
    import harness
    on_the_right = harness.clear_scan()
    on_the_right[harness.ray_at(-21.0):harness.ray_at(-3.0) + 1] = 12.0
    assert lidar.path_obstacle(_scan(on_the_right), 0.0).pass_lateral > 0

    on_the_left = harness.clear_scan()
    on_the_left[harness.ray_at(3.0):harness.ray_at(21.0) + 1] = 12.0
    assert lidar.path_obstacle(_scan(on_the_left), 0.0).pass_lateral < 0


def test_path_obstacle_brakes_when_neither_side_fits():
    import harness
    answer = lidar.path_obstacle(_scan(harness.wall_scan(8.0)), 0.0)
    assert math.isfinite(answer.distance) and answer.pass_lateral is None


def test_gate_logic_finds_the_middle_when_the_bodies_are_separable():
    """_gate() itself works - as long as the two bodies read as two bodies.

    Here they sit at different ranges, so the object walk stops between
    them. Compare the xfail below, where they are at the same range.
    """
    import harness
    ranges = harness.clear_scan()
    lateral = 9.0 * np.sin(harness.RAY_ANGLES)
    ranges[(lateral >= 1.05) & (lateral <= 1.90)] = 9.0        # left body
    near = 7.0 * np.sin(harness.RAY_ANGLES)
    ranges[(near <= -1.05) & (near >= -1.90)] = 7.0            # right body, closer
    answer = lidar.path_obstacle(_scan(ranges), 0.0)
    assert math.isfinite(answer.distance)
    assert answer.pass_lateral is not None
    assert abs(answer.pass_lateral) < 1.0     # between the two, not round them


@pytest.mark.xfail(strict=True, reason=(
    'Two bodies at the same range merge into one. path_obstacle drops the '
    'inf rays before walking neighbours, so the clear sky between the cones '
    'disappears from the array and the range step across the gap is ~0, '
    'well inside SAME_OBJECT. left_edge/right_edge then span the whole gate, '
    'both pass targets land outside SIDE_LIMIT, and _gate() cannot fire '
    'because outer_left/outer_right are empty. The cone gate the GATE_WIDTH '
    'logic was written for is exactly this case, so on this sensor it is '
    'answered with the brake. Separating bodies by angle gap as well as '
    'range step would fix it.'))
def test_path_obstacle_threads_a_cone_gate():
    """The real cone gate: two cones abreast, 2.1 m of road between them."""
    import harness
    answer = lidar.path_obstacle(_scan(harness.gate_scan(10.0)), 0.0)
    assert math.isfinite(answer.distance)
    assert answer.pass_lateral is not None
    assert abs(answer.pass_lateral) < 0.5     # the middle of the two


def test_corridor_swing_has_a_deadband():
    """Curvature wanders by ~0.1 on a straight; below the deadband, point ahead."""
    forward = np.array([20.0])
    assert lidar.corridor_centre(forward, 0.05)[0] == 0.0
    assert lidar.corridor_centre(forward, 0.5)[0] < 0.0      # road bends right
    assert lidar.corridor_centre(forward, -0.5)[0] > 0.0
    far = lidar.corridor_centre(np.array([30.0]), 5.0)[0]
    assert abs(far) <= 30.0 * math.tan(tuning.CORRIDOR_SWING_MAX) + 1e-6
def test_tracker_coasts_an_obstacle_through_a_dropout(clock):
    """The corridor flickered 32 times in 110 s; the pass must not be dropped."""
    import harness
    tracker = lidar.ObstacleTracker()
    ranges = harness.clear_scan()
    ranges[harness.ray_at(-1.5):harness.ray_at(1.5) + 1] = 12.0
    seen = tracker.update(_scan(ranges), 0.0, 10.0)
    assert seen.distance == pytest.approx(12.0, abs=0.1) and not seen.held

    clock.advance()
    held = tracker.update(None, 0.0, 10.0)
    assert held.held and held.distance < seen.distance   # coasted in at our speed
    assert held.pass_lateral == seen.pass_lateral        # and the side is latched

    clock.advance(tuning.TRACK_HOLD + 0.1)
    assert math.isinf(tracker.update(None, 0.0, 10.0).distance)


def test_tracker_latches_the_side_it_chose(clock):
    """trace14 reversed the pass side 3 times mid-manoeuvre."""
    import harness
    tracker = lidar.ObstacleTracker()
    on_the_right = harness.clear_scan()
    on_the_right[harness.ray_at(-21.0):harness.ray_at(-3.0) + 1] = 12.0
    first = tracker.update(_scan(on_the_right), 0.0, 8.0)
    assert first.pass_lateral > 0              # going round it on the left

    # The same body, now reading as passable on the right instead: the
    # committed side wins and only how far round it may change.
    flipped = harness.clear_scan()
    flipped[harness.ray_at(3.0):harness.ray_at(21.0) + 1] = 11.0
    clock.advance()
    again = tracker.update(_scan(flipped), 0.0, 8.0)
    assert again.pass_lateral > 0
    assert tracker.track['side'] == 1.0


# ----------------------------------------------------------------- speeds
def _body_ahead(distance=12.0):
    import harness
    ranges = harness.clear_scan()
    ranges[harness.ray_at(-1.5):harness.ray_at(1.5) + 1] = distance
    return ranges


def test_tracker_drops_a_pass_side_once_the_road_closes(clock):
    """Pass a car, then meet something with no way round at a similar range.

    The latch used to be permanent: it only ever took a side from a reading
    that had one, so the stale side was served for ever and obstacle_speed
    kept treating a wall as a pass - 4 m/s at 1.45 m, with the STOP_RANGE
    stop skipped and the stuck recovery unreachable because the speed was
    never 0.
    """
    import harness
    tracker = lidar.ObstacleTracker()
    assert tracker.update(_scan(_body_ahead()), 0.0, 8.0).pass_lateral is not None

    closed = _scan(harness.wall_scan(12.0))
    assert lidar.path_obstacle(closed, 0.0).pass_lateral is None, 'no way round'

    clock.advance()
    assert tracker.update(closed, 0.0, 8.0).pass_lateral is not None, 'one tick holds'

    clock.advance(tuning.PASS_DROP)
    assert tracker.update(closed, 0.0, 8.0).pass_lateral is None
    assert tracker.track['side'] is None, 'and a fresh decision is possible again'


def test_a_single_bad_tick_does_not_abandon_a_pass(clock):
    """What the latch is for: trace14 engaged and dropped the pass 24 times.

    The corridor moves with the car, so one tick that reports no way round
    is flicker, not news. Withdrawing on it would undo the latch.
    """
    import harness
    tracker = lidar.ObstacleTracker()
    first = tracker.update(_scan(_body_ahead()), 0.0, 8.0)
    assert first.pass_lateral is not None

    closed = _scan(harness.wall_scan(12.0))
    for _ in range(int(tuning.PASS_DROP / 0.05) - 1):      # 20 Hz ticks
        clock.advance()
        held = tracker.update(closed, 0.0, 8.0)
        assert held.pass_lateral == first.pass_lateral
    # And the side survives the flicker intact, not just any side.
    assert tracker.track['side'] == math.copysign(1.0, first.pass_lateral)


def test_a_pass_still_in_progress_is_never_withdrawn(clock):
    """A reading that keeps offering a side keeps refreshing the latch."""
    tracker = lidar.ObstacleTracker()
    body = _body_ahead()
    first = tracker.update(_scan(body), 0.0, 8.0)
    for _ in range(40):                                    # 2 s, well past PASS_DROP
        clock.advance()
        now = tracker.update(_scan(body), 0.0, 8.0)
        assert now.pass_lateral == first.pass_lateral


def test_lane_speed_is_fastest_on_a_straight():
    full = control.lane_speed(0.0, 0.0, len(tuning.SCAN_ROWS))
    assert full == pytest.approx(tuning.BASE_SPEED)
    assert control.lane_speed(0.9, 0.0, len(tuning.SCAN_ROWS)) < full
    assert control.lane_speed(0.0, 1.0, len(tuning.SCAN_ROWS)) < full
    assert control.lane_speed(0.0, 0.0, 3) < full          # rows lost
    assert control.lane_speed(1.5, 1.5, 1) >= tuning.MIN_SPEED
    assert control.lane_speed(0.0, 0.0, 0) == pytest.approx(tuning.BLIND_SPEED)


def test_obstacle_speed_stops_only_when_there_is_no_way_round():
    lane = tuning.BASE_SPEED
    blocked = lidar.Obstacles(2.0, None, False, math.inf)
    assert control.obstacle_speed(lane, lane, blocked) == 0.0

    # Same range, but with a side to pass on: creep and steer, never stop.
    # Stopping here is what ended the last two runs.
    passing = lidar.Obstacles(2.0, 1.8, False, math.inf)
    assert control.obstacle_speed(lane, lane, passing) == pytest.approx(tuning.AVOID_SPEED)
    squeezing = lidar.Obstacles(tuning.BLOCKED_STOP - 0.1, 1.8, False, math.inf)
    creeping = control.obstacle_speed(lane, lane, squeezing)
    assert 0.0 < creeping <= tuning.CRAWL_SPEED


def test_obstacle_speed_hands_back_the_long_approach():
    """trace17 sat under an obstacle cap for 70.7% of a lap at 48 km/h."""
    lane = tuning.BASE_SPEED
    far = control.obstacle_speed(lane, lane, lidar.Obstacles(25.0, 1.8, False, math.inf))
    mid = control.obstacle_speed(lane, lane, lidar.Obstacles(15.0, 1.8, False, math.inf))
    close = control.obstacle_speed(lane, lane, lidar.Obstacles(8.0, 1.8, False, math.inf))
    assert far > mid > close
    assert close == pytest.approx(tuning.AVOID_SPEED, abs=0.1)
    assert control.obstacle_speed(lane, lane, lidar.CLEAR) == lane


def test_a_coasted_range_may_slow_us_but_never_stop_us():
    """trace15 stalled at 1.0 m between two cones on a guessed range."""
    lane = tuning.BASE_SPEED
    held = lidar.Obstacles(0.9, 1.8, True, math.inf)
    assert control.obstacle_speed(lane, lane, held) == pytest.approx(tuning.AVOID_SPEED)
    crawling = lidar.Obstacles(0.9, 1.8, True, math.inf)
    assert control.obstacle_speed(1.0, 1.0, crawling) == pytest.approx(1.0)


def test_watch_band_only_ever_caps():
    assert control.watch_speed(20.0, 10.0) == tuning.WATCH_SPEED
    assert control.watch_speed(2.0, 10.0) == 2.0
    assert control.watch_speed(20.0, math.inf) == 20.0


# ---------------------------------------------------------------- steering
def test_steering_turns_toward_the_road_and_stays_in_range():
    steer = control.SteeringController()
    for _ in range(40):
        steer.observe(vision.RoadReading(1.0, 0.0, len(tuning.SCAN_ROWS), float('nan')))
    right = steer.command(0.0, 7.0)
    assert 0.0 < right <= 100.0

    steer = control.SteeringController()
    for _ in range(40):
        steer.observe(vision.RoadReading(-1.0, 0.0, len(tuning.SCAN_ROWS), float('nan')))
    assert -100.0 <= steer.command(0.0, 7.0) < 0.0


def test_integral_does_not_wind_up_while_stopped():
    """trace13 came away from a six-second wait with 30 units of left lock."""
    steer = control.SteeringController()
    for _ in range(100):
        steer.observe(vision.RoadReading(1.0, 0.0, len(tuning.SCAN_ROWS), float('nan')))
        steer.command(0.0, 0.0)               # standing still
    assert abs(steer.integral) < 1e-6


def test_gains_are_scaled_back_as_speed_rises():
    """The gains were fitted at 7 m/s; at 19 the loop would run hotter."""
    slow = control.SteeringController()
    fast = control.SteeringController()
    for _ in range(40):
        reading = vision.RoadReading(0.5, 0.0, len(tuning.SCAN_ROWS), float('nan'))
        slow.observe(reading)
        fast.observe(reading)
    assert abs(fast.command(0.0, tuning.BASE_SPEED)) < abs(slow.command(0.0, 7.0))


def test_pass_angle_sign_and_absence():
    assert control.pass_angle(None, 10.0) == 0.0
    assert control.pass_angle(1.8, 10.0) > 0.0               # left is positive
    assert control.pass_angle(-1.8, 10.0) < 0.0
    # Closer means a harder angle, and the 2 m floor stops it blowing up.
    assert control.pass_angle(1.8, 0.0) == pytest.approx(math.atan2(1.8, 2.0))


# ----------------------------------------------------------------- lights
def test_gate_holds_until_a_green_is_actually_seen(clock):
    """v2 penalises leaving early by +10 s, so no lamp means no launch."""
    gate = lights.TrafficLightGate()
    assert gate.apply(vision.NO_LAMP, 20.0, 20.0) == 0.0
    assert gate.hold and not gate.launched

    assert gate.apply(vision.LampReading('red', 120, 300), 20.0, 20.0) == 0.0
    assert gate.apply(vision.LampReading('green', 120, 300), 20.0, 20.0) == 20.0
    assert gate.launched and not gate.hold


def test_gate_launches_itself_if_the_lamp_is_unreadable(clock):
    gate = lights.TrafficLightGate()
    assert gate.apply(vision.NO_LAMP, 20.0, 20.0) == 0.0
    clock.advance(tuning.LAUNCH_TIMEOUT + 1.0)
    assert gate.apply(vision.NO_LAMP, 20.0, 20.0) == 20.0
    assert gate.launched


def test_gate_rolls_up_to_the_line_then_latches(clock):
    """trace20 stopped 12.6 s short of the line where it first saw the red."""
    gate = lights.TrafficLightGate()
    gate.apply(vision.LampReading('green', 120, 300), 20.0, 20.0)

    far = gate.apply(vision.LampReading('red', tuning.LAMP_FAR_ROW, 200), 20.0, 20.0)
    assert far == pytest.approx(20.0)                 # keep rolling
    assert not gate.at_line

    nearer = gate.apply(vision.LampReading('red', 130, 200), 20.0, 20.0)
    assert 0.0 < nearer < 20.0                        # easing in

    assert gate.apply(vision.LampReading('red', tuning.LAMP_STOP_ROW, 200), 20.0, 20.0) == 0.0
    assert gate.at_line
    # Losing sight of a red is not permission to cross it.
    assert gate.apply(vision.NO_LAMP, 20.0, 20.0) == 0.0
    assert gate.hold
    # Only a green lets us go.
    assert gate.apply(vision.LampReading('green', 120, 300), 20.0, 20.0) == 20.0
    assert not gate.at_line


def test_lamp_area_alone_means_we_are_at_the_line():
    at_line = vision.LampReading('red', tuning.LAMP_FAR_ROW, tuning.LAMP_STOP_AREA + 10)
    assert lights.TrafficLightGate.nearness(at_line) == 1.0
    assert lights.TrafficLightGate.nearness(vision.NO_LAMP) == 0.0


# ------------------------------------------------------------ stuck
def test_stuck_recovery_forces_a_move_out_of_a_dead_stop(clock):
    """Both of the last two runs ended parked with the road clear behind."""
    stuck = control.StuckRecovery()
    speed, steering = stuck.apply(0.0, 10.0, 1.8, 0.3, False)
    assert speed == 0.0 and steering == 10.0          # the timer has just started

    clock.advance(tuning.STUCK_TIME + 0.1)
    speed, steering = stuck.apply(0.0, 10.0, 1.8, 0.3, False)
    assert speed == tuning.CRAWL_SPEED
    assert steering < 10.0                            # extra lock, toward the left
    assert abs(steering) <= 100.0


def test_a_red_light_is_not_being_stuck(clock):
    stuck = control.StuckRecovery()
    stuck.apply(0.0, 0.0, None, 0.0, True)
    clock.advance(tuning.STUCK_TIME + 0.1)
    speed, _ = stuck.apply(0.0, 0.0, None, 0.0, True)
    assert speed == 0.0
    assert stuck.stopped_since == 0.0


def test_stuck_recovery_resets_once_moving(clock):
    stuck = control.StuckRecovery()
    stuck.apply(0.0, 0.0, None, 0.0, False)
    assert stuck.stopped_since
    stuck.apply(5.0, 0.0, None, 0.0, False)
    assert stuck.stopped_since == 0.0


# -------------------------------------------------- curvature contamination
def test_curvature_is_trusted_on_open_road():
    assert control.curvature_trust(math.inf) == 1.0
    assert control.curvature_trust(30.0) == 1.0
    assert control.curvature_trust(tuning.CURVE_TRUST_RANGE) == 1.0


def test_curvature_is_discounted_at_a_close_obstacle():
    """The near rows look 2.4-3.2 m out, so by then they are all obstacle."""
    assert control.curvature_trust(tuning.CURVE_TRUST_FULL) == tuning.CURVE_TRUST_MIN
    assert control.curvature_trust(0.8) == tuning.CURVE_TRUST_MIN
    assert control.curvature_trust(0.0) == tuning.CURVE_TRUST_MIN
    middle = control.curvature_trust(
        0.5 * (tuning.CURVE_TRUST_FULL + tuning.CURVE_TRUST_RANGE))
    assert tuning.CURVE_TRUST_MIN < middle < 1.0, 'and it eases, not steps'


def test_trust_falls_monotonically_as_the_obstacle_nears():
    ranges = [10.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    trusts = [control.curvature_trust(r) for r in ranges]
    assert all(a >= b for a, b in zip(trusts, trusts[1:])), trusts


def test_the_pass_now_wins_the_argument_at_the_stopped_car():
    """Rebuilt from the recorded grind, which repeated in every single run.

    trace63 at the vehicle: lane -9.2, curvature -42.1, pass +22.5 units,
    wheel -86. The pass was pushing the right way and losing three to one
    to a curvature reading the obstacle itself had manufactured - open-road
    median |curvature| was 0.111 against 0.556 there.
    """
    error = -9.2 / tuning.STEER_KP            # the lane's own small pull
    curvature = -42.1 / tuning.STEER_KC       # the phantom bend
    avoid = -22.5 / tuning.STEER_KA           # pass wants right

    def wheel(clearance):
        steer = control.SteeringController()
        for _ in range(40):                   # let the smoothing settle
            steer.observe(vision.RoadReading(error, curvature,
                                             len(tuning.SCAN_ROWS), float('nan')))
        return steer.command(avoid, 6.0, clearance)

    assert wheel(math.inf) < 0.0, 'far away, the bend reading is still believed'
    close = wheel(0.8)
    assert close > 0.0, (
        'at 0.8 m the wheel must follow the pass, not the phantom bend '
        '(got {:+.1f})'.format(close))


def test_a_real_bend_with_nothing_in_the_way_is_unaffected():
    """The feedforward exists because the car ran wide through bends."""
    steer_far = control.SteeringController()
    steer_near = control.SteeringController()
    for _ in range(40):
        reading = vision.RoadReading(0.0, 0.5, len(tuning.SCAN_ROWS), float('nan'))
        steer_far.observe(reading)
        steer_near.observe(reading)
    assert steer_far.command(0.0, 7.0, math.inf) == pytest.approx(
        steer_near.command(0.0, 7.0, 40.0)), 'a distant obstacle changes nothing'


# ------------------------------------------------- smoothing and cornering
def test_curvature_is_filtered_harder_than_the_error():
    """Curvature is the noisier signal and the slower-changing quantity.

    Measured on the clean run, the curvature feedforward moved the wheel
    1.64 units a tick against the P term's 0.60 - it was the single biggest
    source of movement on a straight, which is the weave you see from
    outside the car.
    """
    steer = control.SteeringController()
    step = vision.RoadReading(1.0, 1.0, len(tuning.SCAN_ROWS), float('nan'))
    for _ in range(4):
        steer.observe(step)
    assert steer.lane_error > steer.curvature, (
        'the error must track faster than the curvature '
        '({:.3f} vs {:.3f})'.format(steer.lane_error, steer.curvature))
    assert tuning.CURVE_SMOOTH < tuning.ERROR_SMOOTH


def test_a_bend_is_still_anticipated_despite_the_slower_filter():
    """The feedforward exists because the car ran wide through bends."""
    steer = control.SteeringController()
    bend = vision.RoadReading(0.0, 0.8, len(tuning.SCAN_ROWS), float('nan'))
    for _ in range(40):            # 2 s at 20 Hz, less than a bend lasts
        steer.observe(bend)
    assert steer.curvature > 0.8 * 0.75, (
        'most of the bend must be seen within two seconds, got '
        '{:.3f}'.format(steer.curvature))
    assert steer.command(0.0, 7.0, math.inf) > 0.0, 'and it must steer into it'


def test_noise_on_a_straight_is_damped():
    """Alternating curvature readings must not reach the wheel."""
    steer = control.SteeringController()
    wheel = []
    for i in range(60):
        jitter = 0.12 if i % 2 else -0.12
        steer.observe(vision.RoadReading(0.0, jitter, len(tuning.SCAN_ROWS),
                                         float('nan')))
        wheel.append(steer.command(0.0, 10.0, math.inf))
    settled = wheel[20:]
    swing = max(settled) - min(settled)
    assert swing < 2.0, 'curvature noise reaching the wheel: {:.1f} units'.format(swing)


def test_corners_are_taken_faster_than_they_were():
    """CURVE_GAIN 0.6 -> 0.4: the recorded bends sat at a median 12.4 m/s."""
    rows = len(tuning.SCAN_ROWS)
    typical = control.lane_speed(0.24, 0.40, rows)      # the run's median bend
    assert typical > 13.0, 'median bend should now carry {:.1f} m/s'.format(typical)
    assert typical < tuning.BASE_SPEED


def test_being_off_line_still_slows_us_more_than_curvature_alone():
    """A car already off line is the one that runs wide - that term stays."""
    rows = len(tuning.SCAN_ROWS)
    off_line = control.lane_speed(0.6, 0.0, rows)
    curved = control.lane_speed(0.0, 0.6, rows)
    assert off_line < curved, 'the error term must remain the stronger brake'
    assert tuning.ERROR_SLOW > tuning.CURVE_GAIN


def test_the_integral_does_not_ride_on_the_derivative_window(clock):
    """They used to share `span`, so widening one changed the other.

    The integral stepped by the derivative window, which meant quietening
    the D term by looking over a longer span would silently multiply the
    integral's gain by the same factor.
    """
    import hanyang_autonomy.control as control_mod
    reading = vision.RoadReading(0.5, 0.0, len(tuning.SCAN_ROWS), float('nan'))

    def run_ticks():
        steer = control.SteeringController()
        for _ in range(10):
            clock.advance(tuning.TICK_PERIOD)
            steer.observe(reading)
            steer.command(0.0, 7.0)
        return steer.integral

    baseline = run_ticks()
    assert baseline > 0.0, 'the integral must actually be accumulating'
    original = control_mod.DERIV_WINDOW
    try:
        control_mod.DERIV_WINDOW = original * 3.0
        widened = run_ticks()
    finally:
        control_mod.DERIV_WINDOW = original
    assert widened == pytest.approx(baseline, rel=1e-6), (
        'tripling the derivative window changed the integral: '
        '{:.4f} vs {:.4f}'.format(widened, baseline))


def test_the_integral_still_reaches_its_old_authority():
    """Gain and clamp were rescaled with the step, so 30 units is unchanged."""
    assert tuning.STEER_KI * tuning.INTEGRAL_CLAMP == pytest.approx(30.0)


# ------------------------------------------------- the constants' own physics
def test_the_gain_scaling_still_reaches_the_top_speed():
    """GAIN_SCALE_MIN below GAIN_REF_SPEED / BASE_SPEED, or the loop runs hot.

    The gains were fitted at GAIN_REF_SPEED and are scaled by
    GAIN_REF_SPEED / speed. If the clamp cuts in before the top speed, the
    loop above that point is hotter than it was ever tuned at - which is the
    0.15 Hz weave the whole derivative term exists to kill.
    """
    assert tuning.GAIN_SCALE_MIN <= tuning.GAIN_REF_SPEED / tuning.BASE_SPEED, (
        'GAIN_SCALE_MIN {:.3f} must be <= {:.3f} at BASE_SPEED {:.2f}'.format(
            tuning.GAIN_SCALE_MIN, tuning.GAIN_REF_SPEED / tuning.BASE_SPEED,
            tuning.BASE_SPEED))


def test_the_brake_ramp_is_within_the_vehicles_braking():
    """The ramp is linear in distance, so it asks for v^2/(range-stop).

    The rulebook gives 20 m/s^2 of braking. A range short enough to demand
    more than that is a profile the car cannot follow, so it would overshoot
    into whatever it was braking for.
    """
    VEHICLE_BRAKING = 20.0        # m/s^2, rulebook 2.6
    demanded = tuning.BASE_SPEED ** 2 / (tuning.BRAKE_RANGE - tuning.STOP_RANGE)
    assert demanded <= VEHICLE_BRAKING, (
        'the brake ramp asks for {:.1f} m/s^2 at {:.1f} m of range'.format(
            demanded, tuning.BRAKE_RANGE))


def test_the_top_speed_is_within_the_rules():
    """80 km/h is the vehicle's limit; there is no speed penalty to fear."""
    assert tuning.BASE_SPEED <= 22.22
    assert tuning.MIN_SPEED < tuning.BASE_SPEED


# ------------------------------------------------------------- lane bias
def test_the_bias_moves_the_aim_left_when_it_is_turned_on():
    """The mechanism, not the setting - LANE_BIAS currently sits at 0.

    It was tried on the course (which turns left: bend ticks run about three
    to one left over right) and taken back off; the knob stays so it can be
    tried again without rebuilding it.
    """
    import harness
    rng = np.random.default_rng(3)
    rgb = harness.road_frame(rng, 0, shadowed=False, paint=False)
    original = vision.LANE_BIAS
    try:
        vision.LANE_BIAS = 0.0
        middle = vision.road_offset(rgb)
        vision.LANE_BIAS = 0.5
        biased = vision.road_offset(rgb)
    finally:
        vision.LANE_BIAS = original
    assert middle.rows == len(tuning.SCAN_ROWS)
    assert biased.error < middle.error, (
        'biased aim {:+.3f} must be left of the middle {:+.3f}'.format(
            biased.error, middle.error))


def test_the_bias_is_a_fraction_of_the_room_there_is():
    """A run cut short on the left must not be aimed at any harder.

    The run narrows exactly when the margin matters - a shadow, a kerb, a
    stopped car on that side - so the bias has to shrink with it rather
    than being a fixed number of pixels.
    """
    wide = vision.mask_runs(np.ones(600, bool), tuning.MIN_ROAD_RUN)
    assert wide == [(0, 599)]
    start, stop = wide[0]
    centre = 0.5 * (start + stop)
    bias = 0.5                     # the mechanism, whatever LANE_BIAS is set to
    wide_aim = centre - bias * (centre - start)

    narrow = (200, 400)
    centre_n = 0.5 * sum(narrow)
    narrow_aim = centre_n - bias * (centre_n - narrow[0])
    assert (centre - wide_aim) > (centre_n - narrow_aim), \
        'the bias must scale with the width of the run'
    assert wide_aim > start and narrow_aim > narrow[0], 'never at the edge'


def test_the_bias_is_capped():
    """However it is set, some of the left margin has to survive."""
    assert 0.0 <= tuning.LANE_BIAS <= 1.0
    assert tuning.LANE_BIAS_MAX < 1.0
    assert min(2.0, tuning.LANE_BIAS_MAX) <= tuning.LANE_BIAS_MAX
    # at the cap the aim still keeps 40% of the half-width in hand
    assert 1.0 - tuning.LANE_BIAS_MAX >= 0.4


# ------------------------------------------------- single-frame glitch
def _reading(error, curvature=0.0):
    return vision.RoadReading(error, curvature, len(tuning.SCAN_ROWS), float('nan'))


def test_a_one_frame_jump_is_held_back():
    """The aim point flipping between pieces of asphalt is not the car moving.

    Measured over three clean runs: the frame-to-frame change in the raw
    measurement is 2 px at the median and 65 px at p99.9, then two ticks in
    4253 that moved 95 and 113 px with all seven rows seen.
    """
    steer = control.SteeringController()
    for _ in range(20):
        steer.observe(_reading(0.1))
    settled = steer.lane_error

    steer.observe(_reading(0.1 + tuning.ERROR_JUMP + 0.2))    # the glitch
    assert steer.lane_error == settled, 'the glitch must not reach the filter'
    assert steer.suspect == 1

    steer.observe(_reading(0.1))                              # back to normal
    assert steer.suspect == 0, 'and the hold must clear itself'


def test_a_jump_that_persists_is_believed():
    """A real change survives being held back, and must not be lost."""
    steer = control.SteeringController()
    for _ in range(20):
        steer.observe(_reading(0.1))
    moved = 0.1 + tuning.ERROR_JUMP + 0.2
    for _ in range(tuning.ERROR_JUMP_FRAMES):
        steer.observe(_reading(moved))
    held = steer.lane_error
    steer.observe(_reading(moved))
    assert steer.lane_error != held, 'a persistent change must be taken'
    assert steer.suspect == 0


def test_ordinary_motion_never_trips_the_filter():
    """p99.9 of the real frame-to-frame change is 0.405; the gate is above it."""
    assert tuning.ERROR_JUMP > 0.405
    steer = control.SteeringController()
    error = 0.0
    for i in range(60):
        error += 0.2 if i % 2 else -0.15          # brisk but plausible motion
        steer.observe(_reading(error))
        assert steer.suspect == 0, 'tripped at step {}'.format(i)


def test_the_first_reading_is_never_rejected():
    """With no previous measurement there is nothing to disagree with."""
    steer = control.SteeringController()
    steer.observe(_reading(1.4))
    assert steer.rows_seen == len(tuning.SCAN_ROWS)
    assert steer.lane_error != 0.0


# ------------------------------------------- integral wind-up while crawling
def test_the_integral_banks_less_while_crawling(clock):
    """Crawling behind a pedestrian it cannot spend what it accumulates.

    The wheel removes a lateral offset by the car travelling, so at 4 m/s it
    has a fraction of the authority it has at cruising speed. Measured over
    the four seconds after a slow-down, this term contributed a mean of 18.7
    units against P's 2.9, D's 5.9 and the feedforward's 5.4.
    """
    # small enough that neither case reaches INTEGRAL_CLAMP, or the ratio
    # would be hidden by saturation
    reading = vision.RoadReading(0.1, 0.0, len(tuning.SCAN_ROWS), float('nan'))

    def integral_after(speed, ticks=20):
        steer = control.SteeringController()
        for _ in range(ticks):
            clock.advance(tuning.TICK_PERIOD)
            steer.observe(reading)
            steer.command(0.0, speed)
        return steer.integral

    crawl = integral_after(4.0)
    cruise = integral_after(tuning.GAIN_REF_SPEED)
    assert cruise < tuning.INTEGRAL_CLAMP, 'the test must stay off the clamp'
    assert crawl < cruise, 'crawling must bank less: {:.4f} vs {:.4f}'.format(crawl, cruise)
    assert crawl == pytest.approx(cruise * 4.0 / tuning.GAIN_REF_SPEED, rel=0.05)


def test_cruising_speed_is_unchanged(clock):
    """At or above GAIN_REF_SPEED the term must behave exactly as before."""
    reading = vision.RoadReading(0.1, 0.0, len(tuning.SCAN_ROWS), float('nan'))

    def integral_after(speed):
        steer = control.SteeringController()
        for _ in range(20):
            clock.advance(tuning.TICK_PERIOD)
            steer.observe(reading)
            steer.command(0.0, speed)
        return steer.integral

    at_ref = integral_after(tuning.GAIN_REF_SPEED)
    faster = integral_after(tuning.BASE_SPEED)
    assert faster == pytest.approx(at_ref, rel=1e-6), (
        'above the reference speed nothing may change: {:.4f} vs {:.4f}'.format(
            faster, at_ref))


def test_a_standstill_still_bleeds_the_integral(clock):
    """The original guard has to survive: trace13 drove into a kerb on this."""
    steer = control.SteeringController()
    reading = vision.RoadReading(0.5, 0.0, len(tuning.SCAN_ROWS), float('nan'))
    for _ in range(40):
        clock.advance(tuning.TICK_PERIOD)
        steer.observe(reading)
        steer.command(0.0, 10.0)
    banked = steer.integral
    assert banked > 0.0
    for _ in range(40):
        clock.advance(tuning.TICK_PERIOD)
        steer.observe(reading)
        steer.command(0.0, 0.0)                 # stopped
    assert steer.integral < banked * 0.5, 'a standstill must bleed it off'


# ------------------------------------------------------ measurement recorder
def test_the_recorder_writes_nothing_unless_asked(tmp_path):
    """The grading environment must never have files appear under it."""
    from hanyang_autonomy.diagnostics import Recorder
    import harness
    quiet = Recorder(None, harness.FakeLogger())
    assert quiet.dir is None
    quiet.write(None, vision.NO_ROAD, None, math.inf, math.inf, 0.0, 0.0)
    assert list(tmp_path.iterdir()) == []


def test_the_recorder_saves_run_edges_and_a_frame(tmp_path):
    from hanyang_autonomy.diagnostics import Recorder
    import harness
    rng = np.random.default_rng(5)
    rgb = harness.road_frame(rng, 0, shadowed=False, paint=False)
    road = vision.road_offset(rgb)
    assert road.edges, 'the reading must carry the per-row run edges'

    rec = Recorder(str(tmp_path), harness.FakeLogger())
    ranges = harness.clear_scan()
    ranges[harness.ray_at(0.0)] = 12.0
    rec.write(rgb, road, harness.ScanMsg(ranges, None), 12.0, 14.0, 0.1, 8.0)
    rec.rows.flush()

    rows = (tmp_path / 'rows.csv').read_text().splitlines()
    assert rows[0] == Recorder.ROWS_HEADER
    assert len(rows) - 1 == len(road.edges), 'one line per row that saw road'
    first = rows[1].split(',')
    assert int(first[2]) in tuning.SCAN_ROWS
    assert int(first[3]) < int(first[4]), 'start must be left of stop'
    assert first[-1].endswith('.png'), 'the row must name the frame it came from'
    assert (tmp_path / first[-1]).exists()
    scans = (tmp_path / 'scans.csv').read_text().splitlines()
    assert scans[0] == Recorder.SCAN_HEADER
    assert len(scans) > 1, 'the scan must be saved beside the frame'


def test_the_recorder_never_breaks_the_run(tmp_path):
    """A disk fault must cost a measurement, not a lap."""
    from hanyang_autonomy.diagnostics import Recorder
    import harness
    rec = Recorder(str(tmp_path), harness.FakeLogger())
    rec.rows = None                       # simulate the file going away
    rec.write(None, vision.RoadReading(0.0, 0.0, 1, float('nan'), ((330, 10, 90),)),
              None, 5.0, 5.0, 0.0, 1.0)
    assert rec.dir is None, 'it must disable itself rather than raise'
    rec.write(None, vision.NO_ROAD, None, 5.0, 5.0, 0.0, 1.0)


# ------------------------------------------------ clipped near scan rows
def test_a_run_cut_by_both_frame_edges_says_nothing():
    """Its midpoint is the image centre however far off-line the car is.

    Measured over 3487 ticks, y=310 is in this state 87% of the time, and
    its centre's standard deviation is 11.7 px against 46-56 for the far
    rows - the near bucket was reporting no error at all.
    """
    assert vision.road_centre(310, 0, 639, 640) is None
    assert vision.road_centre(310, 1, 638, 640) is None


def test_one_visible_edge_still_locates_the_road():
    """The measured road width puts the centre back."""
    width = vision.expected_width(290)
    assert width > 640, 'the road is wider than the frame at this row'
    # left edge visible at 100, right edge off the frame
    left_seen = vision.road_centre(290, 100, 639, 640)
    assert left_seen == pytest.approx(100 + width / 2)
    # right edge visible at 500, left edge off the frame
    right_seen = vision.road_centre(290, 0, 500, 640)
    assert right_seen == pytest.approx(500 - width / 2)
    assert right_seen < 320 < left_seen, 'the two cases must lie either side'


def test_an_unclipped_run_is_unchanged():
    assert vision.road_centre(230, 150, 450, 640) == pytest.approx(300.0)


def test_the_expected_width_matches_the_calibration():
    """7.47 m of road, measured independently at three rows."""
    for row, px in ((250, 453), (230, 326), (210, 200)):
        assert vision.expected_width(row) == pytest.approx(px, abs=6)
    assert vision.expected_width(int(tuning.HORIZON_ROW)) < 5


def test_a_row_dropped_for_clipping_is_not_a_lost_row():
    """ROWS_SLOW is for "the run broke up", not "the road is wide"."""
    rows = len(tuning.SCAN_ROWS)
    broke_up = control.lane_speed(0.0, 0.0, rows - 2, rows - 2)
    just_wide = control.lane_speed(0.0, 0.0, rows - 2, rows)
    assert just_wide > broke_up, 'a wide road must not be a speed penalty'
    assert just_wide == pytest.approx(control.lane_speed(0.0, 0.0, rows, rows))
