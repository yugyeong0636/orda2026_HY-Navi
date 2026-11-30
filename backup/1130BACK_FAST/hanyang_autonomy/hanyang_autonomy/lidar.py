"""LiDAR: is our own corridor blocked, and which way round it.

path_obstacle() is stateless - one scan in, one answer out. ObstacleTracker
wraps it with the memory that makes the answer usable: the corridor moves
with the car, so a single tick's detection is not a measurement of one
object over time.
"""
import collections
import math
import time

import numpy as np

from .tuning import *

# distance: metres forward to the nearest return in the corridor, inf when
#   clear. pass_lateral: sideways offset (positive left) that would take us
#   past it, None when neither side has room - the one case that has to be
#   answered with the brake. held: this tick's distance is coasted, not seen.
#   watch: nearest thing in the wider brake-only band, inf when empty.
Obstacles = collections.namedtuple('Obstacles', 'distance pass_lateral held watch')

CLEAR = Obstacles(math.inf, None, False, math.inf)


def corridor_centre(forward, curvature):
    """Where the driving corridor sits sideways at each forward range.

    Swing it into the bend rather than along the nose: a tube that cannot
    bend cannot see round a corner however wide it is. Positive curvature is
    a road bending right and lateral is positive to the left, so the centre
    of the corridor moves to negative lateral as the road turns right.

    This is a straight ray, which cannot truly follow an arc; an arc was
    tried and measured worse. See CORRIDOR_SWING in tuning.py.
    """
    swing = curvature
    swing = 0.0 if abs(swing) <= CORRIDOR_SWING_DEAD else math.copysign(
        abs(swing) - CORRIDOR_SWING_DEAD, swing)
    swing = CORRIDOR_SWING * swing
    swing = max(-CORRIDOR_SWING_MAX, min(CORRIDOR_SWING_MAX, swing))
    return -math.tan(swing) * forward


def path_obstacle(scan, curvature):
    """Obstacles for one scan, with held always False.

    The corridor has the car's own width rather than a fixed angle: the old
    +/-15 degree sector was 5.3 m either side at 20 m and braked for kerbs,
    poles and parked cars that were never in the way.
    """
    if scan is None or len(scan.ranges) == 0:
        return CLEAR
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    angles = scan.angle_min + np.arange(ranges.size, dtype=np.float32) * scan.angle_increment
    keep = (np.isfinite(ranges) & (ranges >= scan.range_min)
            & (ranges <= scan.range_max) & (np.cos(angles) > 0.0))
    if not keep.any():
        return CLEAR
    ranges, angles = ranges[keep], angles[keep]
    forward = ranges * np.cos(angles)
    lateral = ranges * np.sin(angles)        # positive to the left

    near = (forward > MIN_FORWARD) & (forward <= OBSTACLE_LOOK)
    centre = corridor_centre(forward, curvature)
    corridor = CORRIDOR_HALF + CORRIDOR_FLARE * forward
    blocking = near & (np.abs(lateral - centre) <= corridor)

    # The wider brake-only band. Read before the corridor test returns, so
    # something beside the corridor still slows us even when nothing is in it.
    watching = near & (forward <= WATCH_RANGE) & (np.abs(lateral - centre) <= WATCH_HALF)
    watch = float(forward[watching].min()) if watching.any() else math.inf

    if not blocking.any():
        return Obstacles(math.inf, None, False, watch)
    order = np.flatnonzero(blocking)
    hit = int(order[int(np.argmin(forward[order]))])
    distance = float(forward[hit])

    # Walk out from the ray that found it while the range keeps stepping
    # smoothly, so the body's own width is what gets measured and the
    # road showing past its edge is not counted as part of it.
    lo = hi = hit
    while lo > 0 and abs(float(forward[lo - 1] - forward[lo])) <= SAME_OBJECT:
        lo -= 1
    while hi + 1 < forward.size and abs(float(forward[hi + 1] - forward[hi])) <= SAME_OBJECT:
        hi += 1
    right_edge = float(lateral[lo:hi + 1].min())
    left_edge = float(lateral[lo:hi + 1].max())

    # The next thing out beyond each edge, at a range worth minding: a
    # kerb, a wall, or the second car of a queue two abreast.
    beside = near & (forward <= distance + 4.0)
    outer_right = beside & (lateral < right_edge)
    outer_left = beside & (lateral > left_edge)
    gap_right = (right_edge - float(lateral[outer_right].max())
                 if outer_right.any() else SIDE_LIMIT)
    gap_left = (float(lateral[outer_left].min()) - left_edge
                if outer_left.any() else SIDE_LIMIT)

    # Left first, so an even choice goes left: the room on that side is
    # the oncoming lane, which is road, while the room on the right runs
    # out at a kerb the LiDAR may be too high to see - and leaving the
    # carriageway is the one thing that is scored against us.
    options = []
    right_target = right_edge - PASS_CLEARANCE
    left_target = left_edge + PASS_CLEARANCE
    if gap_left >= PASS_WIDTH and abs(left_target) <= SIDE_LIMIT:
        options.append((gap_left, left_target))
    if gap_right >= PASS_WIDTH and abs(right_target) <= SIDE_LIMIT:
        options.append((gap_right, right_target))
    if not options:
        # Neither side has a lane's worth of room. Before falling back on
        # the brake, see whether this body and the next one out form a gate
        # the car fits through, and aim at the middle of it.
        gate = _gate(lateral, outer_left, outer_right, left_edge, right_edge)
        return Obstacles(distance, gate, False, watch)
    # The roomier side, and on a tie the one that moves us least.
    options.sort(key=lambda option: (-option[0], abs(option[1])))
    return Obstacles(distance, float(options[0][1]), False, watch)


def _gate(lateral, outer_left, outer_right, left_edge, right_edge):
    """Middle of the widest gate the car fits through, else None.

    A cone gate is not a car to be gone round: with neither side holding
    PASS_WIDTH the brake used to be the only answer left, and lap 1 of
    trace14 crawled the first gate at 2.5 m/s. The span between two bodies
    is a way through when the car fits.
    """
    gates = []
    if outer_left.any():
        other = float(lateral[outer_left].min())
        middle = 0.5 * (left_edge + other)
        if other - left_edge >= GATE_WIDTH and abs(middle) <= SIDE_LIMIT:
            gates.append((other - left_edge, middle))
    if outer_right.any():
        other = float(lateral[outer_right].max())
        middle = 0.5 * (right_edge + other)
        if right_edge - other >= GATE_WIDTH and abs(middle) <= SIDE_LIMIT:
            gates.append((right_edge - other, middle))
    if not gates:
        return None
    # The wider gate, and on a tie the one that moves us least.
    gates.sort(key=lambda gate: (-gate[0], abs(gate[1])))
    return float(gates[0][1])


class ObstacleTracker:
    """path_obstacle() with memory.

    Keeps the obstacle while the corridor flickers off it, coasting the
    range in at our own speed, and latches the side chosen to pass it so
    the wheel is not handed a fresh decision every tick. trace14 flipped
    between a reading and nothing 32 times in 110 s, engaged and dropped
    the pass 24 times, and reversed the pass side 3 times mid-manoeuvre.
    """

    def __init__(self):
        self.track = None
        self.track_time = 0.0

    def update(self, scan, curvature, speed_mps):
        seen = path_obstacle(scan, curvature)
        now = time.monotonic()
        step = now - self.track_time if self.track_time else 0.0
        self.track_time = now
        track = self.track

        if math.isfinite(seen.distance):
            if track is not None and abs(seen.distance - track['distance']) <= TRACK_MATCH:
                track['distance'] = seen.distance
                track['seen'] = now
                if seen.pass_lateral is not None:
                    track['open'] = now        # last tick a way round was there
                    if track['side'] is None:
                        track['side'] = math.copysign(1.0, seen.pass_lateral)
                    # Committed to a side; only how far round it may change.
                    track['lateral'] = math.copysign(abs(seen.pass_lateral), track['side'])
                elif (track['lateral'] is not None
                      and now - track['open'] > PASS_DROP):
                    # The body is in plain sight and has offered no way round
                    # for PASS_DROP, so the road really has closed rather than
                    # the corridor having clipped it oddly for a tick. Drop the
                    # side: while it stands, obstacle_speed treats this as a
                    # pass and the STOP_RANGE stop never runs.
                    track['lateral'] = None
                    track['side'] = None
            else:
                side = (None if seen.pass_lateral is None
                        else math.copysign(1.0, seen.pass_lateral))
                track = {'distance': seen.distance, 'seen': now,
                         'lateral': seen.pass_lateral, 'side': side,
                         'open': now}
                self.track = track
            return seen._replace(distance=track['distance'], pass_lateral=track['lateral'])

        if track is None:
            return seen
        if now - track['seen'] > TRACK_HOLD:
            self.track = None
            return seen
        # Unseen, but the car still closes the gap: coast it in at our speed.
        track['distance'] -= max(speed_mps, 0.0) * step
        if track['distance'] <= TRACK_PASSED:
            self.track = None
            return seen
        return Obstacles(track['distance'], track['lateral'], True, seen.watch)
