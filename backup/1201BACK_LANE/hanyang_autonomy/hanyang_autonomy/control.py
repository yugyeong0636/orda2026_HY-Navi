"""Steering law and speed law.

SteeringController keeps the loop's own state (the smoothed measurement,
the integral, the derivative window); the speed functions are stateless and
are applied in order, each one only ever a further cap on the last:

    lane_speed -> obstacle_speed -> watch_speed -> the light hold in lights.py

Why each gain is the number it is lives in tuning.py next to the value.
"""
import collections
import math
import time

from .tuning import *


class SteeringController:
    """PD + I on the lane error, with curvature and pass-angle feedforward.

    Used twice per tick and in this order: observe() takes the frame's
    measurement, then the curvature it exposes aims the LiDAR corridor, and
    command() turns the result into a wheel angle once the pass angle that
    corridor produced is known.
    """

    def __init__(self):
        self.lane_error = 0.0      # smoothed; coasts on the last good reading
        self.curvature = 0.0
        self.rows_seen = 0
        self.rows_found = 0
        self.raw_error = 0.0       # before smoothing, for the trace
        self.integral = 0.0
        self.suspect = 0           # frames held back as a glitch
        self.last_tick = 0.0
        self.error_history = collections.deque()

    def observe(self, road):
        """Fold one RoadReading into the smoothed error and curvature.

        Smooth before steering: a single noisy frame should not swing the
        wheel, and the D term below divides by a 50 ms tick.
        Weight by how much of the road was actually seen. Through the
        sharp right-hander about 23 s after the start the far rows drop
        out (7 rows -> 4.1) and the reading jumps to 1.296 - nearly the
        clamp - for five seconds. A reading built from half the rows
        should not move the steering as hard as a complete one.
        """
        if road.rows and self.rows_seen:
            # A single frame that disagrees this much with the last one is the
            # aim point jumping between pieces of asphalt, not the car moving:
            # at 20 Hz the car travels about 0.5 m a tick. Hold it back, and
            # take it anyway if it is still there in ERROR_JUMP_FRAMES.
            if (abs(road.error - self.raw_error) > ERROR_JUMP
                    and self.suspect < ERROR_JUMP_FRAMES):
                self.suspect += 1
                return
        self.suspect = 0
        self.rows_seen = road.rows
        self.rows_found = road.found
        self.raw_error = road.error
        if road.rows:
            confidence = float(road.rows) / len(SCAN_ROWS)
            gain = ERROR_SMOOTH * confidence
            self.lane_error += gain * (road.error - self.lane_error)
            # Curvature is filtered harder than the error: it is noisier and
            # what it measures changes more slowly. See CURVE_SMOOTH.
            self.curvature += CURVE_SMOOTH * confidence * (road.curvature
                                                           - self.curvature)

    def command(self, avoid, speed_mps, clearance=float('inf')):
        """Steering in -100..100.

        `avoid` is the pass angle in radians and `clearance` is how far the
        corridor is clear, which decides how much of the curvature term is
        still believable.
        """
        error = self.lane_error
        curvature = self.curvature

        # Rate over a window: a one-tick difference is dominated by jitter and
        # produced commands the steering rate limit could not follow.
        now = time.monotonic()
        self.error_history.append((now, error))
        while len(self.error_history) > 2 and now - self.error_history[0][0] > DERIV_WINDOW:
            self.error_history.popleft()
        old_t, old_e = self.error_history[0]
        span = now - old_t
        derivative = (error - old_e) / span if span > 1e-3 else 0.0
        derivative = max(-DERIV_CLAMP, min(DERIV_CLAMP, derivative))

        # The integral used to step by `span` - the DERIVATIVE window - which
        # tied the two together: widening the window to quieten the D term
        # would silently multiply the integral's gain by the same factor.
        # Step by the actual tick instead, so the two can be tuned apart.
        step = now - self.last_tick if self.last_tick else TICK_PERIOD
        step = max(0.0, min(step, 4.0 * TICK_PERIOD))   # ignore a stalled tick
        self.last_tick = now

        # Not while the car is stopped: the wheel cannot work the error away,
        # so it only accumulates. In trace13 the car waited six seconds behind
        # a vehicle, came away with the integral against its clamp - 30 units
        # of left lock - and drove into the kerb the moment the road cleared.
        #
        # A standstill was only the extreme of that. What this term removes is
        # a steady LATERAL OFFSET, and the only way the wheel works one away
        # is by the car travelling - so crawling behind a pedestrian at 4 m/s
        # it still banks a correction it has no way to spend, then spends it
        # all at once when the road clears. Measured over the four seconds
        # after a slow-down, on near-straight road, this term contributed a
        # mean of 18.7 units against P's 2.9, D's 5.9 and the feedforward's
        # 5.4 - more than all three together.
        # So weight the accumulation by the authority the wheel actually has.
        # Capped at 1, so at or above GAIN_REF_SPEED this is exactly what it
        # always was and only the crawl changes.
        authority = min(1.0, speed_mps / GAIN_REF_SPEED)
        if self.rows_seen and speed_mps > CREEP_SPEED:
            self.integral += error * step * authority
            self.integral = max(-INTEGRAL_CLAMP, min(INTEGRAL_CLAMP, self.integral))
        else:
            self.integral *= 0.95     # bleed off while it cannot be worked away

        bend_ff = 0.0
        if abs(curvature) > CURVE_DEADBAND:
            bend_ff = math.copysign(abs(curvature) - CURVE_DEADBAND, curvature)
        # A close obstacle manufactures curvature; do not steer on it.
        bend_ff *= curvature_trust(clearance)

        # Lateral travel per unit of steering grows with speed, so the gains
        # are scaled back to the speed they were fitted at.
        scale = GAIN_REF_SPEED / max(speed_mps, 1.0)
        scale = max(GAIN_SCALE_MIN, min(GAIN_SCALE_MAX, scale))
        steering = scale * (STEER_KP * error + STEER_KD * derivative
                            + STEER_KI * self.integral + STEER_KC * bend_ff
                            - STEER_KA * avoid)
        if abs(steering) > 100.0:     # anti-windup: stop integrating once saturated
            self.integral -= error * step * authority
            steering = max(-100.0, min(100.0, steering))
        return steering


class LaneHold:
    """Carries the lane error across a brief dropout.

    The two aim points are half a lane apart, so once the car is tracking
    lane 1 the lane law reads about zero and the drivable-area law reads
    about +0.45 - and handing the steering back and forth between them is a
    STEP of that size, in alternating directions. A step is the one thing
    the D term must not be given, and weaving is what it produces: the very
    complaint the lane law was built to answer.

    Offline on 260 recorded frames the laws swapped 36 times, a dropout in
    10 of 18 cases lasting one or two frames. Those frames are 5 ticks apart
    (diagnostics.IMAGE_EVERY), so that is an OVERSTATEMENT of the tick-level
    rate - adjacent ticks agree far better than frames five apart - and the
    true figure is for a trace with the lane columns to settle. The step
    itself is not in doubt, though, and neither is the shape of the fix.

    So a gap shorter than LANE_HOLD keeps the last lane error instead. The
    pattern is the one used already: ObstacleTracker coasts a range it has
    lost, and observe() coasts the whole reading when no row is found. This
    coasts no further than a measurement stays meaningful - laterally the
    car moves very little in a few ticks, whatever it is doing forward.
    """

    def __init__(self):
        self.error = None
        self.since = 0.0
        self.holding = False

    def apply(self, road, now=None):
        """A RoadReading whose error is the lane's, held if need be."""
        now = time.monotonic() if now is None else now
        if road.lane_rows >= LANE_MIN_ROWS:
            self.error = road.error
            self.since = now
            self.holding = False
            return road
        if self.error is None or now - self.since > LANE_HOLD:
            # Really gone, not flickering. Let the other law drive, and stop
            # claiming a lane error we no longer have any basis for.
            self.error = None
            self.holding = False
            return road
        self.holding = True
        return road._replace(error=self.error)


def curvature_trust(clearance):
    """How much of STEER_KC to keep, given what is in the corridor.

    1.0 on open road, falling to CURVE_TRUST_MIN once the obstacle fills the
    near scan rows. See the tuning.py note: at that point the curvature
    reading is measuring the obstacle, not the road, and steering on it puts
    the car into the thing it is supposed to be going round.
    """
    if not math.isfinite(clearance) or clearance >= CURVE_TRUST_RANGE:
        return 1.0
    if clearance <= CURVE_TRUST_FULL:
        return CURVE_TRUST_MIN
    span = CURVE_TRUST_RANGE - CURVE_TRUST_FULL
    fraction = (clearance - CURVE_TRUST_FULL) / span
    return CURVE_TRUST_MIN + fraction * (1.0 - CURVE_TRUST_MIN)


def pass_angle(pass_lateral, clearance):
    """Radians of steering-off-the-lane a pass wants, 0 when there is none.

    The angle that puts us PASS_CLEARANCE to its side by the time we are
    level with it. Positive is to the left, and left is negative steering,
    so STEER_KA comes off the sum in command().
    """
    if pass_lateral is None:
        return 0.0
    return math.atan2(pass_lateral, max(clearance, 2.0))


def lane_speed(error, curvature, rows, found=None):
    """Speed the lane alone allows: ease off for offset, bend, lost rows.

    `found` is how many rows saw a road run; `rows` how many could locate
    its centre. The two differ where the road is wider than the frame, and
    only the first means "the run broke up". Defaults to `rows` so a caller
    that does not distinguish them behaves as before.

    The |error| term matters more than the curvature one, since a car
    already off line is the one that runs wide. Rows lost means the
    drivable run broke up - a kerb, a narrowing, or something standing in
    the road - and the camera reports it before the LiDAR corridor does.
    """
    speed = BASE_SPEED if rows else BLIND_SPEED
    seen = rows if found is None else max(rows, found)
    lost = 1.0 - float(seen) / len(SCAN_ROWS) if rows else 0.0
    bend = min(1.0, CURVE_GAIN * abs(curvature) + ERROR_SLOW * abs(error)
               + ROWS_SLOW * lost)
    return speed - (speed - MIN_SPEED) * bend


def obstacle_speed(speed, lane, obstacles):
    """Cap `speed` for what is in the corridor. `lane` is the lane-only speed."""
    if not math.isfinite(obstacles.distance):
        return speed
    clearance = obstacles.distance

    if obstacles.pass_lateral is None:
        # Nothing to go round, so the brake is all that is left.
        if clearance <= STOP_RANGE:
            speed = 0.0
        elif clearance < BRAKE_RANGE:
            speed *= (clearance - STOP_RANGE) / (BRAKE_RANGE - STOP_RANGE)
    else:
        # Ease towards AVOID_SPEED as the gap closes. Dropping straight
        # to it at BRAKE_RANGE is what put 10.7% of trace14 at 4 m/s
        # with the pass already decided and the obstacle 20 m away.
        if clearance < BRAKE_RANGE:
            span = max(1.0, BRAKE_RANGE - PASS_SPEED_RANGE)
            ease = (clearance - PASS_SPEED_RANGE) / span
            ease = max(0.0, min(1.0, ease))
            # Hold most of the speed until the gap is actually short.
            # Easing linearly from BRAKE_RANGE put trace17 under an
            # obstacle cap for 70.7% of the lap at a mean of 48 km/h,
            # and 39.5 s of that was for things over 20 m away.
            # Squaring the shortfall keeps the late braking - about 12
            # m/s at 15 m, 6.6 at 10, AVOID_SPEED at 8 - and hands the
            # long approach back: 59 -> 67 km/h on those far ticks.
            ease = 1.0 - (1.0 - ease) ** 2
            speed = min(speed, AVOID_SPEED + ease * (speed - AVOID_SPEED))
        if clearance <= BLOCKED_STOP:
            # A side to pass on is known, so creep and steer rather
            # than stop: stopping here is what ended the last two runs.
            speed = min(speed, CRAWL_SPEED)

    if obstacles.held:
        # A coasted range is a guess, not a measurement, so it may hold
        # the car down to the pass speed but must never stop it. The
        # guess closes at our own speed and goes on closing after the
        # obstacle has in fact gone by: in trace15 it walked the cone
        # gate's range from 4.6 m down to BLOCKED_STOP and stalled the
        # car at 1.0 m between the cones, which is the one place where
        # stopping is worse than carrying on through.
        # Dropped to CRAWL_SPEED for one run while AVOID_SPEED was up
        # at 5.5, and left there by mistake after AVOID_SPEED went
        # back to 4.0. trace25 is what that cost: 19.1 s stopped at
        # obstacles and 10.9 s stuck outright, because a held track
        # now ground the car down to 1.5 m/s and it took forever to
        # clear anything. The floor is the pass speed.
        speed = max(speed, min(AVOID_SPEED, lane))
    return speed


def watch_speed(speed, watch):
    """Cap for anything close to our line, in or out of the driving corridor.

    +15 s for a pedestrian is the most expensive thing on the course, and
    the answer to one is always the brake - someone walking into the road
    walks into wherever we swerved to. This band only ever caps the speed,
    so unlike a stop it cannot deadlock.
    """
    return min(speed, WATCH_SPEED) if math.isfinite(watch) else speed


class StuckRecovery:
    """Breaks the one remaining full stop out of itself.

    A stopped car sees the same frame and the same range for ever, so the
    obstacle-with-no-way-round stop has to break itself. Creeping with
    extra lock toward whichever side was last thought passable turns a dead
    run into a slow one; if it really is a wall, 1.5 m/s into it costs
    nothing the stop was not already costing.
    """

    def __init__(self):
        self.stopped_since = 0.0

    def apply(self, speed, steering, pass_lateral, avoid, light_hold):
        # A red light is not being stuck, and the timer must not run while we
        # are legitimately held at the line.
        if speed > 0.0 or light_hold:
            self.stopped_since = 0.0
            return speed, steering
        if not self.stopped_since:
            self.stopped_since = time.monotonic()
        elif time.monotonic() - self.stopped_since > STUCK_TIME:
            speed = CRAWL_SPEED
            side = pass_lateral or avoid or 1.0
            steering -= math.copysign(STUCK_STEER, side)
            steering = max(-100.0, min(100.0, steering))
        return speed, steering
