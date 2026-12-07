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
        if self.rows_seen and speed_mps > CREEP_SPEED:
            self.integral += error * step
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
            self.integral -= error * step
            steering = max(-100.0, min(100.0, steering))
        return steering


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


def pass_budget(step):
    """Radians of pass angle the wheel may be given over `step` seconds.

    The angle is worth scale * STEER_KA * angle units of wheel, and the move
    may spend PASS_RELEASE_RATE of them a second. Priced at the gain ceiling
    rather than the scale of the moment: the car is slowest exactly when it
    is nearest an obstacle, which is where the scale is highest, and pricing
    it low would hand the limiter the saturation back.
    """
    units = PASS_RELEASE_RATE * max(0.0, step)
    return units / (GAIN_SCALE_MAX * STEER_KA)


class PassLimiter:
    """Caps how fast the pass angle may move, in BOTH directions.

    pass_angle() is atan2(lateral, clearance), so it does not merely jump
    when an obstacle is dropped - it ACCELERATES as one is approached.
    Differentiating at the 2 m floor with a 1.8 m offset gives 0.25 rad per
    metre closed, and closing at AVOID_SPEED that is about 110 wheel units a
    second from the geometry alone, against a STEER_SLEW of 200. The lap's
    closest pass is where the car saw 0.4 m of clearance and the steering sat
    on its rate limit for 27 ticks.

    Ramping only the fall fixed the encounter that ends at 7.7 m (17 pinned
    ticks -> 0, in all three runs after it went in) and did nothing for the
    one that ends at 0.4 m, because there the damage is done on the way IN.
    So the same budget now governs the rise.

    A pass that cannot be steered as fast as it is asked for is not a pass
    that fails: obstacle_speed is still braking all the while, and braking is
    the response that is always available. Capping the swerve shifts a close
    encounter toward the brake, which is the safer of the two.
    """

    def __init__(self):
        self.angle = 0.0
        self.last = 0.0

    def apply(self, target, now=None):
        now = time.monotonic() if now is None else now
        step = now - self.last if self.last else TICK_PERIOD
        step = max(0.0, min(step, 4.0 * TICK_PERIOD))   # ignore a stalled tick
        self.last = now
        delta = target - self.angle
        budget = pass_budget(step)
        if abs(delta) > budget:
            delta = math.copysign(budget, delta)
        self.angle += delta
        return self.angle


def lane_speed(error, curvature, rows):
    """Speed the lane alone allows: ease off for offset, bend, lost rows.

    The |error| term matters more than the curvature one, since a car
    already off line is the one that runs wide. Rows lost means the
    drivable run broke up - a kerb, a narrowing, or something standing in
    the road - and the camera reports it before the LiDAR corridor does.
    """
    speed = BASE_SPEED if rows else BLIND_SPEED
    lost = 1.0 - float(rows) / len(SCAN_ROWS) if rows else 0.0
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
            ease = 1.0 - (1.0 - ease) 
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


def smooth_speed(held, wanted):
    """The speed target the car is actually given, from the one asked for.

    The wheel has had a filter and a rate limit on its target since the
    weave of 2026-11-29; the speed target had neither, and in a corner it
    moved 0.52-0.78 m/s EVERY TICK while the car ran 2.4-4.9 m/s below it
    (traces 121, 124, 127, 128, 133). That is the corridor sweeping the
    outside of the bend, not traffic, and obstacle_speed() turned every
    range jump straight into a new target. This gives the speed the same
    treatment: an EMA, then a cap on the change per tick.

    `held` is last tick's given target, `wanted` what the caps ask for now.

    A BRAKE IS NOT JITTER. A drop of SPEED_DROP_NOW or more - a pedestrian,
    a red light, a stopped car - is applied whole, this tick, with neither
    the filter nor the limit in the way. Smoothing may cost a little
    acceleration; it must never cost a stop.
    """
    if not math.isfinite(wanted):
        return held
    if wanted <= held - SPEED_DROP_NOW:
        return wanted
    target = held + SPEED_TARGET_SMOOTH * (wanted - held)
    return held + max(-SPEED_SLEW, min(SPEED_SLEW, target - held))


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
