"""Which lap we are on, from the speed feedback and the start/finish checker.

The simulator gives us nothing to ask: the qualifier README is explicit -
"odometry, IMU, 랩, 정답 위치, 채점 토픽, /clock은 제공하지 않습니다". The
HUD knows the lap; we do not. So it has to be inferred from the two signals
we do have, and neither is trustworthy on its own:

  the odometer   /orda/vehicle/speed integrated over the tick. Repeatable
                 to about 2% lap to lap (see LAP_LENGTH), but it is dead
                 reckoning: a recovery, a different line or a slipping
                 wheel all walk it off, and nothing ever puts it back.
  the checker    the painted band across the road at the gantry, which
                 painted_band() already measures every tick. Unmistakable
                 where it is real - 53-89 rows against 34 for the widest
                 zebra crossing - but it also fires in places that are not
                 the gantry at all. That is the whole lesson of the XWALK
                 note in tuning.py, and it is not repeated here.

Together they cover each other. The checker is believed only inside a
window of distance where the line can actually be, which is what makes a
stray detection harmless; and the odometer rolls the lap over by itself if
the checker is never seen, which is what makes a missed one harmless. When
the checker IS seen in the window it snaps the odometer back onto the
course, so the drift does not accumulate from lap 1 into lap 2.

COUNTING ONLY. Nothing in the node steers, brakes or routes on the lap
number: it goes to the status line and the trace so it can be scored
against whole runs first. The cone section is the reason this exists - it
opens on lap 2 - but the gate for driving it is a lap number that has been
seen to be right on a lap, not one that looks right here.
"""
import math
import time

from .tuning import *


class LapTracker:
    """Lap number (1-based) and how far into it we are, in metres.

    Call update() once a tick, after the frame has been read. `lap` counts
    on past the last lap of the race - 3 means the finish line has gone by
    - because capping it would hide a miscount rather than show it.
    """

    def __init__(self):
        self.lap = 1
        self.distance = 0.0        # m since the start line, best estimate
        self.total = 0.0           # m since the node started; never reset
        self.synced = False        # checker already seen this lap
        self.sightings = 0         # checkers believed, for the status line
        self.source = '-'          # what rolled the last lap: band / odo
        self.last = 0.0            # monotonic stamp of the previous tick

    def update(self, speed_mps, band, now=None):
        """Advance by one tick; returns the lap number.

        `band` is painted_band()'s row count for this frame. A stopped car
        contributes nothing, so the light hold and the red at the gantry
        cost the odometer nothing.
        """
        now = time.monotonic() if now is None else now
        step = now - self.last if self.last else TICK_PERIOD
        step = max(0.0, min(step, 4.0 * TICK_PERIOD))   # ignore a stalled tick
        self.last = now

        if math.isfinite(speed_mps) and speed_mps > 0.0:
            moved = speed_mps * step
            self.distance += moved
            self.total += moved

        # The checker, once a lap, and only where the line can be. The band
        # keeps firing for as long as it is in frame - several seconds if a
        # red holds us on it - so the first sighting latches and the rest
        # are ignored; otherwise the snap below would peg the odometer.
        if (not self.synced and band >= LAP_BAND_RUN
                and self.distance >= LAP_SYNC_MIN):
            self.synced = True
            self.sightings += 1
            # Seen from LAP_BAND_LEAD short of the line, so this is where
            # we are now, not where the lap ends.
            self.distance = LAP_LENGTH - LAP_BAND_LEAD

        # Rolling over. With the checker seen, the line is LAP_LENGTH away
        # and we know it. Without one, the odometer is on its own and is
        # given the extra LAP_ODO_MAX - LAP_LENGTH to find the checker
        # before it gives up and rolls the lap by distance alone: a lap
        # with a recovery in it can run 50 m long, and rolling at the
        # nominal length would hand lap 2 over while still on lap 1.
        if self.distance >= (LAP_LENGTH if self.synced else LAP_ODO_MAX):
            self.lap += 1
            self.source = 'band' if self.synced else 'odo'
            self.distance -= LAP_LENGTH     # keep the tick's overshoot
            self.synced = False
        return self.lap
