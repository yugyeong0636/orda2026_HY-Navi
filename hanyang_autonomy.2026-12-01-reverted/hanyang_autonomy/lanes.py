"""Which lane to hold, and when to leave it. NOT CALLED - see tuning.py.

Driven once, in trace77, and worse on every measure that matters: wheel
movement per tick 2.01 -> 3.43, the lap 75.1 s -> 90.9 s. The note at
LANE_FRACTION in tuning.py has the figures and the mechanism. Kept because
the measurement under it stands and the fault was in handing the steering
between two laws, not in the lane itself.

Lane 1 - the left-hand one - is the line to keep. It is the inside of a
course that turns left, and a pass out of it moves toward the middle of the
carriageway rather than off its edge, which matters because leaving the
carriageway is the one thing this event scores against us.

Why a lane target rather than the pass angle already in control.py:

    pass_angle() steers off the lane for as long as an obstacle is in the
    corridor, so the centring term and the avoidance term pull against each
    other for the whole approach and the car weaves. A lane change is a move
    of the SETPOINT: it happens once, and the steering settles onto it the
    way it settles onto anything else. The two must not both run, or the
    angle is added on top of a target that has already moved - so a planner
    holding lane 2 for an obstacle suppresses the angle for that obstacle.

The sizes agree, which is a useful check rather than a coincidence: a lane
change moves the car a full lane, ROAD_WIDTH/2 = 3.735 m, where the pass
angle aims for PASS_CLEARANCE = 1.8 m from our centre line to the obstacle.
The lane change clears it by more than the angle was asking for.

This keeps time, so it is the one piece here with state, and it is
deliberately slow to change its mind: LANE_CHANGE_HOLD is a floor on how
long it stays anywhere, and the return waits for a wholly clear corridor.
"""
import math
import time

from .tuning import *


class LanePlanner:
    """Lane 1 by default; lane 2 while something is in lane 1.

    `lane` is what vision.road_offset() aims at. The planner never reads the
    camera: the corridor it is given is already the corridor of the lane we
    are in, so an obstacle in it is an obstacle in our lane, and no second
    detector is needed to work out which lane the obstacle occupies.
    """

    def __init__(self):
        self.lane = 1
        self.changed = 0.0          # when the lane last changed
        self.clear_since = 0.0      # when the corridor last became empty
        self.changes = 0            # for the trace

    def update(self, obs, now=None):
        """Fold one tick of corridor into the lane choice. Returns the lane."""
        now = time.monotonic() if now is None else now
        if not self.changed:
            self.changed = now
        settled = now - self.changed >= LANE_CHANGE_HOLD
        # Anything at all, a coasted range included. Used for the RETURN test,
        # where a held track still means "the thing we passed may be beside
        # us", and treating that as clear would steer back into it.
        tracked = math.isfinite(obs.distance)

        if self.lane == 1:
            self.clear_since = 0.0
            # Move only when the room is on the RIGHT. Lane 1's left is the
            # edge of the carriageway, so a left pass out of it is the one
            # manoeuvre that could put us off the road; with no room right
            # the answer is the brake, which obstacle_speed already applies.
            room_right = obs.pass_lateral is not None and obs.pass_lateral < 0.0
            if (tracked and obs.distance <= LANE_CHANGE_RANGE
                    and room_right and settled):
                self._commit(2, now)
        else:
            if tracked:
                self.clear_since = 0.0
            else:
                if not self.clear_since:
                    self.clear_since = now
                elif now - self.clear_since >= LANE_RETURN_HOLD and settled:
                    self._commit(1, now)
        return self.lane

    def _commit(self, lane, now):
        self.lane = lane
        self.changed = now
        self.clear_since = 0.0
        self.changes += 1

    def suppresses_pass(self, obs):
        """Is the lane target already doing this obstacle's avoidance?

        Only for the obstacle the change was made for - something whose room
        is on the right. A second body with room only on the LEFT is one the
        lane target is not handling, so the pass angle has to run for it,
        and this says so by returning False.
        """
        return (self.lane == 2 and obs.pass_lateral is not None
                and obs.pass_lateral < 0.0)
