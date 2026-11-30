"""The start line and any lamp after it: wait, roll up, stop, go.

Everything that remembers something about a lamp lives here, because all of
it is latching behaviour: whether we have ever been released, and whether we
are now standing on the line.
"""
import time

from .tuning import *


class TrafficLightGate:
    """Holds the car for a red, and holds it at the line rather than short of it.

    Wait for an actual green before the first move (v2 penalises leaving
    early by +10 s), then stop again for any red or yellow ahead. The
    timeout only exists so an unreadable lamp cannot strand us forever.
    """

    def __init__(self):
        self.launched = False      # set once green has actually been seen
        self.at_line = False       # held at the stop line until a green shows
        self.light = '-'           # last classified lamp state, for telemetry
        self.hold = True           # start line: assume we must wait
        self.start_time = time.monotonic()

    def apply(self, lamp, speed, lane):
        """Cap `speed` for the lamp and update the hold. `lane` is lane-only speed."""
        state = lamp.state
        self.light = state or '-'
        if not self.launched:
            if state == 'green':
                self.launched = True
            elif state is None and time.monotonic() - self.start_time > LAUNCH_TIMEOUT:
                self.launched = True
        if state == 'green':
            self.at_line = False          # the lamp that held us has let us go
        self.hold = (not self.launched) or state in ('red', 'yellow') or self.at_line
        if not self.hold:
            return speed
        if not self.launched:
            return 0.0
        # Roll up to the line and stop on it rather than wherever the
        # lamp was first read. Once we are there the hold latches: at
        # the line the lamp is near the top of the frame and the next
        # metre takes it out of view altogether, and losing sight of a
        # red is not permission to cross it.
        near = self.nearness(lamp)
        if self.at_line or near >= 0.98:
            self.at_line = True
            return 0.0
        return min(speed, lane * (1.0 - near))

    @staticmethod
    def nearness(lamp):
        """0 at LAMP_FAR_ROW, 1 on the line. The lamp rising is our range gauge."""
        if lamp.row is None:
            return 0.0
        near = (LAMP_FAR_ROW - lamp.row) / float(LAMP_FAR_ROW - LAMP_STOP_ROW)
        near = max(0.0, min(1.0, near))
        return 1.0 if lamp.area >= LAMP_STOP_AREA else near
