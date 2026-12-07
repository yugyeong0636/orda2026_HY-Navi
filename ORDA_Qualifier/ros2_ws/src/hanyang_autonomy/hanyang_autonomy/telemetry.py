"""Logging: one status line per second, and the per-tick tuning trace.

Neither of these may ever be able to end a run, so every call here is
wrapped: an exception raised in a timer callback propagates out of
rclpy.spin and kills the node.
"""
import math
import time


def _metres(value):
    return 'inf' if math.isinf(value) else '{:.1f}'.format(value)


def status_line(rows, error, curvature, steering, command, actual, clearance,
                avoid, lamp, hold, launched, lap=1, lap_m=0.0, boom=0, boom_px=0.0):
    """The 1 Hz line, so a run can be debugged from the log alone."""
    return ('rows={} err={:+.3f} curv={:+.3f} steer={:+.1f} cmd={:.2f} actual={:.2f}'
            ' clear={} avoid={:+.3f} lamp={} hold={} launched={} lap={}@{:.0f}m'
            ' boom={}/{:.0f}px'.format(
                rows, error, curvature, steering, command, actual,
                _metres(clearance), avoid, lamp, hold, launched, lap, lap_m,
                boom, boom_px))


class Tracer:
    """Per-tick CSV for tuning. Off unless ORDA_TRACE names a file.

    The grading environment therefore writes nothing, while a tuning run
    gets 20 Hz: 1 Hz telemetry cannot tell a control oscillation from a
    jumpy measurement, and 20 Hz can.
    """

    COLUMNS = ('t,rows,raw_err,err,curv,steer,cmd,actual,clear,lamp,yellow_x,'
               'avoid,held,band,lap,lap_m,boom,boom_x,boom_px')
    ROW = ('{:.3f},{},{:+.4f},{:+.4f},{:+.4f},{:+.2f},{:.2f},{:.2f},{:.1f},{},{:.1f},'
           '{:+.4f},{},{},{},{:.1f},{},{:.1f},{:.1f}')

    def __init__(self, path, logger):
        self.file = None
        self.start = time.monotonic()
        self.flushed = 0.0
        if not path:
            return
        try:
            self.file = open(path, 'w')
            self.file.write(self.COLUMNS + '\n')
            logger.info('tracing per tick to {}'.format(path))
        except Exception as exc:
            logger.warn('trace disabled: {!r}'.format(exc))
            self.file = None

    def write(self, rows, raw_error, error, curvature, steering, command, actual,
              clearance, lamp, yellow_x, avoid, held, band=0, lap=1, lap_m=0.0,
              boom=0, boom_x=float('nan'), boom_px=0.0):
        """Append one row; never fatal, and disables itself on any failure."""
        if self.file is None:
            return
        try:
            now = time.monotonic()
            self.file.write(self.ROW.format(
                now - self.start, rows, raw_error, error, curvature, steering,
                command, actual, 999.0 if math.isinf(clearance) else clearance,
                lamp, yellow_x, avoid, 1 if held else 0, band, lap, lap_m,
                boom, boom_x, boom_px) + '\n')
            if now - self.flushed > 1.0:
                self.file.flush()
                self.flushed = now
        except Exception:
            self.file = None
