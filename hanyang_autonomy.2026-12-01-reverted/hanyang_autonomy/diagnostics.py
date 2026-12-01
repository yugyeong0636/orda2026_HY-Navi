"""Measurement only. Off unless ORDA_FRAMES names a directory.

Two things are not known about this car and both need the same recording:

  the row -> ground distance mapping
      The scan rows are picked in pixels, but what a pixel of lateral offset
      MEANS depends on how far ahead that row looks. Projecting it from the
      camera spec is not enough: a ten-pixel error in where the horizon sits
      moves the far row from 11.8 m to 17.7 m. The LiDAR measures the real
      distance, so an obstacle that cuts the drivable run at a known row
      while the LiDAR reports its range gives a (row, metres) pair directly.

  what a zebra crossing looks like here
      No recorded frame contains one - the saved runs stop before the
      pedestrian section - so there is nothing to set a threshold against.

Both come from saving the camera frame together with the run edges and the
scan, at the moments where something is actually in front of the car.

Nothing here is read by the driving. It is wrapped so a disk error cannot
end a run, and it writes nothing at all when the variable is unset, so the
grading environment never sees it.
"""
import math
import os
import time

FRAMES_PATH = os.environ.get('ORDA_FRAMES')

# An image every tick would be 20 a second and most of them identical. Save
# one when there is something to look at, and a slow background sample so
# the ordinary road is represented too.
IMAGE_EVERY = 5                   # ticks between images while something is near
BACKGROUND_EVERY = 40             # ticks between images with the road clear
INTERESTING_RANGE = 30.0          # m: something this close is worth a picture
MAX_IMAGES = 600                  # stop before the disk does


class Recorder:
    """Saves frames and per-row run edges for an offline calibration."""

    ROWS_HEADER = 't,tick,row,start,stop,clear,watch,avoid,speed,image'
    SCAN_HEADER = 't,tick,angle_deg,range_m'

    def __init__(self, path, logger):
        self.dir = None
        self.tick = 0
        self.images = 0
        self.since_image = 1 << 30      # save the first interesting tick
        self.start = time.monotonic()
        self.rows = self.scans = None
        if not path:
            return
        try:
            os.makedirs(path, exist_ok=True)
            self.dir = path
            self.rows = open(os.path.join(path, 'rows.csv'), 'w')
            self.rows.write(self.ROWS_HEADER + '\n')
            self.scans = open(os.path.join(path, 'scans.csv'), 'w')
            self.scans.write(self.SCAN_HEADER + '\n')
            logger.info('recording frames and run edges to {}'.format(path))
        except Exception as exc:
            logger.warn('frame recording disabled: {!r}'.format(exc))
            self.dir = None

    def wanted(self, clearance, watch):
        """Is this tick worth an image?

        Counted since the last one rather than by tick number: the interval
        changes as things come into range, and a modulo would then skip or
        bunch frames around the change (and never save the first tick).
        """
        near = min(clearance, watch)
        every = IMAGE_EVERY if near <= INTERESTING_RANGE else BACKGROUND_EVERY
        return self.images < MAX_IMAGES and self.since_image >= every

    def write(self, rgb, road, scan, clearance, watch, avoid, speed):
        """One tick. `road` is a RoadReading, `scan` the raw LaserScan."""
        if self.dir is None:
            return
        self.tick += 1
        try:
            now = time.monotonic() - self.start
            name = ''
            self.since_image += 1
            if self.wanted(clearance, watch) and rgb is not None:
                import cv2
                name = 'frame_{:05d}.png'.format(self.tick)
                cv2.imwrite(os.path.join(self.dir, name),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                self.images += 1
                self.since_image = 0
                self._scan(now, scan)
            for row, start, stop in road.edges:
                self.rows.write('{:.3f},{},{},{},{},{:.2f},{:.2f},{:+.4f},{:.2f},{}\n'.format(
                    now, self.tick, row, start, stop,
                    999.0 if math.isinf(clearance) else clearance,
                    999.0 if math.isinf(watch) else watch, avoid, speed, name))
            if self.tick % 20 == 0:
                self.rows.flush()
        except Exception:
            self.dir = None          # one failure is enough; never retry

    def _scan(self, now, scan):
        """The whole scan, but only on ticks that also saved an image."""
        if scan is None or not self.scans:
            return
        step = getattr(scan, 'angle_increment', 0.0)
        base = getattr(scan, 'angle_min', 0.0)
        for i, rng in enumerate(scan.ranges):
            if rng is None or not math.isfinite(rng):
                continue
            self.scans.write('{:.3f},{},{:.2f},{:.3f}\n'.format(
                now, self.tick, math.degrees(base + i * step), float(rng)))
        self.scans.flush()
