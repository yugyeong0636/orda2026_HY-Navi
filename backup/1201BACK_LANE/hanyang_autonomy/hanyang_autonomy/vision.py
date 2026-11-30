"""Camera: where the drivable road is, and what the traffic lamp is doing.

Pure functions over one decoded frame - nothing here keeps state between
frames or knows about the vehicle, so a frame saved off disk can be fed
straight in while tuning the thresholds in tuning.py.
"""
import collections

import cv2
import numpy as np

from .tuning import *

# error: fraction of ERROR_SCALE_PX the road centre sits to the right of us.
# curvature: far-row error minus near-row error, the only bend signal we have.
# rows: how many of SCAN_ROWS produced an aim point, i.e. how much to trust it.
# yellow_x: centre-line pixel at YELLOW_REPORT_ROW, for the trace only.
# edges: ((row, start, stop), ...) for the rows that produced an aim point.
# Only diagnostics read it - the driving uses error/curvature/rows - but it is
# what a calibration needs: the column where the drivable run is cut at a row
# whose ground distance the LiDAR can measure at the same moment.
# rows:  rows that produced an aim point - how much was actually measured.
# found: rows where a road run was found at all, including those dropped for
#        being clipped at both frame edges. The speed law wants this one: its
#        point is "the run broke up, something is in the way", and a row that
#        saw plenty of road but too much of it to locate its centre is the
#        opposite of that.
# lane_rows: rows that measured the whole carriageway and so could place a
#        lane centre. 0 means the error below is the old drivable-area aim
#        point, not a lane - the one number that says which law was driving.
RoadReading = collections.namedtuple('RoadReading',
                                     'error curvature rows yellow_x edges found lane_rows')
RoadReading.__new__.__defaults__ = ((), 0, 0)
# state: 'red' / 'yellow' / 'green' / None. row and area are set whenever a
# lamp-shaped blob was found, even when its hue could not be classified, so
# the approach to the line still has a distance gauge on an unreadable lamp.
LampReading = collections.namedtuple('LampReading', 'state row area')

NO_ROAD = RoadReading(0.0, 0.0, 0, float('nan'), (), 0)
NO_LAMP = LampReading(None, None, 0)


def decode_rgb(msg):
    """Image message -> (h, w, 3) uint8 RGB, honouring row stride."""
    if msg.encoding != 'rgb8':
        return None
    flat = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    rows = flat.reshape(msg.height, msg.step)
    trimmed = rows[:, :msg.width * 3]
    return np.ascontiguousarray(trimmed).reshape(msg.height, msg.width, 3)


def mask_runs(mask, min_len, gap=0):
    """Runs of a 1-D boolean mask, bridging gaps of at most `gap` pixels."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > gap + 1)
    out = []
    start = 0
    for stop in list(breaks) + [idx.size - 1]:
        seg = idx[start:stop + 1]
        if seg.size >= min_len:
            out.append((int(seg[0]), int(seg[-1])))
        start = stop + 1
    return out


def pick_run(runs, anchor, max_dist=None):
    """The run containing anchor, else the nearest one within max_dist.

    Without the distance limit a row with no real road in reach latches onto
    whatever dark sliver is nearest: in the corner that kept throwing the car
    off, y=270 jumped to a 56 px strip at x=0 and y=230 jumped back to x=408,
    345 px away. The aim point is better left unset for that row.
    """
    for start, stop in runs:
        if start <= anchor <= stop:
            return start, stop
    if not runs:
        return None
    best = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - anchor))
    if max_dist is not None and abs(0.5 * (best[0] + best[1]) - anchor) > max_dist:
        return None
    return best


def road_mask(hsv_band):
    """Road-coloured pixels across one band of rows, collapsed to 1-D.

    Asphalt is dark and nearly grey; grass, kerbs, buildings and cones are
    not. The second term is that same asphalt inside a building's shadow,
    where it is lit by the blue sky alone and so takes the sky's colour -
    see SHADOW_MAX_V in tuning.py for why that term has to be there.
    """
    sat = hsv_band[..., 1].min(axis=0)          # darkest/greyest of the band
    val = hsv_band[..., 2].min(axis=0)
    hue = np.median(hsv_band[..., 0], axis=0)   # a band min means nothing on hue
    return (((val <= ROAD_MAX_V) & (sat <= ROAD_MAX_S))
            | ((val <= SHADOW_MAX_V) & (sat <= SHADOW_MAX_S)
               & (hue >= SHADOW_HUE[0]) & (hue <= SHADOW_HUE[1])))


def expected_width(row):
    """How wide the road is, in pixels, at this scan row. See tuning.py."""
    return max(0.0, ROAD_WIDTH_SLOPE * (row - HORIZON_ROW))


def road_centre(row, start, stop, width):
    """Centre of the ROAD at this row, or None when the row cannot say.

    A run that reaches a frame edge is cut by the camera, not by the road, so
    its midpoint is not the road's. With one edge visible the measured width
    of the road at this row puts the centre back; with neither visible the
    row carries no lateral information at all and has to be dropped, because
    its midpoint sits at the image centre however far off-line the car is.
    """
    expected = expected_width(row)
    left_cut = start <= EDGE_MARGIN
    right_cut = stop >= width - 1 - EDGE_MARGIN
    if left_cut and right_cut:
        return None
    if right_cut:
        return start + 0.5 * expected
    if left_cut:
        return stop - 0.5 * expected
    return 0.5 * (start + stop)


def lane_target(row, start, stop, width, fraction):
    """Pixel of a lane centre at this row, or None when the row cannot say.

    Speaks only on complete, corroborated evidence: both edges of the run
    inside the frame, and a measured width that matches what the row's
    distance predicts. Either test failing means the run is not the whole
    carriageway - clipped by the camera, or cut short by a kerb, a shadow or
    a stopped car - and a quarter of the wrong width is not a lane.
    """
    if start <= EDGE_MARGIN or stop >= width - 1 - EDGE_MARGIN:
        return None
    expected = expected_width(row)
    if expected <= 0.0:
        return None
    measured = float(stop - start)
    if abs(measured - expected) > LANE_WIDTH_TOL * expected:
        return None
    return start + fraction * measured


def lane_agreement(errors):
    """The lane error the rows agree on, or None if they do not agree.

    A median, so one row reading a merged blob cannot drag the aim point:
    that tail is 10% of recorded ticks. Two rows have no median worth the
    name, so they must instead agree outright.
    """
    if len(errors) < LANE_MIN_ROWS:
        return None
    if len(errors) == 2 and abs(errors[0] - errors[1]) > LANE_SPREAD_MAX:
        return None
    ordered = sorted(errors)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def centre_line_x(hsv_full, row, height, anchor):
    """Centre-line pixel near the anchor, or nan. For the trace only.

    Measured against the aim point the row below produced, so a dash on the
    far side of the road is not mistaken for ours.
    """
    lo = max(0, row - YELLOW_ROW_BAND)
    hi = min(height, row + YELLOW_ROW_BAND + 1)
    mask = cv2.inRange(hsv_full[lo:hi], np.array(YELLOW_LO, np.uint8),
                       np.array(YELLOW_HI, np.uint8)).max(axis=0) > 0
    runs = mask_runs(mask, 3, 6)
    if not runs:
        return float('nan')
    best = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - anchor))
    mid = 0.5 * (best[0] + best[1])
    return mid if abs(mid - anchor) <= YELLOW_NEAR else float('nan')


def road_offset(rgb):
    """Steering error from the drivable area, as a RoadReading.

    Walks the scan rows bottom-up, following the run of road-coloured
    pixels the vehicle sits in. A positive error means the aim point is
    right of the vehicle.

    lane_target() below can place a lane centre instead, and it is NOT
    used - driven, it was worse on every measure that matters. See the note
    at LANE_FRACTION in tuning.py.
    """
    hsv_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    height = rgb.shape[0]
    yellow_x = float('nan')        # stale values would misread the trace
    anchor = IMAGE_CENTRE
    near, far = [], []
    edges = []
    rows_used = 0
    rows_found = 0

    for row in SCAN_ROWS:
        lo = max(0, row - BAND)
        hi = min(height, row + BAND + 1)
        if lo >= hi:
            continue

        run = pick_run(mask_runs(road_mask(hsv_full[lo:hi]), MIN_ROAD_RUN, GAP_MERGE),
                       anchor, RUN_MAX_DIST)
        if run is None:
            continue
        start, stop = run

        if stop - start < MIN_ROAD_RUN:
            continue
        rows_found += 1

        # A run wider than one lane spans the oncoming side too, so its
        # centre is not where we drive. Keep the aim point near the one
        # the row below produced instead of chasing the blob centre.
        # road_centre() below reconstructs a clipped row's true centre, and
        # it is NOT used: driven, it made the error worse, not better.
        # Offline on recorded frames it looked right - the near rows started
        # reporting a real magnitude (median |error| 0.034 -> 0.281) and
        # agreed with the far rows far better (correlation +0.40 -> +0.70).
        # In closed loop the lateral error got worse (median 0.144 -> 0.231,
        # std 0.197 -> 0.346) and the corridor spent 37.6 s of the lap
        # occupied against 25.0. The reconstruction trusts the one visible
        # edge to be the road's; when it is a shadow line or a kerb instead,
        # a row that used to say nothing now says something large and wrong.
        # The clipping it addresses is real (see HORIZON_ROW in tuning.py) -
        # the answer has to come from a measurement that fits in the frame.
        centre = 0.5 * (start + stop)
        centre = max(anchor - ANCHOR_SLEW, min(anchor + ANCHOR_SLEW, centre))
        centre = max(float(start), min(float(stop), centre))

        if row == YELLOW_REPORT_ROW:
            yellow_x = centre_line_x(hsv_full, row, height, anchor)
        # The anchor keeps following the MIDDLE of the run, so which piece of
        # road we are in stays a stable question; only where we sit inside it
        # moves with the bias below.
        anchor = centre
        edges.append((row, int(start), int(stop)))
        rows_used += 1
        # Left of the middle of the drivable area, whatever paint crosses it.
        # The middle keeps the most room before the car could leave the
        # carriageway - the only thing actually scored - and the bias trades
        # part of that for the inside of a course that turns left. See
        # LANE_BIAS; at 0 this is the middle again.
        bias = max(0.0, min(LANE_BIAS_MAX, LANE_BIAS))
        aim = centre - bias * (centre - float(start))
        # Fixed scale, not the run width: a narrow run (road half hidden by
        # a kerb or a stopped car) would otherwise blow the error up to 6+.
        entry = (aim - IMAGE_CENTRE) / ERROR_SCALE_PX
        entry = max(-ERROR_CLAMP, min(ERROR_CLAMP, entry))
        # Every used row must land in a bucket, or both averages can come
        # back empty while rows_used > 0 and the error becomes None.
        if row >= NEAR_ROW:
            near.append(entry)
        else:
            far.append(entry)

    if rows_used == 0:
        return NO_ROAD._replace(found=rows_found)
    near_err = sum(near) / len(near) if near else None
    far_err = sum(far) / len(far) if far else None
    if near_err is None:
        error, curvature = far_err, 0.0
    elif far_err is None:
        error, curvature = near_err, 0.0
    else:
        error = FAR_WEIGHT * far_err + (1.0 - FAR_WEIGHT) * near_err
        curvature = far_err - near_err

    return RoadReading(float(error), float(curvature), rows_used, yellow_x,
                       tuple(edges), rows_found)


def _lamp_blob(hsv, value):
    """((area, label, x, y, w, h) or None, label image) for the frame top.

    Shape alone is not enough - a red building wall passes every size test -
    so the ring of pixels around the blob has to be the near-black housing
    that a real lamp is set in.
    """
    mask = cv2.inRange(hsv, np.array(LAMP_SAT_LO, np.uint8), np.array(LAMP_SAT_HI, np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    height, width = value.shape
    best = None
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if not LAMP_AREA[0] <= area <= LAMP_AREA[1] or w == 0 or h == 0:
            continue
        if not LAMP_ASPECT[0] <= w / float(h) <= LAMP_ASPECT[1]:
            continue
        if area / float(w * h) < LAMP_FILL:
            continue
        # A lamp is set in a near-black housing; a painted wall is not.
        x0, y0 = max(0, x - HOUSING_PAD), max(0, y - HOUSING_PAD)
        x1, y1 = min(width, x + w + HOUSING_PAD), min(height, y + h + HOUSING_PAD)
        ring = (value[y0:y1, x0:x1].astype(np.int32).sum()
                - value[y:y + h, x:x + w].astype(np.int32).sum())
        ring_px = (y1 - y0) * (x1 - x0) - w * h
        if ring_px <= 0 or ring / float(ring_px) > HOUSING_MAX_V:
            continue
        if best is None or area > best[0]:
            best = (area, i, x, y, w, h)
    return best, labels


def light_state(rgb):
    """LampReading for the nearest lamp; state is None when unreadable.

    Hue is classified by counting pixels per band rather than averaging:
    red sits on both sides of the 0/180 wrap, so its mean is meaningless.
    """
    top = rgb[:LAMP_ROW_MAX]
    hsv = cv2.cvtColor(top, cv2.COLOR_RGB2HSV)
    value = hsv[..., 2]
    best, labels = _lamp_blob(hsv, value)
    if best is None:
        return NO_LAMP

    area, index, x, y, w, h = best
    # How far up the frame it sits, and how big it is: our range gauge.
    row, area = int(y), int(area)
    hue = hsv[y:y + h, x:x + w, 0][labels[y:y + h, x:x + w] == index]
    if hue.size == 0:
        return LampReading(None, row, area)
    red = sum(int(((hue >= lo) & (hue < hi)).sum()) for lo, hi in RED_BANDS)
    yellow = int(((hue >= YELLOW_BAND[0]) & (hue < YELLOW_BAND[1])).sum())
    green = int(((hue >= GREEN_BAND[0]) & (hue < GREEN_BAND[1])).sum())
    top_count = max(red, yellow, green)
    if top_count < 0.4 * hue.size:
        return LampReading(None, row, area)
    if top_count == red:
        state = 'red'
    else:
        state = 'yellow' if top_count == yellow else 'green'
    return LampReading(state, row, area)
