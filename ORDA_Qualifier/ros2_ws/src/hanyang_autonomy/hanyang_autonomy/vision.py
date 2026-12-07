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
RoadReading = collections.namedtuple('RoadReading', 'error curvature rows yellow_x')
# bands: alternating red/white stripes counted up the post, 0 for no post.
# x: the post's centre column; width: how many columns carry the stripes.
# top: the topmost row of the stripes; band_px: the median stripe height,
# which grows as the post is approached and is the only range gauge the
# camera has for it.
BoomReading = collections.namedtuple('BoomReading', 'bands x width top band_px')
# state: 'red' / 'yellow' / 'green' / None. row and area are set whenever a
# lamp-shaped blob was found, even when its hue could not be classified, so
# the approach to the line still has a distance gauge on an unreadable lamp.
LampReading = collections.namedtuple('LampReading', 'state row area')

NO_ROAD = RoadReading(0.0, 0.0, 0, float('nan'))
NO_LAMP = LampReading(None, None, 0)
NO_BOOM = BoomReading(0, float('nan'), 0, 0, 0)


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
    pixels the vehicle sits in. A positive error means the road centre is
    right of the vehicle.
    """
    hsv_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    height = rgb.shape[0]
    yellow_x = float('nan')        # stale values would misread the trace
    anchor = IMAGE_CENTRE
    near, far = [], []
    rows_used = 0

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

        # A run wider than one lane spans the oncoming side too, so its
        # centre is not where we drive. Keep the aim point near the one
        # the row below produced instead of chasing the blob centre.
        centre = 0.5 * (start + stop)
        centre = max(anchor - ANCHOR_SLEW, min(anchor + ANCHOR_SLEW, centre))
        centre = max(float(start), min(float(stop), centre))

        if row == YELLOW_REPORT_ROW:
            yellow_x = centre_line_x(hsv_full, row, height, anchor)
        # The anchor keeps following the MIDDLE of the run, so which piece of
        # road we are in stays a stable question; only where we sit inside it
        # moves with the bias below.
        anchor = centre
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
        return NO_ROAD
    near_err = sum(near) / len(near) if near else None
    far_err = sum(far) / len(far) if far else None
    if near_err is None:
        error, curvature = far_err, 0.0
    elif far_err is None:
        error, curvature = near_err, 0.0
    else:
        error = FAR_WEIGHT * far_err + (1.0 - FAR_WEIGHT) * near_err
        curvature = far_err - near_err
    return RoadReading(float(error), float(curvature), rows_used, yellow_x)


def painted_band(rgb):
    """Rows of paint lying across the carriageway ahead, 0 for none.

    The zebra crossing and the checker at the start/finish gantry both read
    as a band of bright, barely-coloured pixels spanning the middle of the
    road. The caller compares the result with XWALK_RUN; the count is
    returned rather than a flag so the trace can show how strong it was.

    The asphalt gate matters more than the paint test: without it the cone
    field's grass and the red-and-white barrier score higher than the bands
    do. A pedestrian standing ON the crossing must not suppress it - that is
    the case this exists for - so nothing here looks at what is above the
    band.
    """
    height, width = rgb.shape[:2]
    # Slice before converting: this runs every tick, and the strip is an
    # eighth of the frame.
    band = rgb[XWALK_ROW_LO:min(XWALK_ROW_HI, height),
               int(XWALK_X_LO * width):int(XWALK_X_HI * width)]
    if band.size == 0:
        return 0
    strip = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    value, sat = strip[..., 2], strip[..., 1]
    road = (value <= ROAD_MAX_V) & (sat <= ROAD_MAX_S)
    if road.mean() < XWALK_MIN_ROAD:
        return 0
    paint = ((value > XWALK_MIN_V) & (sat < XWALK_MAX_S)).mean(axis=1)
    best = run = 0
    for fraction in paint:
        run = run + 1 if fraction >= XWALK_FRAC else 0
        best = max(best, run)
    return int(best)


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


def _stripe_chain(column):
    """Longest run of ADJACENT alternating red/white bands in one column.

    Returns (bands, heights, top). Adjacency is the whole trick: the post
    is red|white|red|white with nothing in between, while a barricade seen
    end-on or a brick wall with white window bands gives the same colours
    with gaps of something else between them. Allowing those gaps found
    7-band "posts" in the cone field; requiring adjacency does not.
    """
    edges = np.flatnonzero(np.diff(column)) + 1
    bounds = np.concatenate(([0], edges, [column.size]))
    kinds = column[bounds[:-1]]
    lengths = np.diff(bounds)
    best_n, best = 0, []
    run = []
    for kind, start, length in zip(kinds, bounds[:-1], lengths):
        if kind and BOOM_BAND_PX[0] <= length <= BOOM_BAND_PX[1]:
            if run and run[-1][0] != kind:
                run.append((kind, start, length))
            else:
                run = [(kind, start, length)]
        else:
            run = []
        if len(run) > best_n:
            best_n, best = len(run), list(run)
    if not best:
        return 0, [], 0
    return best_n, [int(r[2]) for r in best], int(best[0][1])


def boom_post(rgb):
    """The red-and-white striped post at the cone entrance, or NO_BOOM.

    VERTICAL ONLY, and that is the point. The boom lies across the
    entrance on lap 1 and stands up on lap 2, so a striped bar lying
    horizontally is the way in being shut. The stripes are counted DOWN A
    SINGLE COLUMN, and a horizontal bar puts one colour in each column -
    it cannot reach BOOM_BANDS however close or thick it is.

    The post is otherwise the one thing at that junction that cannot be
    confused with the course: a narrow column of evenly spaced red and
    white bands standing well above the horizon. The cones beside it are
    the same two colours and the barricade across the entrance is the
    same two colours, which is why the test is the pattern and not the
    colour - see the BOOM_* notes in tuning.py for what each number was
    measured against.
    """
    band = rgb[:BOOM_ROW_MAX]
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    hue, sat, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((hue <= BOOM_RED_HUE) | (hue >= 180 - BOOM_RED_HUE))
           & (sat > BOOM_RED_MIN_S) & (value > BOOM_RED_MIN_V))
    white = (sat < BOOM_WHITE_MAX_S) & (value > BOOM_WHITE_MIN_V)

    # Only columns holding enough of BOTH colours can carry the stripes,
    # and on the recorded frames that is 8 columns of 640 on average. The
    # chain below is a Python loop, so it only ever sees those.
    candidates = np.flatnonzero((red.sum(axis=0) >= BOOM_MIN_PIXELS)
                                & (white.sum(axis=0) >= BOOM_MIN_PIXELS))
    if candidates.size == 0:
        return NO_BOOM

    labels = np.where(red, 2, np.where(white, 1, 0)).astype(np.int8)
    found = {}
    for x in candidates:
        bands, heights, top = _stripe_chain(labels[:, x])
        if bands >= BOOM_BANDS:
            found[int(x)] = (bands, heights, top)
    if not found:
        return NO_BOOM

    # Adjacent qualifying columns are one post. The widest group is not
    # wanted here, the strongest is: take the column with the most bands
    # and measure the post around it.
    best_x = max(found, key=lambda x: (found[x][0], -abs(x - IMAGE_CENTRE)))
    lo = hi = best_x
    while lo - 1 in found:
        lo -= 1
    while hi + 1 in found:
        hi += 1
    width = hi - lo + 1
    if width > BOOM_MAX_WIDTH:          # a wall, not a post
        return NO_BOOM
    bands, heights, top = found[best_x]
    inner = heights[1:-1] if len(heights) > 2 else heights
    return BoomReading(bands, 0.5 * (lo + hi), width, top,
                       float(np.median(inner)))
