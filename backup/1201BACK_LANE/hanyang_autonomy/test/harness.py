"""Run the node without ROS, on frames and scans we make up.

Three things are needed to tick the node in a plain pytest process:

  install_fake_ros()  puts stand-ins for rclpy and the message packages in
                      sys.modules, so main_node imports and its Node base
                      class does nothing. Must be called before the import.
  Clock               pins time.monotonic, so the derivative window, the
                      launch timeout and the stuck timer advance by exactly
                      one tick per tick and a run is reproducible.
  scenario()          the fixed 230-tick course below: a red light at the
                      line, a green, open road, a wall, a cone gate.

Nothing here pokes at node internals - the scenario drives every branch
through the sensors, the way the simulator would.
"""
import math
import time
import types
import sys

import numpy as np

HEIGHT, WIDTH = 360, 640
TICK = 0.05


# ------------------------------------------------------------------ clock
class Clock:
    """Fake monotonic clock. Patches time.monotonic for the whole process."""

    def __init__(self, start=1000.0):
        self.now = start
        self._real = time.monotonic
        time.monotonic = lambda: self.now

    def advance(self, step=TICK):
        self.now += step

    def restore(self):
        time.monotonic = self._real


# --------------------------------------------------------------- fake ros
class FakeLogger:
    def __init__(self):
        self.lines = []

    def info(self, text=''):
        self.lines.append(('info', text))

    def warn(self, text=''):
        self.lines.append(('warn', text))

    def error(self, text=''):
        self.lines.append(('error', text))


class FakePublisher:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)


class FakeNode:
    """Enough of rclpy.node.Node to construct the real node and tick it by hand.

    The timers are deliberately not run: the test calls tick() and report()
    itself, so there is no executor and no wall-clock dependence.
    """

    def __init__(self, name):
        self.node_name = name
        self.subscriptions_made = []
        self.timers_made = []
        self._logger = FakeLogger()

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscriptions_made.append((topic, callback))
        return None

    def create_publisher(self, msg_type, topic, depth):
        return FakePublisher()

    def create_timer(self, period, callback):
        self.timers_made.append((period, callback))
        return None

    def get_logger(self):
        return self._logger

    def destroy_node(self):
        pass


class Header:
    def __init__(self):
        self.stamp = None
        self.frame_id = ''


class FakeDriveCommand:
    def __init__(self):
        self.header = Header()
        self.sequence = 0
        self.target_speed_mps = 0.0
        self.steering_command = 0.0


def _value_msg(name):
    """std_msgs-style message: Float32(data=1.0), or .data assigned after."""
    def __init__(self, data=None):
        self.data = data
    return type(name, (), {'__init__': __init__})


def install_fake_ros():
    """Put the stand-ins in sys.modules. Call before importing main_node."""
    rclpy = types.ModuleType('rclpy')
    rclpy.init = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None
    rclpy.spin = lambda *a, **k: None
    rclpy.ok = lambda: False

    node_mod = types.ModuleType('rclpy.node')
    node_mod.Node = FakeNode
    qos_mod = types.ModuleType('rclpy.qos')
    qos_mod.qos_profile_sensor_data = object()
    rclpy.node, rclpy.qos = node_mod, qos_mod

    sensor = types.ModuleType('sensor_msgs')
    sensor.msg = types.ModuleType('sensor_msgs.msg')
    sensor.msg.Image = type('Image', (), {})
    sensor.msg.LaserScan = type('LaserScan', (), {})

    std = types.ModuleType('std_msgs')
    std.msg = types.ModuleType('std_msgs.msg')
    std.msg.Float32 = _value_msg('Float32')
    std.msg.Bool = _value_msg('Bool')

    orda = types.ModuleType('orda_interfaces')
    orda.msg = types.ModuleType('orda_interfaces.msg')
    orda.msg.OrdaDriveCommand = FakeDriveCommand

    for name, mod in [('rclpy', rclpy), ('rclpy.node', node_mod),
                      ('rclpy.qos', qos_mod),
                      ('sensor_msgs', sensor), ('sensor_msgs.msg', sensor.msg),
                      ('std_msgs', std), ('std_msgs.msg', std.msg),
                      ('orda_interfaces', orda),
                      ('orda_interfaces.msg', orda.msg)]:
        sys.modules[name] = mod


# -------------------------------------------------------------- fake data
class Stamp:
    def __init__(self, sec, nanosec):
        self.sec = sec
        self.nanosec = nanosec


class ImageMsg:
    """An rgb8 sensor_msgs/Image, stride included so decode_rgb is exercised."""

    def __init__(self, rgb, stamp, encoding='rgb8', pad=0):
        self.height, self.width = rgb.shape[:2]
        self.step = self.width * 3 + pad
        self.encoding = encoding
        if pad:
            rows = np.zeros((self.height, self.step), np.uint8)
            rows[:, :self.width * 3] = rgb.reshape(self.height, -1)
            self.data = rows.tobytes()
        else:
            self.data = rgb.tobytes()
        self.header = Header()
        self.header.stamp = stamp


# The sensor exactly as the rulebook specifies and scans.csv records it:
# forward 180 degrees, 121 rays 1.5 degrees apart, 0.15-35 m, and - this is
# the part that matters - a ray that hits nothing reports inf, not range_max.
RAYS = 121
RAY_STEP_DEG = 1.5
RANGE_MIN, RANGE_MAX = 0.15, 35.0
RAY_ANGLES = np.radians(-90.0 + RAY_STEP_DEG * np.arange(RAYS))


class ScanMsg:
    """A LaserScan with the competition sensor's geometry."""

    def __init__(self, ranges, stamp):
        self.ranges = list(ranges)
        self.angle_min = math.radians(-90.0)
        self.angle_increment = math.radians(RAY_STEP_DEG)
        self.range_min = RANGE_MIN
        self.range_max = RANGE_MAX
        self.header = Header()
        self.header.stamp = stamp


def ray_at(degrees):
    """Index of the ray nearest `degrees` off the nose (negative is right)."""
    return int(round((degrees + 90.0) / RAY_STEP_DEG))


class Float32Msg:
    def __init__(self, data):
        self.data = float(data)


# ------------------------------------------------------------------ paint
GRASS = (90, 150, 70)
SKY = (120, 170, 230)
ASPHALT = (46, 47, 44)        # measured H 107-135, S 12-34, V 36-58
SHADOW = (28, 30, 38)         # measured H 107-108, S 83-105, V 24-39
PAINT = (210, 160, 40)        # the orange centre line
HOUSING = (10, 10, 10)
LAMP_COLOUR = {'red': (230, 20, 20), 'yellow': (230, 200, 20),
               'green': (20, 220, 60)}


def road_frame(rng, tick, shadowed=True, paint=True):
    """Asphalt band on grass under sky, the band sliding left and right."""
    rgb = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    rgb[:, :] = GRASS
    rgb[:190] = SKY
    centre = 320 + 150 * np.sin(tick / 7.0) + rng.integers(-20, 20)
    for y in range(190, HEIGHT):
        half = 40 + (y - 190) * 1.4
        lo = int(max(0, centre - half))
        hi = int(min(WIDTH, centre + half))
        rgb[y, lo:hi] = SHADOW if (shadowed and rng.random() < 0.25 and y > 250) else ASPHALT
    if paint and rng.random() < 0.3:
        rgb[250:HEIGHT, int(centre) - 3:int(centre) + 3] = PAINT
    noise = rng.integers(-3, 4, rgb.shape, dtype=np.int16)
    return np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def add_lamp(rgb, colour, row, size, col=448):
    """A lit lamp of `size` px square at `row`, in its near-black housing.

    Sized off the recorded frames: 18x18 (324 px^2) on the start line,
    14x14 further back, which is what the roll-up-to-the-line logic reads
    as distance.
    """
    pad = 8
    rgb[row - pad:row + size + pad, col - pad:col + size + pad] = HOUSING
    rgb[row:row + size, col:col + size] = LAMP_COLOUR[colour]
    return rgb


def clear_scan():
    """Nothing anywhere. A ray that hits nothing reports inf, as the sim does."""
    return np.full(RAYS, np.inf, np.float32)


def scan_with_body(rng):
    """Open road, sometimes with something in or beside the corridor."""
    ranges = clear_scan()
    if rng.random() < 0.7:
        width = int(rng.integers(2, 9))
        at = ray_at(0.0) + int(rng.integers(-7, 7))
        ranges[at:at + width] = float(rng.uniform(1.0, 33.0))
    if rng.random() < 0.4:
        at = ray_at(0.0) + int(rng.integers(-20, 20))
        ranges[at:at + 4] = float(rng.uniform(1.0, 33.0))
    return ranges


def wall_scan(distance=2.5):
    """A body spanning the whole forward view: no way round at any range.

    Note the floor on `distance` where this is used. Closer than about 2 m
    the wall's own lateral extent (distance * sin(90 deg)) shrinks inside
    SIDE_LIMIT, so path_obstacle starts offering to go round it - at short
    range the edge of the 180 degree field of view masquerades as the edge
    of the object.
    """
    ranges = clear_scan()
    ranges[ray_at(-60.0):ray_at(60.0) + 1] = distance
    return ranges


def gate_scan(distance, inner=1.05, outer=1.90):
    """Two bodies either side of our line, `inner` to `outer` metres out.

    The span between them is 2.1 m: wider than GATE_WIDTH, so the car fits,
    but narrower than PASS_WIDTH, so neither side is a lane's worth of room.
    Going round the pair is out too, since outer + PASS_CLEARANCE is past
    SIDE_LIMIT. That makes the middle the only answer - the cone gate.

    Defined by where the bodies are, not by which rays they fall on, so the
    geometry stays the same as the gate closes.
    """
    ranges = clear_scan()
    lateral = np.abs(distance * np.sin(RAY_ANGLES))
    ranges[(lateral >= inner) & (lateral <= outer)] = distance
    return ranges


# --------------------------------------------------------------- scenario
# (first tick, last tick, name) - what each stretch of the course is for.
PHASES = (
    (0, 29, 'red_before_launch'),    # must not move before a green
    (30, 44, 'green_launch'),        # green releases us
    (45, 64, 'red_far'),             # red well short of the line: roll up
    (65, 84, 'red_at_line'),         # red on the line: stop there
    (85, 99, 'red_out_of_view'),     # lamp gone, the hold must latch
    (100, 114, 'green_again'),       # released again
    (115, 189, 'open_road'),         # bends, shadows, bodies to pass
    # Driven up to, not teleported in front of: the car has to brake from
    # range, stop, and then break its own stop. Long enough to outlast
    # STUCK_TIME once stopped, or the recovery can never fire.
    (190, 259, 'wall'),              # no way round: brake, then recover
    (260, 289, 'gate'),              # a cone gate to thread
)

LAST_TICK = PHASES[-1][1]


def phase_of(tick):
    for first, last, name in PHASES:
        if first <= tick <= last:
            return name
    raise AssertionError('tick {} is outside the scenario'.format(tick))


def scenario(seed=7):
    """Yield (tick, phase, image msg, scan msg) for the whole course."""
    rng = np.random.default_rng(seed)
    for tick in range(LAST_TICK + 1):
        phase = phase_of(tick)
        stamp = Stamp(tick, (tick * 50) * 1000000)
        rgb = road_frame(rng, tick)

        if phase in ('red_before_launch', 'red_far'):
            add_lamp(rgb, 'red', 160, 14)
        elif phase == 'red_at_line':
            add_lamp(rgb, 'red', 100, 18)
        elif phase in ('green_launch', 'green_again'):
            add_lamp(rgb, 'green', 120, 16)

        if phase == 'wall':
            # 25 m and closing, then held just inside STOP_RANGE.
            ranges = wall_scan(max(2.5, 25.0 - (tick - 190) * 1.0))
        elif phase == 'gate':
            ranges = gate_scan(max(4.0, 10.0 - (tick - 260) * 0.2))
        elif phase in ('open_road', 'green_again'):
            ranges = scan_with_body(rng)
        else:
            ranges = clear_scan()

        # Every 29th frame is unreadable, and every 23rd tick brings no scan:
        # the node must ride both out rather than throw.
        encoding = 'bgr8' if tick and tick % 29 == 0 else 'rgb8'
        pad = 4 if tick % 11 == 0 else 0
        image = ImageMsg(rgb, stamp, encoding, pad)
        scan = None if tick and tick % 23 == 0 else ScanMsg(ranges, stamp)
        yield tick, phase, image, scan


def run(node, clock, on_tick=None):
    """Drive `node` through the whole scenario. Returns a list of per-tick rows.

    Each row is (tick, phase, commanded speed, wheel angle, sequence).
    """
    rows = []
    speed = 0.0
    for tick, phase, image, scan in scenario():
        clock.advance()
        node.on_image(image)
        if scan is not None:
            node.on_scan(scan)
        node.on_speed(Float32Msg(speed))
        node.tick()
        # The vehicle chases the command, so the speed-scaled gains and the
        # integral's creep gate both see a plausible road speed.
        speed += 0.35 * (node.target_speed - speed)
        sent = node.publisher.sent[-1] if node.publisher.sent else None
        rows.append((tick, phase,
                     sent.target_speed_mps if sent else float('nan'),
                     sent.steering_command if sent else float('nan'),
                     sent.sequence if sent else -1))
        if on_tick is not None:
            on_tick(tick, phase, node)
    return rows
