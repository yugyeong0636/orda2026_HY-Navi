"""Participant node: drivable-area tracking + LiDAR passing + traffic-light hold.

Lane paint is not reliable away from the start line, so steering follows the
asphalt itself: per scan row we take the run of road-coloured pixels that the
vehicle is sitting in, and aim at its centre. Cones, kerbs and stopped cars are
not road-coloured, so they narrow that run on their own.

Touching or crossing lane paint is not scored in this event; leaving the
carriageway is. The aim point is therefore the middle of the drivable area -
the line with the most room to both edges - and not a place inside one lane.

Reference frames used for tuning (both 640x360 rgb8):
  sensors/camera.png   start line, both lane lines visible, red lamp 18x18 px
  sensors2/camera.png  cone section, no usable lane paint, red building wall
Values marked TUNE still need testing across the rest of the course.

This file is the glue only - subscriptions, the 20 Hz tick, and the order the
pieces run in. The pieces themselves:
  tuning.py     every tuned constant, with the run that produced it
  vision.py     camera -> RoadReading, LampReading
  lidar.py      scan -> Obstacles (what blocks us, and which way round)
  control.py    steering law, speed law, stuck recovery
  lap.py        which lap we are on (counted, not acted on)
  lights.py     start-line wait, roll up to the line, hold for a red
  telemetry.py  1 Hz status line, optional 20 Hz trace
"""
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32
from orda_interfaces.msg import OrdaDriveCommand

from .tuning import *
from .control import (PassLimiter, SteeringController, StuckRecovery, lane_speed,
                      obstacle_speed, pass_angle, smooth_speed, watch_speed)
from .lap import LapTracker
from .lidar import CLEAR, ObstacleTracker
from .lights import TrafficLightGate
from .telemetry import Tracer, status_line
from .vision import (NO_BOOM, boom_post, decode_rgb, light_state, painted_band,
                     road_offset)


class HanyangAutonomy(Node):
    def __init__(self):
        super().__init__('hanyang_autonomy')
        self.image = self.scan = self.sensor_stamp = None
        self.speed_mps = 0.0
        self.sequence = 0

        self.steering = 0.0        # last commanded steering, for the slew limit
        self.steer_target = 0.0
        self.steer = SteeringController()
        self.obstacles = ObstacleTracker()
        self.lights = TrafficLightGate()
        self.stuck = StuckRecovery()
        self.release = PassLimiter()
        self.laps = LapTracker()

        self.obs = CLEAR           # last obstacle answer, for the log
        self.avoid = 0.0           # radians of pass angle, for the trace
        self.yellow_x = float('nan')
        self.target_speed = 0.0
        self.band = 0             # rows of painted band seen this tick
        self.boom = NO_BOOM        # cone-entrance post, lap 2 only
        self.fail_logged = 0.0
        self.trace = Tracer(TRACE_PATH, self.get_logger())

        self.create_subscription(Image, '/orda/camera/front/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/orda/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Float32, '/orda/vehicle/speed', self.on_speed, qos_profile_sensor_data)
        self.publisher = self.create_publisher(OrdaDriveCommand, '/orda/vehicle/command', 1)
        self.create_timer(0.05, self.tick)  # Recommended command rate: 20 Hz.
        self.create_timer(TELEMETRY_PERIOD, self.report)

    # ------------------------------------------------------------ sensors
    def remember_stamp(self, stamp):
        if self.sensor_stamp is None or (stamp.sec, stamp.nanosec) > (self.sensor_stamp.sec, self.sensor_stamp.nanosec):
            self.sensor_stamp = stamp

    def on_image(self, msg):
        self.image = msg
        self.remember_stamp(msg.header.stamp)

    def on_scan(self, msg):
        self.scan = msg
        self.remember_stamp(msg.header.stamp)

    def on_speed(self, msg):
        self.speed_mps = msg.data

    # ------------------------------------------------------------ control
    def control(self):
        """Return (target speed m/s, steering -100..100)."""
        if self.image is None:
            return 0.0, self.steering

        rgb = decode_rgb(self.image)
        if rgb is None:
            return 0.0, self.steering

        # Where the road is. The curvature this produces is also what aims
        # the LiDAR corridor, so it has to be folded in before the scan.
        road = road_offset(rgb)
        self.yellow_x = road.yellow_x
        # A band of paint across the carriageway - the zebra crossing, the
        # checker at the gantry - moves the middle of the road-coloured run
        # somewhere new on every frame. Coast the measurement through it
        # rather than steer at it; see XWALK_* in tuning.py.
        # Measured and traced, NOT acted on - see XWALK_* in tuning.py for
        # what acting on it cost. The column is here so the next attempt
        # can see where this fires on a real lap before it steers on it.
        self.band = painted_band(rgb)
        # Lap count. Reads the band and the speed feedback, commands
        # nothing: the cone section opens on lap 2, but this number has to
        # be scored against whole runs before anything is routed on it.
        self.laps.update(self.speed_mps, self.band)
        # The cone entrance, and only once its boom is up. Looking for it
        # on lap 1 would cost the tick for a post we may not pass through,
        # and the whole point of the lap count is that this question is
        # only asked when the answer can matter. Measured, not acted on.
        self.boom = (boom_post(rgb) if self.laps.lap >= CONE_LAP else NO_BOOM)
        self.steer.observe(road)

        # What is in the way, and which side we would go round it.
        self.obs = self.obstacles.update(self.scan, self.steer.curvature, self.speed_mps)
        # Rate-limited both ways. The corridor drops an obstacle in one
        # tick, and the angle it asks for also accelerates as one is
        # approached; both outrun the wheel. See PassLimiter.
        self.avoid = self.release.apply(
            pass_angle(self.obs.pass_lateral, self.obs.distance))
        steering = self.steer.command(self.avoid, self.speed_mps, self.obs.distance)

        # Speed: the lane's own limit, then each cap that can only lower it.
        lane = lane_speed(self.steer.lane_error, self.steer.curvature, self.steer.rows_seen)
        speed = obstacle_speed(lane, lane, self.obs)
        speed = watch_speed(speed, self.obs.watch)
        speed = self.lights.apply(light_state(rgb), speed, lane)

        # The remaining full stop is the one for an obstacle with no way
        # round it, and that stop has to break itself.
        return self.stuck.apply(speed, steering, self.obs.pass_lateral,
                                self.avoid, self.lights.hold)

    # ------------------------------------------------------------ logging
    def report(self):
        """One status line per second. Wrapped: a throw here kills the node."""
        try:
            self.get_logger().info(status_line(
                self.steer.rows_seen, self.steer.lane_error, self.steer.curvature,
                self.steering, self.target_speed, self.speed_mps, self.obs.distance,
                self.avoid, self.lights.light, self.lights.hold, self.lights.launched,
                self.laps.lap, self.laps.distance, self.boom.bands, self.boom.band_px))
        except Exception as exc:
            self.get_logger().warn('report() failed: {!r}'.format(exc))

    # ------------------------------------------------------------ tick
    def tick(self):
        if self.sensor_stamp is None:
            return
        try:
            speed, steering = self.control()
        except Exception as exc:      # never let one frame kill the node
            now = time.monotonic()
            if now - self.fail_logged > 2.0:
                self.get_logger().warn('control() failed: {!r}'.format(exc))
                self.fail_logged = now
            speed, steering = 0.0, self.steering

        if not math.isfinite(speed) or not math.isfinite(steering):
            speed = steering = 0.0

        # Smooth the target first, then rate-limit: the simulator clips change
        # to 200 units/s, and a target that jumps past that just leaves the
        # wheel chasing a command it can never reach.
        self.steer_target += STEER_TARGET_SMOOTH * (steering - self.steer_target)
        delta = max(-STEER_SLEW, min(STEER_SLEW, self.steer_target - self.steering))
        self.steering += delta
        self.target_speed = smooth_speed(self.target_speed, speed)
        self.trace.write(
            self.steer.rows_seen, self.steer.raw_error, self.steer.lane_error,
            self.steer.curvature, self.steering, self.target_speed, self.speed_mps,
            self.obs.distance, self.lights.light, self.yellow_x, self.avoid,
            self.obs.held, self.band, self.laps.lap, self.laps.distance,
            self.boom.bands, self.boom.x, self.boom.band_px)

        msg = OrdaDriveCommand()
        msg.header.stamp = self.sensor_stamp
        msg.header.frame_id = 'base_link'
        self.sequence += 1
        msg.sequence = self.sequence
        msg.target_speed_mps = float(self.target_speed)
        msg.steering_command = float(self.steering)
        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = HanyangAutonomy()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
