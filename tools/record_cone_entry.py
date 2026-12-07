"""Record the cone entrance on BOTH laps, to see what the shut boom looks like.

vision.boom_post() finds the raised boom - a vertical column of red and
white stripes - and refuses a bar lying across the road. That refusal is
proven on synthetic frames and on the 181 recorded frames of the cone
field, but never on a real frame of the gate SHUT, because no recording
holds one: every sighting in auto_frames, drive_log* and calib has the
boom already up.

This records a whole run with the lap odometer and the detector's own
answer beside each frame, so the lap-1 pass of that junction can be found
afterwards by distance and looked at.

Lives outside ros2_ws/src/hanyang_autonomy on purpose: it must never end up
in the submission ZIP.

Usage (inside WSL, with ROS sourced, while a run is live):
    python3 /mnt/c/orda/tools/record_cone_entry.py --output /mnt/c/orda/cone_log
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32

PACKAGE = '/mnt/c/orda/ORDA_Qualifier/ros2_ws/src/hanyang_autonomy'
if PACKAGE not in sys.path:
    sys.path.insert(0, PACKAGE)

from hanyang_autonomy.lap import LapTracker          # noqa: E402
from hanyang_autonomy.vision import boom_post, decode_rgb, painted_band  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='/mnt/c/orda/cone_log')
    parser.add_argument('--interval', type=float, default=0.2,
                        help='seconds between sampled frames; every detection '
                             'is saved whatever this says')
    parser.add_argument('--limit', type=int, default=1200)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    index = open(os.path.join(args.output, 'index.csv'), 'w', newline='')
    writer = csv.writer(index)
    writer.writerow(['frame', 't', 'speed_mps', 'lap', 'lap_m', 'band',
                     'bands', 'boom_x', 'boom_px', 'why'])

    rclpy.init(args=[])
    node = Node('orda_cone_recorder')
    laps = LapTracker()
    state = {'speed': 0.0, 'count': 0, 'next': 0.0, 'start': time.monotonic(),
             'seen': 0}

    def on_speed(msg):
        state['speed'] = msg.data

    def on_image(msg):
        if state['count'] >= args.limit:
            return
        rgb = decode_rgb(msg)
        if rgb is None:
            return
        now = time.monotonic()
        band = painted_band(rgb)
        laps.update(state['speed'], band, now=now)
        # Run the detector on EVERY lap, not just lap 2: what it says on
        # lap 1 at the shut gate is the whole question.
        post = boom_post(rgb)
        due = now >= state['next']
        if not due and not post.bands:
            return
        state['next'] = now + args.interval
        name = 'frame_{:04d}.png'.format(state['count'])
        cv2.imwrite(os.path.join(args.output, name),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.writerow([name, '{:.2f}'.format(now - state['start']),
                         '{:.2f}'.format(state['speed']), laps.lap,
                         '{:.1f}'.format(laps.distance), band, post.bands,
                         '{:.1f}'.format(post.x), '{:.1f}'.format(post.band_px),
                         'post' if post.bands else 'sample'])
        index.flush()
        state['count'] += 1
        if post.bands:
            state['seen'] += 1
            print('POST lap {} at {:.0f} m: {} bands, x={:.0f}, {:.0f} px  [{}]'
                  .format(laps.lap, laps.distance, post.bands, post.x,
                          post.band_px, name), flush=True)
        elif state['count'] % 25 == 0:
            print('lap {} {:.0f} m  {} frames'.format(
                laps.lap, laps.distance, state['count']), flush=True)

    node.create_subscription(Image, '/orda/camera/front/image_raw', on_image,
                             qos_profile_sensor_data)
    node.create_subscription(Float32, '/orda/vehicle/speed', on_speed,
                             qos_profile_sensor_data)

    print('recording to {} (Ctrl-C to stop)'.format(args.output), flush=True)
    try:
        while rclpy.ok() and state['count'] < args.limit:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print('saved {} frames, {} with a post'.format(state['count'], state['seen']),
              flush=True)
        index.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
