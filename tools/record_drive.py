"""Record camera frames and speed while the course is driven, for tuning.

Lives outside ros2_ws/src/hanyang_autonomy on purpose: it must never end up
in the submission ZIP.

Usage (inside WSL, with ROS and the workspace sourced, while a run is live):
    python3 /mnt/c/orda/tools/record_drive.py --output /mnt/c/orda/drive_log
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32


def decode_rgb(msg):
    if msg.encoding != 'rgb8':
        return None
    flat = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    rows = flat.reshape(msg.height, msg.step)
    return np.ascontiguousarray(rows[:, :msg.width * 3]).reshape(msg.height, msg.width, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='/mnt/c/orda/drive_log')
    parser.add_argument('--interval', type=float, default=1.0, help='seconds between saved frames')
    parser.add_argument('--limit', type=int, default=400, help='stop after this many frames')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    index = open(os.path.join(args.output, 'index.csv'), 'w', newline='')
    writer = csv.writer(index)
    writer.writerow(['frame', 'stamp_sec', 'stamp_nsec', 'speed_mps', 'scan_min_m'])

    rclpy.init(args=[])
    node = Node('orda_drive_recorder')
    state = {'speed': 0.0, 'scan': None, 'count': 0, 'next': 0.0}

    def on_speed(msg):
        state['speed'] = msg.data

    def on_scan(msg):
        state['scan'] = msg

    def on_image(msg):
        now = time.monotonic()
        if now < state['next'] or state['count'] >= args.limit:
            return
        rgb = decode_rgb(msg)
        if rgb is None:
            return
        state['next'] = now + args.interval
        n = state['count']
        name = 'frame_{:04d}.png'.format(n)
        cv2.imwrite(os.path.join(args.output, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        scan = state['scan']
        if scan is None:
            near = ''
        else:
            r = np.asarray(scan.ranges, dtype=np.float32)
            r = r[np.isfinite(r) & (r > 0.0)]
            near = '{:.2f}'.format(float(r.min())) if r.size else ''
        writer.writerow([name, msg.header.stamp.sec, msg.header.stamp.nanosec,
                         '{:.2f}'.format(state['speed']), near])
        index.flush()
        state['count'] = n + 1
        if n % 10 == 0:
            print('saved {} (speed {:.1f} m/s)'.format(name, state['speed']), flush=True)

    node.create_subscription(Image, '/orda/camera/front/image_raw', on_image, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/orda/scan', on_scan, qos_profile_sensor_data)
    node.create_subscription(Float32, '/orda/vehicle/speed', on_speed, qos_profile_sensor_data)

    print('recording to {} every {:.1f}s (Ctrl-C to stop)'.format(args.output, args.interval), flush=True)
    try:
        while rclpy.ok() and state['count'] < args.limit:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print('saved {} frames'.format(state['count']), flush=True)
        index.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
