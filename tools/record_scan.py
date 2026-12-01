"""Dump raw LiDAR scans while a run is live, for looking at by hand.

Lives outside ros2_ws/src/hanyang_autonomy on purpose: it must never end up
in the submission ZIP.

Usage (inside WSL, with ROS sourced and ROS_DOMAIN_ID=42, while a run is live):
    python3 /mnt/c/orda/tools/record_scan.py --output /mnt/c/orda/scans.csv

One row per scan: t, speed, then every range in metres. Column headers carry
the ray's bearing in degrees so the file can be read without recomputing it.
"""
import argparse
import csv
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='/mnt/c/orda/scans.csv')
    parser.add_argument('--limit', type=int, default=4000)
    args = parser.parse_args()

    out = open(args.output, 'w', newline='')
    writer = csv.writer(out)

    rclpy.init(args=[])
    node = Node('orda_scan_recorder')
    state = {'speed': 0.0, 'count': 0, 'header': False, 'start': time.monotonic()}

    def on_speed(msg):
        state['speed'] = msg.data

    def on_scan(msg):
        if state['count'] >= args.limit:
            return
        if not state['header']:
            cols = ['t', 'speed']
            for i in range(len(msg.ranges)):
                bearing = math.degrees(msg.angle_min + i * msg.angle_increment)
                cols.append('{:+.1f}'.format(bearing))
            writer.writerow(cols)
            state['header'] = True
        row = ['{:.3f}'.format(time.monotonic() - state['start']),
               '{:.2f}'.format(state['speed'])]
        row += ['{:.2f}'.format(r) for r in msg.ranges]
        writer.writerow(row)
        state['count'] += 1
        if state['count'] % 100 == 0:
            out.flush()
            print('scans {}'.format(state['count']), flush=True)

    node.create_subscription(LaserScan, '/orda/scan', on_scan, qos_profile_sensor_data)
    node.create_subscription(Float32, '/orda/vehicle/speed', on_speed, qos_profile_sensor_data)

    print('recording scans to {} (Ctrl-C to stop)'.format(args.output), flush=True)
    try:
        while rclpy.ok() and state['count'] < args.limit:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print('saved {} scans'.format(state['count']), flush=True)
        out.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
