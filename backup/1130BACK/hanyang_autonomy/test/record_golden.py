"""Re-record test/golden.csv from the current code.

    python test/record_golden.py

Only do this when a change to the driving was intended: the file is the
reference the golden test compares against, so re-recording a regression
hides it. Read the failing diff first, then re-record, and say in the
commit message what changed and why.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(HERE)
for path in (HERE, PACKAGE_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import harness                                    # noqa: E402

harness.install_fake_ros()

GOLDEN = os.path.join(HERE, 'golden.csv')


def main():
    from hanyang_autonomy.main_node import HanyangAutonomy

    if os.environ.get('ORDA_TRACE'):
        sys.exit('unset ORDA_TRACE before recording: it changes nothing in the '
                 'commands but writes a file nobody asked for')

    clock = harness.Clock()
    try:
        rows = harness.run(HanyangAutonomy(), clock)
    finally:
        clock.restore()

    with open(GOLDEN, 'w') as handle:
        handle.write('tick,phase,speed,steering\n')
        for tick, phase, speed, steering, _ in rows:
            handle.write('{},{},{:.4f},{:.4f}\n'.format(tick, phase, speed, steering))

    moving = [speed for _, _, speed, _, _ in rows if speed > 0.0]
    print('recorded {} ticks to {}'.format(len(rows), GOLDEN))
    print('{} ticks moving, mean {:.2f} m/s, peak {:.2f} m/s'.format(
        len(moving), sum(moving) / max(len(moving), 1), max(moving, default=0.0)))
    print('peak wheel {:+.1f}'.format(
        max((steering for _, _, _, steering, _ in rows), key=abs, default=0.0)))


if __name__ == '__main__':
    main()
