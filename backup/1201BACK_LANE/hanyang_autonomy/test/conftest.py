"""Make the package importable without ROS, and hand out the fake clock.

The fake rclpy has to be in sys.modules before any test module imports
main_node, and conftest is loaded first, so it goes in here at import time
rather than in a fixture.
"""
import os
import sys

import pytest

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)        # running from a source tree
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness                              # noqa: E402

harness.install_fake_ros()


@pytest.fixture
def clock():
    """time.monotonic pinned, and put back afterwards."""
    fake = harness.Clock()
    yield fake
    fake.restore()


@pytest.fixture
def node(clock):
    """A constructed node with the fake clock already running."""
    from hanyang_autonomy.main_node import HanyangAutonomy
    return HanyangAutonomy()
