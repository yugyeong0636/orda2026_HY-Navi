"""Docker-free development backend. Own process groups only, clean build per launch."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def session_path():
    identity = hashlib.sha256(str(ROOT).encode()).hexdigest()[:16]
    directory = Path.home() / '.local/share/hanyang-qualifier/sessions'
    directory.mkdir(parents=True, exist_ok=True)
    return directory / (identity + '.lock')


def stop_children(children):
    for child in reversed(children):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    for child in reversed(children):
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def stop_session():
    path = session_path()
    if not path.exists():
        return
    with path.open('r+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return  # No active owner; never use a stale PID.
        except BlockingIOError:
            pid = int(lock.read().strip())
            # Verify identity before signalling a PID loaded from disk.
            arguments = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            if str(Path(__file__).resolve()).encode() not in arguments:
                raise RuntimeError('Session PID does not belong to this runner.')
            os.kill(pid, signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check', 'run', 'stop'])
    mode = parser.parse_args().mode
    if mode == 'stop':
        stop_session()
        return
    children = []
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with session_path().open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A session is already running for this release folder.')
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        subprocess.run(['python3', str(ROOT / 'scripts/validate_submission.py'),
                        str(ROOT / 'ros2_ws/src/hanyang_autonomy')], check=True)
        endpoint = Path('/opt/hanyang-qualifier/ros_tcp_endpoint')
        if not (endpoint / 'package.xml').is_file():
            raise RuntimeError('ROS TCP Endpoint missing. Run installation first.')
        with tempfile.TemporaryDirectory(prefix='hanyang-build-') as work:
            try:
                children.append(subprocess.Popen([
                    'colcon', 'build', '--base-paths', str(ROOT / 'ros2_ws/src'), str(endpoint),
                    '--event-handlers', 'console_direct+'], cwd=work, start_new_session=True))
                if children[-1].wait() != 0:
                    raise RuntimeError('Participant build failed.')
                if mode == 'check':
                    print('PASS: native packages built', flush=True)
                    return
                with socket.socket() as probe:
                    if probe.connect_ex(('127.0.0.1', 10000)) == 0:
                        raise RuntimeError('Port 10000 is already in use.')
                setup = str(Path(work) / 'install/setup.bash')
                def launch(command):
                    # Paths are positional arguments, not interpolated shell code.
                    process = subprocess.Popen(['bash', '-c', 'source "$1"; shift; exec "$@"',
                                                'hanyang', setup, *command], start_new_session=True)
                    children.append(process)
                    return process
                server = launch(['ros2', 'launch', 'orda_runtime', 'runtime.launch.py'])
                deadline = time.monotonic() + 30
                while True:
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('ROS endpoint failed to start.')
                    with socket.socket() as probe:
                        if probe.connect_ex(('127.0.0.1', 10000)) == 0:
                            break
                    time.sleep(0.2)
                controller = launch(['ros2', 'run', 'orda_runtime', 'supervise'])
                print('ROS ready on localhost:10000. Development mode, no container isolation.', flush=True)
                while True:
                    if server.poll() is not None or controller.poll() is not None:
                        raise RuntimeError('ROS endpoint or participant exited. See the log above.')
                    time.sleep(0.2)
            finally:
                stop_children(children)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
