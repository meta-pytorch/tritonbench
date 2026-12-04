"""run_config gives each config entry its own timeout, and stopping an entry stops all of it."""

import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import tritonbench.utils.run_utils as run_utils


def _running(pid: int) -> bool:
    """Whether pid is a live process; a zombie waiting to be reaped is not."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


class RunConfigEntryTimeoutTest(unittest.TestCase):
    def timeout_for(self, entry: dict) -> int:
        with patch.object(run_utils, "run_in_task") as run_in_task:
            run_utils._run_config_entry("softmax", entry, lambda op: True, args=[])
        return run_in_task.call_args.kwargs["timeout_s"]

    def test_an_entry_without_a_timeout_gets_the_default(self) -> None:
        self.assertEqual(
            self.timeout_for({"args": "--op softmax"}),
            run_utils.DEFAULT_ENTRY_TIMEOUT_S,
        )

    def test_an_entry_sets_its_own_timeout(self) -> None:
        self.assertEqual(
            self.timeout_for({"args": "--op softmax", "timeout": 2700}), 2700
        )

    def test_a_disabled_entry_does_not_run(self) -> None:
        with patch.object(run_utils, "run_in_task") as run_in_task:
            run_utils._run_config_entry(
                "softmax", {"args": "--op softmax", "disabled": True}, lambda op: True, args=[]
            )
        run_in_task.assert_not_called()


class CheckCallInOwnGroupTest(unittest.TestCase):
    def test_a_timeout_stops_the_processes_the_command_started(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "pid")
            script = f"sleep 60 & echo $! > {pid_file}; wait"
            with self.assertRaises(subprocess.TimeoutExpired):
                run_utils.check_call_in_own_group(["/bin/sh", "-c", script], 2)
            with open(pid_file) as f:
                grandchild = int(f.read())
        deadline = time.monotonic() + 10
        while _running(grandchild) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_running(grandchild))

    def test_a_failure_raises_and_a_success_returns(self) -> None:
        with self.assertRaises(subprocess.CalledProcessError):
            run_utils.check_call_in_own_group(["/bin/sh", "-c", "exit 3"], 10)
        run_utils.check_call_in_own_group(["/bin/sh", "-c", "exit 0"], 10)

    def test_a_sigterm_stops_the_processes_the_command_started(self) -> None:
        # torchelastic stops a worker with SIGTERM to the worker's process
        # group, which the command's own group is not part of.
        handler_before = signal.getsignal(signal.SIGTERM)
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "pid")
            script = f"sleep 60 & echo $! > {pid_file}; wait"
            sigterm = threading.Timer(2, os.kill, (os.getpid(), signal.SIGTERM))
            sigterm.start()
            try:
                with self.assertRaises(SystemExit) as raised:
                    run_utils.check_call_in_own_group(["/bin/sh", "-c", script], 60)
            finally:
                sigterm.cancel()
            with open(pid_file) as f:
                grandchild = int(f.read())
        self.assertEqual(raised.exception.code, 128 + signal.SIGTERM)
        self.assertIs(signal.getsignal(signal.SIGTERM), handler_before)
        deadline = time.monotonic() + 10
        while _running(grandchild) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_running(grandchild))
