"""Verify scheduler dependency syntax without submitting any job."""

import types
import unittest
from unittest.mock import patch

from submit_step_chain import submit


class StepChainTest(unittest.TestCase):
    def test_later_steps_require_successful_predecessor(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            number = len(calls)
            return types.SimpleNamespace(stdout=f"[INFO] PJM 0000 pjsub Job 54321_{number} submitted.\n")

        jobs = [{"remote_script": f"/remote/step_{n}.sh"} for n in range(1, 4)]
        with patch("submit_step_chain.subprocess.run", side_effect=fake_run):
            self.assertEqual(submit(jobs), "54321")
        self.assertEqual([call[3] for call in calls], [
            "sn=1", "jid=54321,sn=2,sd=ec!=0:after:1",
            "jid=54321,sn=3,sd=ec!=0:after:2"])


if __name__ == "__main__":
    unittest.main()
