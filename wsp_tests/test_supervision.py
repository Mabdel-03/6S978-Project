import unittest
from wsp.supervision import termination_reason


class SupervisionTests(unittest.TestCase):
    def test_healthy_remote_job_survives_controller_pause(self):
        self.assertIsNone(termination_reason(current_time=1500, deadline=3000, heartbeat_time=0, remote_job_active=True))

    def test_hard_deadline_still_stops_an_active_job(self):
        self.assertIn("hard spending deadline", termination_reason(current_time=3001, deadline=3000, heartbeat_time=3000, remote_job_active=True))

    def test_idle_instance_stops_after_controller_timeout(self):
        self.assertIn("no verified active job", termination_reason(current_time=1500, deadline=3000, heartbeat_time=0))

    def test_recent_controller_activity_allows_setup_work(self):
        self.assertIsNone(termination_reason(current_time=1500, deadline=3000, heartbeat_time=1490))


if __name__ == "__main__":
    unittest.main()
