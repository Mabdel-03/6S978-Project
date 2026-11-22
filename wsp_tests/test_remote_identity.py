"""A recycled IP must not bypass provider instance and lifecycle checks."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import remote


class RemoteIdentityTests(unittest.TestCase):
    def connection(self, *, pod_status="ACTIVE", pod_id="study", connection_id="study", ssh="root@192.0.2.1 -p 2222"):
        status = {"pod": {"id": pod_id, "status": pod_status},
                  "connection": {"data": [{"podId": connection_id, "status": "ACTIVE", "sshConnection": ssh}]}}
        allocation = {"pod_id": "study"}
        with patch.object(remote.Path, "read_text", side_effect=[json.dumps(status), json.dumps(allocation)]):
            return remote.connection()

    def test_matching_active_instance_uses_provider_connection(self):
        self.assertEqual(self.connection(), ("root@192.0.2.1", "2222", "study"))

    def test_provisioning_instance_is_rejected_even_with_stale_active_connection(self):
        with self.assertRaisesRegex(RuntimeError, "provider-confirmed ACTIVE"):
            self.connection(pod_status="PROVISIONING")

    def test_terminated_instance_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "provider-confirmed ACTIVE"):
            self.connection(pod_status="TERMINATED")

    def test_other_instance_connection_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "active study instance"):
            self.connection(connection_id="other")

    def test_missing_ssh_connection_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "ready SSH connection"):
            self.connection(ssh=None)


if __name__ == "__main__":
    unittest.main()
