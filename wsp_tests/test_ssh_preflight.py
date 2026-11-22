"""A failed local signing test must prevent paid allocation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prime_lifecycle


class SSHAllocationGuardTests(unittest.TestCase):
    def test_unusable_key_blocks_allocation(self):
        with patch.object(prime_lifecycle, "ssh_agent_run", return_value={"exit_code": 1}):
            with self.assertRaisesRegex(RuntimeError, "before allocating"):
                prime_lifecycle.require_local_ssh_signing()

    def test_working_key_passes_without_loading_or_reading_it(self):
        with patch.object(prime_lifecycle, "ssh_agent_run", return_value={"exit_code": 0}) as check:
            prime_lifecycle.require_local_ssh_signing()
            self.assertEqual(check.call_args.args[0], ["-T", str(prime_lifecycle.PUBLIC_PATH)])


if __name__ == "__main__":
    unittest.main()
