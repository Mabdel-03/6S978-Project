"""SSH/SCP using the existing key path; never opens or copies the private key."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
KEY = Path.home() / ".ssh/primeintellect_ed25519"


def connection():
    status = json.loads((ROOT / "infra/status.json").read_text())
    data = status.get("connection", {}).get("data", [])
    if not data:
        raise RuntimeError("No saved pod connection available.")
    allocation = json.loads((ROOT / "infra/allocation.json").read_text())
    pod = status.get("pod") or {}
    if pod.get("id") != allocation.get("pod_id") or pod.get("status") != "ACTIVE":
        raise RuntimeError("Wait for provider-confirmed ACTIVE state before connecting.")
    if data[0].get("podId") != allocation.get("pod_id") or data[0].get("status") in ("TERMINATED", "FAILED", "STOPPED"):
        raise RuntimeError("Saved connection does not identify the active study instance.")
    raw = data[0]["sshConnection"]
    if isinstance(raw, list):
        if not raw:
            raise RuntimeError("Provider has not supplied a ready SSH connection.")
        raw = raw[0]
    if not isinstance(raw, str):
        raise RuntimeError("Provider has not supplied a ready SSH connection.")
    match = re.fullmatch(r"([a-zA-Z0-9_.-]+@[a-zA-Z0-9_.-]+)(?: -p (\d+))?", raw)
    if not match:
        raise RuntimeError("Unrecognized API SSH connection format.")
    return match.group(1), match.group(2) or "22", data[0]["podId"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("probe", "diagnose", "upload", "push", "run", "tail", "download"))
    parser.add_argument("--script")
    parser.add_argument("--source")
    parser.add_argument("--destination")
    args = parser.parse_args()
    host, port, pod_id = connection()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", pod_id):
        raise RuntimeError("Invalid instance identifier in provider connection metadata.")
    host_directory = ROOT / "infra/ssh_hosts"
    host_directory.mkdir(exist_ok=True)
    known_hosts = host_directory / pod_id
    # Pin host keys by provider instance, so a recycled IP for a newly created
    # instance gets its own trust record. Never discard a pin for the same pod.
    if pod_id == "078f0b099bfe41848c07fb99a014c059" and not known_hosts.exists() and (ROOT / "infra/known_hosts").exists():
        known_hosts.write_bytes((ROOT / "infra/known_hosts").read_bytes())
    opts = ["-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "UserKnownHostsFile=" + str(known_hosts)]
    (ROOT / "infra/heartbeat").touch()
    ssh = ["ssh", *opts, "-p", port, host]
    if args.action == "diagnose":
        result = subprocess.run(["ssh", "-v", *opts, "-p", port, host, "true"], text=True, capture_output=True)
        lines = [line for line in result.stderr.splitlines() if any(word in line.lower() for word in
                 ("offering public key", "server accepts key", "load key", "sign_and_send", "agent", "authenticated", "authentications", "permission denied", "identity file"))]
        print("\n".join(lines))
        print("exit_code", result.returncode)
    elif args.action == "probe":
        command = "id\nnvidia-smi\nlsblk -f\ndf -h\npython3 --version\nwhich nvcc\n"
        subprocess.run([*ssh, "bash -s"], input=command.encode(), check=True)
    elif args.action == "upload":
        bundle = ROOT / "infra/source_bundle.tar.gz"
        with tarfile.open(bundle, "w:gz") as archive:
            for name in ("scripts", "data", "wsp_tests", "wsp", "eval.py", "task.md", "protocol_amendment.md"):
                path = ROOT / name
                if path.exists():
                    archive.add(path, arcname=name, filter=lambda info: None if "__pycache__" in info.name else info)
        subprocess.run(["scp", *opts, "-P", port, str(bundle), host + ":/tmp/bioreason-wsp-source.tar.gz"], check=True)
        (ROOT / "infra/upload_receipt.json").write_text(json.dumps({"host": host, "utc": datetime.now(timezone.utc).isoformat()}))
        print("Explicit study sources/data uploaded; no credentials or SSH private key included.")
    elif args.action == "push":
        source = (ROOT / args.source).resolve()
        if not source.is_relative_to(ROOT) or source.name == ".env":
            raise RuntimeError("Only non-secret study files may be pushed.")
        if not args.destination.startswith("/workspace/bioreason-wsp/"):
            raise RuntimeError("Push target must stay within the study directory.")
        subprocess.run(["scp", *opts, "-P", port, str(source), host + ":" + args.destination], check=True)
    elif args.action == "run":
        path = ROOT / args.script
        if not path.is_file() or path.suffix != ".sh":
            raise RuntimeError("Expected a local shell script.")
        command = "bash -s" if host.startswith("root@") else "sudo -n bash -s"
        subprocess.run([*ssh, command], input=path.read_text().encode(), check=True)
    elif args.action == "tail":
        subprocess.run([*ssh, "tail -n 35 /workspace/bioreason-wsp/runs/setup.log"], check=True)
    else:
        if not args.source or not args.destination:
            raise RuntimeError("Download requires source and destination.")
        subprocess.run(["scp", *opts, "-P", port, host + ":" + args.source, args.destination], check=True)


if __name__ == "__main__":
    main()
