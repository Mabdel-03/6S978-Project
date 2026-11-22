"""Check SSH signing through OpenSSH; never inspect private-key contents."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SSH_ADD = Path("C:/Windows/System32/OpenSSH/ssh-add.exe")
KEY_PATH = Path.home() / ".ssh/primeintellect_ed25519"
PUBLIC_PATH = KEY_PATH.with_name(KEY_PATH.name + ".pub")


def run(arguments, timeout=10):
    try:
        result = subprocess.run([str(SSH_ADD), *arguments], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=timeout)
        return {"exit_code": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except subprocess.TimeoutExpired as error:
        return {"exit_code": None, "requires_local_interaction": True,
                "stdout": (error.stdout or b"").decode(errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or ""),
                "stderr": (error.stderr or b"").decode(errors="replace") if isinstance(error.stderr, bytes) else (error.stderr or ""),
                "note": "SSH-add did not finish without interaction; enter any passphrase in a local window."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()
    result = {"key_path": str(KEY_PATH), "key_exists": KEY_PATH.is_file(),
              "public_key_exists": PUBLIC_PATH.is_file(), "agent_keys_before": run(["-l"])}
    if args.load:
        result["load"] = run([str(KEY_PATH)])
    result["agent_keys_after"] = run(["-l"])
    result["signing_test"] = run(["-T", str(PUBLIC_PATH)])
    result["signing_works"] = result["signing_test"]["exit_code"] == 0
    (ROOT / "infra/local_ssh_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
