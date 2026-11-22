"""Manage only this study's recorded Prime resources. No private SSH key access."""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
import uuid
import re
import subprocess
import sys

from prime_inventory import ROOT, BASE, api_key, get
from check_local_ssh import run as ssh_agent_run, PUBLIC_PATH
sys.path.insert(0, str(ROOT))
from wsp.supervision import termination_reason

STATE = ROOT / "infra/allocation.json"
BEAT = ROOT / "infra/heartbeat"
EVENTS = ROOT / "infra/events.jsonl"
NAME = "bioreason-wsp-20261111"


def require_local_ssh_signing():
    result = ssh_agent_run(["-T", str(PUBLIC_PATH)])
    if result["exit_code"] != 0:
        raise RuntimeError("SSH agent cannot sign with the registered Prime key. Unlock it locally before allocating any paid resources.")


def now():
    return datetime.now(timezone.utc).isoformat()


def save(obj):
    STATE.parent.mkdir(exist_ok=True)
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temp.replace(STATE)


def event(action, **details):
    with EVENTS.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": now(), "action": action, **details}) + "\n")


def request(method, path, body=None):
    secret = api_key()
    req = urllib.request.Request(BASE + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            raw = response.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        msg = exc.read().decode(errors="replace").replace(secret, "[REDACTED]")
        raise RuntimeError(f"HTTP {exc.code}: {msg[:1200]}") from None


def terminate(state, reason):
    if state.get("pod_id") and not state.get("pod_terminated_at"):
        request("DELETE", "/pods/" + state["pod_id"])
        state["pod_terminated_at"] = now()
        state["termination_reason"] = reason
        save(state)
        event("pod_termination_requested", pod_id=state["pod_id"], reason=reason)


def remote_job_active(state):
    """Use the existing per-instance host pin; never reset a pin or copy keys."""
    try:
        saved = json.loads((ROOT / "infra/status.json").read_text())
        matches = [row for row in saved.get("connection", {}).get("data", [])
                   if row.get("podId") == state["pod_id"] and row.get("status") == "ACTIVE"]
        if not matches:
            return False
        raw = matches[0].get("sshConnection")
        if isinstance(raw, list):
            raw = raw[0] if raw else ""
        parsed = re.fullmatch(r"([a-zA-Z0-9_.-]+@[a-zA-Z0-9_.-]+)(?: -p (\d+))?", raw or "")
        pin = ROOT / "infra/ssh_hosts" / state["pod_id"]
        if not parsed or not pin.exists():
            return False
        command = ["ssh", "-i", str(Path.home() / ".ssh/primeintellect_ed25519"),
                   "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                   "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + str(pin),
                   "-p", parsed.group(2) or "22", parsed.group(1), "bash -s"]
        result = subprocess.run(command, input=(ROOT / "scripts/watchdog_remote_health.sh").read_bytes(),
                                capture_output=True, timeout=25)
        return result.returncode == 0 and json.loads(result.stdout.decode())["active_job"] is True
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "prepare-resume", "recover", "retire-recovery-cpu", "retarget", "create-disk", "create-pod", "extend-active", "status", "heartbeat", "terminate", "delete-completed-disk", "watchdog", "start-watchdog", "remote-health"))
    parser.add_argument("--confirm-disk-id", help="Exact recorded disk ID; use only after explicit approval to delete its cached data.")
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--on-demand", action="store_true", help="Exclude spot GPUs after provider interruptions.")
    parser.add_argument("--storage-only", action="store_true", help="Use a CPU helper to inspect preserved results before more model work.")
    parser.add_argument("--hours", type=float, default=8, help="Spend-checked extension duration, from 0.25 to 8 hours.")
    args = parser.parse_args()
    if args.action == "heartbeat":
        BEAT.touch()
        return
    if args.action == "start-watchdog":
        marker = ROOT / "infra/watchdog_status.json"
        if marker.exists() and time.time() - marker.stat().st_mtime < 45:
            raise RuntimeError("A recently active watchdog is already recorded.")
        with (ROOT / "infra/watchdog.log").open("a") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "watchdog"], cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(json.dumps({"watchdog_pid": process.pid}))
        return
    if args.action == "remote-health":
        print(json.dumps({"active_job": remote_job_active(json.loads(STATE.read_text()))}))
        return
    if args.action == "retire-recovery-cpu":
        state = json.loads(STATE.read_text())
        pod = get("/pods/" + state["pod_id"])
        if state.get("recovery_mode") != "storage_cpu" or pod.get("gpuName") != "CPU_NODE":
            raise RuntimeError("Only the storage-recovery CPU instance can be retired this way.")
        request("DELETE", "/pods/" + state["pod_id"])
        event("recovery_cpu_retirement_requested", pod_id=state["pod_id"], reason="Completed artifact recovery; replacing with GPU")
        BEAT.touch()
        print("Recovery CPU retirement requested; disk retained and watchdog stays live for replacement.")
        return
    if args.action == "recover":
        previous = json.loads(STATE.read_text())
        if previous.get("pod_terminated_at"):
            # Our successful DELETE receipt plus absence from the active list
            # also verifies termination when a deleted-pod detail URL fails.
            active_pods = get("/pods/").get("data", [])
            if any(item["id"] == previous["pod_id"] for item in active_pods):
                raise RuntimeError("Prior terminated pod is still in the active list.")
            pod = {"status": "TERMINATED", "terminatedAt": previous["pod_terminated_at"]}
        else:
            pod = get("/pods/" + previous["pod_id"])
        if pod.get("status") != "TERMINATED":
            raise RuntimeError("Recovery requires provider-confirmed termination of the prior pod.")
        disk = get("/disks/" + previous["disk_id"])
        if disk.get("status") != "ACTIVE" or disk.get("pods") or disk.get("clusters"):
            raise RuntimeError("Recovery requires the preserved disk to be active and unattached.")
        availability = get("/availability/gpus?gpu_count=1&disks=" + previous["disk_id"])
        offers = availability.get("items", [])
        if not offers:
            # This endpoint has occasionally returned a transient empty result.
            time.sleep(1)
            availability = get("/availability/gpus?gpu_count=1&disks=" + previous["disk_id"])
            offers = availability.get("items", [])
        (ROOT / "infra/recovery_availability.json").write_text(json.dumps(availability, indent=2))
        gpu_offers = [o for o in offers if o.get("gpuMemory", 0) >= 24]
        if args.storage_only:
            gpu_offers = []
        if args.on_demand:
            gpu_offers = [o for o in gpu_offers if not o.get("isSpot")]
        # An on-demand CPU helper can recover artifacts without another GPU or
        # a second persistent disk while the original datacenter has no GPU.
        cpu_offers = [o for o in offers if o["gpuType"] == "CPU_NODE" and not o.get("isSpot")]
        choices = (cpu_offers or [o for o in offers if o.get("gpuMemory", 0) >= 24 and not o.get("isSpot")]) if args.storage_only else (gpu_offers or ([] if args.gpu_only else cpu_offers))
        if not choices:
            raise RuntimeError("No instance can currently attach the preserved disk.")
        def quote(offer):
            size = max(100 if offer.get("gpuMemory", 0) else 50, offer["disk"].get("minCount") or 0)
            rate = offer["prices"]["onDemand"] + size * (offer["disk"]["pricePerUnit"] or 0) + disk["priceHr"]
            return rate, size
        selected = min(choices, key=lambda o: quote(o)[0])
        rate, system_gb = quote(selected)
        wallet = get("/billing/wallet?limit=100")
        entries = [json.loads(line) for line in EVENTS.read_text().splitlines()]
        owned = {e[k] for e in entries for k in ("pod_id", "disk_id") if k in e}
        billed = sum(row["amount_usd"] for row in wallet["recent_billings"] if row["resource_id"] in owned)
        if billed + rate * 8 > previous["working_stop_usd"] or wallet["balance_usd"] < rate * 8 + 5:
            raise RuntimeError("Replacement would exceed the spend limit or wallet reserve.")
        archived = dict(previous, pod_terminated_at=pod.get("terminatedAt"),
                        termination_reason="provider-confirmed termination observed during recovery")
        with (ROOT / "infra/allocation_history.jsonl").open("a") as stream:
            stream.write(json.dumps(archived) + "\n")
        event("provider_termination_observed", pod_id=previous["pod_id"], provider_time=pod.get("terminatedAt"))
        state = dict(previous)
        for field in ("pod_response", "pod_created_at", "pod_terminated_at", "termination_reason", "deadline_epoch", "deadline_extended_at"):
            state.pop(field, None)
        state.update(pod_id=None, quoted_hourly_total=rate, gpu_hourly=selected["prices"]["onDemand"],
                     system_disk_hourly=system_gb * (selected["disk"]["pricePerUnit"] or 0),
                     persistent_disk_hourly=disk["priceHr"], disk_has_study_data=True,
                     recovery_mode=("storage_cpu" if selected["gpuType"] == "CPU_NODE" else "storage_gpu") if args.storage_only else ("gpu" if gpu_offers else "storage_cpu"),
                     initial_session_max_hours=0.5 if args.storage_only else 3, planned_at=now(),
                     pod_request={"pod": {"name": NAME + "-recovery-" + uuid.uuid4().hex[:8], "cloudId": selected["cloudId"],
                         "gpuType": selected["gpuType"], "socket": selected["socket"], "gpuCount": 1,
                         "diskSize": system_gb, "image": "ubuntu_22_cuda_12", "dataCenterId": selected["dataCenter"],
                         "country": selected["country"], "security": "secure_cloud", "maxPrice": round(rate + .01, 2),
                         "sshKeyId": previous["pod_request"]["pod"]["sshKeyId"], "autoRestart": False},
                         "provider": {"type": selected["provider"]}})
        save(state)
        BEAT.touch()
        event("recovery_planned", mode=state["recovery_mode"], hourly_total=rate, preserved_disk=state["disk_id"])
        print(json.dumps({"mode": state["recovery_mode"], "hourly_total": rate, "gpu_type": selected["gpuType"],
                          "datacenter": selected["dataCenter"], "preserved_disk": state["disk_id"]}))
        return
    if args.action == "prepare-resume":
        state = json.loads(STATE.read_text())
        if not state.get("pod_terminated_at"):
            raise RuntimeError("The prior pod must be terminated before resuming.")
        pods = get("/pods/").get("data", [])
        if any(p["id"] == state.get("pod_id") for p in pods):
            raise RuntimeError("Prior pod is still in the active list.")
        with (ROOT / "infra/allocation_history.jsonl").open("a") as stream:
            stream.write(json.dumps(state) + "\n")
        for field in ("pod_response", "pod_created_at", "pod_terminated_at", "termination_reason", "deadline_epoch"):
            state.pop(field, None)
        state["pod_id"] = None
        state["disk_has_study_data"] = (ROOT / "infra/upload_receipt.json").exists()
        save(state)
        BEAT.touch()
        print("Prior allocation archived; persistent disk retained for resumption.")
        return
    if args.action == "watchdog":
        while True:
            (ROOT / "infra/watchdog_status.json").write_text(json.dumps({"pid": os.getpid(), "utc": now()}))
            if STATE.exists():
                state = json.loads(STATE.read_text())
                if state.get("pod_terminated_at"):
                    return
                stale = time.time() - BEAT.stat().st_mtime if BEAT.exists() else 9999
                if state.get("pod_id") and (stale > 900 or time.time() > state["deadline_epoch"]):
                    try:
                        active = False
                        if time.time() <= state["deadline_epoch"]:
                            active = remote_job_active(state)
                        latest = json.loads(STATE.read_text())
                        if latest.get("pod_id") != state["pod_id"] or latest.get("pod_terminated_at"):
                            continue
                        reason = termination_reason(current_time=time.time(), deadline=latest["deadline_epoch"],
                                                    heartbeat_time=BEAT.stat().st_mtime if BEAT.exists() else 0,
                                                    remote_job_active=active)
                        if reason:
                            terminate(latest, reason)
                        elif active:
                            BEAT.touch()
                            event("watchdog_verified_active_job", pod_id=latest["pod_id"])
                    except Exception as exc:
                        event("watchdog_termination_error", error=str(exc))
            time.sleep(15)
    if args.action in ("plan", "retarget"):
        previous = json.loads(STATE.read_text()) if STATE.exists() else None
        if STATE.exists() and args.action == "plan":
            raise RuntimeError("An allocation plan already exists; inspect it before changing resources.")
        if previous and previous.get("pod_id"):
            raise RuntimeError("Retargeting is only allowed before any pod has been created.")
        inventory = json.loads((ROOT / "infra/inventory.json").read_text())
        eligible = [o for o in inventory["offers_24gb_plus"] if o["has_persistent_disk"]]
        selected = min(eligible, key=lambda o: o["total_hourly_100gb"])
        gpu, disk = selected["gpu"], selected["compatible_100gb_disks"][0]
        system_gb = max(100, gpu["disk"].get("minCount") or 0)
        rate = gpu["prices"]["onDemand"] + system_gb * (gpu["disk"]["pricePerUnit"] or 0) + 100 * disk["spec"]["pricePerUnit"]
        rate += sum((gpu.get(k, {}).get("defaultCount") or 0) * (gpu.get(k, {}).get("pricePerUnit") or 0) for k in ("vcpu", "memory"))
        if rate > 7.01 or inventory["wallet"]["balance_usd"] < 25:
            raise RuntimeError("Quote/balance outside prepared allocation limits.")
        if not inventory["matching_ssh_keys"]:
            raise RuntimeError("Existing public SSH key is not registered.")
        state = {"name": NAME, "planned_at": now(), "quoted_hourly_total": rate,
                 "gpu_hourly": gpu["prices"]["onDemand"], "system_disk_hourly": system_gb * (gpu["disk"]["pricePerUnit"] or 0),
                 "persistent_disk_hourly": 100 * disk["spec"]["pricePerUnit"],
                 "available_balance": inventory["wallet"]["balance_usd"], "working_stop_usd": 45,
                 "task_hard_cap_usd": 80, "initial_session_max_hours": 3,
                 "disk_request": {"disk": {"name": NAME + "-cache", "size": 100, "dataCenterId": gpu["dataCenter"]},
                                  "provider": {"type": gpu["provider"]}},
                 "pod_request": {"pod": {"name": NAME, "cloudId": gpu["cloudId"],
                    "gpuType": gpu["gpuType"], "socket": gpu["socket"], "gpuCount": 1,
                    "diskSize": system_gb, "image": "ubuntu_22_cuda_12", "dataCenterId": gpu["dataCenter"],
                    "country": gpu["country"], "security": "secure_cloud", "maxPrice": round(rate + 0.01, 2),
                    "sshKeyId": inventory["matching_ssh_keys"][0]["id"], "autoRestart": False},
                    "provider": {"type": gpu["provider"]}}, "pod_id": None, "disk_id": None}
        if previous and previous.get("disk_id"):
            if previous.get("disk_has_study_data", False):
                raise RuntimeError("Persistent disk contains study data; migrate it before retargeting.")
            old_disk = get("/disks/" + previous["disk_id"])
            if old_disk.get("pods") or old_disk.get("clusters"):
                raise RuntimeError("Cannot retire an attached disk.")
            # The upload receipt guards against deleting cached study artifacts.
            request("DELETE", "/disks/" + previous["disk_id"])
            event("empty_unattached_disk_deleted", disk_id=previous["disk_id"], reason="No compatible GPU capacity")
            state["retired_disks"] = previous.get("retired_disks", []) + [{
                "id": previous["disk_id"], "created_at": previous["disk_created_at"],
                "terminated_at": now(), "price_hr": old_disk["priceHr"]}]
        save(state)
        BEAT.touch()
        print(json.dumps(state, indent=2))
        return
    state = json.loads(STATE.read_text())
    if args.action == "delete-completed-disk":
        if not state.get("pod_terminated_at") or state.get("disk_deleted_at"):
            raise RuntimeError("Require a stopped pod and a disk not already deleted.")
        disk_id = state.get("disk_id")
        if not disk_id or args.confirm_disk_id != disk_id:
            raise RuntimeError("Explicit disk ID does not match the study allocation.")
        registry = json.loads((ROOT / "frozen_candidates.json").read_text())
        if not registry.get("all_attempts_closed") or registry["candidates"]:
            raise RuntimeError("This cleanup requires the completed empty-candidate study.")
        receipt = json.loads((ROOT / "infra/recovery_primary_study_receipt.json").read_text())
        archive = ROOT / "infra/primary_study_results.tar.gz"
        with archive.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != receipt["archive_sha256"] or not receipt["intact_features_crc_valid"]:
            raise RuntimeError("Completed study backup verification failed.")
        disk = get("/disks/" + disk_id)
        if disk.get("id") != disk_id or disk.get("name") != NAME + "-cache":
            raise RuntimeError("Provider disk identity does not match this study.")
        if disk.get("pods") != [] or disk.get("clusters") != []:
            raise RuntimeError("Refusing to delete a disk whose detachment is unconfirmed.")
        event("completed_disk_delete_requested", disk_id=disk_id,
              reason="User explicitly approved deletion after verified local backup",
              archive_sha256=actual)
        request("DELETE", "/disks/" + disk_id)
        state["disk_deleted_at"] = now()
        save(state)
        event("completed_disk_delete_accepted", disk_id=disk_id)
        print(json.dumps({"disk_id": disk_id, "deletion_requested_at": state["disk_deleted_at"],
                          "raw_cache_removed": True, "local_result_backup_verified": True}))
        return
    if args.action == "extend-active":
        if not .25 <= args.hours <= 8:
            raise RuntimeError("Extension duration must be between 0.25 and 8 hours.")
        if time.time() + args.hours * 3600 <= state.get("deadline_epoch", 0):
            raise RuntimeError("Requested duration would shorten the current deadline; no change made.")
        if not state.get("pod_id") or state.get("pod_terminated_at"):
            raise RuntimeError("No active study pod to extend.")
        wallet = get("/billing/wallet?limit=100")
        events = [json.loads(line) for line in EVENTS.read_text().splitlines()]
        owned = {e[k] for e in events for k in ("pod_id", "disk_id") if k in e}
        billed = sum(row["amount_usd"] for row in wallet["recent_billings"] if row["resource_id"] in owned)
        forecast = state["quoted_hourly_total"] * args.hours
        if billed + forecast > min(state["working_stop_usd"],state["task_hard_cap_usd"]) or wallet["balance_usd"] < forecast + 5:
            raise RuntimeError("Requested deadline would exceed the working/task spend limit or wallet reserve.")
        state["deadline_epoch"] = time.time() + args.hours * 3600
        state["deadline_extended_at"] = now()
        save(state)
        BEAT.touch()
        event("deadline_extended", hours=args.hours, billed_usd=billed, maximum_additional_usd=forecast)
        print(json.dumps({"hard_deadline_utc": datetime.fromtimestamp(state["deadline_epoch"], timezone.utc).isoformat(),
                          "requested_hours": args.hours, "maximum_additional_usd": forecast, "billed_so_far": billed,
                          "idle_heartbeat_timeout_seconds": 900}, indent=2))
        return
    if args.action.startswith("create-"):
        require_local_ssh_signing()
        watchdog = ROOT / "infra/watchdog_status.json"
        if not watchdog.exists() or time.time() - watchdog.stat().st_mtime > 45:
            raise RuntimeError("Live watchdog required before allocating.")
        BEAT.touch()
    if args.action == "create-disk":
        if state.get("disk_id"):
            raise RuntimeError("Disk already recorded; no duplicate allocation.")
        event("disk_create_requested", request=state["disk_request"])
        result = request("POST", "/disks/", state["disk_request"])
        state.update(disk_id=result["id"], disk_created_at=now(), disk_response=result)
        save(state)
        event("disk_created", disk_id=result["id"], hourly=result.get("priceHr"))
        print(json.dumps(result, indent=2))
    elif args.action == "create-pod":
        if state.get("pod_id") or not state.get("disk_id"):
            raise RuntimeError("Need one existing persistent disk and no recorded pod.")
        disk = get("/disks/" + state["disk_id"])
        if disk.get("status") != "ACTIVE":
            raise RuntimeError(f"Disk is not ready: {disk.get('status')}")
        body = dict(state["pod_request"], disks=[state["disk_id"]])
        state["deadline_epoch"] = time.time() + state.get("initial_session_max_hours", 3) * 3600
        save(state)
        event("pod_create_requested", request=body)
        result = request("POST", "/pods/", body)
        state.update(pod_id=result["id"], pod_created_at=now(), pod_response=result)
        save(state)
        event("pod_created", pod_id=result["id"], hourly=result.get("priceHr"))
        print(json.dumps({k: result.get(k) for k in ("id", "status", "priceHr", "sshConnection", "ip", "isSpot")}, indent=2))
    elif args.action == "status":
        BEAT.touch()
        result = {"disk": get("/disks/" + state["disk_id"]) if state.get("disk_id") else None,
                  "pod": get("/pods/" + state["pod_id"]) if state.get("pod_id") and not state.get("pod_terminated_at") else None}
        if state.get("pod_id") and not state.get("pod_terminated_at"):
            result["connection"] = get("/pods/status/?pod_ids=" + state["pod_id"])
        (ROOT / "infra/status.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    elif args.action == "terminate":
        terminate(state, "task requested shutdown")
        print("Pod termination requested; persistent disk retained.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error))
