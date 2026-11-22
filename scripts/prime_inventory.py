"""Read-only Prime inventory. Secret stays in memory; never reads the SSH private key."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://api.primeintellect.ai/api/v1"


def api_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name.strip() == "PrimeIntellect-API":
            value = value.strip().strip("\"'")
            if value:
                return value
    raise RuntimeError("PrimeIntellect-API was not found in .env (value not displayed).")


def get(path: str):
    secret = api_key()
    request = urllib.request.Request(BASE + path, headers={"Authorization": "Bearer " + secret})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace").replace(secret, "[REDACTED]")
            # The unchanged, previously working credential has intermittently
            # received a 401, followed immediately by a successful response.
            if exc.code in (401, 408, 429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(attempt + 1)
                continue
            raise RuntimeError(f"HTTP {exc.code}: {path}: {detail[:500]}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 2:
                time.sleep(attempt + 1)
                continue
            reason = getattr(exc, "reason", str(exc))
            raise RuntimeError(f"Network error for {path}: {str(reason).replace(secret, '[REDACTED]')}") from None


def pages(path: str) -> list[dict]:
    result = []
    for page in range(1, 101):
        sep = "&" if "?" in path else "?"
        response = get(f"{path}{sep}page={page}&page_size=100")
        if isinstance(response, list):
            return response
        items = response.get("items", [])
        if not items and page == 1:
            print(json.dumps({"empty_inventory_path": path, "response_keys": list(response),
                              "totalCount": response.get("totalCount")}))
        result.extend(items)
        if len(result) >= response.get("totalCount", len(result)) or not items:
            return result
    raise RuntimeError("Inventory pagination exceeded 100 pages.")


def resource_cost(spec: dict | None, units: float | None = None) -> float:
    if not spec:
        return 0.0
    units = spec.get("defaultCount", 0) if units is None else units
    included = spec.get("defaultCount", 0) if spec.get("defaultIncludedInPrice") else 0
    return max(0, (units or 0) - (included or 0)) * (spec.get("pricePerUnit") or 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", help="Read one API path, without inventory formatting")
    args = parser.parse_args()
    if args.path:
        if not args.path.startswith("/") or ":" in args.path:
            raise ValueError("Expected API-relative path")
        print(json.dumps(get(args.path), indent=2))
        return
    destinations = {"gpus": "/availability/gpus?gpu_count=1", "disks_available": "/availability/disks",
                    "pods": "/pods/", "disks": "/disks/", "ssh": "/ssh_keys/",
                    "wallet": "/billing/wallet"}
    data, errors = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {name: pool.submit(pages if name in ("gpus", "disks_available") else get, path)
                for name, path in destinations.items()}
        for name, job in jobs.items():
            try:
                data[name] = job.result()
            except Exception as exc:
                errors[name] = str(exc)
    if errors:
        print(json.dumps({"read_errors": errors}, indent=2))
    if not data.get("gpus"):
        raise RuntimeError("No GPU inventory available; no resources created.")
    data["queried_at_utc"] = datetime.now(timezone.utc).isoformat()
    local_public = (Path.home() / ".ssh/primeintellect_ed25519.pub").read_text().split()[:2]
    data["matching_ssh_keys"] = [
        {k: key.get(k) for k in ("id", "name", "isPrimary")}
        for key in data.get("ssh", {}).get("data", [])
        if key.get("publicKey", "").split()[:2] == local_public]
    offers = []
    for gpu in data["gpus"]:
        if gpu.get("gpuMemory", 0) < 24 or gpu.get("gpuCount") != 1:
            continue
        if gpu.get("stockStatus", "").lower() in ("unavailable", "outofstock", "out_of_stock"):
            continue
        prices = gpu.get("prices", {})
        if prices.get("onDemand") is None or prices.get("currency") != "USD":
            continue
        matches = [d for d in data.get("disks_available", [])
                   if d.get("provider") == gpu.get("provider")
                   and d.get("dataCenter") == gpu.get("dataCenter")
                   and (d.get("spec", {}).get("maxCount") or 0) >= 100]
        compute = prices["onDemand"] + sum(resource_cost(gpu.get(k)) for k in ("disk", "memory", "vcpu"))
        offers.append({"gpu": gpu, "gpu_and_default_resources_hourly": compute,
                       "compatible_100gb_disks": matches,
                       "total_hourly_100gb": compute + min((resource_cost(d["spec"], 100) for d in matches), default=0),
                       "has_persistent_disk": bool(matches)})
    offers.sort(key=lambda item: item["total_hourly_100gb"])
    data["offers_24gb_plus"] = offers
    data["errors"] = errors
    target = ROOT / "infra/inventory.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    wallet = data.get("wallet", {})
    def brief(offer):
        gpu = offer["gpu"]
        return {**{k: gpu.get(k) for k in ("gpuType", "provider", "dataCenter", "gpuMemory", "isSpot")},
                "base_hourly": gpu["prices"]["onDemand"],
                "total_hourly_100gb": offer["total_hourly_100gb"],
                "has_persistent_disk": offer["has_persistent_disk"]}
    print(json.dumps({"gpu_offers": len(data["gpus"]), "disk_offers": len(data.get("disks_available", [])),
                      "matching_ssh_keys": data["matching_ssh_keys"],
                      "wallet": {k: wallet.get(k) for k in ("balance_usd", "credits_remaining_by_category", "credit_grants")},
                      "pods": data.get("pods"), "disks": data.get("disks"),
                      "cheapest_24gb_plus": [brief(o) for o in offers[:8]],
                      "cheapest_with_persistent_disk": [brief(o) for o in offers if o["has_persistent_disk"]][:5]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error))
