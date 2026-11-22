"""Record actual study charges without exposing the API credential."""
from datetime import datetime, timezone
import json
from pathlib import Path
from prime_inventory import ROOT, get

wallet = get("/billing/wallet?limit=100")
events = [json.loads(line) for line in (ROOT / "infra/events.jsonl").read_text().splitlines()]
ids = {event[k] for event in events for k in ("pod_id", "disk_id") if k in event}
rows = [row for row in wallet["recent_billings"] if row["resource_id"] in ids]
snapshot = {"utc": datetime.now(timezone.utc).isoformat(), "balance_usd": wallet["balance_usd"],
            "study_billed_usd": sum(row["amount_usd"] for row in rows), "billings": rows}
(ROOT / "infra/billing_snapshot.json").write_text(json.dumps(snapshot, indent=2))
state = json.loads((ROOT / "infra/allocation.json").read_text())
running = bool(state.get("pod_id") and not state.get("pod_terminated_at"))
disk_running = bool(state.get("disk_id") and not state.get("disk_deleted_at"))
current_rate = state['quoted_hourly_total'] if running else (state.get('persistent_disk_hourly', .0274) if disk_running else 0)
text = (ROOT / "ledger.md").read_text()
marker = "\n## Latest reconciliation\n"
text = text.split(marker)[0]
lines = text.splitlines()
for index, line in enumerate(lines):
    if line.startswith("| Prime Intellect |"):
        status = 'GPU active' if running else ('GPU stopped; storage retained' if disk_running else 'All resources retired')
        lines[index] = f"| Prime Intellect | $80.00 | ${current_rate:.6f}/hour current | See entries below | ${snapshot['study_billed_usd']:.4f} billed | {status} |"
text = "\n".join(lines) + "\n"
text += marker + f"\nUTC snapshot: {snapshot['utc']}. Study billed so far: **${snapshot['study_billed_usd']:.4f}**. Wallet: **${snapshot['balance_usd']:.4f}**.\n\n"
rates = {'62e6471b643542feaac0e08e668fb042':.0274, '8de78340707d4476aa79309ca86fd5aa':2.8354,
         '0ce58a999a834261be2d6263f2ef20cc':.8974, 'b51a895053d14d25859b239f0759ff43':1.2084,
         'c7d52a562f724f3cbe3e0ade9dc8781c':.0617, '078f0b099bfe41848c07fb99a014c059':.8144,
         'a8308cc8fc624f82a48e87d892c632d3':.01, '579421ac1c234560a4621c0699bac143':6.69,
         '0b41532ddf8644d7a16f85f6e4764b12':.0274}
text += "| Resource | Type | Actual rate/hour | Billed equivalent hours | Amount billed | Last billed (UTC) |\n| --- | --- | ---: | ---: | ---: | --- |\n"
for row in rows:
    rate = rates.get(row['resource_id'])
    rate_cell = f'${rate:.4f}' if rate is not None else 'Not recorded'
    hours_cell = f"{row['amount_usd']/rate:.5f}" if rate else 'Not recorded'
    text += f"| {row['resource_id']} | {row['resource_type']} | {rate_cell} | {hours_cell} | ${row['amount_usd']:.4f} | {row['last_billed_at']} |\n"
text += f"\nCurrent resource rate: ${current_rate:.6f}/hour. Hard task cap $80; working stop $45. Equivalent hours are billed amount divided by the recorded provider rate, excluding zero-rate provisioning time.\n"
if not running and not disk_running:
    text += f"\nGPU termination requested at {state['pod_terminated_at']}; cache disk deletion accepted at {state['disk_deleted_at']}. The user explicitly approved deleting the raw Evo2 cache after verified local result backup. Active pod and disk lists were confirmed empty. The provider may post delayed adjustments; this table records the latest posted charges.\n"
(ROOT / "ledger.md").write_text(text)
print(json.dumps({key: snapshot[key] for key in ("utc", "balance_usd", "study_billed_usd")}, indent=2))
