# Resource ledger

Task date: 2026-11-11 (America/New_York).

| Service | Hard cap | Hourly rate | Billed hours | Spend to date | State |
| --- | ---: | ---: | ---: | ---: | --- |
| Prime Intellect | $80.00 | $0.000000/hour current | See entries below | $17.8900 billed | All resources retired |
| Tinker | $50.00 | Not applicable | 0 | $0.00 | Optional Phase 6 only; no API calls |
| Colab | Not authorized | Not applicable | 0 | $0.00 | Not used |

Public repository and data downloads incur no GPU or API-credit charges.
Record actual GPU and persistent-disk rates, allocation timestamps, elapsed
hours, and running totals before starting paid work. Include disk charges while
the GPU is terminated, provisioning time, and other provider fees. Persist the
cache before terminating each idle pod. Do not claim local process exit stops
provider billing. A shutdown watchdog and a reserve below the available balance
must be established before renting.

The initial authenticated wallet balance was $50.00. A $45.00 working stop with
$5.00 reserved stays below the task's $80 cap. The latest reconciled balance is
reported below.

Initial cheapest quoted offer supporting persistent disk: DataCrunch
FIN-02, one H100 80 GB spot GPU, $2.544/hour; 100 GB system disk,
$0.0274/hour; separate 100 GB persistent disk, $0.02777778/hour. Combined quoted
rate $2.59917778/hour. A10 and A100 Lambda offers were cheaper but had no
compatible persistent disk. The community-cloud query returned no offers.

Initial pod deadline: three hours from creation (under $8 quoted cost).
The local watchdog requests termination after the spend-checked deadline or 15
minutes without a controller heartbeat when no verified remote job is active.
Remote job verification checks the process, working directory and recent log
progress. The hard deadline takes precedence. It is a local safeguard;
the agent also monitors status and terminates the pod when idle. Record actual
provider prices and timestamps in infra/events.jsonl and reconcile billing.

## Actual allocations and billing

The DataCrunch H100 spot create request returned HTTP 503 twice. No H100 pod
was created. Once that offer disappeared, the cheapest available offer with
persistent storage was Nebius H200 141 GB in us-central1.

| Resource | Rate/hour | Billed equivalent hours | Billed amount | State |
| --- | ---: | ---: | ---: | --- |
| DataCrunch 100 GB disk | $0.0274 | 0.64234 | $0.0176 | Deleted empty and unattached at 10:31:33 PM ET |
| Nebius H200 and system resources | $6.69 | 0.12329 | $0.8248 | Termination requested 10:44:45 PM ET; active pod list verified empty |
| Nebius 100 GB persistent disk | $0.01 | 22.99 | $0.2299 | Deleted empty before the RTX allocation |
| DataCrunch RTX 6000 Ada + system disk | $0.8144 | See reconciliation | See reconciliation | Provider terminated at 2026-11-13 05:13:13 UTC |
| DataCrunch recovery CPU + system disk | $0.0617 | See reconciliation | See reconciliation | Terminated at 05:36:18 UTC after artifact backup |
| DataCrunch A100 80 GB + system disk | $1.2084 | See reconciliation | See reconciliation | Provider terminated at 06:14:12 UTC |
| DataCrunch A6000 48 GB + system disk | $0.8974 | See reconciliation | See reconciliation | Local watchdog terminated at 07:22:49 UTC; active-job check subsequently fixed |
| DataCrunch RTX PRO 6000 Blackwell 96 GB + system disk | $2.8354 | See reconciliation | See reconciliation | Terminated 2026-11-13 12:41:35 UTC after verified backup |
| DataCrunch 100 GB study disk | $0.0274 | See reconciliation | See reconciliation | Deleted with user approval 2026-11-13 13:00:37 UTC |

Equivalent hours are the billed amount divided by the rate; provisioning
charges were $0/hour and are not represented as running time. Disk charges may
post with delay. Latest totals below include all study resources.

No code or data was uploaded to the earlier H200: the server accepted the registered
public key but SSH could not sign locally, and no SSH agent was available.
The pod was terminated promptly after this was established. No neural model
was loaded or run there. After the local agent repair, the RTX pod authenticated
successfully. Its persistent disk contains the study cache. Actual
combined RTX rate was $0.8418/hour; the initial quote was $0.842178/hour.
The A100 combined rate was $1.2358/hour and the A6000 rate was $0.9248/hour.
The final on-demand Blackwell combined rate was $2.8628/hour. This was the
available compatible GPU when storage recovery began. It completed the primary
baseline and all three edits/controls before shutdown. The last
spend-checked deadline was 2026-11-13 18:22:30 UTC. Its eight-hour forecast was
$22.9024 additional against $11.044 billed, below the $45 working stop.

## Latest reconciliation

UTC snapshot: 2026-11-13T13:03:06.659959+00:00. Study billed so far: **$17.8900**. Wallet: **$32.1100**.

| Resource | Type | Actual rate/hour | Billed equivalent hours | Amount billed | Last billed (UTC) |
| --- | --- | ---: | ---: | ---: | --- |
| 62e6471b643542feaac0e08e668fb042 | disks | $0.0274 | 9.12044 | $0.2499 | 2026-11-13T13:00:38.373000 |
| 8de78340707d4476aa79309ca86fd5aa | compute | $2.8354 | 4.89455 | $13.8780 | 2026-11-13T12:41:36.159000 |
| 0ce58a999a834261be2d6263f2ef20cc | compute | $0.8974 | 0.89046 | $0.7991 | 2026-11-13T07:22:49.396000 |
| b51a895053d14d25859b239f0759ff43 | compute | $1.2084 | 0.59111 | $0.7143 | 2026-11-13T06:14:12.313000 |
| c7d52a562f724f3cbe3e0ade9dc8781c | compute | $0.0617 | 0.14425 | $0.0089 | 2026-11-13T05:36:29.017000 |
| 078f0b099bfe41848c07fb99a014c059 | compute | $0.8144 | 1.43357 | $1.1675 | 2026-11-13T05:13:13.122000 |
| a8308cc8fc624f82a48e87d892c632d3 | disks | $0.0100 | 22.99000 | $0.2299 | 2026-11-13T03:42:58.005000 |
| 579421ac1c234560a4621c0699bac143 | compute | $6.6900 | 0.12329 | $0.8248 | 2026-11-12T03:45:26.344000 |
| 0b41532ddf8644d7a16f85f6e4764b12 | disks | $0.0274 | 0.64234 | $0.0176 | 2026-11-12T03:31:33.014000 |

Current resource rate: $0.000000/hour. Hard task cap $80; working stop $45. Equivalent hours are billed amount divided by the recorded provider rate, excluding zero-rate provisioning time.

GPU termination requested at 2026-11-13T12:41:35.759680+00:00; cache disk deletion accepted at 2026-11-13T13:00:37.940031+00:00. The user explicitly approved deleting the raw Evo2 cache after verified local result backup. Active pod and disk lists were confirmed empty. The provider may post delayed adjustments; this table records the latest posted charges.
