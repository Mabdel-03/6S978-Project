# DR-017 — Data construction runs on one pinned BLAS kernel with one thread

Date: 2026-12-07 · Status: accepted · Incident: G3 programs D03/D05 exit 3 (jobs 32002302, 32002304)

## Context
Two P05 program-label jobs stopped with the "labels and public program definition disagree" hard stop, even
though the same command passed when re-run on the login node. Diagnosis:

* `pe-orch`'s numpy uses a DYNAMIC_ARCH OpenBLAS 0.3.34. It picks kernels per CPU: SkylakeX on Zen 4/5 and
  Cascade Lake, Haswell or Zen on other nodes. ORCD partitions mix these.
* The label pipeline has two BLAS calls, both float32 SGEMM:
  * the bootstrap arm means `w @ z` (`data/effects.bootstrap_means`, used by outcomes, contrasts and
    combinations);
  * the program projection (`data/programs.project`).
* Their results change with the kernel and with the thread count. The same D05 context gave
  `eps_prog` 0.029824471101 (SkylakeX, 8 threads, which built the public asset) and 0.029824467376
  (Haswell, 1 thread). Program-label hashes differed between 16 and 1 threads on the same node.
* Every G3 artifact computed before this record therefore depended on which node ran it:
  * the outcomes (bootstrap s.e.);
  * responsiveness, panels and labels;
  * public program assets.

  A requeue on a different node could not reproduce them. That violates the G3 gate's "byte-identical
  re-run" and could flip borderline labels.

## Decision
* Every data-construction command runs with the following, exported before Python starts by every CPU sbatch:
  * `OPENBLAS_CORETYPE=Haswell` (AVX2+FMA, present on every ORCD x86 node);
  * `OPENBLAS_NUM_THREADS=1`;
  * `OMP_NUM_THREADS=1`.

  The CLI groups `data`, `splits`, `labels`, `tasks` and `baselines` refuse to run otherwise. The guard is
  `perturb_eval/determinism.py` and the command exits 2. The guard checks both the environment and the loaded
  library's kernel and thread count through threadpoolctl.
* Single-threaded SGEMM costs a few seconds per arm at these sizes. Parallelism comes from jobs, never from
  BLAS threads.
* All G3 outputs built before this record moved to `derived/_superseded/20261207-blas-nondeterminism/`:
  outcomes D02–D06, labels, panels D02–D06/P06/P07P08/P09, and public program assets. The full chain was
  rebuilt under the pinned configuration with jobs 32003964 to 32004003. D01 legacy panels, the P01/P02 and
  S01–S03 task builds, the splits and the public control assets involve no BLAS call, so they are unchanged.
* The repro check (`slurm/pe_labels.sbatch repro`) re-runs a source on a different node. It must be
  byte-identical, and a difference is a hard stop.

## Consequence
Gold labels, intervals and public program margins are now a deterministic function of the locked inputs and
the code on x86-64 with AVX2. GPU model inference is outside this record: vLLM sampling is distributional and is
covered by DR-004 and DR-006.

## Amendment (same day): numpy's own SIMD dispatch
The first pinned rebuild still stopped on programs D03 (job 32003995, node2109). Public eps_prog was 0.052873823791742325
(job 32003981, node4511) and the labels gave 0.05287383496761322, with the same OpenBLAS kernel and thread count on
both sides. The remaining source was numpy itself:

* numpy 2.5 dispatches float32/float64 transcendental ufuncs per CPU: X86_V4/AVX-512 kernels where present, X86_V3
  (AVX2) elsewhere. `numpy.lib.introspect.opt_func_info` showed `log1p` on X86_V4 on the login node.
* Measured: float32 `log1p` of the same 2M values hashes differently between the two dispatch levels.
* `log1p` is in every log1p-tp10k value, so outcomes, labels, program assets and the public control assets'
  `mean_log1p_tp10k` all depended on the node's AVX-512 support.

Decision:
* `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`, the X86_V4/AVX-512 targets of this numpy build, joins
  the required environment and every CPU sbatch.
* The guard checks the *current* target of every ufunc loop and refuses any X86_V4/AVX-512 one.
* Cross-node probes (AVX-512 and non-AVX-512 nodes) must hash identically before the chain is resubmitted.
* The partial first rebuild moved to `derived/_superseded/20261207-numpy-dispatch/`, and the chain was rebuilt
  again.
* The public control assets were rebuilt under the pins into a scratch location and compared byte for byte with the
  live assets (result recorded in the G3 gate row).

## Amendment 2 (same day): the forced core type is withdrawn, data construction is BLAS-invariant by construction
The cross-node probes for amendment 1 (`derived/repro/dispatch_check/probe-*.out`) ran with the pinned environment on
Zen3, Zen4, Zen5 and Sapphire Rapids nodes:
* `log1p`, the log1p-tp10k matrix, column means, SDs and quantiles hashed identically on all of them.
* Float32 SGEMM did not: one hash on Zen4/Zen5 (EPYC 9474F, 9135) and another on Zen3/Sapphire Rapids (EPYC 7543,
  7643; Xeon 8462Y+), although threadpoolctl reported the Haswell kernel and one thread everywhere.
* On the Zen5 login node, `OPENBLAS_CORETYPE=Haswell` made float64 DGEMM segfault (30×700 @ 700×300). Without the
  override it runs.

A forced core type evidently runs another core's kernels with blocking derived from the detected CPU. It neither
fixes the bits nor is safe.

Decision:
* `OPENBLAS_CORETYPE` is **forbidden**. The guard refuses it if set, and every CPU sbatch unsets it.
  `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and the numpy dispatch pin stay.
* **Bootstrap arm means are exact.** `data.effects.exact_weighted_sums` puts Z on the grid 2^-S, with S ≤ 30 chosen
  so that (Σ weights) · max|Z| · 2^S < 2^52.
  * For log1p-tp10k values this changes nothing ≥ 2^-7 and moves smaller ones by < 2^-31.
  * Every product and partial sum of the multinomial-count × Z product is then exactly representable in float64, so
    DGEMM returns the same bits for any kernel, blocking, FMA order or thread split.
  * Unit tests check equality with an integer-matmul reference and bit-invariance under cell permutation and gene
    blocking.
* **Program activities are BLAS-free.** `data.programs.project` gathers each program's members and reduces them
  with numpy's axis-0 add (fixed sequential order, elementwise, so SIMD width does not matter). They are float64 now,
  float32 before.
* A tokenizer-based unit test (`test_no_blas_products_in_data_construction`) fails on any other matrix product,
  `dot`, `matmul`, `einsum` or `tensordot` under `src/perturb_eval/data/`.
* **Baselines** (`baselines/models.py`: ridge, logistic) still use float64 BLAS. Their fits are reproducible on one
  CPU family with one thread. Across families they may differ in the last bits. Their predictions are frozen and
  hashed submission artifacts, so scoring is unaffected. A cross-family refit is compared with tolerance (atol 1e-9),
  not bytes, and the fit records the CPU model.
* The amendment-2 probe (`probe2.py`) runs the outcome intervals, program activities and intervals, eps_prog and a
  20000-cell exact sum on each CPU family. All hashes must agree before the G3 chain is resubmitted; the result is
  recorded in the G3 gate row.
* Nothing built under amendment 1 survives except the public control assets. A pinned rebuild on two nodes was
  identical, 65 of 65, and they involve no matrix product. The cancelled chain's partial outputs are already under
  `derived/_superseded/20261207-numpy-dispatch/`.
