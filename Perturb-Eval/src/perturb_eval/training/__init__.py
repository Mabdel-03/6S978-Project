"""Adapted C2S systems (regime ``adapted``; DR-024): train-only fine-tunes of the locked C2S parents.

Modules
-------
``config``     the frozen recipe (configs/training/c2s_adapted.yaml) and output paths.
``select``     train-only arm selection per split profile (G02 from the built split; G00 from the PerturbQA splits).
               Metadata only: no cell is read here.
``leakage``    the machine check (no training / early-stopping arm is a test node, no target is a held-out target,
               no read row belongs to a test arm). A violation is a hard stop with an incident record.
``examples``   deterministic (control sentence, perturbed sentence) construction from canonical single cells, in the
               benchmark's inference protocol (models/c2s.py), plus prompt/response tokenization.
``build_data`` CPU driver (pe-orch): select -> check -> read train/dev cells -> example files + manifest.
``trainer``    GPU trainer (pe-train: torch 2.11, transformers 5.23), resume-safe.
``export``     HF export of the selected weights and the per-file sha256 lock.
``sanity``     dev-only sanity: dev loss, valid/copy rates vs the frozen parent, card cell-type example.

The core package never imports torch: only ``trainer`` and ``sanity`` (GPU parts) do, lazily.
"""
