"""bm-medea: recompute TranscriptFormer (TF-Sapiens) contextual gene embeddings (CGE) from the source atlases,
to test the MedeaDB store's row <-> gene labels and to build a correctly-aligned biological input.

For each item context (disease, cell type) and state (disease / normal), up to --max-cells cells are sampled from
the CELLxGENE atlas (raw counts, var = Ensembl ids, obs.assay as TF's aux token), run through TF-Sapiens with
emb_type=cge exactly as the MedeaDB generation script does (transcriptformer inference defaults, 16-mixed), and
the per-gene CGEs are averaged over the sampled cells in which the gene was embedded (running mean, as MEDEA).
Saved: R/bm/medea/tfcge/<disease_key>/<group>.npz with ensembl ids, mean CGE (float16) and cell counts, for every
gene embedded in the group (needed to map MedeaDB rows back to genes).

    python -m dnaharness.bm.families.medea_tfcge --max-cells 128        (GPU job, envs/bm-tf)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bm.families import medea as M

CKPT = M.BM / "tf_ckpt" / "tf_sapiens"
OUT = M.BM / "tfcge"


def load_model(batch_size: int):
    import torch
    from omegaconf import OmegaConf
    import transcriptformer
    from transcriptformer.tokenizer.vocab import load_vocabs_and_embeddings
    from transcriptformer.model.model import Transcriptformer
    conf = Path(transcriptformer.__file__).parent / "cli" / "conf" / "inference_config.yaml"
    cfg = OmegaConf.merge(OmegaConf.create(json.load(open(CKPT / "config.json"))), OmegaConf.load(conf))
    cfg.model.checkpoint_path = str(CKPT)
    cfg.model.inference_config.load_checkpoint = str(CKPT / "model_weights.pt")
    cfg.model.data_config.aux_vocab_path = str(CKPT / "vocabs")
    cfg.model.data_config.esm2_mappings_path = str(CKPT / "vocabs")
    cfg.model.inference_config.emb_type = "cge"
    cfg.model.inference_config.batch_size = batch_size
    cfg.model.inference_config.obs_keys = ["medea_group"]
    cfg.model.inference_config.device = "cuda"
    # the CLI's defaults (transcriptformer inference, as in MedeaDB's generation script)
    cfg.model.data_config.clip_counts = 30
    cfg.model.data_config.filter_to_vocabs = True
    cfg.model.data_config.remove_duplicate_genes = False
    cfg.model.model_config.compile_block_mask = False     # no triton compile on the GPU nodes; same maths
    (gene_vocab, aux_vocab), emb_matrix = load_vocabs_and_embeddings(cfg)
    model = Transcriptformer(data_config=cfg.model.data_config, model_config=cfg.model.model_config,
                             loss_config=cfg.model.loss_config, inference_config=cfg.model.inference_config,
                             gene_vocab_dict=gene_vocab, aux_vocab_dict=aux_vocab, emb_matrix=emb_matrix)
    sd = torch.load(cfg.model.inference_config.load_checkpoint, weights_only=True, map_location="cuda")
    model.load_state_dict(sd)
    model.eval().cuda()
    return cfg, model, gene_vocab, aux_vocab


def run(max_cells: int, batch_size: int, seed: int = 0, diseases=None):
    import anndata as ad
    import scipy.sparse as sp
    import torch
    from torch.utils.data import DataLoader
    from transcriptformer.data.dataloader import AnnDataset
    cfg, model, gene_vocab, aux_vocab = load_model(batch_size)
    dc = cfg.model.data_config
    items = M.load_manifest()
    rng = np.random.default_rng(seed)
    for dk, g in items.groupby("disease_key"):
        if diseases and dk not in diseases:
            continue
        a = ad.read_h5ad(M.BM / "atlas" / f"{dk}.h5ad")
        ct = np.array([M._norm(x) for x in a.obs["cell_type"].astype(str)])
        ds = a.obs["disease"].astype(str).values
        dstate = sorted(set(ds) - {"normal"})[0]
        raw = sp.csr_matrix(a.raw.X if a.raw is not None else a.X)
        ens = [str(x).split(".")[0] for x in a.var.index]
        for ctx in sorted(g.context.unique()):
            key = ctx.split("|")[1]
            key = "endothelial_cell" if key == "endothelial" else key
            for state, sval in (("disease", dstate), ("normal", "normal")):
                out = OUT / dk / f"{key}__{state}.npz"
                if out.exists():
                    continue
                idx = np.where((ct == key) & (ds == sval))[0]
                if len(idx) > max_cells:
                    idx = np.sort(rng.choice(idx, max_cells, replace=False))
                sub = ad.AnnData(X=raw[idx].astype(np.float32),
                                 obs=pd.DataFrame({"assay": a.obs["assay"].astype(str).values[idx],
                                                   "medea_group": f"{ctx}|{state}"},
                                                  index=a.obs.index[idx].astype(str)),
                                 var=pd.DataFrame({"ensembl_id": ens}, index=ens))
                dataset = AnnDataset([sub], gene_vocab=gene_vocab, aux_vocab=aux_vocab,
                                     max_len=cfg.model.model_config.seq_len, pad_zeros=dc.pad_zeros,
                                     pad_token=dc.gene_pad_token, sort_genes=dc.sort_genes,
                                     filter_to_vocab=dc.filter_to_vocabs, filter_outliers=dc.filter_outliers,
                                     gene_col_name=dc.gene_col_name, normalize_to_scale=dc.normalize_to_scale,
                                     randomize_order=dc.randomize_genes, min_expressed_genes=dc.min_expressed_genes,
                                     clip_counts=dc.clip_counts, obs_keys=["medea_group"],
                                     remove_duplicate_genes=dc.remove_duplicate_genes, use_raw=False)
                dl = DataLoader(dataset, batch_size=batch_size, num_workers=0, drop_last=False,
                                collate_fn=dataset.collate_fn)
                sums, cnt = {}, {}
                t0 = time.time()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    for bi, batch in enumerate(dl):
                        batch.gene_counts = batch.gene_counts.cuda()
                        batch.gene_token_indices = batch.gene_token_indices.cuda()
                        if batch.aux_token_indices is not None:
                            batch.aux_token_indices = batch.aux_token_indices.cuda()
                        res = model.predict_step(batch, bi)
                        for cell in res["embeddings"]:
                            for gene, e in cell.items():
                                if gene in sums:
                                    sums[gene] += e.astype(np.float64)
                                    cnt[gene] += 1
                                else:
                                    sums[gene] = e.astype(np.float64)
                                    cnt[gene] = 1
                genes = sorted(sums)
                X = np.stack([sums[x] / cnt[x] for x in genes]).astype(np.float16) if genes else np.zeros((0, 2048))
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez(out, ensembl=np.array(genes, dtype="U"), X=X, n_cells=np.array([cnt[x] for x in genes]),
                         n_sampled=len(idx), n_total=int(((ct == key) & (ds == sval)).sum()))
                print(f"{dk} {key} {state}: {len(idx)} cells, {len(genes)} genes, {time.time() - t0:.0f}s",
                      flush=True)
        del a, raw


def main(argv=None):
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--diseases", nargs="*", default=None)
    a = ap.parse_args(argv)
    run(a.max_cells, a.batch_size, diseases=a.diseases)


if __name__ == "__main__":
    main()
