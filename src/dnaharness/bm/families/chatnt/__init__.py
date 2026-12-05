"""bm-chatnt: ChatNT (InstaDeepAI/ChatNT: NT-v2 500M encoder -> Perceiver resampler (64 tokens) -> frozen
Vicuna-7B) on the classification tasks of its own instruction data, InstaDeepAI/ChatNT_training_data.

  common.py    task registry, label <-> option wording, the BioMirage selection / shuffles (imported from the
               vendored bio-mirage chatnt_driver so the three paper tasks get exactly the paper's queries)
  build.py     raw parquet -> R/bm/chatnt/{manifest.parquet, probe_train.parquet, answer_templates.json}
               and the Harbor tasks R/datasets/bm-chatnt/<condition>/<task>/ (bm.harbor.TaskWriter)
  analysis.py  native-arm scoring (acc, MCC, AUROC, wt - shuf with item-bootstrap CIs), probes on ChatNT's
               own encoder / resampler output (bm.probe.fit_predict), probe - ChatNT gaps, summary.md + CSVs

Conditions: wt; shuf_dna (mononucleotide shuffle, bio-mirage seed 0); on the three BioMirage tasks also
shuf_dna_s1 / shuf_dna_s2 (seeds 1, 2: the paper averages three seeds) and shuf_dinuc (dinucleotide-preserving).
"""
