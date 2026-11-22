"""Separate paper-style diagnostic: fixed C=1, ten seeds, genome-grouped CV."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import warnings
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from eval import load_rows

saved=np.load(ROOT/'runs/baseline/reference_probe_165.features.npz')
by_id={r['example_id']:r for r in load_rows()}
rows=[by_id[str(eid)] for eid in saved['ids']]
y=np.array([r['answer'] for r in rows])
groups=np.array([r['genome_id'] for r in rows])
minority=np.array([r['minority_label'] for r in rows],dtype=bool)
report={'label_fitted_diagnostic_only':True,'queries':len(rows),'genomes':len(set(groups)),
        'config':{'C':1.0,'folds':5,'seeds':list(range(10)),'max_iter':5000,'standardize_inside_folds':True,
                  'source_method':'vendor/bio-mirage/analysis/dna_probe_raw.py and dna_probe_projected.py',
                  'separate_from_primary_probes':'Primary layer-wise diagnostic uses fixed C=0.1 and seed=0; no hyperparameter is selected by accuracy.',
                  'bootstrap':'5000 genome-cluster draws, seed 0, conditional on averaged fixed out-of-fold predictions.'},'probes':{}}
families={'raw_variant':saved['raw'][:,1],'raw_reference_variant':saved['raw'].reshape(len(rows),-1),
          'projected_variant':saved['projected'][:,1],'projected_reference_variant':saved['projected'].reshape(len(rows),-1)}
destination=ROOT/'runs/baseline/reference_probe_165.json'
if destination.exists():
    raise RuntimeError('Reference probe already exists; refusing replacement.')
for name,features in families.items():
    hits=[]
    notes=[]
    for seed in range(10):
        unique=np.array(sorted(set(groups)))
        np.random.default_rng(seed).shuffle(unique)
        assignment={g:i%5 for i,g in enumerate(unique)}
        folds=np.array([assignment[g] for g in groups])
        correct=np.empty(len(rows))
        for fold in range(5):
            train,test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
            scale=StandardScaler().fit(features[train])
            with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
                model=LogisticRegression(C=1.0,max_iter=5000,solver='lbfgs').fit(scale.transform(features[train]),y[train])
            correct[test]=model.predict(scale.transform(features[test]))==y[test]
            notes.extend(str(w.message) for w in caught)
        hits.append(correct)
    hits=np.array(hits)
    mean=hits.mean(0)
    members=defaultdict(list)
    for i,g in enumerate(groups):
        members[g].append(i)
    totals=np.array([[mean[ix].sum(),len(ix),(mean[ix]*minority[ix]).sum(),minority[ix].sum()] for ix in members.values()])
    draws=np.random.default_rng(0).integers(0,len(totals),size=(5000,len(totals)))
    sampled=totals[draws].sum(1)
    valid=sampled[:,3]>0
    result={'accuracy':float(mean.mean()),'fold_assignment_sd':float(hits.mean(1).std()),
            'minority_accuracy':float(mean[minority].mean()),'per_seed_accuracy':hits.mean(1).tolist(),
            'bootstrap_95':np.percentile(sampled[:,0]/sampled[:,1],[2.5,97.5]).tolist(),
            'minority_bootstrap_95':np.percentile(sampled[valid,2]/sampled[valid,3],[2.5,97.5]).tolist(),
            'dimensions':features.shape[1],'warnings':sorted(set(notes))}
    report['probes'][name]=result
    print(json.dumps({'probe':name,**result}),flush=True)
destination.write_text(json.dumps(report,indent=2))
