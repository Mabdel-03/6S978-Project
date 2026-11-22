"""Export measured results, intervals and strata without reading generations."""
import argparse
import csv
import json
from pathlib import Path

METRICS=('intact_accuracy','shuffled_accuracy_mean','intact_minus_shuffled',
         'minority_accuracy','minority_shuffled_accuracy','evidence_conflict_follow_dna')


def rows_for(report,model,context,population,probes=None):
    rows=[]
    for stratum in ('overall','PRNP','non_PRNP','original_train','original_test_val'):
        if stratum not in report:
            continue
        section=report if stratum=='overall' else report[stratum]
        metrics=section['overall'] if stratum=='overall' else section['metrics']
        intervals=section['bootstrap_95']
        row={'model':model,'context':context,'population':population,'stratum':stratum,
             'n':metrics['n'],'minority_n':metrics['minority_n']}
        for name in METRICS:
            row[name]=metrics.get(name)
            limits=intervals.get(name) or [None,None]
            row[name+'_ci_low'],row[name+'_ci_high']=limits
        for name in ('intact_accuracy_change_vs_baseline','minority_accuracy_change_vs_baseline','intact_minus_shuffled_change_vs_baseline'):
            limits=intervals.get(name) or [None,None]
            row[name+'_ci_low'],row[name+'_ci_high']=limits
        for prefix,key in (('mcnemar','mcnemar'),('minority_mcnemar','minority_mcnemar')):
            test=section.get(key) or {}
            for name in ('gained','lost','exact_two_sided_p'):
                row[prefix+'_'+name]=test.get(name)
        row['full_dataset_gate_passes']=report.get('full_dataset_gate',{}).get('passes')
        if stratum=='overall' and probes:
            for label,key in (('projected_probe','projected_dna_ref_var_concatenated'),('final_residual_probe','residual_after_block_28')):
                value=probes['probes'][key]
                row[label+'_accuracy']=value['accuracy']
                row[label+'_minority_accuracy']=value['minority_accuracy']
        rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--output-dir',default='report/results')
    args=parser.parse_args()
    root=Path(args.root)
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    def add(folder,model,context,population,metrics_name=None,probes_name=None):
        metrics=folder/(metrics_name or population+'_metrics.json')
        if not metrics.exists():
            return
        probes=folder/(probes_name or population+'_probes.json')
        records.extend(rows_for(json.loads(metrics.read_text()),model,context,population,
                                json.loads(probes.read_text()) if probes.exists() else None))
    for population in ('dev','held_out','all'):
        add(root/'runs/baseline','original','full_cohort',population)
    add(root/'runs/baseline_dev','original','dev_selection','dev')
    names={1:'attempt1_centering',2:'attempt2_gene_ablation',3:'attempt3_contrast'}
    for attempt,name in names.items():
        folder=root/f'runs/attempt{attempt}'
        add(folder,name,'dev_selection','dev',probes_name='predictions_dev_probes.json')
        add(folder,name+'_random','dev_selection','dev',metrics_name='random_dev_metrics.json',probes_name='random_predictions_dev_probes.json')
    registry=root/'frozen_candidates.json'
    if registry.exists():
        for name in json.loads(registry.read_text())['candidates']:
            for population in ('dev','held_out','all'):
                add(root/'runs/final'/name,name,'final_full_cohort',population)
    majority=root/'runs/baseline/text_majority_control.json'
    if majority.exists():
        for population,report in json.loads(majority.read_text())['populations'].items():
            records.extend(rows_for(report,'text_majority_cv','diagnostic_label_fitted',population))
    if not records:
        raise RuntimeError('No completed metric files found.')
    columns=list(dict.fromkeys(key for row in records for key in row))
    with (output/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    (output/'metrics.json').write_text(json.dumps(records,indent=2))
    lines=['Measured values; accuracy and gaps are proportions. Missing cells mean not evaluated.',
           'Full-cohort and dev-selection contexts use separate matched unedited references. Probe coefficients fit labels and are excluded from edits.','',
           '| Model | Context | Population | n | Intact | Shuffled | Gap | Minority | Conflict follows DNA |',
           '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    def cell(value):
        return '—' if value is None else f'{100*value:.2f}%'
    for row in records:
        if row['stratum']=='overall':
            lines.append('| '+' | '.join([row['model'],row['context'],row['population'],str(row['n']),
                *(cell(row[k]) for k in ('intact_accuracy','shuffled_accuracy_mean','intact_minus_shuffled','minority_accuracy','evidence_conflict_follow_dna'))])+' |')
    (output/'table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Exported {len(records)} population/stratum rows to {output}.')


if __name__=='__main__':
    main()
