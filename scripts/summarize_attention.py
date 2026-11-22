"""Summarize unlabeled attention measurements; never inspect query outputs."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(values):
    records = []
    for layer, heads in enumerate(values):
        for head, v in enumerate(heads):
            dna, gene, dna_per, gene_per, ref, var, _, _ = map(float, v)
            records.append({'layer': layer, 'head': head, 'dna_mass': dna,
                            'gene_mass': gene, 'dna_per_token': dna_per,
                            'gene_per_token': gene_per, 'reference_mass': ref,
                            'variant_mass': var, 'variant_share_of_dna': var / dna if dna else None})
    a = np.array(values)
    return {'mean_dna_mass': float(a[..., 0].mean()),
            'mean_gene_mass': float(a[..., 1].mean()),
            'mean_dna_per_token': float(a[..., 2].mean()),
            'mean_gene_per_token': float(a[..., 3].mean()),
            'top_dna_heads': sorted(records, key=lambda r: r['dna_mass'], reverse=True)[:12],
            'largest_variant_reference_contrasts': sorted(records, key=lambda r: abs(r['variant_mass'] - r['reference_mass']), reverse=True)[:12]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--read', required=True)
    parser.add_argument('--answer')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    r = json.loads(Path(args.read).read_text())
    values = [r['attention'][str(i)]['heads'] for i in range(len(r['attention']))]
    result = {'projected_tokens': r['projected_tokens'],
              'last_prompt_query_weighted': summarize(values),
              'label_use': 'None; head ranking uses attention masses only.'}
    if args.answer:
        answer = json.loads(Path(args.answer).read_text())
        result.update(answer_prefix_caveat=answer['limitation'],
                      eligible_queries=answer['eligible_queries'],
                      eligible_genomes=answer['eligible_genomes'],
                      paired_last_prompt_genome_weighted=summarize(answer['last_prompt_heads_by_layer']),
                      answer_prefix_genome_weighted=summarize(answer['answer_prefix_heads_by_layer']))
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({name: {key: value for key, value in section.items() if key.startswith('mean_')}
                      for name, section in result.items() if isinstance(section, dict) and 'mean_dna_mass' in section}, indent=2))


if __name__ == '__main__':
    main()
