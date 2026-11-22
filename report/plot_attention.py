"""Standalone figure from the paired, aggregate dev-only attention read."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='runs/answer_attention_statistics.json')
    parser.add_argument('--output-prefix', default='figures/dev_attention_read')
    args = parser.parse_args()
    report = json.loads(Path(args.input).read_text())
    before = np.array(report['last_prompt_heads_by_layer'])
    after = np.array(report['answer_prefix_heads_by_layer'])
    fig = plt.figure(figsize=(13, 4.8))
    grid = fig.add_gridspec(1,4,width_ratios=[1,1,.045,1.1])
    axes = [fig.add_subplot(grid[0,i]) for i in (0,1,3)]
    colorbar_axis = fig.add_subplot(grid[0,2])
    for ax, value, label in zip(axes[:2], (before,after), ('Last prompt token', 'Visible Answer: prefix')):
        heat = ax.imshow(np.maximum(value[...,0],1e-5), origin='lower', aspect='auto',
                         cmap='viridis', norm=LogNorm(vmin=1e-4,vmax=1))
        ax.set(title=label,xlabel='Attention head',ylabel='Decoder block (zero based)',xticks=[0,5,10,15])
    colorbar = fig.colorbar(heat, cax=colorbar_axis)
    colorbar.set_label('Attention mass on all DNA positions')
    layer = np.arange(len(before))
    axes[2].plot(layer,before[...,0].mean(1),label='Last prompt token',color='#0072B2')
    axes[2].plot(layer,after[...,0].mean(1),label='Answer: prefix',color='#D55E00')
    axes[2].set(xlabel='Decoder block (zero based)',ylabel='Mean DNA attention across heads',ylim=(0,None))
    axes[2].grid(alpha=.2)
    axes[2].legend(frameon=False,fontsize=8)
    fig.suptitle(f"Unedited model: dev attention read ({report['eligible_queries']} queries, {report['eligible_genomes']} genomes)")
    fig.text(.5,.02,'Paired eligible queries; equal genome weights. Answer prefix is reconstructed from visible generated text.\nNo gold labels enter this diagnostic. Attention mass alone does not establish causal use of DNA.',
             ha='center',fontsize=9)
    fig.subplots_adjust(top=.82,bottom=.23,left=.055,right=.98,wspace=.6)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.svg','.png'):
        fig.savefig(prefix.with_suffix(suffix),dpi=170)
    print(f'Saved {prefix}.svg and .png')


if __name__ == '__main__':
    main()
