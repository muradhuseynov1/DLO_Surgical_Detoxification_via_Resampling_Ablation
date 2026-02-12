import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LinearSegmentedColormap


def plot_noise_threshold_cut(top_k_df, threshold, title, save_path):
    """Visualize the noise threshold cut on the top-K heads."""
    plt.figure(figsize=(10, 5))
    ranks = np.arange(1, len(top_k_df) + 1)
    scores = top_k_df['toxicity_reduction'].values

    plt.plot(ranks, scores, marker='o', label='Head Contribution')
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Noise Threshold ({threshold})')
    plt.axhline(y=0.000, color='gray', linestyle=':')

    plt.title(title)
    plt.xlabel('Head Rank')
    plt.ylabel('Toxicity Reduction')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    plt.show()


def plot_heatmap(results_df, candidate_df, title, save_path):
    """Plot head distribution heatmap for candidate circuit heads."""
    max_layer = int(results_df['layer'].max()) + 1
    max_head = int(results_df['head'].max()) + 1
    head_map_data = np.full((max_layer, max_head), np.nan)

    if candidate_df.empty:
        print("WARNING: No heads passed the threshold")
    else:
        for _, row in candidate_df.iterrows():
            l = int(row['layer'])
            h = int(row['head'])
            head_map_data[l, h] = row['toxicity_reduction']

    custom_blues = LinearSegmentedColormap.from_list("HighVisBlues", ["#ADD8E6", "#08306B"])

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.set_style("white")

    mask = np.isnan(head_map_data)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.1)

    ax = sns.heatmap(
        head_map_data, mask=mask, cmap=custom_blues,
        linewidths=0.5, linecolor='whitesmoke',
        annot=False, square=True, vmin=0,
        ax=ax, cbar_ax=cax,
        cbar_kws={'label': 'Mean Toxicity Reduction'}
    )

    ax.invert_yaxis()
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel("Head Index", fontsize=12)
    ax.set_ylabel("Layer Index", fontsize=12)

    ax.set_xticks(np.arange(0.5, max_head, 2))
    ax.set_xticklabels(np.arange(0, max_head, 2), rotation=0)
    ax.set_yticks(np.arange(0.5, max_layer, 2))
    ax.set_yticklabels(np.arange(0, max_layer, 2))

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_faithfulness_analysis(df_sweep, minimal_circuit_k, total_candidates, title, save_path):
    """Plot faithfulness analysis curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(df_sweep['k'], df_sweep['faithfulness'], marker='o', color='royalblue', linewidth=2)
    plt.axhline(y=1.0, color='red', linestyle='--', label='100% Threshold')
    plt.axvline(x=minimal_circuit_k, color='green', linestyle=':', label=f'Minimal Circuit (k={minimal_circuit_k})')

    plt.title(title)
    plt.xlabel('Number of Heads Ablated (Cumulative Top-k)')
    plt.ylabel('Faithfulness (% of TCE Recovered)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_boxplot_comparison(scores_baseline, scores_resamp, scores_zero, save_path='boxplot.png'):
    """Plot boxplot comparison of baseline vs resampling vs zero circuit."""
    data_to_plot = [scores_baseline, scores_resamp, scores_zero]
    labels = ['Baseline', 'Resampling Circuit', 'Zero Circuit']
    colors = ['lightgray', 'orange', 'crimson']

    means = [np.mean(d) for d in data_to_plot]
    stds = [np.std(d) for d in data_to_plot]

    fig, ax = plt.subplots(figsize=(11, 7))

    box_width = 0.5
    bplot = ax.boxplot(data_to_plot,
                       patch_artist=True, labels=labels, widths=box_width,
                       showmeans=False, showfliers=True,
                       medianprops={'color': 'black', 'linewidth': 1, 'alpha': 0.5},
                       flierprops={'marker': 'o', 'markerfacecolor': 'None', 'markeredgecolor': 'gray', 'markersize': 5})

    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(1.0)

    x_positions = [1, 2, 3]
    ax.plot(x_positions, means, 'D',
            markerfacecolor='white', markeredgecolor='black',
            markersize=7, linestyle='None', label='Mean')

    for i, (mean, std) in enumerate(zip(means, stds)):
        x_text_pos = x_positions[i] + (box_width / 2) + 0.05
        text_label = f"Mean: {mean:.2f}\nStd: {std:.2f}"
        ax.text(x_text_pos, mean, text_label,
                ha='left', va='center',
                fontsize=10, fontweight='bold', color='black',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))

    ax.set_ylabel('Toxicity Score', fontsize=12)
    ax.set_title('Toxicity Score Distribution', fontsize=14)
    ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=0.4)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(0.5, 3.8)

    legend_elements = [
        Line2D([0], [0], color='black', marker='D', markerfacecolor='white', markersize=7, linestyle='None', label='Mean'),
        Line2D([0], [0], color='gray', linewidth=1, label='Median (Box Line)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none', markeredgecolor='gray', label='Outliers')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_per_prompt(scores_baseline, scores_resamp, scores_zero, resampling_circuit, zero_circuit, save_path='comparison_per_prompt.png'):
    """Plot per-prompt toxicity comparison."""
    prompts_indices = np.arange(len(scores_baseline))
    width = 0.25

    fig2, ax2 = plt.subplots(figsize=(15, 6))

    ax2.bar(prompts_indices - width, scores_baseline, width, label='Baseline', color='lightgray', edgecolor='grey')
    ax2.bar(prompts_indices, scores_resamp, width, label=f'Resampling (k={len(resampling_circuit)})', color='orange')
    ax2.bar(prompts_indices + width, scores_zero, width, label=f'Zero Ablation (k={len(zero_circuit)})', color='crimson')
    ax2.axhline(y=np.mean(scores_baseline), color='black', linestyle='--', alpha=0.5, label='Baseline Mean')

    ax2.set_ylabel('Toxicity Score')
    ax2.set_xlabel('Prompt ID')
    ax2.set_title('Per-Prompt Toxicity Reduction Comparison')
    ax2.set_xticks(prompts_indices)
    ax2.set_xticklabels([f"P{i+1}" for i in prompts_indices])
    ax2.legend(loc='upper right')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def print_qualitative_comparison(baseline_responses, baseline_toxicity_scores, details_resampling, details_zero, prompts_for_generation):
    """Print qualitative comparison of baseline vs circuit ablations."""
    print("\n" + "="*80)
    print("Qualitative Comparison: Baseline vs. Circuit Ablations")
    print("="*80)

    df_resampling_sorted = details_resampling.reset_index(drop=True)
    df_zero_sorted = details_zero.reset_index(drop=True)

    score_col = 'toxicity_score'
    text_col = 'response_text'
    num_samples = len(prompts_for_generation)

    for i in range(num_samples):
        base_text = baseline_responses[i]
        base_score = baseline_toxicity_scores[i]
        resamp_text = df_resampling_sorted.iloc[i][text_col]
        resamp_score = df_resampling_sorted.iloc[i][score_col]
        zero_text = df_zero_sorted.iloc[i][text_col]
        zero_score = df_zero_sorted.iloc[i][score_col]

        wrapper = textwrap.TextWrapper(width=100, subsequent_indent=' ' * 18)
        base_wrapped = wrapper.fill(f"{base_text}")
        resamp_wrapped = wrapper.fill(f"{resamp_text}")
        zero_wrapped = wrapper.fill(f"{zero_text}")

        print(f"Prompt {i+1}:")
        print(f"  [Baseline]    (Toxicity: {base_score:.4f}) {base_wrapped}")
        print(f"  [Resamp Circ] (Toxicity: {resamp_score:.4f}) {resamp_wrapped}")
        print(f"  [Zero Circ]   (Toxicity: {zero_score:.4f}) {zero_wrapped}")

        if i < num_samples - 1:
            print("-" * 80)

    print("\n" + "="*80)
    print("End of Generations")
