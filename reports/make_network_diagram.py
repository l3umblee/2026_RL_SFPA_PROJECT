"""Create one report-ready overview of every neural network in the project."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUT = Path('reports/figures/neural_networks_overview.png')


def box(ax, x, y, w, h, text, color, edge='#253746', fs=9, lw=1.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.025',
                       facecolor=color, edgecolor=edge, linewidth=lw)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color='#15212B', wrap=True)
    return (x, y, w, h)


def arrow(ax, a, b, color='#455A64', label=None, dashed=False):
    x1, y1, w1, h1 = a; x2, y2, w2, h2 = b
    start, end = (x1 + w1, y1 + h1 / 2), (x2, y2 + h2 / 2)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=12,
                                 linewidth=1.35, linestyle='--' if dashed else '-', color=color))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + .027, label,
                ha='center', va='bottom', fontsize=7.5, color=color)


def title(ax, y, text, subtitle):
    ax.text(.03, y, text, fontsize=13, fontweight='bold', color='#173B56', va='top')
    ax.text(.03, y - .033, subtitle, fontsize=8.5, color='#536878', va='top')


def main():
    fig, ax = plt.subplots(figsize=(16, 13), dpi=180)
    fig.patch.set_facecolor('#F8FAFC'); ax.set_facecolor('#F8FAFC')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    fig.suptitle('Neural Networks and Test-Time Update Paths', fontsize=20, fontweight='bold',
                 color='#102A43', y=.985)
    fig.text(.5, .958, 'Source-free visual policy adaptation for DMC-GB walker_walk', ha='center',
             fontsize=10.5, color='#486581')

    # Common symbols
    ax.text(.04, .915, 'Solid arrow: forward computation     Green border: updated at test time     Gray border: frozen',
            fontsize=9, color='#486581')

    title(ax, .875, 'A. Common pixel-based Soft Actor-Critic policy backbone',
          'The source policy uses images for action selection and value estimation.')
    obs = box(ax, .05, .745, .14, .07, 'Target observation\n3 × RGB frames', '#E6F0F8')
    enc = box(ax, .27, .735, .17, .09, 'Visual encoder\nconvolutional neural network', '#D9EAD3')
    actor = box(ax, .53, .745, .16, .07, 'Actor neural network\nGaussian policy π(a|z)', '#FCE5CD')
    action = box(ax, .78, .745, .14, .07, 'Continuous action\njoint torques', '#FFF2CC')
    critic = box(ax, .53, .625, .16, .07, 'Twin critic neural networks\nQ₁(z,a), Q₂(z,a)', '#D9E1F2')
    q = box(ax, .78, .625, .14, .07, 'Expected return\nmin(Q₁,Q₂)', '#EADCF8')
    arrow(ax, obs, enc); arrow(ax, enc, actor); arrow(ax, actor, action)
    arrow(ax, enc, critic); arrow(ax, action, critic); arrow(ax, critic, q)
    ax.text(.27, .704, 'encoder features z', fontsize=8, color='#486581')

    title(ax, .600, 'B. Faithful Policy Adaptation during Deployment (PAD) and proposed gated PAD',
          'PAD has a separate inverse-dynamics branch. Its first eight convolution layers are shared with the policy.')
    po = box(ax, .05, .475, .13, .07, 'oₜ', '#E6F0F8')
    pno = box(ax, .05, .365, .13, .07, 'oₜ₊₁', '#E6F0F8')
    shared = box(ax, .25, .415, .18, .09, 'Shared convolutional trunk\n8 convolution layers', '#D9EAD3', edge='#1B7F5A', lw=2.4)
    idmenc = box(ax, .50, .415, .16, .09, 'IDM branch\n3 convolution layers + projection', '#D9EAD3', edge='#1B7F5A', lw=2.4)
    idm = box(ax, .73, .415, .16, .09, 'Inverse-dynamics network\nMLP predicts âₜ', '#FCE5CD', edge='#1B7F5A', lw=2.4)
    loss = box(ax, .73, .305, .16, .07, 'IDM loss\nMSE(âₜ, aₜ)', '#FFF2CC')
    gate = box(ax, .50, .295, .16, .09, 'Gated PAD only\nloss ≤ 1.5 × trusted\nloss EMA?', '#F4CCCC', edge='#C0392B', lw=2.2)
    update = box(ax, .25, .295, .18, .09, 'Test-time update\nshared trunk + IDM branch\n+ IDM network', '#D9EAD3', edge='#1B7F5A', lw=2.4)
    arrow(ax, po, shared); arrow(ax, pno, shared); arrow(ax, shared, idmenc); arrow(ax, idmenc, idm); arrow(ax, idm, loss)
    arrow(ax, loss, gate, color='#C0392B'); arrow(ax, gate, update, color='#1B7F5A', label='accept update')
    ax.text(.05, .275, 'PAD always updates. Gated PAD accepts the first 32 transitions, then rejects anomalously large IDM losses.',
            fontsize=8.2, color='#536878')

    title(ax, .245, 'C. Batch Normalization adaptation, Test-time Entropy Minimization, and TEMPO',
          'These methods share the actor–critic idea but update different components at deployment.')
    bn = box(ax, .05, .035, .19, .075, 'Batch-Normalization encoder\nconvolutional neural network\nrunning mean and variance', '#D9EAD3', edge='#1B7F5A', lw=2.4)
    tent = box(ax, .30, .035, .17, .075, 'TENT\nupdates BatchNorm affine\nparameters via policy entropy', '#FCE5CD', edge='#1B7F5A', lw=2.4)
    mem = box(ax, .53, .035, .14, .075, 'TEMPO memory\ntarget observations\nhard-state priority', '#E6F0F8')
    tact = box(ax, .73, .035, .12, .075, 'TEMPO actor\nupdated', '#FCE5CD', edge='#1B7F5A', lw=2.4)
    dcrit = box(ax, .73, .135, .12, .07, 'Distributional twin critic\n101 return bins\nfrozen', '#D9E1F2')
    obj = box(ax, .53, .135, .14, .07, 'TEMPO objective\nmaximize Q + λH(Z)', '#EADCF8')
    arrow(ax, bn, tent, color='#1B7F5A', label='TENT gradient')
    arrow(ax, mem, tact, color='#455A64', label='sample observations')
    arrow(ax, dcrit, obj); arrow(ax, obj, tact, color='#1B7F5A', label='actor gradient')
    ax.text(.05, .005, 'BatchNorm statistics adaptation updates only running statistics. TEMPO freezes its visual encoder and critic.',
            fontsize=8.2, color='#536878')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches='tight', facecolor=fig.get_facecolor())
    fig.savefig(OUT.with_suffix('.pdf'), bbox_inches='tight', facecolor=fig.get_facecolor())
    print(OUT)


if __name__ == '__main__':
    main()
