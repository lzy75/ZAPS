"""Immutable A173 ancestry and production panel."""
from pathlib import Path
from utils.a173 import plan

BASE = '36c7773dd79f6d84597b6c5cef9bf49fec58f68a'
TREE = '0cf2927215f7addeb6a48838c311ee179f9affe0'
P0 = Path('/data0/lzy/ZAPS-results/diag_a173_thesis20/20261229T111428Z-CHsWZFK6/20261229T111428Z-CHsWZFK6-P0')
CARD = plan.PROJECTS/'experiment_cards/A174_cond_gaussian_v1.md'
TASKS = ('super_resolution', 'motion_deblur')
ARMS = ('K0', 'K1', 'B')
CLEAR = 'no_other_pid_sampled'


def matrix():
    # Keep the A173 protocol label P0 for its ImageNet admission gates.
    parents = list(plan.matrix('P0'))
    return [dict(c, arms=['B' if a == 'BASE' else a for a in c['arms']])
            for task in TASKS for c in parents if c['dataset'] == 'imagenet' and
            c['task'] == task and int(c['image_id']) < 10]
