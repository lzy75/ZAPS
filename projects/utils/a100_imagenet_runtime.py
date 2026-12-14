"""Use the original A100 solver with A164's frozen ImageNet entry."""
import copy
from contextlib import contextmanager, ExitStack
import math
from pathlib import Path
from unittest.mock import patch

from utils import equal_budget_ray_diagonal as a100
from utils import overall_direction_audit as native
from utils import response_target_runtime as response
from utils.equal_nfe_feedback_runtime import _informative
from utils.paper_clock_alignment import require

SUFFIX_F = 175


def guided_checkpoint_scope(approved_path, expected_network):
    source = Path(approved_path).resolve()
    found = {}
    for layer in expected_network.modules():
        namespace = getattr(getattr(type(layer), 'forward', None), '__globals__', {})
        checkpoint = getattr(namespace.get('checkpoint'), '__code__', None)
        if checkpoint and Path(checkpoint.co_filename).resolve() == source:
            found[id(namespace)] = namespace
    require(found, 'No A164 fingerprinted checkpoint namespace was loaded')

    @contextmanager
    def scope(network):
        require(network is expected_network, 'A100 checkpoint bypass is bound to the qualified model')

        def direct(function, inputs, parameters, flag):
            return function(*inputs)

        with ExitStack() as stack:
            for namespace in found.values():
                stack.enter_context(patch.dict(namespace, checkpoint=direct))
            yield len(found)

    return scope


def run_suffix(arm, model, operator, y, prefix, config, check, counts):
    """A100's 30-step scientific path, without an unused final optimizer step."""
    import torch
    from modules.zaps_algorithm import ZAPS

    require(arm in a100.ARMS, 'Unknown A100 ImageNet arm')
    zaps = ZAPS(model, operator, **config)
    entry = prefix['entry']
    with torch.no_grad():
        zaps.zeta.copy_(entry['zeta'].to(zaps.device))
        zaps.D.copy_(entry['D'].to(zaps.device))
    optimizer = torch.optim.Adam([zaps.zeta, zaps.D], lr=zaps.lr)
    optimizer.load_state_dict(copy.deepcopy(prefix['optimizer']))
    native.restore_rng(entry, model.device)
    x = entry['initial'].to(zaps.device)
    check(zaps, y, x, optimizer)
    trace = []
    for k in range(30):
        x, _, detail, trials, _ = a100.step(model, zaps, operator, y, x, k, arm, counts)
        trace.append(dict(detail, solver_trials=trials['response_update']))
    final = native.rng_state(model.device)
    with torch.no_grad():
        residual = _informative(operator.H(x) - y, operator)
        mse = float(residual.square().mean())
        physical_rmse = float(residual.double().square().mean().sqrt())
    require(math.isfinite(mse) and math.isfinite(physical_rmse), 'Nonfinite A100 terminal observation metric')
    module_keys = ('module_dwt_analysis', 'module_dwt_synthesis', 'response_base_forward_attempts',
                   'solver_vjp_forward_attempts', 'solver_jvp_forward_attempts', 'solver_value_attempts',
                   'terminal_operator_vjp_attempts', 'terminal_operator_jvp_attempts', 'terminal_value_attempts')
    return x.detach().cpu(), dict(loss=mse, physical_rmse=physical_rmse, trace=trace,
        gram_family='a100_next_initializer',
        module_counts={key: counts.get(key, 0) for key in module_keys},
        final_rng=dict(cpu=final['cpu_rng'], cuda=final['cuda_rng']))
