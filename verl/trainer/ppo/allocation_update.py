"""Online adapter; uncertainty-aware rules retain grouped gradient vectors."""
import json
import math
import time
from pathlib import Path
from verl.utils import tensordict_utils as tu
from verl.trainer.ppo.allocation_rules import choose
from verl.trainer.ppo.probe_numerics import compare_coefficients

COVARIANCE_METHODS = ('pessimistic',)

PAIRS = {'c0':'actor/c1_sketch/c0_tilde_hat', 'c1raw':'actor/c1_sketch/c1_base_hat',
    'c2raw':'ghost_probe/c2_hat', 'c3raw':'ghost_probe/c3_hat',
    **{f'c{i}_unbiased_hat':f'actor/c1_sketch/c{i}_unbiased_hat' for i in (1,2,3)}}


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n'); tmp.replace(path)


def attach(engine, accumulator, data):
    cfg = tu.get_non_tensor_data(data, key='online_m_observer', default=None)
    if cfg is None or cfg['probe_selection']['method'] not in COVARIANCE_METHODS:
        return None
    from verl.trainer.ppo.distributed_jackknife import DistributedObserver
    if accumulator is None or accumulator.world_size not in (1, 2, 4):
        raise ValueError('Allocation observer requires DP1, DP2 or DP4')
    if accumulator.world_size != cfg['probe_selection']['dp_size']:
        raise ValueError('Probe accumulator and selector DP sizes disagree')
    if cfg['first']:
        if getattr(engine, '_online_m_observer', None) is not None:
            raise RuntimeError('Leaked observer')
        engine._online_m_observer = DistributedObserver(
            accumulator.sum_vec, cfg['B'], int(cfg['probe_selection']['jackknife_groups']), cfg['G'])
    observer = getattr(engine, '_online_m_observer', None)
    if observer is None: raise RuntimeError('Missing first block')
    accumulator.prompt_observer = observer
    return cfg


def finish(engine, cfg, output):
    if cfg is None or not cfg['last']: return
    from verl.utils.metric import Metric, AggregationType
    result = engine._online_m_observer.finalize()
    tick = time.perf_counter()
    result['choice'] = choose(result['coefficients'], cfg['probe_selection']['method'], result['covariance'],
        cfg['previous_g'], cfg['probe_selection']['quantile'], settings=cfg['probe_selection'])
    result['timing']['selection_s'] = time.perf_counter()-tick
    result.update(global_step=cfg['step'], previous_g=cfg['previous_g'],
        probe_selection=cfg['probe_selection'], live_online=True, no_is=True)
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_rank() == 0:
        save(cfg['artifact'], result)
    if dist.is_initialized():
        dist.barrier()
    metrics = {'regularization/g_star_hat':result['choice']['target_g']}
    metrics.update({'regularization/check_'+k:v for k,v in result['coefficients'].items()})
    metrics.update({'regularization/timing/'+k:v for k,v in result['timing'].items()})
    output['metrics'].update(Metric.from_dict(metrics, aggregation=AggregationType.MEAN))
    engine._online_m_observer = None


def finalize_pooled(metrics, settings, repeat_metrics, previous_g, step, B, G, artifact):
    expected_version = 1
    if settings.get('version') != expected_version: raise ValueError('Unknown rule version')
    coeff = {key:float(metrics[source]) for key,source in PAIRS.items()}
    if not all(math.isfinite(v) for v in coeff.values()): raise ValueError('Nonfinite probe')
    # The score-backward loss marker must be present on EVERY streamed block.
    for block in repeat_metrics:
        if block.get('joint_probe/audit/no_is_loss') != 1.:
            raise RuntimeError('Online probe did not use the no-IS loss')
    if settings['method'] in COVARIANCE_METHODS:
        result = json.loads(Path(artifact).read_text())
        # Persist both paths before checking. A failed audit must leave enough
        # information to distinguish cancellation from a data/estimator defect.
        result['production_coefficients'] = coeff
        result['pooled_coefficients_audit_pass'] = False
        result['no_is_blocks'] = len(repeat_metrics)
        try:
            if (result['B'], result['G'], result['global_step']) != (B, G, step):
                raise ValueError('Stale observer artifact geometry/step')
            if result['probe_selection'] != settings or result['previous_g'] != previous_g:
                raise ValueError('Stale observer artifact selection settings')
            if result['dp_size'] != settings['dp_size']:
                raise ValueError('Observer DP count disagrees with selection settings')
            production_stats = dict(sum_vec_sq=float(metrics['joint_probe/pooled_sum_vec_sq']),
                sum_sq=float(metrics['joint_probe/pooled_sum_sq']),
                count=float(metrics['joint_probe/pooled_num_groups']))
            result['production_sufficient_stats'] = production_stats
            audit = compare_coefficients(coeff, result['coefficients'], production_stats,
                result['sufficient_stats'], B=B, G=G, chunks=len(repeat_metrics),
                dp_size=settings['dp_size'])
            result['numerical_audit'] = audit
            if not audit['passed']:
                raise RuntimeError('Pooled/observer mismatch: '+', '.join(audit['failures']))
            # Diagnostic only: the established observer/covariance decision is
            # still authoritative. Near a decision boundary, accepted rounding
            # may change an integer argmin; expose that instead of hiding it.
            alternative = choose(coeff, settings['method'], result['covariance'],
                previous_g, settings['quantile'], settings=settings)
            fields = ('target_g', 'applied_g', 'branch')
            result['numerical_decision_comparison'] = dict(
                production={k:alternative.get(k) for k in fields},
                observer={k:result['choice'].get(k) for k in fields},
                same_applied_g=alternative['applied_g'] == result['choice']['applied_g'],
                same_branch=alternative['branch'] == result['choice']['branch'])
        except (ValueError, KeyError, RuntimeError) as exc:
            result['pooled_audit_error'] = str(exc)
            save(artifact, result)
            raise
        last = {k:float(v) for k,v in repeat_metrics[-1].items() if k.startswith('regularization/')}
        metrics.update(last)
        if 'regularization/g_star_hat' not in last: raise RuntimeError('Missing covariance-based decision')
        choice = result['choice']
    else:
        tick = time.perf_counter()
        choice = choose(coeff, settings['method'], previous=previous_g, settings=settings)
        result = dict(status='POOLED_NO_JACKKNIFE_PASS', coefficients=coeff, choice=choice,
            B=B, G=G, global_step=step, previous_g=previous_g, probe_selection=settings,
            groups=0, covariance=None, timing={'selection_s':time.perf_counter()-tick},
            host_group_vector_bytes=0, extra_gpu_vector_bytes=0, live_online=True, no_is=True)
    result['production_coefficients'] = coeff
    result['pooled_coefficients_audit_pass'] = True
    result['no_is_blocks'] = len(repeat_metrics)
    result.pop('pooled_audit_error', None)
    save(artifact, result)
    metrics.update({'regularization/g_star_hat':choice['target_g'],
        'regularization/pooled_coefficients_audit_pass':1.,
        'regularization/B':float(B), 'regularization/G':float(G),
        'regularization/no_is_blocks':float(len(repeat_metrics)),
        'regularization/selected_applied_g':choice['applied_g'],
        'regularization/jackknife_groups':float(result['groups'])})
    print('SMALL_ONLINE_PROBE_COMPLETE '+json.dumps(dict(step=step,B=B,G=G,
        method=settings['method'],choice=choice,timing=result['timing'])), flush=True)
