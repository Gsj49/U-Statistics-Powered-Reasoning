"""Small-scalar consistency checks for two FP32 vector reduction paths.

The c0 roundoff tolerance accounts for subtraction conditioning using prompt
additions and nominal balanced dot-reduction depth for both paths. Tolerances
are numerical consistency checks based on geometry and operand magnitudes.
"""
import math


def c0_roundoff_budget(B, vector_dim, chunks, dp_size, production, observer):
    """Propagate a predeclared relative moment budget through (V-S)/B(B-1)."""
    if B < 2 or vector_dim < 1 or chunks < 1 or dp_size not in (1, 2, 4):
        raise ValueError('Invalid numerical audit geometry')
    unit_roundoff = 2.**-24
    operations = 2 * (B + math.ceil(math.log2(max(vector_dim, 2)))) + chunks + dp_size
    if operations * unit_roundoff >= .01:
        raise ValueError('Numerical audit geometry exceeds the validated FP32 screen')
    gamma = operations * unit_roundoff / (1 - operations * unit_roundoff)
    scale = max(abs(production['sum_vec_sq']), abs(observer['sum_vec_sq']))
    scale += max(abs(production['sum_sq']), abs(observer['sum_sq']))
    return dict(unit_roundoff=unit_roundoff, operation_budget=operations,
                relative_moment_budget=gamma, operand_scale=scale/(B*(B-1)),
                c0_roundoff_allowance=gamma*scale/(B*(B-1)))


def compare_coefficients(production, observer, production_stats, observer_stats, *, B, G, chunks, dp_size):
    """Return all discrepancies together, so failures can be persisted first."""
    failures = []
    for label, values in (('production', production), ('observer', observer),
                          ('production_stats', production_stats), ('observer_stats', observer_stats)):
        if not all(math.isfinite(float(v)) for v in values.values()):
            raise ValueError('Nonfinite '+label)
    for label, stats in (('production', production_stats), ('observer', observer_stats)):
        if stats['count'] != B or stats['sum_sq'] < 0 or stats['sum_vec_sq'] < 0:
            failures.append(label+'_invalid_moments_or_count')
    budget = c0_roundoff_budget(B, int(observer_stats['vector_dim']), chunks, dp_size,
                               production_stats, observer_stats)
    # Both paths sum the same FP32 q dot products in FP64. Compare their totals
    # to detect missing or duplicated prompt contributions.
    s_scale = max(abs(production_stats['sum_sq']), abs(observer_stats['sum_sq']))
    s_tol = 8 * B * (2.**-53) * s_scale + 1e-12
    s_error = abs(production_stats['sum_sq']-observer_stats['sum_sq'])
    if s_error > s_tol:
        failures.append('sum_sq')
    divisor = B*(B-1)
    # Check the scalar moment identities at FP64 precision.
    for label, coeff, stats in (('production', production, production_stats),
                                ('observer', observer, observer_stats)):
        c0 = (stats['sum_vec_sq']-stats['sum_sq'])/divisor
        tol = 64*(2.**-53)*(stats['sum_vec_sq']+stats['sum_sq'])/divisor + 1e-12
        if abs(coeff['c0']-c0) > tol:
            failures.append(label+'_c0_identity')
        if abs(coeff['c1raw']-(stats['sum_sq']/B-c0)) > B*tol + 1e-12:
            failures.append(label+'_c1_identity')
        if stats['sum_vec_sq'] > B*stats['sum_sq']*(1+budget['relative_moment_budget'])+1e-12:
            failures.append(label+'_impossible_vector_norm')
    checks = {}
    for key, value in production.items():
        other = observer[key]
        scale = max(abs(value), abs(other), 1e-8)
        if key.startswith('c1'):
            scale = max(scale, abs(production['c1raw']))
        old_tol = 2e-4*scale+1e-6
        tol = old_tol + (budget['c0_roundoff_allowance'] if key == 'c0' else 0.)
        error = abs(value-other)
        checks[key] = dict(absolute_error=error, tolerance=tol, old_tolerance=old_tol,
                           passed=error <= tol)
        if error > tol:
            failures.append(key)
    return dict(version=2, passed=not failures, failures=failures, B=B, G=G,
                chunks=chunks, dp_size=dp_size, c0_budget=budget, coefficients=checks,
                sum_sq=dict(absolute_error=s_error, tolerance=s_tol, passed=s_error <= s_tol),
                qualification='Numerical consistency tolerance based on geometry and operand magnitudes')
