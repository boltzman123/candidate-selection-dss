"""Pure, full-precision calculations for the educational candidate DSS."""
from dataclasses import dataclass
from io import StringIO
import csv
import re
import numpy as np
import pandas as pd

TOL = 1e-9
RI = {3: .58, 4: .90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}

@dataclass(frozen=True)
class Criterion:
    key: str
    unit: str
    lower: float
    upper: float
    benefit: bool = True
    uncertain: bool = True

CRITERIA = [Criterion(k, 'points / 100', 0., 100.) for k in
            ['technical_test_score', 'communication_score', 'aptitude_score', 'interview_score']]
CRITERIA += [Criterion('experience_years', 'years', 0., 50., True, False),
             Criterion('expected_salary', 'USD / year', 0., 500000., False, False)]
KEYS = [c.key for c in CRITERIA]
SCALE = np.array([1/i for i in range(9, 1, -1)] + list(range(1, 10)), dtype=float)


def validate_data(frame):
    """Accept canonical numeric fields only; IDs must be anonymous C + digits."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError('Provide at least one candidate.')
    if len(frame) > 100000:
        raise ValueError('Use at most 100,000 source rows and select a shortlist.')
    if frame.columns.duplicated().any():
        raise ValueError('Column headers must be unique.')
    missing = set(KEYS) - set(frame.columns)
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(sorted(missing)))
    out = frame[KEYS].copy()
    for c in CRITERIA:
        values = pd.to_numeric(out[c.key], errors='coerce').to_numpy(dtype=float)
        bad = ~np.isfinite(values) | (values < c.lower) | (values > c.upper)
        if bad.any():
            rows = ', '.join(str(i + 1) for i in np.flatnonzero(bad)[:8])
            raise ValueError(f'{c.key}: rows {rows} must contain finite numbers in [{c.lower:g}, {c.upper:g}] {c.unit}.')
        out[c.key] = values
    if 'candidate_id' not in frame:
        ids = [f'C{i+1:03d}' for i in range(len(frame))]
    else:
        ids = frame['candidate_id'].astype(str).tolist()
        if any(re.fullmatch(r'C[0-9]{1,8}', x) is None for x in ids):
            raise ValueError('Use anonymous candidate_id values such as C001 (C followed by 1–8 digits), or omit the ID column.')
        if len(set(ids)) != len(ids):
            raise ValueError('candidate_id values must be unique.')
    out.insert(0, 'candidate_id', ids)
    return out.reset_index(drop=True)


def read_csv(source):
    try:
        raw = source.read() if hasattr(source, 'read') else source
        text = raw.decode('utf-8-sig') if isinstance(raw, bytes) else raw.lstrip('\ufeff')
        rows = list(csv.reader(StringIO(text), strict=True))
        if not rows or len(rows[0]) != len(set(rows[0])):
            raise ValueError('CSV must have unique column headers.')
        if any(len(row) != len(rows[0]) for row in rows[1:] if row):
            raise ValueError('Each CSV row must have the same number of fields as the header.')
        return validate_data(pd.read_csv(StringIO(text), dtype={'candidate_id': str}))
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise ValueError('Use a UTF-8, comma-separated CSV with a header row.') from exc


def screen(data, constraints):
    reasons = [[] for _ in range(len(data))]
    for key, (op, threshold) in constraints.items():
        if key not in KEYS or op not in ('min', 'max') or not np.isfinite(threshold):
            raise ValueError('Constraints require a known criterion, min/max and a finite threshold.')
        fail = data[key].to_numpy() < threshold if op == 'min' else data[key].to_numpy() > threshold
        for i in np.flatnonzero(fail):
            reasons[i].append(f'{key} fails {op} {threshold:g}')
    report = pd.DataFrame({'candidate_id': data.candidate_id, 'Feasible': [not r for r in reasons],
                           'Exclusion reasons': ['; '.join(r) for r in reasons]})
    return data.loc[report.Feasible].reset_index(drop=True), report


def dominance(data):
    x = data[KEYS].to_numpy() * np.array([1 if c.benefit else -1 for c in CRITERIA])
    rows = []
    for i, identifier in enumerate(data.candidate_id):
        dominating = np.all(x >= x[i], axis=1) & np.any(x > x[i], axis=1)
        rows.append({'candidate_id': identifier, 'Dominated by': ', '.join(data.candidate_id[dominating]) or '—'})
    return pd.DataFrame(rows, columns=['candidate_id', 'Dominated by'])


def utility_points(criterion, worst, best, method='Linear', intermediate=(), ce=None):
    if not np.isfinite([worst, best]).all() or worst == best:
        raise ValueError('Worst and best anchors must be finite and distinct.')
    if (best > worst) != criterion.benefit:
        raise ValueError('Anchor direction must agree with benefit/cost direction.')
    if not criterion.lower <= min(worst, best) < max(worst, best) <= criterion.upper:
        raise ValueError('Anchors must lie within physical measurement bounds; they need not equal those bounds.')
    if method == 'Linear':
        extra = np.empty((0, 2))
    elif method == 'CE':
        if ce is None:
            raise ValueError('Enter a certainty equivalent strictly between the anchors.')
        extra = np.array([[ce, .5]], dtype=float)
    elif method == 'Custom':
        extra = np.asarray(intermediate, dtype=float).reshape(-1, 2)
    else:
        raise ValueError('Unknown utility method.')
    if not np.isfinite(extra).all():
        raise ValueError('Every intermediate x and utility must be finite.')
    if len(extra) and (np.any(extra[:, 0] <= min(worst, best)) or np.any(extra[:, 0] >= max(worst, best))):
        raise ValueError('Intermediate x values must be strictly between the anchors.')
    points = np.vstack(([[worst, 0.], [best, 1.]], extra))
    points = points[np.argsort(points[:, 0])]
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError('Attribute values must be unique; remove duplicate points.')
    if np.any((points[:, 1] < 0) | (points[:, 1] > 1)):
        raise ValueError('Utilities must be between 0 and 1.')
    return points


def utility(x, points):
    return np.interp(x, points[:, 0], points[:, 1])


def normalized_curve(lower, upper, values, benefit=True):
    """Six editable bounded utilities, including endpoints, stored in raw units."""
    values = np.asarray(values, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Provide six finite utility values between 0 and 1.')
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise ValueError('Reference range must be finite and increasing.')
    return np.column_stack((np.linspace(lower, upper, 6), values))


def default_curves():
    return {c.key: utility_points(c, *( (50000., 180000.)[::-1] if not c.benefit else
                                       (0., 15.) if c.key == 'experience_years' else (0., 100.)),
                                  method='CE' if c.key == 'technical_test_score' else 'Linear',
                                  ce=60.) for c in CRITERIA}


def ahp(matrix):
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not len(a):
        raise ValueError('AHP requires a nonempty square matrix.')
    if not np.isfinite(a).all() or np.any(a <= 0) or not np.allclose(np.diag(a), 1) or not np.allclose(a * a.T, 1):
        raise ValueError('AHP entries must be positive, finite, reciprocal, with diagonal 1.')
    if np.any(a < 1/9 - 1e-12) or np.any(a > 9 + 1e-12):
        raise ValueError('AHP judgments must be between 1/9 and 9.')
    sums = a.sum(axis=0)
    normalized = a / sums
    weights = normalized.mean(axis=1)
    products = a @ weights
    ratios = products / weights
    n = len(a)
    lam = ratios.mean()
    ci = (lam - n) / (n - 1) if n > 2 else None
    if n > 2 and n not in RI:
        raise ValueError('No configured Saaty RI for this matrix size.')
    return dict(matrix=a, column_sums=sums, normalized=normalized, weights=weights,
                products=products, ratios=ratios, lambda_est=lam, ci=ci,
                cr=ci / RI[n] if ci is not None else None)


def check_weights(weights, n):
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError('Weights must be finite, nonnegative and sum to 1.')
    return w


def ranks(scores):
    """Competition ranks; groups use absolute distance <= TOL from group leader."""
    values = np.asarray(scores)
    order = np.argsort(-values, kind='stable')
    result = np.empty(len(values), dtype=int)
    start, anchor = 0, None
    for pos, idx in enumerate(order):
        if anchor is None or anchor - values[idx] > TOL:
            start, anchor = pos, values[idx]
        result[idx] = start + 1
    return result


def maut(data, curves, weights):
    if data.empty:
        raise ValueError('No feasible candidates. Relax constraints or revise the shortlist.')
    w = check_weights(weights, len(KEYS))
    u = np.column_stack([utility(data[k].to_numpy(), curves[k]) for k in KEYS])
    contributions = u * w
    scores = contributions.sum(axis=1)
    return dict(utilities=u, contributions=contributions, scores=scores, ranks=ranks(scores))


def sensitivity(utilities, weights, k):
    u = np.asarray(utilities, dtype=float)
    if u.ndim != 2 or not len(u):
        raise ValueError('Sensitivity requires at least one feasible candidate.')
    w = check_weights(weights, u.shape[1])
    if not 0 <= k < len(w):
        raise ValueError('Unknown sensitivity criterion.')
    if len(w) == 1 or 1 - w[k] <= 1e-15:
        raise ValueError('Sensitivity unavailable: no positive remaining weight to rescale.')
    other = w.copy()
    other[k] = 0
    intercept = (u @ other) / (1 - w[k])
    slope = u[:, k] - intercept
    crossings = []
    for i in range(len(u)):
        for j in range(i+1, len(u)):
            delta = slope[i] - slope[j]
            if abs(delta) > 1e-14:
                t = (intercept[j] - intercept[i]) / delta
                if 0 <= t <= 1:
                    y = intercept + slope * t
                    crossings.append(dict(t=float(t), i=i, j=j, on_envelope=bool(y[i] >= y.max() - TOL)))
    knots = sorted(set([0., 1.] + [x['t'] for x in crossings]))
    def leaders(t):
        y = intercept + slope * t
        return tuple(np.flatnonzero(y.max() - y <= TOL).tolist())
    segments = []
    for left, right in zip(knots, knots[1:]):
        who = leaders((left+right)/2)
        if segments and segments[-1]['leaders'] == who:
            segments[-1]['right'] = right
        else:
            segments.append(dict(left=left, right=right, leaders=who))
    # Each baseline co-leader's closed optimal interval, including singleton ties.
    optimal = {}
    for i in leaders(w[k]):
        lo, hi = 0., 1.
        for j in range(len(u)):
            a, b = intercept[i] - intercept[j], slope[i] - slope[j]
            if abs(b) <= 1e-14:
                if a < -TOL:
                    lo, hi = 1., 0.
            elif b > 0:
                lo = max(lo, -a/b)
            else:
                hi = min(hi, -a/b)
        optimal[i] = (max(0., lo), min(1., hi)) if lo <= hi else None
    return dict(intercept=intercept, slope=slope, crossings=crossings,
                segments=segments, optimal=optimal, baseline_leaders=leaders(w[k]),
                endpoints={0.: leaders(0.), 1.: leaders(1.)})


def monte_carlo(data, curves, weights, q=.05, count=2000, seed=42):
    uncertainty = uncertainty_vector(q)
    if not isinstance(count, (int, np.integer)) or not 100 <= count <= 10000:
        raise ValueError('Simulation count must be an integer between 100 and 10,000.')
    base = maut(data, curves, weights)
    rng = np.random.default_rng(seed)
    values = np.broadcast_to(data[KEYS].to_numpy(), (count, len(data), len(KEYS))).copy()
    for j, c in enumerate(CRITERIA):
        if c.uncertain:
            values[:, :, j] = np.clip(rng.normal(values[:, :, j], uncertainty[j]*(c.upper-c.lower)), c.lower, c.upper)
    u = np.stack([utility(values[:, :, j], curves[k]) for j, k in enumerate(KEYS)], axis=2)
    weighted = u * np.asarray(weights)
    scores = weighted.sum(axis=2)
    winners = scores.max(axis=1, keepdims=True) - scores <= TOL
    credit = winners / winners.sum(axis=1, keepdims=True)
    summary = pd.DataFrame({'candidate_id': data.candidate_id, 'Baseline score': base['scores'],
        'Mean simulated score': scores.mean(axis=0), 'Std deviation': scores.std(axis=0, ddof=0),
        '5th percentile': np.quantile(scores, .05, axis=0), '95th percentile': np.quantile(scores, .95, axis=0),
        'First-place frequency': credit.mean(axis=0)})
    return dict(summary=summary, scores=scores, values=values, utilities=u, contributions=weighted,
                uncertainty=uncertainty, count=count, seed=seed, draw_values=values[0], draw_utilities=u[0],
                draw_contributions=weighted[0], draw_scores=scores[0])


def utility_equation(points):
    """Display the saved curve as a piecewise affine function of normalized x."""
    points = np.asarray(points, dtype=float)
    x = (points[:, 0] - points[0, 0]) / (points[-1, 0] - points[0, 0])
    def number(value):
        return f'{float(value):.6f}'.rstrip('0').rstrip('.') if abs(value) >= .0000005 else '0'
    rows = [rf'{number(points[0,1])}, & x \leq 0']
    for i in range(len(x)-1):
        slope = (points[i+1,1]-points[i,1])/(x[i+1]-x[i])
        intercept = points[i,1] - slope*x[i]
        expression = number(intercept) if abs(slope) < .0000005 else (
            f'{number(slope)}x ' + ('- ' if intercept < 0 else '+ ') + number(abs(intercept)))
        relation = '<' if i == len(x)-2 else r'\leq'
        rows.append(rf'{expression}, & {number(x[i])} < x {relation} {number(x[i+1])}')
    rows.append(rf'{number(points[-1,1])}, & x \geq 1')
    return r'u(x) \approx \begin{cases}' + r' \\ '.join(rows) + r'\end{cases}'


def redistributed_weights(weights, k, t):
    """Proportional sweep; never mutate the saved AHP vector."""
    w = check_weights(weights, len(weights))
    if not 0 <= k < len(w) or not np.isfinite(t) or not 0 <= t <= 1:
        raise ValueError('Select a known criterion and a weight between 0 and 1.')
    if 1 - w[k] <= 1e-15:
        if t == 1:
            return w.copy()
        raise ValueError('Sensitivity unavailable: no positive remaining weight to rescale.')
    adjusted = w * ((1-t) / (1-w[k]))
    adjusted[k] = t
    return adjusted


def sensitivity_scenario(utilities, weights, k, t):
    adjusted = redistributed_weights(weights, k, t)
    scores = np.asarray(utilities) @ adjusted
    return dict(weights=adjusted, scores=scores, ranks=ranks(scores),
                leaders=tuple(np.flatnonzero(scores.max()-scores <= TOL)))


def sensitivity_summary(utilities, weights, k):
    """Enrich the existing analytical result, without sampling for switch locations.

    Stability means all baseline co-leaders remain optimal. At an exact baseline
    tie the distance can be zero; endpoint-only changes are explicit events.
    """
    s = sensitivity(utilities, weights, k)
    events = []
    segments = s['segments']
    for left, right in zip(segments, segments[1:]):
        t = left['right']
        scores = s['intercept'] + s['slope']*t
        events.append(dict(t=t, left=left['leaders'], right=right['leaders'],
                           at=tuple(np.flatnonzero(scores.max()-scores <= TOL))))
    for t, seg in [(0., segments[0]), (1., segments[-1])]:
        if s['endpoints'][t] != seg['leaders']:
            events.append(dict(t=t, left=None if t == 0 else seg['leaders'],
                               right=seg['leaders'] if t == 0 else None, at=s['endpoints'][t]))
    events.sort(key=lambda e: e['t'])
    baseline = float(weights[k])
    intervals = [v for v in s['optimal'].values() if v is not None]
    lo = max(v[0] for v in intervals) if intervals else baseline
    hi = min(v[1] for v in intervals) if intervals else baseline
    lo, hi = min(lo, baseline), max(hi, baseline)
    lower = [e for e in events if e['t'] <= baseline + 1e-14]
    upper = [e for e in events if e['t'] >= baseline - 1e-14]
    nearest = min(events, key=lambda e: abs(e['t']-baseline)) if events else None
    return dict(analysis=s, k=k, baseline=baseline, lower=lo, upper=hi, events=events,
                lower_distance=abs(baseline-lower[-1]['t']) if lower else None,
                upper_distance=abs(upper[0]['t']-baseline) if upper else None,
                distance=abs(nearest['t']-baseline) if nearest else float('inf'), nearest=nearest)


def sensitivity_overview(utilities, weights):
    rows = []
    for k in range(len(weights)):
        try:
            rows.append(sensitivity_summary(utilities, weights, k))
        except ValueError as exc:
            rows.append(dict(k=k, baseline=float(weights[k]), distance=float('inf'), error=str(exc)))
    return sorted(rows, key=lambda row: (row['distance'], row['k']))


def uncertainty_vector(q):
    """Scalar fraction of full range, or one fraction per uncertain criterion."""
    keys = [c.key for c in CRITERIA if c.uncertain]
    if isinstance(q, dict):
        if set(q) != set(keys):
            raise ValueError('Specify uncertainty for exactly the four assessment criteria.')
        values = np.array([q[k] for k in keys], dtype=float)
    elif np.isscalar(q):
        values = np.full(len(keys), q, dtype=float)
    else:
        values = np.asarray(q, dtype=float)
    if values.shape != (len(keys),) or not np.isfinite(values).all() or np.any((values < 0) | (values > .2)):
        raise ValueError('Uncertainty q must be between 0 and 0.20 for each assessment.')
    return values


def simulation_draw(simulation, index):
    """Inspect an existing zero-indexed draw without resampling."""
    if not isinstance(index, (int, np.integer)) or not 0 <= index < len(simulation['scores']):
        raise ValueError('Draw index is outside the simulation.')
    return dict(values=simulation['values'][index], utilities=simulation['utilities'][index],
                contributions=simulation['contributions'][index], scores=simulation['scores'][index],
                ranks=ranks(simulation['scores'][index]))


def pairwise_comparison(simulation, a, b):
    """Paired comparisons using shared scenarios and the ranking absolute tolerance."""
    scores = simulation['scores']
    if a == b or not (0 <= a < scores.shape[1] and 0 <= b < scores.shape[1]):
        raise ValueError('Choose two distinct feasible candidates.')
    difference = scores[:, a] - scores[:, b]
    return dict(a_higher=float(np.mean(difference > TOL)),
                b_higher=float(np.mean(difference < -TOL)),
                tie=float(np.mean(np.abs(difference) <= TOL)),
                mean_difference=float(difference.mean()), differences=difference)


def decision_summary(base, simulation, weights):
    """Shared facts for risk and executive views; no presentation or saved stale model."""
    scores = base['scores']
    order = np.argsort(-scores, kind='stable')
    leaders = tuple(np.flatnonzero(base['ranks'] == 1))
    first = int(order[0])
    second = int(order[1]) if len(order) > 1 else None
    summary = simulation['summary']
    frequency = summary['First-place frequency'].to_numpy()
    means = summary['Mean simulated score'].to_numpy()
    frequency_leaders = tuple(np.flatnonzero(frequency.max() - frequency <= TOL))
    mean_leaders = tuple(np.flatnonzero(means.max() - means <= TOL))
    alternatives = sorted((i for i in range(len(scores)) if i != first),
                          key=lambda i: (-frequency[i], -means[i], -scores[i]))
    alternative = alternatives[0] if alternatives else None
    overview = sensitivity_overview(base['utilities'], weights)
    return dict(leaders=leaders, first=first, second=second,
                gap=float(scores[first]-scores[second]) if second is not None else None,
                delta=base['contributions'][first]-base['contributions'][second] if second is not None else None,
                frequency_leaders=frequency_leaders, mean_leaders=mean_leaders,
                alternative=alternative,
                pairwise=pairwise_comparison(simulation, first, alternative) if alternative is not None else None,
                sensitivity=overview, nearest=next((r for r in overview if np.isfinite(r['distance'])), None))


def score_histograms(simulation, indices, bins=32):
    """Common, data-scaled bins for comparing empirical score distributions."""
    if not indices:
        return dict(edges=np.array([]), frequencies=np.empty((0, bins)))
    scores = simulation['scores'][:, indices]
    baseline = simulation['summary'].iloc[indices]['Baseline score'].to_numpy()
    low, high = min(float(scores.min()), float(baseline.min())), max(float(scores.max()), float(baseline.max()))
    padding = max((high-low)*.05, .001)
    edges = np.linspace(max(0., low-padding), min(1., high+padding), bins+1)
    frequencies = np.array([np.histogram(scores[:,j], bins=edges)[0]/len(scores)
                            for j in range(len(indices))])
    return dict(edges=edges, frequencies=frequencies)
