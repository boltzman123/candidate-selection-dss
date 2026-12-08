from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from analysis import (CRITERIA, KEYS, TOL, ahp, default_curves, dominance, maut,
                      monte_carlo, ranks, read_csv, screen, sensitivity, utility,
                      utility_points, validate_data)

DEMO = Path(__file__).resolve().parents[1] / 'data/demo_candidates.csv'

@pytest.fixture
def data():
    return read_csv(DEMO.read_bytes())


def test_ahp_equal():
    r = ahp(np.ones((6, 6)))
    np.testing.assert_allclose(r['weights'], np.ones(6)/6)
    np.testing.assert_allclose(r['products'], 1)
    np.testing.assert_allclose(r['ratios'], 6)
    np.testing.assert_allclose(r['normalized'].sum(axis=0), 1)
    assert abs(r['ci']) < 1e-14 and abs(r['cr']) < 1e-14


def test_ahp_consistent_and_inconsistent():
    w = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    a = w[:, None]/w[None, :]
    r = ahp(a)
    np.testing.assert_allclose(r['weights'], w/w.sum())
    assert abs(r['cr']) < 1e-14
    a = np.array([[1, 9, 1/9], [1/9, 1, 9], [9, 1/9, 1]])
    assert ahp(a)['cr'] > .1
    assert ahp(np.ones((2, 2)))['cr'] is None
    assert ahp(np.ones((1, 1)))['ci'] is None
    with pytest.raises(ValueError):
        ahp([[1, 2], [1, 1]])


def test_screen_and_dominance(data):
    feasible, report = screen(data, {'technical_test_score': ('min', 60)})
    assert len(feasible) == 6
    assert not report.iloc[5].Feasible
    assert 'technical_test_score' in report.iloc[5]['Exclusion reasons']
    dom = dominance(feasible).set_index('candidate_id')
    assert 'C003' in dom.loc['C005', 'Dominated by']
    empty, _ = screen(data, {'technical_test_score': ('min', 100)})
    assert empty.empty
    with pytest.raises(ValueError, match='No feasible'):
        maut(empty, default_curves(), np.ones(6)/6)
    identical = pd.concat([feasible.iloc[:1], feasible.iloc[:1]])
    assert (dominance(identical)['Dominated by'] == '—').all()


def test_utility_linear_cost_ce_and_clipping():
    c = CRITERIA[0]
    points = utility_points(c, 20, 80)
    np.testing.assert_allclose(utility([-1, 20, 35, 80, 101], points), [0, 0, .25, 1, 1])
    cost = utility_points(CRITERIA[-1], 180000, 50000, 'CE', ce=100000)
    np.testing.assert_allclose(utility([0, 50000, 100000, 140000, 180000, 200000], cost), [1,1,.5,.25,0,0])


def test_custom_knots_flat_and_sort():
    p = utility_points(CRITERIA[0], 0, 100, 'Custom', [(80,.7),(20,.3),(50,.3)])
    np.testing.assert_allclose(utility([0,20,35,50,65,80,100], p), [0,.3,.3,.3,.5,.7,1])
    p = utility_points(CRITERIA[-1], 200000, 0, 'Custom', [(150000,.2),(50000,.8)])
    np.testing.assert_allclose(utility([0,50000,100000,150000,200000], p), [1,.8,.5,.2,0])

@pytest.mark.parametrize('extra', [[(20,.4),(20,.6)], [(0,.2)], [(101,.5)], [(50,1.1)],
                                   [(float('nan'),.5)], [(20,float('inf'))]])
def test_invalid_points(extra):
    with pytest.raises(ValueError):
        utility_points(CRITERIA[0], 0, 100, 'Custom', extra)

@pytest.mark.parametrize('worst,best,ce', [(0,0,0),(100,0,50),(-1,100,50),(0,100,100),(0,100,float('nan'))])
def test_invalid_anchors_ce(worst,best,ce):
    with pytest.raises(ValueError):
        utility_points(CRITERIA[0], worst, best, 'CE', ce=ce)


def test_maut_ranks(data):
    curves = default_curves()
    r = maut(data, curves, np.ones(6)/6)
    expected_c001 = ((.5+.5*(94-60)/40) + .70 + .90 + .78 + 6/15 + (180000-145000)/130000)/6
    assert r['scores'][0] == pytest.approx(expected_c001)
    np.testing.assert_allclose(r['scores'], r['contributions'].sum(axis=1))
    np.testing.assert_array_equal(ranks([.8, .8-TOL/2, .5, .9]), [2,2,4,1])


def test_sensitivity_crossover_and_envelope():
    u = np.array([[1,0],[0,1],[.1,.1]])
    r = sensitivity(u, [.4,.6], 0)
    assert r['optimal'][1] == pytest.approx((0,.5))
    assert [(s['leaders']) for s in r['segments']] == [(1,), (0,)]
    assert sum(c['on_envelope'] for c in r['crossings']) == 1
    assert len(r['crossings']) == 3
    for t in [0, .2, .5, 1]:
        np.testing.assert_allclose(r['intercept']+r['slope']*t, u @ [t,1-t])
    same = sensitivity(np.array([[.5,.5],[.5,.5]]), [.5,.5], 0)
    assert same['segments'][0]['leaders'] == (0,1)
    assert same['optimal'] == {0:(0,1),1:(0,1)}
    single = sensitivity(np.array([[.2,.8]]), [.5,.5], 0)
    assert single['optimal'] == {0:(0,1)}
    with pytest.raises(ValueError):
        sensitivity(u, [1.,0.], 0)


def test_simulation_zero_reproducible_ties_bounds(data):
    curves, w = default_curves(), np.ones(6)/6
    a = monte_carlo(data, curves, w, q=0, count=100)
    expected = np.broadcast_to(maut(data,curves,w)['scores'], a['scores'].shape)
    np.testing.assert_allclose(a['scores'], expected)
    b = monte_carlo(data, curves, w, q=.2, count=100)
    c = monte_carlo(data, curves, w, q=.2, count=100)
    np.testing.assert_array_equal(b['scores'], c['scores'])
    np.testing.assert_array_equal(b['draw_values'][:,4:], data[KEYS].to_numpy()[:,4:])
    assert ((b['draw_values'][:,:4] >= 0) & (b['draw_values'][:,:4] <= 100)).all()
    assert b['summary']['First-place frequency'].sum() == pytest.approx(1)
    duplicated = pd.concat([data.iloc[:1],data.iloc[:1]], ignore_index=True)
    z = monte_carlo(duplicated,curves,w,q=0,count=100)
    np.testing.assert_allclose(z['summary']['First-place frequency'], .5)


def test_csv_valid_generated_ids_and_ignored_columns(data):
    source = data.drop(columns='candidate_id').assign(unrelated='ignored')
    parsed = read_csv(source.to_csv(index=False).encode())
    assert list(parsed.columns) == ['candidate_id'] + KEYS
    assert parsed.candidate_id.iloc[0] == 'C001'
    pd.testing.assert_frame_equal(read_csv(data.to_csv(index=False)),data)

@pytest.mark.parametrize('field,value', [('technical_test_score',101), ('experience_years',-1),
    ('expected_salary',float('inf')), ('interview_score','oops'), ('aptitude_score',None), ('candidate_id','Jane Doe')])
def test_csv_invalid(data,field,value):
    frame = data.astype(object)
    frame.loc[0,field] = value
    with pytest.raises(ValueError):
        read_csv(frame.to_csv(index=False))


def test_csv_structure(data):
    with pytest.raises(ValueError):
        read_csv('candidate_id,candidate_id\nC001,C001')
    with pytest.raises(ValueError):
        read_csv(data.to_csv(index=False)+'bad,row\n')
    with pytest.raises(ValueError):
        validate_data(data.assign(candidate_id='C001'))
    with pytest.raises(ValueError):
        validate_data(data.drop(columns=KEYS[0]))
    with pytest.raises(ValueError):
        read_csv(b'\xff')
    with pytest.raises(ValueError):
        read_csv('')

@pytest.mark.parametrize('imported', [False, True])
def test_complete_workflow(data,imported):
    if imported:
        data = read_csv(data.iloc[[0,1,2,4,5]].to_csv(index=False))
    feasible,_ = screen(data, {KEYS[0]:('min',60)})
    curves = default_curves()
    w = ahp(np.ones((6,6)))['weights']
    result = maut(feasible,curves,w)
    s = sensitivity(result['utilities'],w,0)
    m = monte_carlo(feasible,curves,w,count=100)
    assert s['optimal']
    assert len(m['summary']) == len(feasible)
    assert np.isfinite(m['scores']).all()


def test_nonmonotone_normalized_curve_uses_raw_units(data):
    from analysis import normalized_curve
    ratings = [1., 0.8, 0.3, 0.9, 0.4, 0.]
    points = normalized_curve(50000, 180000, ratings, benefit=False)
    np.testing.assert_allclose(utility([50000,76000,89000,180000],points), [1.,.8,.55,0.])
    curves = default_curves()
    curves['expected_salary'] = points
    w = np.ones(6)/6
    result = maut(data,curves,w)
    simulation = monte_carlo(data,curves,w,q=0,count=100)
    np.testing.assert_allclose(simulation['scores'][0],result['scores'])
    assert len(sensitivity(result['utilities'],w,5)['segments']) > 0
    custom = utility_points(CRITERIA[0],0,100,'Custom',[(20,.8),(80,.2)])
    assert utility(20,custom) > utility(80,custom)


@pytest.mark.parametrize('benefit,values', [
    (True, [-.2,.8,.3,.9,.4,1]), (False, [0,.8,.3,.9,.4,1.1]),
    (True, [0,-.1,.3,.9,.4,1]),
    (True, [0,.8,1.1,.9,.4,1]), (True, [0,.8,float('nan'),.9,.4,1])])
def test_normalized_curve_rejects_invalid_utilities(benefit, values):
    from analysis import normalized_curve
    with pytest.raises(ValueError):
        normalized_curve(0,100,values,benefit=benefit)


@pytest.mark.parametrize('benefit', [True, False])
def test_editable_endpoints_interpolate_and_clamp(benefit):
    from analysis import normalized_curve
    points = normalized_curve(0,100,[.3,.5,.4,.6,.5,.7],benefit=benefit)
    np.testing.assert_allclose(utility([-10,0,10,90,100,110],points),
                               [.3,.3,.4,.6,.7,.7])


def test_display_equation_uses_normalized_input_and_clamped_endpoints():
    from analysis import utility_equation, normalized_curve
    cost = utility_equation(np.array([[50000.,1.],[180000.,0.]]))
    assert r'-1x + 1' in cost
    assert r'1, & x \leq 0' in cost
    assert r'0, & x \geq 1' in cost
    custom = utility_equation(normalized_curve(0,100,[0,.8,.2,.5,.5,1]))
    assert '4x + 0' in custom
    assert '-3x + 1.4' in custom
    assert r'0.5, & 0.6 < x \leq 0.8' in custom


def test_sensitivity_lecture_car_example():
    # SYS660 Week 8, slides 10 and 14–15. Scores are on the lecture's 0–10 scale.
    u = np.array([[8,7,10,8,6], [6,8,10,8,9]], dtype=float)
    w = np.array([.15,.25,.35,.15,.10])
    r = sensitivity(u, w, 0)
    np.testing.assert_allclose(r['intercept'] + r['slope']*.15, [8.25,8.50])
    np.testing.assert_allclose(r['intercept'] + r['slope']*.165, [8.245588235294118,8.455882352941176])
    assert r['crossings'][0]['t'] == pytest.approx(11/45)
    assert r['optimal'][1] == pytest.approx((0,11/45))
    # Lecture transfers .015 from cargo only, rather than proportionally from all others.
    np.testing.assert_allclose(u @ [.165,.25,.35,.15,.085], [8.28,8.455])


def test_sensitivity_tablet_workbook_baseline():
    # Sensitivity Analysis Example.xlsx, Sheet1 C4:F6, O9:Q9 and I9:L9.
    raw = np.array([[11,16.8,450],[8.1,10,138],[11,16,299],[12.4,20,1099]])
    size, mass, price = raw.T
    u = np.column_stack((-.0776*size**3+2.1889*size**2-20.054*size+60.058,
                         -.0995*mass+2.0127, .0000004*price**2-.0016*price+1.2136))
    # Preserve source utilities for this reconciliation only. The source weights sum to 1.0001.
    source_weights = np.array([.2973,.1638,.5390])
    w = source_weights/source_weights.sum()
    cached_scores = np.array([.6733762700000041,.7042913964200032,.7922530056000041,-.029633596720001053])
    for k in range(3):
        r = sensitivity(u, w, k)
        np.testing.assert_allclose(r['intercept'] + r['slope']*w[k], cached_scores/source_weights.sum(), atol=1e-13)
        assert r['baseline_leaders'] == (2,)


def test_sensitivity_direct_recalculation_and_winner_intervals():
    rng = np.random.default_rng(660)
    for _ in range(20):
        u = rng.random((8,6))
        w = rng.dirichlet(np.ones(6))
        for k in range(6):
            r = sensitivity(u,w,k)
            for t in [0.,w[k],.01,.17,.5,.83,.99,1.]:
                adjusted = w*(1-t)/(1-w[k])
                adjusted[k] = t
                assert adjusted.sum() == pytest.approx(1)
                np.testing.assert_allclose(r['intercept']+r['slope']*t, u@adjusted, atol=1e-14)
            for seg in r['segments']:
                for fraction in [.1,.5,.9]:
                    t = seg['left'] + fraction*(seg['right']-seg['left'])
                    adjusted = w*(1-t)/(1-w[k])
                    adjusted[k] = t
                    assert np.argmax(u@adjusted) in seg['leaders']
            for crossing in r['crossings']:
                y = r['intercept'] + r['slope']*crossing['t']
                assert y[crossing['i']] == pytest.approx(y[crossing['j']])
                assert crossing['on_envelope'] == (y[crossing['i']] >= y.max()-TOL)


def test_sensitivity_near_tie_has_no_reversed_optimal_interval():
    # A numerical co-leader at t=0 is never an exact maximizer on [0,1].
    r = sensitivity([[0,0],[1,5e-10]], [0,1], 0)
    assert r['baseline_leaders'] == (0,1)
    assert r['optimal'][0] is None
    assert r['optimal'][1] == (0,1)


def test_monte_carlo_controlled_draws_and_summary(data, monkeypatch):
    # Known draws exercise both bounds and the nonlinear utility transformation.
    import analysis
    data = data.iloc[:2].copy()
    draws = np.resize(np.array([[-20.,50.],[50.,120.],[120.,-20.]]), (100,2))
    class ControlledRng:
        def normal(self, loc, scale):
            assert loc.shape == (100,2)
            assert scale == pytest.approx(5.)  # 5% of H-L = 100, not of each candidate's score.
            return draws.copy()
    monkeypatch.setattr(analysis.np.random, 'default_rng', lambda seed: ControlledRng())
    curves = default_curves()
    w = np.array([.3,.2,.15,.1,.15,.1])
    r = monte_carlo(data,curves,w,q=.05,count=100,seed=42)
    expected = np.zeros((100,2))
    for trial in range(100):
        for candidate in range(2):
            for j,key in enumerate(KEYS):
                raw = min(100.,max(0.,draws[trial,candidate])) if j < 4 else data.iloc[candidate][key]
                expected[trial,candidate] += w[j]*np.interp(raw,curves[key][:,0],curves[key][:,1])
    np.testing.assert_allclose(r['scores'],expected)
    summary = r['summary']
    np.testing.assert_allclose(summary['Mean simulated score'],expected.mean(axis=0))
    np.testing.assert_allclose(summary['Std deviation'],expected.std(axis=0,ddof=0))
    np.testing.assert_allclose(summary['5th percentile'],np.quantile(expected,.05,axis=0))
    np.testing.assert_allclose(summary['95th percentile'],np.quantile(expected,.95,axis=0))
    wins = np.zeros(2)
    for row in expected:
        leaders = np.flatnonzero(row.max()-row <= TOL)
        wins[leaders] += 1/len(leaders)
    np.testing.assert_allclose(summary['First-place frequency'],wins/100)
    np.testing.assert_allclose(r['draw_scores'],expected[0])
    np.testing.assert_allclose(r['draw_contributions'].sum(axis=1),expected[0])


def test_interactive_sensitivity_matches_direct_maut(data):
    from analysis import sensitivity_overview, sensitivity_scenario
    curves = default_curves()
    w = np.array([.1,.2,.15,.25,.1,.2])
    u = maut(data, curves, w)['utilities']
    overview = sensitivity_overview(u,w)
    assert len(overview) == 6
    assert [r['distance'] for r in overview] == sorted(r['distance'] for r in overview)
    for row in overview:
        k, s = row['k'], row['analysis']
        for t in [0.,.17,w[k],.61,1.] + [e['t'] for e in row['events']]:
            scenario = sensitivity_scenario(u,w,k,t)
            assert scenario['weights'].sum() == pytest.approx(1)
            assert scenario['weights'][k] == t
            np.testing.assert_allclose(scenario['weights'][np.arange(6)!=k], w[np.arange(6)!=k]*(1-t)/(1-w[k]))
            direct = maut(data,curves,scenario['weights'])
            np.testing.assert_allclose(scenario['scores'], direct['scores'])
            np.testing.assert_array_equal(scenario['ranks'], direct['ranks'])
            np.testing.assert_allclose(scenario['scores'],s['intercept']+s['slope']*t)
        for event in row['events']:
            assert event['t'] in (0.,1.) or any(abs(event['t']-c['t'])<1e-12 and c['on_envelope'] for c in s['crossings'])
    np.testing.assert_array_equal(w,[.1,.2,.15,.25,.1,.2])


def test_robustness_ties_endpoints_and_no_switches():
    from analysis import sensitivity_summary, redistributed_weights, sensitivity_overview
    for u in [np.array([[.2,.8]]), np.array([[.5,.5],[.5,.5]]),np.array([[1,1],[0,0]])]:
        s = sensitivity_summary(u,[.5,.5],0)
        assert s['events'] == []
        assert s['distance'] == float('inf')
        assert (s['lower'],s['upper']) == (0,1)
    s = sensitivity_summary(np.array([[1,0],[0,1]]),[.5,.5],0)
    assert s['distance'] == 0
    assert s['lower'] == s['upper'] == .5
    assert s['events'][0]['at'] == (0,1)
    for w in [[0.,1.],[.4,.6]]:
        s = sensitivity_summary(np.array([[1,1],[0,1]]),w,0)
        assert len(s['events']) == 1
        assert s['events'][0]['t'] == 0
        assert s['events'][0]['at'] == (0,1)
        assert s['events'][0]['right'] == (0,)
        assert s['upper_distance'] is None if w[0] else s['upper_distance'] == 0
    s = sensitivity_summary(np.array([[1,1],[1,0]]),[.4,.6],0)
    assert s['events'][0]['t'] == 1
    assert s['distance'] == pytest.approx(.6)
    rows = sensitivity_overview(np.array([[1,0],[0,1]]),[1.,0.])
    assert any('error' in r for r in rows)
    np.testing.assert_array_equal(redistributed_weights([1.,0.],0,1),[1,0])
    with pytest.raises(ValueError):
        redistributed_weights([1.,0.],0,.5)


def test_switch_boundary_includes_boundary_only_candidate():
    from analysis import sensitivity_summary
    s = sensitivity_summary(np.array([[1.,0.],[0.,1.],[.5,.5]]),[.25,.75],0)
    assert len(s['events']) == 1
    event = s['events'][0]
    assert event == dict(t=.5,left=(1,),right=(0,),at=(0,1,2))
    assert s['upper_distance'] == .25
    assert s['lower_distance'] is None


def test_individual_uncertainty_sampling_draws_and_fixed_fields(data):
    from analysis import simulation_draw
    data = data.iloc[:3]
    q = dict(zip(KEYS[:4], [0., .05, .1, .2]))
    sim = monte_carlo(data, default_curves(), np.ones(6)/6, q=q, count=100, seed=17)
    rng = np.random.default_rng(17)
    expected = np.broadcast_to(data[KEYS].to_numpy(), (100,3,6)).copy()
    for j in range(4):
        expected[:,:,j] = np.clip(rng.normal(expected[:,:,j], q[KEYS[j]]*100), 0, 100)
    np.testing.assert_array_equal(sim['values'], expected)
    for index in [0, 37, 99]:
        draw = simulation_draw(sim, index)
        np.testing.assert_array_equal(draw['values'], expected[index])
        np.testing.assert_allclose(draw['contributions'].sum(axis=1), sim['scores'][index])
        np.testing.assert_array_equal(draw['ranks'], ranks(sim['scores'][index]))
    with pytest.raises(ValueError):
        simulation_draw(sim, 100)
    repeat = monte_carlo(data, default_curves(), np.ones(6)/6, q=q, count=100, seed=17)
    np.testing.assert_array_equal(sim['scores'], repeat['scores'])
    uniform = monte_carlo(data, default_curves(), np.ones(6)/6, q=.05, count=100)
    individual = monte_carlo(data, default_curves(), np.ones(6)/6, q=[.05]*4, count=100)
    np.testing.assert_array_equal(uniform['values'], individual['values'])


@pytest.mark.parametrize('q', [[.1]*3, [.1,.1,.1,.3], [0,0,0,np.nan], {'technical_test_score': .05}])
def test_invalid_individual_uncertainty(data, q):
    with pytest.raises(ValueError):
        monte_carlo(data, default_curves(), np.ones(6)/6, q=q, count=100)


def test_pairwise_tolerance_and_shared_draws():
    from analysis import pairwise_comparison
    scores = np.array([[.8,.2],[.2,.8],[.5,.5],[.5,.5+TOL/2]])
    pair = pairwise_comparison({'scores': scores}, 0, 1)
    assert pair['a_higher'] == .25
    assert pair['b_higher'] == .25
    assert pair['tie'] == .5
    assert pair['mean_difference'] == pytest.approx((scores[:,0]-scores[:,1]).mean())
    reverse = pairwise_comparison({'scores': scores}, 1, 0)
    np.testing.assert_array_equal(pair['differences'], -reverse['differences'])
    assert pair['a_higher']+pair['b_higher']+pair['tie'] == 1
    with pytest.raises(ValueError):
        pairwise_comparison({'scores': scores}, 0, 0)


def test_decision_summary_single_tied_and_all_criteria(data):
    from analysis import decision_summary, sensitivity_overview
    w, curves = np.ones(6)/6, default_curves()
    for size in [1, 2]:
        subset = data.iloc[:size].copy()
        if size == 2:
            subset.iloc[1,1:] = subset.iloc[0,1:].values
        base = maut(subset, curves, w)
        sim = monte_carlo(subset, curves, w, q=[0]*4, count=100)
        facts = decision_summary(base, sim, w)
        assert len(facts['leaders']) == size
        assert len(facts['sensitivity']) == 6
        assert facts['nearest'] is None
        np.testing.assert_allclose(sim['summary']['First-place frequency'], 1/size)
        np.testing.assert_allclose(sim['summary']['5th percentile'], base['scores'])
        if size == 1:
            assert facts['second'] is facts['pairwise'] is None
        else:
            assert facts['gap'] == 0 and facts['pairwise']['tie'] == 1
    base = maut(data, curves, w)
    sim = monte_carlo(data, curves, w, count=100)
    facts = decision_summary(base, sim, w)
    expected = sensitivity_overview(base['utilities'], w)[0]
    assert facts['nearest']['k'] == expected['k']
    assert facts['nearest']['distance'] == expected['distance']
    assert facts['delta'].sum() == pytest.approx(facts['gap'])


def test_score_histograms_share_bins_and_preserve_all_draws(data):
    from analysis import score_histograms
    for q in [0, .05, .2]:
        sim = monte_carlo(data, default_curves(), np.ones(6)/6, q=q, count=100)
        hist = score_histograms(sim, [0, 1])
        assert len(hist['edges']) == 33
        assert np.all(np.diff(hist['edges']) > 0)
        np.testing.assert_allclose(hist['frequencies'].sum(axis=1), 1)
        for j in [0, 1]:
            expected, _ = np.histogram(sim['scores'][:,j], bins=hist['edges'])
            np.testing.assert_array_equal(hist['frequencies'][j], expected/100)
    assert score_histograms(sim, [])['frequencies'].shape == (0,32)
