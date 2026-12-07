from pathlib import Path
import numpy as np
from streamlit.testing.v1 import AppTest
from analysis import read_csv

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ['1 · Decision & screening','2 · Utility functions','3 · AHP weights',
            '4 · MAUT & ranking','5 · Sensitivity','6 · Risk & conclusion']


def start():
    app = AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    assert not app.exception
    return app


def test_demo_navigation_and_reset():
    app = start()
    for name in SECTIONS:
        app.sidebar.radio[0].set_value(name).run()
        assert not app.exception, name
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.session_state.source_label == 'Synthetic demo'


def test_imported_shortlist_navigation():
    app = start()
    # Same parser and session values as import handler; browser verifies uploader separately.
    data = read_csv((ROOT/'data/demo_candidates.csv').read_bytes()).iloc[[0,1,2,4,5]].reset_index(drop=True)
    app.session_state['data'] = data
    app.session_state['source'] = data
    app.session_state['source_label'] = 'Imported canonical CSV'
    for name in SECTIONS:
        app.sidebar.radio[0].set_value(name).run()
        assert not app.exception, name


def test_live_component_commits_persist_and_flow_downstream(monkeypatch):
    from streamlit.components import v1
    payload = {}
    def component(**kwargs):
        return payload.get(kwargs['criterion'])
    monkeypatch.setattr(v1, 'declare_component', lambda *args, **kwargs: component)
    app = start()
    app.sidebar.radio[0].set_value(SECTIONS[1]).run()
    for value in [.45,.65,.35,.55,0.,1.,.2]:
        payload['technical_test_score'] = {'criterion':'technical_test_score','values':[0,value,.1,.5,.75,1]}
        app.run()
        assert not app.exception
        assert app.session_state['curves']['technical_test_score'][1,1] == value
    assert 'Clamped' not in app.dataframe[-1].value.columns
    app.sidebar.radio[0].set_value(SECTIONS[3]).run()
    assert not app.exception
    app.sidebar.radio[0].set_value(SECTIONS[1]).run()
    assert app.session_state['curves']['technical_test_score'][1,1] == .2
    payload['technical_test_score']['values'][0] = .5
    payload['technical_test_score']['values'][-1] = .8
    app.run()
    assert not app.error
    np.testing.assert_allclose(app.session_state['curves']['technical_test_score'][[0,-1],1], [.5,.8])
    payload['technical_test_score']['values'][0] = -0.1
    app.run()
    assert app.error
    assert app.session_state['curves']['technical_test_score'][0,1] == .5


def test_no_constraints_and_only_exclusions_shown():
    app = start()
    assert not any('Pareto' in x.value for x in app.subheader)
    assert any('C006' in x.value for x in app.markdown)
    app.radio(key='constraint_mode').set_value('No constraints').run()
    assert not app.exception
    assert app.session_state['constraints'] == {}
    assert not any('excluded' in x.value for x in app.warning)
    # Only the editable consequence table remains; no hierarchy, metadata or screening tables.
    assert len(app.dataframe) == 1
    app.sidebar.radio[0].set_value(SECTIONS[3]).run()
    assert len(app.dataframe[0].value) == 7
    app.sidebar.radio[0].set_value(SECTIONS[0]).run()
    assert app.radio(key='constraint_mode').value == 'No constraints'


def test_inconsistency_flag_and_empty_screen():
    app = start()
    app.sidebar.radio[0].set_value(SECTIONS[2]).run()
    app.text_input(key='pair_0_1').set_value('9').run()
    app.text_input(key='pair_0_2').set_value('1/9').run()
    app.text_input(key='pair_1_2').set_value('9').run()
    app.sidebar.radio[0].set_value(SECTIONS[3]).run()
    assert any('inconsistent' in x.value for x in app.warning)
    app.session_state['constraints'] = {'technical_test_score':('min',100.)}
    app.run()
    assert any('No feasible candidates' in x.value for x in app.error)
    assert not app.exception


def test_csv_import_handler_valid_invalid_and_workflow(monkeypatch):
    from io import BytesIO
    import streamlit as st
    payload = (ROOT/'data/demo_candidates.csv').read_bytes()
    monkeypatch.setattr(st, 'file_uploader', lambda *args, **kwargs: BytesIO(payload))
    app = start()
    app.checkbox[0].set_value(True)
    next(b for b in app.button if b.label == 'Import CSV').click().run()
    assert not app.exception
    assert app.session_state['source_label'] == 'Imported canonical CSV'
    before = app.session_state['data'].copy()
    for name in SECTIONS[1:]:
        app.sidebar.radio[0].set_value(name).run()
        assert not app.exception
    app.sidebar.radio[0].set_value(SECTIONS[0]).run()
    monkeypatch.setattr(st, 'file_uploader', lambda *args, **kwargs: BytesIO(b'bad,headers\n1,2'))
    app.checkbox[0].set_value(True)
    next(b for b in app.button if b.label == 'Import CSV').click().run()
    assert any('Missing required columns' in x.value for x in app.error)
    assert app.session_state['data'].equals(before)
    assert not app.exception


def test_risk_inputs_persist_across_navigation():
    app = start()
    app.sidebar.radio[0].set_value(SECTIONS[5]).run()
    app.slider[0].set_value(10).run()
    app.number_input[0].set_value(100).run()
    app.number_input[1].set_value(7).run()
    app.sidebar.radio[0].set_value(SECTIONS[3]).run()
    app.sidebar.radio[0].set_value(SECTIONS[5]).run()
    assert app.slider[0].value == 10
    assert app.number_input[0].value == 100
    assert app.number_input[1].value == 7
    assert not app.exception


def test_edited_endpoints_persist_across_navigation():
    app = start()
    for key in app.session_state['curves']:
        app.session_state['curves'][key][[0,-1],1] = [.3,.7]
    app.sidebar.radio[0].set_value(SECTIONS[1]).run()
    assert not app.exception
    app.sidebar.radio[0].set_value(SECTIONS[3]).run()
    app.sidebar.radio[0].set_value(SECTIONS[1]).run()
    for points in app.session_state['curves'].values():
        np.testing.assert_array_equal(points[[0,-1],1],[.3,.7])
    assert len(app.slider) == 0


def test_judgment_matrix_reciprocals_validation_and_persistence():
    app = start()
    app.sidebar.radio[0].set_value(SECTIONS[2]).run()
    assert len(app.text_input) == 36
    assert all(app.text_input(key=f'pair_{i}_{i}').disabled for i in range(6))
    assert not any('Reference start' in frame.value.columns for frame in app.dataframe)
    app.text_input(key='pair_0_1').set_value('3').run()
    assert app.text_input(key='pair_1_0').value == '1/3'
    app.text_input(key='pair_1_0').set_value('5').run()
    assert app.text_input(key='pair_0_1').value == '1/5'
    app.text_input(key='pair_0_2').set_value('1/9').run()
    assert app.text_input(key='pair_2_0').value == '9'
    before = app.session_state['matrix'].copy()
    for invalid in ['', '0', '-2', '10', '2.5', '1/0', 'nan', 'hello']:
        app.text_input(key='pair_0_1').set_value(invalid).run()
        assert app.error
        assert app.text_input(key='pair_0_1').value == '1/5'
        np.testing.assert_array_equal(app.session_state['matrix'], before)
    app.text_input(key='pair_0_1').set_value('1').run()
    assert not app.error
    matrix = app.session_state['matrix'].copy()
    np.testing.assert_allclose(matrix * matrix.T, 1)
    np.testing.assert_array_equal(np.diag(matrix), 1)
    app.sidebar.radio[0].set_value(SECTIONS[3]).run()
    app.sidebar.radio[0].set_value(SECTIONS[2]).run()
    np.testing.assert_array_equal(app.session_state['matrix'], matrix)
    assert app.text_input(key='pair_2_0').value == '9'
    assert not app.exception


def test_sensitivity_slider_reset_selection_and_isolation():
    from analysis import ahp, screen, maut, sensitivity_scenario
    app = start()
    matrix = app.session_state['matrix'].copy()
    app.sidebar.radio[0].set_value(SECTIONS[4]).run()
    assert not app.exception
    baseline = ahp(matrix)['weights']
    assert app.slider(key='sensitivity_slider').value == baseline[0]*100
    app.slider(key='sensitivity_slider').set_value(73.).run()
    assert not app.exception
    feasible, _ = screen(app.session_state['data'], app.session_state['constraints'])
    u = maut(feasible,app.session_state['curves'],baseline)['utilities']
    scenario = sensitivity_scenario(u,baseline,0,.73)
    assert any(f"{max(scenario['scores']):.6f}" in m.value for m in app.markdown)
    np.testing.assert_array_equal(app.session_state['matrix'],matrix)
    next(b for b in app.button if b.label == 'Reset to AHP weights').click().run()
    assert app.slider(key='sensitivity_slider').value == baseline[0]*100
    app.selectbox(key='sensitivity_choice').set_value('expected_salary').run()
    assert not app.exception
    assert app.slider(key='sensitivity_slider').value == baseline[5]*100
    for value in [0.,100.]:
        app.slider(key='sensitivity_slider').set_value(value).run()
        assert not app.exception
    app.sidebar.radio[0].set_value(SECTIONS[3]).run()
    assert not app.exception
    np.testing.assert_array_equal(app.session_state['matrix'],matrix)


def test_sensitivity_single_and_coincident_candidates():
    for count in [1,2]:
        app = start()
        data = app.session_state['data'].iloc[:count].copy()
        if count == 2:
            data.iloc[1,1:] = data.iloc[0,1:].values
        app.session_state['data'] = data
        app.session_state['constraints'] = {}
        app.sidebar.radio[0].set_value(SECTIONS[4]).run()
        assert not app.exception
        assert any(m.value == 'No switching points' for m in app.metric)
