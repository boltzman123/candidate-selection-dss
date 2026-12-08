"""Streamlit educational DSS. All user data remains in per-session memory."""
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from streamlit.components.v1 import declare_component
from analysis import (CRITERIA, KEYS, SCALE, RI, TOL, ahp, default_curves,
                      maut, monte_carlo, normalized_curve, read_csv, screen,
                      sensitivity, utility, utility_equation, utility_points, validate_data,
                      simulation_draw, decision_summary, score_histograms)

ROOT = Path(__file__).resolve().parent
live_utility_editor = declare_component('live_utility_editor', path=str(ROOT/'utility_editor'))
SECTIONS = ['1 · Decision & Screening', '2 · Utility Functions', '3 · AHP Weights',
            '4 · MAUT & Ranking', '5 · Sensitivity Analysis', '6 · Risk Analysis', '7 · Conclusion']
st.set_page_config(page_title='Candidate Selection · Decision Lab', page_icon='⚖', layout='wide')


def init():
    if 'data' not in st.session_state:
        demo = read_csv((ROOT / 'data/demo_candidates.csv').read_bytes())
        st.session_state.update(data=demo, source=demo.copy(), source_label='Synthetic demo',
            curves=default_curves(), methods={k: 'CE' if k == KEYS[0] else 'Linear' for k in KEYS},
            matrix=np.ones((6,6)), constraints={KEYS[0]:('min',60.), KEYS[4]:('min',2.), KEYS[5]:('max',170000.)},
            reviewed_anchors=None, sensitivity_key=KEYS[0], risk_config=dict(mode='Uniform', uniform=5, individual=[5]*4, count=2000, seed=42))
        st.session_state.reviewed_anchors = anchors_signature()
    if isinstance(st.session_state.risk_config, tuple):
        q, count, seed = st.session_state.risk_config
        st.session_state.risk_config = dict(mode='Uniform', uniform=q, individual=[q]*4, count=count, seed=seed)


def anchors_signature():
    return tuple((k, float(p[0,0]), float(p[-1,0])) for k,p in st.session_state.curves.items())


def table(values, columns=KEYS, ids=None):
    df = pd.DataFrame(values, columns=columns, index=ids)
    st.dataframe(df, width='stretch')
    return df


def show_sensitivity(s, ids):
    st.write('Baseline leader optimal intervals (endpoints include ties):')
    for i, interval in s['optimal'].items():
        st.write(f"{ids[i]}: {interval[0]:.6f} ≤ t ≤ {interval[1]:.6f}" if interval else
                 f'{ids[i]}: numerical co-leader within tolerance, but never an exact envelope leader.')


init()
with st.sidebar:
    st.title('Decision Lab')
    st.caption('SYS 660 · Candidate selection')
    section = st.radio('Workflow', SECTIONS, key='navigation')
    if st.button('Reset to demo', width='stretch'):
        for key in list(st.session_state):
            del st.session_state[key]
        st.rerun()
    st.caption('Utility curves update immediately. Save candidate edits and custom constraints to apply them.')
    st.caption(f"Data: {st.session_state.source_label}")

st.title(section)
st.caption('Educational decision analysis · Anonymous synthetic candidates · Not an automated hiring system')

if section == SECTIONS[0]:
    st.write('Compare candidates for a Data Scientist role. Edit the shortlist, then optionally set minimum requirements.')
    st.subheader('Candidates')
    st.caption('Scores: 0–100 points · Experience: years · Salary: USD per year. Use only anonymous synthetic data; uploads stay in this session.')
    st.download_button('Download canonical example CSV', (ROOT/'data/demo_candidates.csv').read_bytes(),
                       'example_candidates.csv', 'text/csv')
    with st.form('csv_import'):
        upload = st.file_uploader('Upload canonical CSV (UTF-8, at most 2 MB)', type=['csv'])
        consent = st.checkbox('I confirm this file contains only anonymous, synthetic, nonsensitive data.')
        import_clicked = st.form_submit_button('Import CSV')
    if import_clicked:
        if upload is None or not consent:
            st.error('Choose a CSV and confirm it contains only permitted demo data. Last valid data retained.')
        else:
            try:
                imported = read_csv(upload.getvalue())
                st.session_state.source = imported
                st.session_state.data = imported.iloc[:min(8,len(imported))].copy()
                st.session_state.source_label = 'Imported canonical CSV'
                st.session_state.pop('shortlist_choice', None)
                st.session_state.pop('candidate_editor', None)
                st.success(f'Validated {len(imported)} rows. Initial shortlist uses the first {min(8,len(imported))}; select other rows below.')
            except ValueError as exc:
                st.error(f'{exc} Last valid data retained.')
    with st.form('choose_shortlist'):
        options = st.session_state.source.candidate_id.tolist()
        selected = st.multiselect('Select 1–30 source candidates', options,
            default=[x for x in st.session_state.data.candidate_id if x in options], key='shortlist_choice', max_selections=30)
        choose = st.form_submit_button('Use selected rows')
    if choose:
        if not selected:
            st.error('Select at least one candidate. Last valid shortlist retained.')
        else:
            st.session_state.data = st.session_state.source.loc[st.session_state.source.candidate_id.isin(selected)].reset_index(drop=True)
            st.session_state.pop('candidate_editor', None)
    with st.form('edit_candidates'):
        edited = st.data_editor(st.session_state.data, num_rows='dynamic', key='candidate_editor', hide_index=True, width='stretch')
        save = st.form_submit_button('Save consequence table')
    if save:
        try:
            validated = validate_data(edited)
            if len(validated) > 30:
                raise ValueError('Keep the analytical shortlist to at most 30 candidates.')
            st.session_state.data = validated
            st.success('Consequence table saved. Analyses now use these values.')
        except ValueError as exc:
            st.error(f'{exc} Last valid consequence table retained.')
    st.caption('Add/remove rows using the table controls. New rows require a unique anonymous ID and all six numeric values.')
    st.subheader('Constraints')
    mode = st.radio('Screen candidates', ['No constraints', 'Set constraints'],
                    index=1 if st.session_state.constraints else 0, horizontal=True, key='constraint_mode')
    if mode == 'No constraints':
        st.session_state.constraints = {}
    else:
        with st.form('constraints_form'):
            proposed = {}
            for c in CRITERIA:
                columns = st.columns([2,1,2])
                old = st.session_state.constraints.get(c.key)
                enabled = columns[0].checkbox(c.key.replace('_', ' ').capitalize(), value=old is not None, key='enabled_'+c.key)
                op = columns[1].selectbox('Rule', ['min','max'], index=1 if (old and old[0]=='max') or (not old and not c.benefit) else 0, key='op_'+c.key)
                threshold = columns[2].number_input('Threshold · '+c.unit, min_value=c.lower, max_value=c.upper,
                    value=float(old[1]) if old else c.lower, key='threshold_'+c.key)
                if enabled:
                    proposed[c.key] = (op, threshold)
            if st.form_submit_button('Apply constraints'):
                st.session_state.constraints = proposed

feasible, screening = screen(st.session_state.data, st.session_state.constraints)
if section == SECTIONS[0]:
    excluded = screening.loc[~screening.Feasible]
    if not excluded.empty:
        st.warning(f'{len(excluded)} candidate(s) excluded by your constraints; {len(feasible)} remain.')
        for _, row in excluded.iterrows():
            st.write(f"**{row['candidate_id']}** — {row['Exclusion reasons'].replace('_', ' ')}")

if feasible.empty:
    st.error('No feasible candidates. Return to Decision & screening and relax constraints or revise the shortlist.')
    st.stop()
ids = feasible.candidate_id.tolist()

@st.fragment
def render_utility_editor():
    criterion_key = st.selectbox('Choose a feature', KEYS,
                                format_func=lambda key: key.replace('_', ' ').capitalize())
    c = next(c for c in CRITERIA if c.key == criterion_key)
    current = st.session_state.curves[c.key]
    lower, upper = float(current[0,0]), float(current[-1,0])
    grid = np.linspace(0., 1., 6)
    raw_grid = lower + grid * (upper-lower)
    defaults = utility(raw_grid, current)
    raw_values = feasible[c.key].to_numpy()
    normalized_values = np.clip((raw_values-lower)/(upper-lower), 0, 1)
    edited = live_utility_editor(criterion=c.key,values=defaults.tolist(),lower=lower,upper=upper,
        unit=c.unit,feature_name=c.key.replace('_',' ').capitalize(),candidates=[{'id':identifier,'x':float(x),'raw':float(raw)} for identifier,x,raw in zip(ids,normalized_values,raw_values)],
        key='live_curve_'+c.key, default=None)
    values = defaults
    if edited is not None and edited.get('criterion') == c.key:
        values = edited.get('values')
    try:
        p = normalized_curve(lower, upper, values, benefit=c.benefit)
    except (ValueError, TypeError) as exc:
        st.error(f'{exc} Last valid curve retained.')
        p = current
    st.session_state.curves[c.key] = p
    st.session_state.methods[c.key] = 'Custom'
    y = utility(raw_values,p)
    st.caption(f'The fixed horizontal scale maps {lower:,.0f} {c.unit} to 0 and {upper:,.0f} {c.unit} to 1. '
               'Utility is your preference rating; higher utility means more desirable.')
    with st.expander('How values are calculated'):
        st.write('Normalized x = (raw value − lower reference) / (upper reference − lower reference). '
                 'Values outside the fixed reference range use the nearest endpoint utility. '
                 'Adjacent points are joined with straight lines; no monotonicity is imposed.')
        st.latex(r'u(x)=u_1+(u_2-u_1)\frac{x-x_1}{x_2-x_1}')
        st.caption('These direct ratings express preferences, not validated hiring performance or risk-elicited utilities.')
    st.subheader('All utility functions')
    st.caption('Each equation uses that feature’s normalized x. Coefficients are displayed to six decimal places; calculations retain full precision.')
    for offset in range(0,len(CRITERIA),2):
        for col, feature in zip(st.columns(2),CRITERIA[offset:offset+2]):
            with col:
                points = st.session_state.curves[feature.key]
                name = feature.key.replace('_',' ').capitalize()
                normalized_x = (points[:,0]-points[0,0])/(points[-1,0]-points[0,0])
                overview = go.Figure(go.Scatter(x=normalized_x,y=points[:,1],mode='lines+markers',
                                                line=dict(color='#137C80'),name='Utility curve'))
                candidate_x = np.clip((feasible[feature.key].to_numpy()-points[0,0])/(points[-1,0]-points[0,0]),0,1)
                overview.add_trace(go.Scatter(x=candidate_x,y=utility(feasible[feature.key].to_numpy(),points),
                    mode='markers',text=ids,name='Candidates',marker=dict(size=11,color='#db6b00',symbol='diamond',line=dict(color='white',width=1.5)),
                    hovertemplate='%{text}<br>x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>'))
                overview.update_layout(title=name,height=260,margin=dict(l=35,r=15,t=40,b=45),showlegend=False,
                    xaxis=dict(range=[0,1],title=name+' (normalized)',fixedrange=True),
                    yaxis=dict(range=[0,1],title='Utility',fixedrange=True))
                st.plotly_chart(overview,use_container_width=True,key='utility_overview_'+feature.key,
                                config={'displayModeBar': False})
                st.caption(f'x = (raw value − {points[0,0]:g}) / {points[-1,0]-points[0,0]:g} · raw values in {feature.unit}')
                st.latex(utility_equation(points))
    st.subheader('Candidate utilities · '+c.key.replace('_',' ').capitalize())
    st.dataframe(pd.DataFrame({'Candidate':ids,'Raw value':raw_values,'Normalized value':normalized_values,
                              'Utility':y}),hide_index=True,width='stretch')


if section == SECTIONS[1]:
    render_utility_editor()

def judgment_text(value):
    return f'1/{round(1/value)}' if value < 1 else str(round(value))


def update_judgment(i, j):
    key = f'pair_{i}_{j}'
    try:
        value = float(Fraction(st.session_state[key].strip()))
        matches = np.flatnonzero(np.isclose(SCALE, value, rtol=1e-6, atol=0))
        if not len(matches):
            raise ValueError
        value = float(SCALE[matches[0]])
    except (ValueError, ZeroDivisionError, OverflowError):
        st.session_state.judgment_error = 'Enter a whole number from 1 to 9 or its reciprocal (for example, 1/3). Your previous judgment has been restored.'
        st.session_state[key] = judgment_text(st.session_state.matrix[i,j])
        return
    a = st.session_state.matrix.copy()
    a[i,j], a[j,i] = value, 1/value
    np.fill_diagonal(a, 1.)
    ahp(a)  # Validate reciprocity before committing any change.
    st.session_state.matrix = a
    st.session_state[key] = judgment_text(value)
    st.session_state[f'pair_{j}_{i}'] = judgment_text(1/value)
    st.session_state.pop('judgment_error', None)


if section == SECTIONS[2]:
    st.markdown('Compare the importance of improving each criterion **across its fixed reference range**. Saaty scale: 1 equal, 3 moderate, 5 strong, 7 very strong, 9 extreme; 2, 4, 6, 8 and reciprocals are allowed.')
    st.subheader('Pairwise judgment matrix')
    st.caption('Each cell compares the row criterion with the column criterion. Type 1–9 or a fraction such as 1/3, then press Enter or leave the cell. The reverse comparison and weights update automatically. Diagonal values stay at 1.')
    labels = ['Technical', 'Communication', 'Aptitude', 'Interview', 'Experience', 'Salary']
    with st.container(border=True):
        columns = st.columns([1.4] + [1]*len(KEYS), gap='small')
        columns[0].markdown('**Row / Column**')
        for column, label in zip(columns[1:], labels):
            column.markdown(f'**{label}**')
        for i, label in enumerate(labels):
            columns = st.columns([1.4] + [1]*len(KEYS), gap='small')
            columns[0].markdown(f'**{label}**')
            for j, column in enumerate(columns[1:]):
                key = f'pair_{i}_{j}'
                if key not in st.session_state or not isinstance(st.session_state[key], str):
                    st.session_state[key] = judgment_text(st.session_state.matrix[i,j])
                column.text_input(f'{labels[i]} compared with {labels[j]}', key=key,
                                  label_visibility='collapsed', disabled=i == j,
                                  on_change=update_judgment, args=(i,j))
    if st.session_state.get('judgment_error'):
        st.error(st.session_state.judgment_error)
    if st.button('Confirm anchor review'):
        st.session_state.reviewed_anchors = anchors_signature()

result_ahp = ahp(st.session_state.matrix)
w = result_ahp['weights']
if st.session_state.reviewed_anchors != anchors_signature():
    st.warning('Utility anchors changed. Review swing judgments in AHP weights and confirm the new anchors. Current results use the previously saved judgments.')
if result_ahp['cr'] > .10:
    st.warning(f"AHP CR = {result_ahp['cr']:.4f} > 0.10. Judgments are inconsistent; downstream results retain these weights. Review the comparisons.")

if section == SECTIONS[2]:
    st.subheader('Criterion weights')
    weights_table = pd.DataFrame({'Criterion': labels, 'Weight (%)': w * 100})
    st.dataframe(weights_table, hide_index=True, width='stretch',
                 column_config={'Weight (%)': st.column_config.NumberColumn(format='%.2f%%')})
    fig = px.bar(x=w, y=labels, orientation='h', text=[f'{value:.2%}' for value in w],
                 labels={'x': 'Weight', 'y': 'Criterion'})
    fig.update_traces(marker_color='#137C80', textposition='outside', cliponaxis=False)
    fig.update_layout(yaxis=dict(autorange='reversed'), xaxis=dict(tickformat='.0%', range=[0, max(w)*1.2]),
                      margin=dict(l=0, r=40, t=15, b=0), height=320)
    st.plotly_chart(fig, use_container_width=True)
    st.caption('Weights total 100%. Calculations use full precision; displayed percentages are rounded.')

    st.subheader('Consistency')
    lam, ci, cr = (result_ahp[x] for x in ['lambda_est','ci','cr'])
    with st.container(border=True):
        columns = st.columns(3)
        columns[0].metric('Consistency ratio (CR)', f'{cr:.2%}')
        columns[1].metric('Consistency index (CI)', f'{ci:.4f}')
        columns[2].metric('Acceptance threshold', '10%')
        if cr <= .10:
            st.success('Judgments are consistent enough: CR ≤ 10%.')
        else:
            st.warning('Review the pairwise judgments: CR exceeds 10%.')
        st.latex(rf'\lambda_{{\mathrm{{est}}}} = {lam:.4f}, \qquad n = {len(KEYS)}, \qquad RI = {RI[len(KEYS)]:.2f}')
        st.latex(rf'CI = \frac{{\lambda_{{\mathrm{{est}}}} - n}}{{n - 1}} = \frac{{{lam:.4f} - {len(KEYS)}}}{{{len(KEYS)-1}}} = {ci:.4f}')
        st.latex(rf'CR = \frac{{CI}}{{RI}} = \frac{{{ci:.4f}}}{{{RI[len(KEYS)]:.2f}}} = {cr:.4f} \; ({cr*100:.2f}\%)')
    st.caption('AHP weights approximate swing preferences; they do not automatically establish validated utility trade-offs.')

result = maut(feasible,st.session_state.curves,w)
leader_ids = [ids[i] for i in np.flatnonzero(result['ranks']==1)]
if section in SECTIONS[3:]:
    if section == SECTIONS[3]:
        st.info('Baseline leader' + ('s' if len(leader_ids)>1 else '') + ': ' + ', '.join(leader_ids) + ' · Aggregate preference score, not a prediction of employee success.')
    clamped = []
    for key in KEYS:
        p = st.session_state.curves[key]
        for identifier,x in zip(ids,feasible[key]):
            if x < p[0,0] or x > p[-1,0]:
                clamped.append(f'{identifier}: {key}')
    if clamped:
        st.warning('Values outside reference anchors are clamped: ' + '; '.join(clamped))

if section == SECTIONS[3]:
    st.subheader('Final utility function')
    st.caption('The final score combines the six saved utility functions using the current AHP weights.')
    st.latex(r'U(\mathbf{x}) = \sum_{j=1}^{6} w_j\,u_j(x_j)')
    labels = ['Technical', 'Communication', 'Aptitude', 'Interview', 'Experience', 'Salary']
    terms = [rf'{weight:.4f}\,u_{{\mathrm{{{label}}}}}(x_{{\mathrm{{{label}}}}})'
             for weight, label in zip(w, labels)]
    st.latex(r'\begin{aligned} U(\mathbf{x}) \approx {} & ' + ' + '.join(terms[:3])
             + r' \\ & + ' + ' + '.join(terms[3:]) + r'\end{aligned}')
    st.caption('Each u maps the criterion’s raw value to its saved utility between 0 and 1, including the decreasing salary curve. Coefficients are rounded for display; scores use full precision.')
    with st.expander('Preview the calculation for a candidate'):
        selected_id = st.selectbox('Candidate', ids, key='maut_preview_candidate')
        candidate_index = ids.index(selected_id)
        products = [rf'{weight:.4f}\times {value:.4f}'
                    for weight, value in zip(w, result['utilities'][candidate_index])]
        st.latex(r'\begin{aligned} U \approx {} & ' + ' + '.join(products[:3])
                 + r' \\ & + ' + ' + '.join(products[3:])
                 + rf' \\ = {{}} & {result["scores"][candidate_index]:.4f}' + r'\end{aligned}')
    st.subheader('Criterion weights')
    fig = px.bar(x=w, y=labels, orientation='h', text=[f'{value:.2%}' for value in w],
                 labels={'x': 'Weight', 'y': 'Criterion'})
    fig.update_traces(marker_color='#137C80', textposition='outside', cliponaxis=False)
    fig.update_layout(yaxis=dict(autorange='reversed'), xaxis=dict(tickformat='.0%', range=[0, max(w)*1.2]),
                      margin=dict(l=0, r=40, t=15, b=0), height=320)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader('Utility matrix')
    table(result['utilities'],ids=ids)
    st.subheader('Weighted contribution matrix')
    contributions = table(result['contributions'],ids=ids)
    st.subheader('Aggregate scores and ranks')
    ranked = pd.DataFrame({'candidate_id':ids,'Score':result['scores'],'Rank':result['ranks']}).sort_values('Score',ascending=False)
    st.dataframe(ranked,hide_index=True,width='stretch')
    st.caption(f'Competition ranks (1, 1, 3): scores within absolute tolerance {TOL:g} of the highest score in a tie group receive equal ranks; no relative tolerance. Display rounding does not determine ties.')
    long = contributions.rename_axis('candidate_id').reset_index().melt('candidate_id',var_name='Criterion',value_name='Contribution')
    fig = px.bar(long,x='Contribution',y='candidate_id',color='Criterion',orientation='h',
                 category_orders={'candidate_id':ranked.candidate_id.tolist()},barmode='stack')
    st.plotly_chart(fig,use_container_width=True)
    st.markdown('The additive model is **compensatory**: a strength can offset a weakness after must-have screening. Technical, aptitude and interview measures may overlap; avoid interpreting correlated measures as independent evidence. Additive preference/utility independence is an assumption, not an empirical finding. The hierarchy is explanatory and is not scored a second time.')
    if len(ids)>1:
        order = np.argsort(-result['scores'],kind='stable')
        first,second = order[:2]
        delta = result['contributions'][first]-result['contributions'][second]
        st.write(f'Trade-offs: {ids[first]} versus {ids[second]} (positive contributions favor {ids[first]}):')
        table({'Criterion':KEYS,'Contribution difference':delta},columns=['Criterion','Contribution difference'])

if section == SECTIONS[4]:
    from sensitivity_ui import render_sensitivity
    render_sensitivity(result['utilities'], w, ids)

# Sections 6–7 share one configuration and one simulation keyed by the entire model.
LABELS = ['Technical test', 'Communication', 'Aptitude', 'Interview', 'Experience', 'Salary']


def risk_configuration():
    config = st.session_state.risk_config.copy()
    config['individual'] = list(config['individual'])
    st.subheader('Monte Carlo simulation configuration')
    mode = st.radio('Assessment uncertainty', ['Uniform', 'Individual'],
                    index=['Uniform', 'Individual'].index(config['mode']), key='risk_mode', horizontal=True,
                    format_func=lambda x: x + (' uncertainty across criteria' if x == 'Uniform' else ' uncertainty for each criterion'))
    config['mode'] = mode
    if mode == 'Uniform':
        config['uniform'] = st.slider('Standard deviation (% of full measurement range)', 0, 20,
                                      config['uniform'], key='risk_uniform')
    else:
        for j, col in enumerate(st.columns(4)):
            config['individual'][j] = col.slider(LABELS[j] + ' uncertainty (%)', 0, 20,
                                                 config['individual'][j], key='risk_q_'+str(j))
    st.caption('Uncertainty means standard deviation, not maximum possible error. For example, 5% of a 0–100 scale means a standard deviation of 5 points. Experience and salary remain fixed.')
    with st.expander('Advanced settings'):
        config['count'] = int(st.number_input('Simulation draws', 100, 10000, config['count'], 100, key='risk_count'))
        config['seed'] = int(st.number_input('Random seed', 0, 2147483647, config['seed'], 1, key='risk_seed'))
    st.session_state.risk_config = config


def current_simulation():
    config = st.session_state.risk_config
    q = tuple(v/100 for v in (config['individual'] if config['mode'] == 'Individual' else [config['uniform']]*4))
    signature = (tuple(ids), feasible[KEYS].to_numpy().tobytes(), tuple(w),
                 tuple((k, st.session_state.curves[k].tobytes()) for k in KEYS), q, config['count'], config['seed'])
    if st.session_state.get('risk_signature') != signature:
        st.session_state.risk_simulation = monte_carlo(feasible, st.session_state.curves, w, q, config['count'], config['seed'])
        st.session_state.risk_signature = signature
    return st.session_state.risk_simulation


def candidate_names(indices):
    return ', '.join(ids[i] for i in indices)


def risk_assumptions(sim):
    st.caption('Saved assessment standard deviations: ' + ' · '.join(
        f'{LABELS[j]} {q:.0%} of range' for j, q in enumerate(sim['uncertainty'])) +
        f". {sim['count']:,} simulations · seed {sim['seed']}. Independent assessment errors; fixed experience, salary, weights and utility functions. Baseline eligibility is not reevaluated.")


def simulation_interpretation(facts):
    first = facts['first']
    frequency_names = candidate_names(facts['frequency_leaders'])
    mean_names = candidate_names(facts['mean_leaders'])
    return (f"Baseline candidate {ids[first]} " +
            ('remains among the most frequent winners' if first in facts['frequency_leaders'] else 'is not the most frequent winner') +
            f" (highest first-place frequency: {frequency_names}) and " +
            ('remains among the candidates with the highest mean score' if first in facts['mean_leaders'] else 'does not have the highest mean score') +
            f" (highest mean: {mean_names}). These describe different aspects of simulated outcomes; neither replaces the baseline preference ranking.")


def preference_interpretation(facts):
    row = facts['nearest']
    if row is None:
        return 'No decision-switching boundary occurs in the available one-criterion sweeps from 0% to 100%, with the remaining weights rescaled proportionally.'
    event = row['nearest']
    text = (f"Across all six criteria, the nearest change in the optimal set occurs for {LABELS[row['k']]}: "
            f"from the original weight {row['baseline']:.2%} to {event['t']:.2%}, a change of {row['distance']*100:.2f} percentage points. ")
    if event['t'] in (0., 1.):
        return text + f"At that endpoint, {candidate_names(event['at'])} is optimal; there is no weight beyond the allowed domain."
    for side, direction in [('left', 'Decreasing'), ('right', 'Increasing')]:
        if (side == 'left' and event['t'] <= row['baseline']+1e-14 or
                side == 'right' and event['t'] >= row['baseline']-1e-14):
            text += f"{direction} beyond the boundary makes {candidate_names(event[side])} optimal. "
    return text + 'Other weights change proportionally; this is a change in preferences, not candidate data.'


def render_risk(sim, facts, colors):
    st.divider()
    st.subheader('How the simulation works')
    st.markdown('**Original candidate values → Random sampling → Utility functions → Weighted aggregation → Candidate ranking**')
    st.caption('Each draw represents one possible set of assessment values. Every candidate is evaluated in the same draw using the saved model.')
    with st.expander('Explore an individual simulation draw'):
        draw_number = int(st.number_input('Draw number', 1, sim['count'], 1, key='risk_draw'))
        draw = simulation_draw(sim, draw_number-1)
        chosen = st.selectbox('Inspect candidate', ids, key='draw_candidate')
        i = ids.index(chosen)
        st.dataframe(pd.DataFrame({'Criterion': LABELS, 'Original value': feasible.iloc[i][KEYS].to_numpy(),
            'Sampled value (after clipping)': draw['values'][i], 'Utility': draw['utilities'][i],
            'Weight': w, 'Weighted contribution': draw['contributions'][i]}), hide_index=True, width='stretch')
        st.write(f"{chosen} aggregate utility: **{draw['scores'][i]:.6f}** · rank **{draw['ranks'][i]}**")
        st.dataframe(pd.DataFrame({'Candidate': ids, 'Aggregate utility': draw['scores'], 'Rank': draw['ranks']})
                     .sort_values('Rank', kind='stable'), hide_index=True, width='stretch')
    st.divider()
    st.subheader('Monte Carlo results overview')
    first = facts['first']
    summary = sim['summary']
    st.write(f"**Baseline optimal: {candidate_names(facts['leaders'])}** · aggregate utility **{result['scores'][first]:.6f}**")
    for i in facts['leaders']:
        st.write(f"{ids[i]} simulated first-place frequency: **{summary.iloc[i]['First-place frequency']:.1%}**")
    cols = st.columns(2)
    cols[0].metric('Highest first-place frequency', candidate_names(facts['frequency_leaders']))
    cols[1].metric('Highest mean simulated score', candidate_names(facts['mean_leaders']))
    st.write(simulation_interpretation(facts))
    st.divider()
    st.subheader('How do simulated scores vary?')
    st.caption('Compare up to five candidates. Each panel uses the same score scale and bin widths, so distributions can be compared without overlapping bars.')
    selected = st.multiselect('Candidates to compare', ids,
                              default=[ids[i] for i in dict.fromkeys([first] + ([facts['alternative']] if facts['alternative'] is not None else []))],
                              max_selections=5, key='risk_compare')
    if not selected:
        st.info('Select at least one candidate to view their simulated scores.')
    else:
        histograms = score_histograms(sim, [ids.index(n) for n in selected])
        edges = histograms['edges']
        titles = []
        for name in selected:
            row = summary.iloc[ids.index(name)]
            titles.append(f"{name}{' · Baseline optimal' if name in leader_ids else ''}"
                          f"   |   Baseline {row['Baseline score']:.4f} · Simulated mean {row['Mean simulated score']:.4f}")
        fig = make_subplots(rows=len(selected), cols=1, shared_xaxes=True, shared_yaxes=True,
                            vertical_spacing=.13 if len(selected)>1 else 0, subplot_titles=titles)
        for panel, name in enumerate(selected, 1):
            row = summary.iloc[ids.index(name)]
            fig.add_trace(go.Bar(x=(edges[:-1]+edges[1:])/2, y=histograms['frequencies'][panel-1],
                width=np.diff(edges)*.94, marker_color=colors[name], showlegend=False,
                customdata=np.column_stack((edges[:-1], edges[1:])),
                hovertemplate=name+'<br>Score: %{customdata[0]:.4f}–%{customdata[1]:.4f}'
                              '<br>%{y:.1%} of simulations<extra></extra>'), row=panel, col=1)
            for field, dash, color in [('Baseline score','dash','#182b49'), ('Mean simulated score','dot',colors[name])]:
                fig.add_vline(x=row[field], line_dash=dash, line_color=color, line_width=2, row=panel, col=1)
            fig.update_yaxes(title_text='Simulations', tickformat='.0%', rangemode='tozero', row=panel, col=1)
        for label, dash, color in [('Baseline score','dash','#182b49'), ('Simulated mean','dot','#64748b')]:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=label,
                                    line=dict(dash=dash, color=color, width=2)), row=1, col=1)
        fig.update_xaxes(tickformat='.3f', range=[edges[0],edges[-1]])
        fig.update_xaxes(title_text='Aggregate utility score → Higher is better', row=len(selected), col=1)
        fig.update_layout(height=220*len(selected)+100, bargap=.05, plot_bgcolor='white',
                          margin=dict(l=65,r=25,t=85,b=55),
                          legend=dict(orientation='h', y=1.12, x=0), font=dict(size=13))
        fig.update_annotations(font_size=13, x=0, xanchor='left')
        st.plotly_chart(fig, use_container_width=True, key='risk_distribution', config={'displayModeBar': False})
        st.caption('Taller bars mean that score range occurred more often; a wider spread means more score variability. Dashed lines mark baseline scores; dotted lines mark simulated means. When they coincide, the values above each panel make this explicit.')
    st.markdown('#### Compare simulated score ranges')
    st.caption('All feasible candidates, ordered by simulated mean. Each colored line spans the middle 90% of simulated scores (5th–95th percentiles).')
    interval = go.Figure()
    ordered = summary.sort_values('Mean simulated score', ascending=False, kind='stable')
    tick_labels = []
    for position, (_, row) in enumerate(ordered.iterrows()):
        name = row['candidate_id']
        tick_labels.append(name + (' ★ Baseline optimal' if name in leader_ids else ''))
        tooltip = (f"{name}<br>Baseline: {row['Baseline score']:.4f}"
                   f"<br>Simulated mean: {row['Mean simulated score']:.4f}"
                   f"<br>5th percentile: {row['5th percentile']:.4f}"
                   f"<br>95th percentile: {row['95th percentile']:.4f}<extra></extra>")
        interval.add_trace(go.Scatter(x=[row['5th percentile'],row['95th percentile']], y=[position,position],
            mode='lines+markers', line=dict(color=colors[name], width=6),
            marker=dict(symbol='line-ns', size=12), showlegend=False, hovertemplate=tooltip))
        # Offset baseline vertically so near-identical baseline and mean remain visible.
        interval.add_trace(go.Scatter(x=[row['Baseline score']], y=[position-.22], mode='markers',
            marker=dict(symbol='diamond-open',size=11,color='#182b49',line=dict(width=2)),
            showlegend=False, hovertemplate=tooltip))
        interval.add_trace(go.Scatter(x=[row['Mean simulated score']], y=[position], mode='markers',
            marker=dict(symbol='circle', size=12, color=colors[name],line=dict(color='white',width=2)),
            showlegend=False, hovertemplate=tooltip))
        interval.add_annotation(x=1.01, xref='paper', y=position, text=f"{row['Mean simulated score']:.4f}",
                                showarrow=False, xanchor='left', font=dict(size=13))
    for label, symbol in [('Baseline score (above line)','diamond-open'), ('Simulated mean','circle')]:
        interval.add_trace(go.Scatter(x=[None],y=[None],mode='markers',name=label,
            marker=dict(symbol=symbol,size=11,color='#182b49')))
    interval.add_annotation(x=1.01,xref='paper',y=1.08,yref='paper',text='Mean',showarrow=False,xanchor='left')
    interval.update_layout(xaxis=dict(title='Aggregate utility score → Higher is better',tickformat='.3f',showgrid=True,gridcolor='#edf0f4'),
        yaxis=dict(tickmode='array',tickvals=list(range(len(ids))),ticktext=tick_labels,
                   range=[len(ids)-.5,-.65],showgrid=False,zeroline=False),
        legend=dict(orientation='h',y=1.2,x=0), plot_bgcolor='white',
        height=max(340,65*len(ids)+160),margin=dict(l=155,r=80,t=85,b=50),font=dict(size=13))
    st.plotly_chart(interval, use_container_width=True, key='risk_intervals', config={'displayModeBar': False})
    st.caption('Filled circles show simulated means. ◇ Open diamonds just above each line show baseline scores. Overlapping ranges indicate similar possible outcomes. These are simulated outcome ranges, not statistical confidence intervals; outcomes outside them are possible.')
    st.divider()
    st.subheader('First-place frequency')
    ordered = summary.sort_values('First-place frequency', ascending=False, kind='stable')
    wins = go.Figure(go.Bar(x=ordered['First-place frequency'], y=ordered.candidate_id, orientation='h',
        marker=dict(color=[colors[n] for n in ordered.candidate_id],
                    line=dict(color='#172b4d', width=[3 if n in leader_ids else 0 for n in ordered.candidate_id])),
        text=[f'{v:.1%}' for v in ordered['First-place frequency']], textposition='outside', cliponaxis=False,
        hovertemplate='%{y}<br>First-place credit: %{x:.2%}<extra></extra>'))
    wins.update_layout(xaxis=dict(title='Share of first-place credit', tickformat='.0%', range=[0,1.12]),
                       yaxis=dict(title='Candidate', autorange='reversed'), height=max(300, 35*len(ids)+100))
    st.plotly_chart(wins, use_container_width=True, key='risk_wins')
    st.write(simulation_interpretation(facts).split(' and ')[0] + '.')
    st.caption(f'Outlined bars identify baseline optimal candidates. Ties within {TOL:g} share one unit of first-place credit equally. This is not the probability of actual employee success.')
    st.divider()
    with st.expander('Mathematical methodology'):
        st.markdown('Assessment errors are independent across candidates, criteria and draws. Weights and utility functions stay fixed. Baseline eligibility is not reevaluated during simulations. Experience and salary are unchanged.')
        st.latex(r'\sigma_j=q_j(H_j-L_j),\quad X_{ij}^{(s)}\sim N(x_{ij},\sigma_j^2),\quad \tilde X_{ij}^{(s)}=\mathrm{clip}(X_{ij}^{(s)},L_j,H_j)')
        st.write('Assessment measurement bounds are L = 0 and H = 100, regardless of candidate values or utility anchors. Clipping places out-of-range draws at the nearest bound; it can shift means and create mass at the bounds. The normal distribution is not truncated and resampled.')
        st.latex(r'U_i^{(s)}=\sum_{j=1}^{6}w_j u_j(\tilde X_{ij}^{(s)})')
        st.write('Saved piecewise-linear utilities interpolate between knots and use the nearest endpoint utility outside their reference range. Each trial ranks these weighted sums. The saved seed reproduces the same draws for the same inputs.')
        st.latex(r'\bar U_i=\frac1S\sum_s U_i^{(s)},\quad SD_i=\sqrt{\frac1S\sum_s(U_i^{(s)}-\bar U_i)^2}')
        st.write('The standard deviation uses ddof = 0. Percentiles use linearly interpolated empirical quantiles at 0.05 and 0.95.')
        st.latex(r'M_s=\{i:\max_k U_k^{(s)}-U_i^{(s)}\leq\epsilon\},\quad f_i=\frac1S\sum_s\frac{\mathbf1(i\in M_s)}{|M_s|}')
        st.caption(f'ε = {TOL:g}. Finite simulation frequencies depend on the count and seed; they describe the stated model, not employee performance.')
        st.dataframe(sim['summary'], hide_index=True, width='stretch')


def render_conclusion(sim, facts, colors):
    first, second = facts['first'], facts['second']
    st.subheader('Final decision')
    st.markdown(f"### Baseline optimal: {candidate_names(facts['leaders'])}")
    st.write(f"Aggregate utility: **{result['scores'][first]:.6f}**" +
             (f" · Closest baseline competitor: **{ids[second]}** · Utility difference: **{facts['gap']:.6f}**" if second is not None else ' · No feasible competitor.'))
    if len(facts['leaders']) > 1:
        st.warning('The baseline has tied optimal candidates within numerical tolerance. There is no unique recommendation; the comparison below uses the highest numerical score as a reference only.')
    st.caption('The baseline recommendation uses saved assessments and preferences. Simulated rankings below describe uncertainty scenarios separately.')
    st.divider()
    st.subheader('Decision validity')
    cr = result_ahp['cr']
    st.write(f"**{len(st.session_state.data)}** evaluated · **{len(ids)}** satisfy mandatory constraints · **{len(st.session_state.data)-len(ids)}** excluded. "
             f"AHP Consistency Ratio: **{cr:.2%}** (threshold ≤ 10%).")
    if cr <= .1:
        st.write('The importance judgments satisfy the consistency threshold. This checks internal coherence, not the accuracy of candidate assessments.')
    else:
        st.warning('The importance judgments fail the consistency threshold. This recommendation is conditional on inconsistent preferences; review the AHP comparisons before relying on it.')
    st.divider()
    st.subheader('Why this candidate?')
    advantage_text = 'There is no feasible competitor to establish a comparative advantage.'
    if second is not None:
        delta = facts['delta']
        fig = go.Figure(go.Bar(x=delta, y=LABELS, orientation='h',
            marker_color=[colors[ids[first]] if d >= 0 else colors[ids[second]] for d in delta],
            text=[f'{d:+.4f}' for d in delta], textposition='outside', cliponaxis=False,
            hovertemplate='%{y}<br>Weighted contribution difference: %{x:+.6f}<extra></extra>'))
        fig.add_vline(x=0, line_color='#172b4d')
        fig.update_layout(xaxis_title=f'Weighted contribution difference · {ids[first]} minus {ids[second]}',
                           yaxis_autorange='reversed', height=340, margin=dict(r=70))
        st.plotly_chart(fig, use_container_width=True, key='conclusion_advantages')
        positive = sorted([j for j in range(len(KEYS)) if delta[j] > TOL], key=lambda j: -delta[j])
        negative = sorted([j for j in range(len(KEYS)) if delta[j] < -TOL], key=lambda j: delta[j])
        advantage_text = (f"{ids[first]}'s largest weighted advantages over {ids[second]} are " +
                          ', '.join(f'{LABELS[j]} ({delta[j]:+.4f})' for j in positive[:2]) + '.' if positive else
                          f'{ids[first]} has no positive criterion contribution difference beyond tolerance.')
        if negative:
            advantage_text += ' The main trade-offs favor the competitor on ' + ', '.join(f'{LABELS[j]} ({delta[j]:+.4f})' for j in negative[:2]) + '.'
        st.caption('Positive values favor the baseline reference candidate; negative values favor its competitor. Each difference is weight × (utility A − utility B); their sum equals the score gap.')
    st.write(advantage_text)
    st.divider()
    st.subheader('Robustness to preference changes')
    preference_text = preference_interpretation(facts)
    st.write(preference_text)
    st.divider()
    st.subheader('Robustness under Monte Carlo simulation')
    risk_assumptions(sim)
    for i in facts['leaders']:
        row = sim['summary'].iloc[i]
        st.write(f"**{ids[i]}** · first-place frequency **{row['First-place frequency']:.1%}** · mean **{row['Mean simulated score']:.6f}** · 5th–95th percentiles **{row['5th percentile']:.6f}–{row['95th percentile']:.6f}**.")
    st.caption('Percentile intervals show simulated outcome variability, not confidence intervals. Tied first places receive fractional credit.')
    st.write(simulation_interpretation(facts))
    alternative_text = 'There are no other feasible candidates to compare.'
    alternative = facts['alternative']
    if alternative is not None:
        pair = facts['pairwise']
        alternative_text = (f"The strongest alternative to {ids[first]} by first-place frequency (then mean score) is **{ids[alternative]}**. "
                            f"In shared draws, {ids[first]} outscores it in **{pair['a_higher']:.1%}**, it outscores {ids[first]} in **{pair['b_higher']:.1%}**, and **{pair['tie']:.1%}** are ties.")
    st.write(alternative_text)
    st.divider()
    st.subheader('Final assessment')
    st.write((f"{ids[first]} is preferred under the saved baseline model. " if len(facts['leaders']) == 1 else
              f"{candidate_names(facts['leaders'])} share the baseline optimum; these results do not support a unique selection. ") + advantage_text)
    nearest = facts['nearest']
    if nearest is not None:
        st.write(f"Reconsider the preference ranking if {LABELS[nearest['k']]} reaches the {nearest['nearest']['t']:.2%} switching boundary described above.")
    else:
        st.write('No tested one-criterion preference sweep changes the optimal set.')
    if alternative is not None:
        row = sim['summary'].iloc[first]
        st.write(f"The baseline reference receives {row['First-place frequency']:.1%} of simulated first-place credit. "
                 f"Keep {ids[alternative]} under consideration: it outscores {ids[first]} in {facts['pairwise']['b_higher']:.1%} of shared draws.")
        other_mean = [i for i in facts['mean_leaders'] if i not in (first, alternative)]
        if other_mean:
            st.write(f"Also consider {candidate_names(other_mean)}, which shares or achieves the highest simulated mean score.")
    else:
        st.write('First-place frequency is 100% by construction with a single feasible candidate; it provides no evidence of comparative stability.')
    if cr > .1:
        st.write('Resolve the inconsistent importance judgments before treating this as a final recommendation.')
    st.caption('These conclusions are conditional on the saved data, constraints and preferences. Monte Carlo outcomes describe stability under modeled assessment errors, not the probability of actual employee success.')


if section in SECTIONS[5:]:
    if section == SECTIONS[5]:
        risk_configuration()
    simulation = current_simulation()
    facts = decision_summary(result, simulation, w)
    colors = {name: px.colors.qualitative.Alphabet[i % 26] for i, name in enumerate(ids)}
    if section == SECTIONS[5]:
        render_risk(simulation, facts, colors)
    else:
        render_conclusion(simulation, facts, colors)
