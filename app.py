"""Streamlit educational DSS. All user data remains in per-session memory."""
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import declare_component
from analysis import (CRITERIA, KEYS, SCALE, RI, TOL, ahp, default_curves,
                      maut, monte_carlo, normalized_curve, read_csv, screen,
                      sensitivity, utility, utility_equation, utility_points, validate_data)

ROOT = Path(__file__).resolve().parent
live_utility_editor = declare_component('live_utility_editor', path=str(ROOT/'utility_editor'))
SECTIONS = ['1 · Decision & screening', '2 · Utility functions', '3 · AHP weights',
            '4 · MAUT & ranking', '5 · Sensitivity', '6 · Risk & conclusion']
st.set_page_config(page_title='Candidate Selection · Decision Lab', page_icon='⚖', layout='wide')


def init():
    if 'data' not in st.session_state:
        demo = read_csv((ROOT / 'data/demo_candidates.csv').read_bytes())
        st.session_state.update(data=demo, source=demo.copy(), source_label='Synthetic demo',
            curves=default_curves(), methods={k: 'CE' if k == KEYS[0] else 'Linear' for k in KEYS},
            matrix=np.ones((6,6)), constraints={KEYS[0]:('min',60.), KEYS[4]:('min',2.), KEYS[5]:('max',170000.)},
            reviewed_anchors=None, sensitivity_key=KEYS[0], risk_config=(5,2000,42))
        st.session_state.reviewed_anchors = anchors_signature()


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
# Apply the fixed endpoint requirement to curves already present in a live session.
for feature in CRITERIA:
    points = st.session_state.curves[feature.key].copy()
    points[0,1], points[-1,1] = (0., 1.) if feature.benefit else (1., 0.)
    st.session_state.curves[feature.key] = points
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
    st.subheader('Sensitivity to criterion weights')
    st.write('How much would a criterion’s importance need to change before a different candidate becomes best? This analysis varies one weight and adjusts all remaining weights proportionally, keeping their total at 100%.')
    st.caption('This is a proportional weight sweep. Transferring weight between just two criteria, as in the lecture example, is a different scenario and can give different switching points. Candidate attribute values are held fixed here.')
    key = st.selectbox('Vary this criterion’s weight',KEYS,index=KEYS.index(st.session_state.sensitivity_key))
    st.session_state.sensitivity_key = key
    k = KEYS.index(key)
    st.latex(r"w'_k=t,\quad w'_j=w_j\frac{1-t}{1-w_k}\ (j\ne k),\quad 0\leq t\leq1")
    st.caption('Candidate values, baseline feasibility and saved utility curves remain fixed. All other weights preserve their relative proportions.')
    try:
        s = sensitivity(result['utilities'],w,k)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    t = np.linspace(0,1,201)
    fig = go.Figure()
    for i,identifier in enumerate(ids):
        fig.add_trace(go.Scatter(x=t,y=s['intercept'][i]+s['slope'][i]*t,mode='lines',name=identifier))
    fig.add_vline(x=w[k],line_dash='dash',annotation_text=f'Baseline {w[k]:.4f}')
    fig.update_layout(xaxis_title=f'Weight t: {key}',yaxis_title='Aggregate preference score')
    st.plotly_chart(fig,use_container_width=True)
    st.write('Exact score lines: Uᵢ(t) = interceptᵢ + slopeᵢ × t')
    table({'candidate_id':ids,'Intercept':s['intercept'],'Slope':s['slope']},columns=['candidate_id','Intercept','Slope'])
    st.latex(r't_{ij}=(a_j-a_i)/(b_i-b_j)')
    show_sensitivity(s,ids)
    st.subheader('Optimal candidates between crossings')
    table([{'From':seg['left'],'To':seg['right'],'Leaders':', '.join(ids[i] for i in seg['leaders'])} for seg in s['segments']],columns=['From','To','Leaders'])
    st.caption('Intervals describe their interiors; at shared boundaries both adjacent leaders tie. Identical lines remain tied throughout; parallel distinct lines do not intersect.')
    st.write('Endpoint leaders: ' + '; '.join(f"t={t:g}: {', '.join(ids[i] for i in who)}" for t,who in s['endpoints'].items()))
    with st.expander('All analytical intersections, including crossings below the best score'):
        rows = [{'t':x['t'],'Pair':f"{ids[x['i']]} / {ids[x['j']]}",
                 'On best-score envelope':x['on_envelope']} for x in s['crossings']]
        table(rows,columns=['t','Pair','On best-score envelope'])
        st.caption('An envelope intersection is a best-score tie; actual changes in the optimal set are shown by adjacent intervals above. Crossings below the envelope do not change the leader.')

if section == SECTIONS[5]:
    st.markdown('Assessment uncertainty only: technical, communication, aptitude and interview scores vary independently across candidates and criteria. Experience and annual salary are fixed. Baseline feasibility, weights and utility curves are fixed; eligibility is **not reevaluated** in each draw.')
    cols = st.columns(3)
    saved_q, saved_count, saved_seed = st.session_state.risk_config
    q = cols[0].slider('Uncertainty (% of measurement range)',0,20,saved_q)/100
    count = int(cols[1].number_input('Simulation draws',min_value=100,max_value=10000,value=saved_count,step=100))
    seed = int(cols[2].number_input('Random seed',min_value=0,max_value=2147483647,value=saved_seed,step=1))
    st.session_state.risk_config = (round(q*100),count,seed)
    st.latex(r'\sigma_j=q(H_j-L_j),\quad X_{ij}\sim N(x_{ij},\sigma_j^2),\quad \tilde X_{ij}=\mathrm{clip}(X_{ij},L_j,H_j)')
    st.markdown('Here, **L is the lowest allowed raw score (0)** and **H is the highest (100)**, so **H − L = 100 points**. These are the fixed measurement bounds, not the lowest and highest scores among the candidates or the edited utility anchors.')
    st.latex(rf'\sigma = {q:g}\times(100-0) = {100*q:g}\;\text{{points}}')
    st.caption('The uncertainty slider sets the standard deviation as a percentage of the full score range. It is a modeling assumption, not an estimate from observed data or a hard ± limit. Each draw is converted through the saved utility curves and combined using the AHP weights.')
    st.caption('Normal draws outside 0–100 are clipped to the nearest bound. This can shift the simulated mean and creates repeated values at the bounds. The reported standard deviation describes the simulated draws (ddof=0, equivalent to Excel STDEV.P); Excel STDEV uses the sample convention (ddof=1).')
    simulation = monte_carlo(feasible,st.session_state.curves,w,q,count,seed)
    st.subheader('Simulation results')
    st.dataframe(simulation['summary'],hide_index=True,width='stretch')
    st.caption(f'First-place frequency splits one unit of credit equally among scores within {TOL:g} of the draw maximum. Frequencies sum to 1.')
    with st.expander('Illustrative first draw: values → utilities → weighted contributions → scores'):
        st.write('Sampled raw values')
        table(simulation['draw_values'],ids=ids)
        st.write('Utilities from the saved piecewise-linear functions')
        table(simulation['draw_utilities'],ids=ids)
        st.write('Multiply each column by its saved AHP weight')
        table([w],ids=['w'])
        table(simulation['draw_contributions'],ids=ids)
        table({'candidate_id':ids,'Draw score':simulation['draw_scores']},columns=['candidate_id','Draw score'])
        st.write(f"Example {ids[0]}: " + ' + '.join(f'{v:.6f}' for v in simulation['draw_contributions'][0]) + f" = {simulation['draw_scores'][0]:.6f} (full precision internally).")
    st.subheader('How much can each candidate’s score vary?')
    st.write('Each colored line shows one candidate’s final utility scores across the simulations. Scores farther to the right are better. The height shows the percentage of simulations in each small score range.')
    # Bin summaries keep plotting small even with 10,000 draws and 30 candidates.
    fig = go.Figure()
    edges = np.linspace(0,1,51)
    for i,identifier in enumerate(ids):
        counts,_ = np.histogram(simulation['scores'][:,i],bins=edges)
        ranges = [f'{low:.2f} ≤ score {"≤" if j == len(counts)-1 else "<"} {high:.2f}'
                  for j,(low,high) in enumerate(zip(edges[:-1],edges[1:]))]
        fig.add_trace(go.Scatter(x=(edges[:-1]+edges[1:])/2,y=counts/count,mode='lines',name=identifier,
            customdata=list(zip(ranges,counts.tolist())),
            hovertemplate='%{customdata[0]}<br>%{y:.1%} of simulations<br>%{customdata[1]:,.0f} simulations<extra>%{fullData.name}</extra>'))
    fig.update_layout(xaxis_title='Final utility score (higher is better)',
                      yaxis_title='Simulations in each score range', yaxis_tickformat='.0%',
                      legend_title_text='Candidate')
    st.plotly_chart(fig,use_container_width=True)
    st.info('How to read this chart: a height of 20% around a score of 0.43 means about 20 out of every 100 simulations produced a score between 0.42 and 0.44. A taller peak means scores are more concentrated there; a wider spread means more uncertainty about the score.')
    st.caption('This is a histogram shown with connected lines. Each score range is 0.02 wide. Overlapping lines show overlapping possible scores; use the chart below to see how often each candidate finishes first.')
    st.subheader('How often does each candidate finish first?')
    st.write('In each simulation, we compare the candidates’ final scores. A higher bar means the candidate finishes first more often under the selected uncertainty assumptions. Tied candidates share first-place credit equally.')
    wins_fig = px.bar(simulation['summary'],x='candidate_id',y='First-place frequency',
                      labels={'candidate_id':'Candidate','First-place frequency':'Share of first-place credit'},
                      text=simulation['summary']['First-place frequency'].map(lambda value: f'{value:.1%}'))
    wins_fig.update_traces(hovertemplate='%{x}<br>First-place credit: %{y:.1%}<extra></extra>')
    wins_fig.update_layout(yaxis_tickformat='.0%')
    st.plotly_chart(wins_fig,use_container_width=True)
    st.subheader('Conclusion under the saved assumptions')
    st.write('Baseline leader(s): ' + ', '.join(leader_ids))
    for i in np.flatnonzero(result['ranks']==1):
        st.write(f"{ids[i]}: baseline {result['scores'][i]:.6f}; simulated first-place credit {simulation['summary'].iloc[i]['First-place frequency']:.1%}.")
    if len(ids)>1:
        order = np.argsort(-result['scores'],kind='stable')
        delta = result['contributions'][order[0]]-result['contributions'][order[1]]
        st.write(f'Trade-offs against {ids[order[1]]}:')
        table({'Criterion':KEYS,'Contribution advantage of '+ids[order[0]]:delta},columns=['Criterion','Contribution advantage of '+ids[order[0]]])
    k = KEYS.index(st.session_state.sensitivity_key)
    st.write('Weight sensitivity for ' + KEYS[k])
    show_sensitivity(sensitivity(result['utilities'],w,k),ids)
    st.info('Simulation measures robustness to the stated assumptions, not the probability of future employee success. Results are aggregate preference scores; the simulated mean is not labeled expected utility because the required risk-utility and independence assumptions have not been established.')
