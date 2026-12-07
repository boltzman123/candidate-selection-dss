"""Section 5 presentation; analytical calculations live in analysis.py."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from analysis import KEYS, TOL, sensitivity_overview, sensitivity_scenario

LABELS = ['Technical Test', 'Communication', 'Aptitude', 'Interview', 'Experience', 'Expected Salary']


def render_sensitivity(utilities, weights, ids):
    rows = sensitivity_overview(utilities, weights)
    names = lambda who: ', '.join(ids[i] for i in who)
    colors = {identifier: px.colors.qualitative.Alphabet[i % 26] for i, identifier in enumerate(ids)}
    base_scores = utilities @ weights
    leaders = tuple(np.flatnonzero(base_scores.max()-base_scores <= TOL))
    st.subheader('Decision robustness overview')
    cols = st.columns([1, 1, 1.4, 1])
    cols[0].metric('Current optimal candidate(s)', names(leaders))
    cols[1].metric('Aggregate utility', f'{base_scores.max():.6f}')
    closest = rows[0]
    switching = np.isfinite(closest['distance'])
    cols[2].metric('Most sensitive criterion', LABELS[closest['k']] if switching else 'No switching points')
    cols[3].metric('Smallest change', f"{closest['distance']*100:.2f} pp" if switching else '—')
    st.caption('Candidate attributes, utility functions and baseline eligibility stay fixed. Changes below are hypothetical; saved AHP weights remain unchanged. pp = percentage points.')
    st.subheader('Sensitivity comparison across all six criteria')
    st.caption('Ordered by the smallest change to the optimal set. Select a row marker to explore a criterion. A domain endpoint counts only when the optimal set changes there.')
    overview = go.Figure()
    for row in rows:
        k = row['k']
        if 'error' in row:
            continue
        distance = lambda v: 'No switch' if v is None else f'{v*100:.2f} pp'
        tip = (f'{LABELS[k]}<br>AHP: {weights[k]:.2%}<br>Stable: {row["lower"]:.2%}–{row["upper"]:.2%}'
               f'<br>Decrease to switch: {distance(row["lower_distance"])}<br>Increase to switch: {distance(row["upper_distance"])}')
        overview.add_trace(go.Scatter(x=[row['lower'], row['upper']], y=[LABELS[k]]*2,
            mode='lines+markers', line=dict(width=12, color='#bedddd'), marker=dict(size=8),
            customdata=[k,k], hovertemplate=tip+'<extra></extra>', showlegend=False))
        overview.add_trace(go.Scatter(x=[weights[k]], y=[LABELS[k]], mode='markers+text',
            marker=dict(symbol='diamond', size=12, color='#137C80'), customdata=[k],
            text=[f" {weights[k]:.2%} · ↓ {distance(row['lower_distance'])} / ↑ {distance(row['upper_distance'])}"],
            textposition='top right', hovertemplate=tip+'<extra></extra>', showlegend=False))
    overview.update_layout(height=410, margin=dict(l=0,r=30,t=25,b=0), clickmode='event+select',
        xaxis=dict(range=[0,1], tickformat='.0%', title='Criterion weight'),
        yaxis=dict(categoryorder='array', categoryarray=[LABELS[r['k']] for r in rows], autorange='reversed'))
    def select_row():
        points = st.session_state.sensitivity_comparison.selection.points
        if points:
            k = int(points[0]['customdata'])
            st.session_state.sensitivity_choice = KEYS[k]
    st.plotly_chart(overview, key='sensitivity_comparison', on_select=select_row,
                    selection_mode='points', use_container_width=True)
    if 'sensitivity_choice' not in st.session_state:
        st.session_state.sensitivity_choice = st.session_state.sensitivity_key
    key = st.selectbox('Explore criterion', [KEYS[r['k']] for r in rows], key='sensitivity_choice',
                       format_func=lambda key: LABELS[KEYS.index(key)])
    st.session_state.sensitivity_key = key
    k = KEYS.index(key)
    row = next(r for r in rows if r['k'] == k)
    if 'error' in row:
        st.warning(row['error'])
        return
    s = row['analysis']
    st.subheader(f'{LABELS[k]} · stability interpretation')
    st.write(f"**{names(leaders)}** remains optimal while this weight is between **{row['lower']:.2%} and {row['upper']:.2%}** (AHP baseline **{weights[k]:.2%}**).")
    event = row['nearest']
    if event is None:
        st.write('No decision-switching point exists across the 0–100% weight domain.')
    else:
        directions = []
        for direction, side in [('Decreasing', 'left'), ('Increasing', 'right')]:
            if (side == 'left' and event['t'] <= weights[k]+1e-14 or side == 'right' and event['t'] >= weights[k]-1e-14) and event[side] is not None:
                directions.append(f"{direction} beyond {event['t']:.2%} makes {names(event[side])} optimal.")
        st.write(f"Nearest switching point: **{event['t']:.2%}** ({row['distance']*100:.2f} pp). " + ' '.join(directions))
        st.caption(f"At the boundary: {names(event['at'])}." + (' This is an endpoint-only change; there is no weight beyond the domain.' if event['t'] in (0.,1.) else ''))
    if len(leaders) > 1:
        st.caption('The stable range retains all baseline co-leaders. A zero-distance switch means a tie can break immediately; individual optimality ranges appear in the derivation.')
    signature = (key, tuple(weights), tuple(ids), utilities.tobytes())
    if st.session_state.get('sensitivity_signature') != signature:
        st.session_state.sensitivity_slider = float(weights[k]*100)
        st.session_state.sensitivity_signature = signature
    chart = st.empty()
    t = st.slider(f'{LABELS[k]} weight (%)', 0., 100., key='sensitivity_slider', step=.01, format='%.2f%%')/100
    def reset():
        st.session_state.sensitivity_slider = float(weights[k]*100)
    st.button('Reset to AHP weights', on_click=reset)
    scenario = sensitivity_scenario(utilities, weights, k, t)
    fig = go.Figure()
    optimal = set(i for seg in s['segments'] for i in seg['leaders']) | set(s['endpoints'][0.]) | set(s['endpoints'][1.])
    x = sorted(set([0.,1.,t, float(weights[k])] + [e['t'] for e in row['events']]))
    for i, identifier in enumerate(ids):
        fig.add_trace(go.Scatter(x=x, y=s['intercept'][i]+s['slope'][i]*np.array(x), name=identifier,
            mode='lines', line=dict(color=colors[identifier], width=2.5 if i in optimal else 1),
            opacity=1 if i in optimal else .25,
            hovertemplate='Weight: %{x:.4%}<br>Utility: %{y:.6f}<extra>%{fullData.name}</extra>'))
    fig.add_trace(go.Scatter(x=x, y=np.max(s['intercept'][:,None]+s['slope'][:,None]*np.array(x),axis=0),
        mode='lines', line=dict(color='#202b38', width=4, dash='dot'), name='Maximum utility',
        hovertemplate='Weight: %{x:.4%}<br>Maximum: %{y:.6f}<extra></extra>'))
    for e in row['events']:
        fig.add_trace(go.Scatter(x=[e['t']], y=[max(s['intercept']+s['slope']*e['t'])],
            mode='markers+text', text=[f"{e['t']:.2%}"], textposition='top center',
            marker=dict(color='#202b38',size=8), showlegend=False,
            hovertemplate=f"Switch: {e['t']:.6%}<br>{names(e['at'])}<extra></extra>"))
    def references(figure):
        figure.add_vline(x=weights[k], line_dash='dash', line_color='#52616b', annotation_text='AHP', annotation_position='top left')
        figure.add_vline(x=t, line_color='#d14900', annotation_text='Exploring', annotation_position='top right')
        figure.update_xaxes(range=[0,1],tickformat='.0%',title='Criterion weight')
    references(fig)
    fig.update_layout(height=500, yaxis_title='Aggregate utility', margin=dict(l=0,r=20,t=45,b=90), legend=dict(orientation='h', y=-.24, yanchor='top'))
    chart.plotly_chart(fig,use_container_width=True,key='sensitivity_lines')
    st.caption('Bold colored lines can be optimal; muted lines never lead. The dotted line traces maximum utility. Only decision-switching boundaries are marked.')
    intervals = go.Figure()
    for seg in s['segments']:
        # Tied leaders share the segment vertically, preserving each candidate’s color.
        for lane, i in enumerate(seg['leaders']):
            intervals.add_trace(go.Bar(x=[seg['right']-seg['left']], base=[seg['left']],
                y=[(lane+.5)/len(seg['leaders'])], width=.8/len(seg['leaders']), orientation='h',
                marker_color=colors[ids[i]], text=[ids[i]], textposition='inside', insidetextanchor='middle', showlegend=False,
                hovertemplate=f"{seg['left']:.6%}–{seg['right']:.6%}<br>Optimal: {names(seg['leaders'])}<extra></extra>"))
    for e in row['events']:
        intervals.add_vline(x=e['t'],line_width=1,line_color='#202b38')
        intervals.add_trace(go.Scatter(x=[e['t']],y=[1.12],mode='markers+text',text=[f"{e['t']:.2%}"],
            textposition='top center',marker=dict(symbol='diamond',color='#202b38'),showlegend=False,
            hovertemplate=f"Boundary: {e['t']:.6%}<br>Optimal at boundary: {names(e['at'])}<extra></extra>"))
    references(intervals)
    intervals.update_layout(height=205,barmode='overlay', margin=dict(l=0,r=20,t=35,b=0),yaxis=dict(visible=False,range=[0,1.5]))
    st.plotly_chart(intervals,use_container_width=True,key='sensitivity_intervals')
    st.caption('Optimal candidates across the full domain. Stacked colors indicate tied lines; diamonds show exact boundary ties. Hover to inspect narrow intervals.')
    st.subheader('Hypothetical decision')
    st.write(f"**Optimal: {names(scenario['leaders'])}** · Utility **{max(scenario['scores']):.6f}** · {LABELS[k]} weight **{t:.2%}**")
    left, right = st.columns(2)
    order = np.argsort(-scenario['scores'],kind='stable')
    ranking = go.Figure(go.Bar(x=scenario['scores'][order],y=[ids[i] for i in order],orientation='h',
        marker_color=[colors[ids[i]] for i in order],
        text=[f"#{scenario['ranks'][i]} · {scenario['scores'][i]:.6f}" for i in order],textposition='auto',
        hovertemplate='%{y}<br>%{text}<extra></extra>'))
    ranking.update_layout(height=max(280,len(ids)*28),title='Candidate ranking',margin=dict(l=0,r=10,t=40,b=0),
                          xaxis=dict(range=[0,1],title='Aggregate utility'),yaxis=dict(autorange='reversed'))
    left.plotly_chart(ranking,use_container_width=True,key='sensitivity_ranking')
    weight_chart = go.Figure()
    for label, values, color in [('Original AHP',weights,'#b8c2cc'),('Hypothetical',scenario['weights'],'#137C80')]:
        weight_chart.add_trace(go.Bar(x=values,y=LABELS,orientation='h',name=label,marker_color=color,
            text=[f'{v:.2%}' for v in values],hovertemplate='%{y}: %{x:.4%}<extra>%{fullData.name}</extra>'))
    weight_chart.update_layout(height=350,barmode='group',title='Criterion weights',margin=dict(l=0,r=10,t=40,b=0),
        xaxis=dict(range=[0,1],tickformat='.0%'),yaxis=dict(autorange='reversed'),legend=dict(orientation='h'))
    right.plotly_chart(weight_chart,use_container_width=True,key='sensitivity_weights')
    right.caption(f"Adjusted total: {sum(scenario['weights']):.2%}. Other criteria retain their relative proportions.")
    with st.expander('Mathematical derivation and calculations'):
        st.write('Proportional redistribution varies one weight and rescales all others. The lecture’s two-criterion transfer changes only two weights, so it can yield different switching points.')
        st.latex(r"w'_k=t,\quad w'_j=w_j\frac{1-t}{1-w_k}\;(j\ne k),\quad 0\leq t\leq1")
        st.latex(r'U_i(t)=t u_{ik}+\frac{1-t}{1-w_k}\sum_{j\ne k}w_j u_{ij}=a_i+b_i t')
        st.latex(r'a_i=\frac{\sum_{j\ne k}w_j u_{ij}}{1-w_k},\qquad b_i=u_{ik}-a_i')
        st.dataframe(pd.DataFrame({'Candidate':ids,'Intercept':s['intercept'],'Slope':s['slope']}),hide_index=True)
        st.latex(r't_{ij}=(a_j-a_i)/(b_i-b_j),\qquad b_i\ne b_j')
        st.write('Baseline candidate optimality intervals (closed, including ties):')
        for i, interval in s['optimal'].items():
            st.write(f'{ids[i]}: {interval[0]:.6%}–{interval[1]:.6%}' if interval else f'{ids[i]}: numerical co-leader only.')
        st.dataframe(pd.DataFrame([{'From':seg['left'],'To':seg['right'],'Optimal candidates':names(seg['leaders'])} for seg in s['segments']]),hide_index=True)
        st.caption('Intervals describe interiors. Coincident lines tie throughout; parallel distinct lines never intersect. Endpoint leaders: ' + '; '.join(f'{v:.0%}: {names(who)}' for v,who in s['endpoints'].items()))
        st.write('Full analytical intersection table')
        st.dataframe(pd.DataFrame([{'Weight':e['t'],'Pair':f"{ids[e['i']]} / {ids[e['j']]}",'On upper envelope':e['on_envelope']} for e in s['crossings']], columns=['Weight','Pair','On upper envelope']),hide_index=True)
        st.caption(f'Below-envelope intersections do not change the decision. Scores use full precision; ties use absolute tolerance {TOL:g}. Displayed percentages are rounded. A baseline weight of 100% has no remaining proportions to rescale, so that sweep is undefined.')
