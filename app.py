"""CounterMeasureAI | Decision Intelligence Studio — premium, interactive Streamlit UI.

Drop-in replacement for app.py from the existing CounterMeasureAI project.
Uses the *existing* experiment.py, llm_engine.py, data and MCDA methods unchanged.
Run: python -m streamlit run app.py
"""
from __future__ import annotations

import json
import os
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from experiment import (
    catalog,
    comparison_to_table4,
    criteria,
    diversity,
    evaluate_matrix,
    load_v1,
    matrix_from_v2,
    perturbed_weights,
    read_json,
    sensitivity,
    v2_status,
)
from llm_engine import evaluate_one, evaluate_groq
from groq_results import groq_status, groq_matrix

ROOT = Path(__file__).resolve().parent
ACCENT = '#6155E8'
INK = '#17233C'
TEAL = '#10B8A0'
MUTED = '#77849B'
BORDER = '#E5EAF3'
CRIT_IDS = [f'C{i}' for i in range(1, 6)]
# Live Ollama inference is opt-in. Disabled by default on public cloud deployments.
ALLOW_LOCAL_OLLAMA = os.getenv('COUNTERMEASURE_ENABLE_OLLAMA', '0').strip() == '1'


def get_groq_key() -> str:
    """Read Groq secret without requiring a local secrets.toml file."""
    key = os.environ.get('GROQ_API_KEY', '').strip()
    if key:
        return key
    try:
        return str(st.secrets.get('GROQ_API_KEY', '')).strip()
    except Exception:
        return ''


st.set_page_config(
    page_title='CounterMeasureAI · Decision Intelligence Studio',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded',
)
css = ROOT / 'assets' / 'studio.css'
if css.exists():
    st.markdown('<style>' + css.read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)


def h(value: object) -> str:
    return escape(str(value), quote=True)


def block(title: str, sub: str = '', label: str = '') -> None:
    eyebrow = f'<div class="section-eyebrow">{h(label)}</div>' if label else ''
    description = f'<div class="section-sub">{h(sub)}</div>' if sub else ''
    st.markdown(f'<div class="section-head">{eyebrow}<h2>{h(title)}</h2>{description}</div>', unsafe_allow_html=True)


def surface_note(text: str, tone: str = 'info', title: str = 'Note de recherche') -> None:
    st.markdown(
        f'<div class="surface-note {h(tone)}"><span class="note-symbol">'
        f'{"✦" if tone == "info" else "!"}</span><div><b>{h(title)}</b>'
        f'<p>{h(text)}</p></div></div>',
        unsafe_allow_html=True,
    )


def kpi(value: str, label: str, detail: str, symbol: str, tone: str = 'purple') -> None:
    st.markdown(
        f'<div class="stat-card"><div class="stat-top"><span>{h(label)}</span>'
        f'<span class="stat-symbol {h(tone)}">{h(symbol)}</span></div>'
        f'<div class="stat-value">{h(value)}</div><div class="stat-detail">{h(detail)}</div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig: go.Figure, height: int = 380, *, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=26, t=30, b=18),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, Segoe UI, system-ui, sans-serif', size=12, color='#4F6079'),
        showlegend=legend,
        hoverlabel=dict(bgcolor='#111F3B', bordercolor='#111F3B', font=dict(color='#FFFFFF')),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, font=dict(size=11)),
        transition=dict(duration=250, easing='cubic-in-out'),
    )
    fig.update_xaxes(gridcolor='#EEF1F7', zeroline=False, linecolor='#E9EDF4', automargin=True)
    fig.update_yaxes(gridcolor='#EEF1F7', zeroline=False, linecolor='#E9EDF4', automargin=True)
    return fig


def display_plot(fig: go.Figure) -> None:
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False, 'responsive': True})


def ranking_figure(data: pd.DataFrame, limit: int = 10) -> go.Figure:
    df = data.head(limit).iloc[::-1]
    vmax = float(data['Global_Score'].max())
    colors = [ACCENT if np.isclose(x, vmax) else '#CAD4F0' for x in df['Global_Score']]
    fig = go.Figure(go.Bar(
        y=df.index.tolist(), x=df['Global_Score'].tolist(), orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f'{v:.5f}' for v in df['Global_Score']], textposition='outside',
        customdata=df['name'].to_numpy().reshape(-1, 1),
        hovertemplate='<b>%{y}</b><br>%{customdata[0]}<br>Score : %{x:.6f}<extra></extra>',
    ))
    fig.update_layout(bargap=.36, xaxis_title='Score MCDA pondéré', yaxis_title=None)
    fig.update_xaxes(range=[0, vmax * 1.27], tickformat='.3f')
    return chart_layout(fig, 405)


def weight_figure(weight_series: pd.Series, crit: pd.DataFrame) -> go.Figure:
    """Compact, readable AHP-weight chart for the narrow Streamlit right column."""
    w = weight_series.reindex(CRIT_IDS).iloc[::-1]
    short_names = {
        'C1': 'C1 · Confiance',
        'C2': 'C2 · Éducation',
        'C3': 'C3 · Vérification',
        'C4': 'C4 · Stabilité',
        'C5': 'C5 · Police',
    }
    labels = [short_names[cid] for cid in w.index]
    original_names = [str(crit.loc[cid, 'name']) for cid in w.index]
    fig = go.Figure(go.Bar(
        x=w.to_numpy(dtype=float),
        y=labels,
        orientation='h',
        marker=dict(color=['#CBD5F5', '#B3C1F6', '#9D9CF7', '#7A7AEE', ACCENT]),
        text=[f'{value * 100:.1f} %' for value in w],
        textposition='outside',
        textfont=dict(size=11, color=INK),
        cliponaxis=False,
        customdata=np.array(original_names).reshape(-1, 1),
        hovertemplate='<b>%{customdata[0]}</b><br>Poids AHP : %{x:.1%}<extra></extra>',
    ))
    fig = chart_layout(fig, 285)
    fig.update_layout(
        bargap=.48,
        margin=dict(l=110, r=55, t=14, b=12),
        xaxis_title=None,
        yaxis_title=None,
    )
    fig.update_xaxes(
        range=[0, .37], showgrid=False, showticklabels=False,
        zeroline=False, fixedrange=True,
    )
    fig.update_yaxes(
        showgrid=False, tickfont=dict(size=10), fixedrange=True,
    )
    return fig


def matrix_figure(data: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=data.to_numpy(), x=data.columns.tolist(), y=data.index.tolist(),
        zmin=1, zmax=10,
        colorscale=[[0, '#F0F3FB'], [.3, '#C9D2FA'], [.65, '#9994F3'], [1, '#5545D6']],
        text=data.to_numpy(), texttemplate='%{text}', textfont=dict(size=11),
        xgap=5, ygap=5,
        colorbar=dict(title='Score', thickness=11, len=.76, tickvals=[1, 3, 5, 7, 10]),
        hovertemplate='<b>%{y} · %{x}</b><br>Évaluation : %{z}/10<extra></extra>',
    ))
    fig.update_yaxes(autorange='reversed', type='category', fixedrange=True)
    fig.update_xaxes(side='top', fixedrange=True)
    return chart_layout(fig, 625)


def stress_figure(scores: pd.DataFrame, rank: pd.DataFrame, limit: int = 10) -> go.Figure:
    subset = scores.loc[[c for c in rank.head(limit).index if c in scores.index]].iloc[::-1]
    mid = subset.mean(axis=1)
    fig = go.Figure(go.Scatter(
        x=mid.values, y=subset.index.tolist(), mode='markers',
        marker=dict(color=ACCENT, size=11, line=dict(color='#FFFFFF', width=2)),
        error_x=dict(type='data', symmetric=False, array=(subset.max(axis=1) - mid).values,
                     arrayminus=(mid - subset.min(axis=1)).values,
                     color='#9C99F0', thickness=2, width=6),
        customdata=np.column_stack([subset.min(axis=1), subset.max(axis=1)]),
        hovertemplate='<b>%{y}</b><br>Moyenne : %{x:.6f}<br>Minimum : %{customdata[0]:.6f}'
                      '<br>Maximum : %{customdata[1]:.6f}<extra></extra>',
    ))
    fig.update_layout(xaxis_title='Score pondéré sur les 11 scénarios', yaxis_title=None)
    return chart_layout(fig, 400)


def comparison_figure(comp: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=comp['Published_Mean_Rank'], y=comp['Mean_Rank'],
        mode='markers+text', text=comp.index.tolist(), textposition='top center',
        textfont=dict(size=10, color='#738096'),
        marker=dict(size=13, color=ACCENT, opacity=.85, line=dict(color='white', width=2)),
        hovertemplate='<b>%{text}</b><br>Étude : %{x:.2f}<br>Expérience : %{y:.2f}<extra></extra>',
    ))
    fig.add_shape(type='line', x0=1, y0=1, x1=19, y1=19,
                  line=dict(color='#B6C0D3', width=1.6, dash='dash'))
    fig.update_layout(xaxis_title='Rang moyen publié', yaxis_title='Rang moyen expérimental')
    fig.update_xaxes(range=[0, 20], dtick=3)
    fig.update_yaxes(range=[20, 0], dtick=3)
    return chart_layout(fig, 480)


def delta_figure(base: pd.DataFrame, adjusted: pd.DataFrame, limit: int = 12) -> go.Figure:
    ids = base.head(limit).index.tolist()
    b = base.loc[ids, 'Global_Score']
    a = adjusted.loc[ids, 'Global_Score']
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Poids publiés', y=ids[::-1], x=b.iloc[::-1], orientation='h',
        marker_color='#D2D8E7', opacity=.90,
        hovertemplate='%{y}<br>Référence : %{x:.6f}<extra></extra>',
    ))
    fig.add_trace(go.Bar(
        name='Poids personnalisés', y=ids[::-1], x=a.iloc[::-1], orientation='h',
        marker_color=ACCENT,
        hovertemplate='%{y}<br>Simulation : %{x:.6f}<extra></extra>',
    ))
    fig.update_layout(barmode='group', bargap=.38, xaxis_title='Score global')
    return chart_layout(fig, 450, legend=True)


def sweep_figure(data: pd.DataFrame, selected_cm: str, criterion: str, amplitude: int) -> go.Figure:
    baseline = criteria()['weight']
    changes = np.linspace(-amplitude / 100, amplitude / 100, 21)
    rows = []
    for value in changes:
        adjusted = perturbed_weights(baseline, criterion, float(value))
        computed, _, _ = evaluate_matrix(data, adjusted)
        rows.append((value * 100, float(computed.loc[selected_cm, 'Global_Score']),
                     int(computed.loc[selected_cm, 'Rank'])))
    x = [r[0] for r in rows]
    scores = [r[1] for r in rows]
    ranks = [r[2] for r in rows]
    fig = go.Figure(go.Scatter(
        x=x, y=scores, mode='lines+markers',
        line=dict(color=ACCENT, width=3, shape='spline'),
        marker=dict(color=ACCENT, size=5),
        customdata=np.array(ranks).reshape(-1, 1),
        hovertemplate='Variation : %{x:+.1f}%<br>Score : %{y:.6f}'
                      '<br>Rang : %{customdata[0]}<extra></extra>',
    ))
    fig.add_vline(x=0, line_dash='dash', line_color='#BFC7D5')
    fig.update_layout(xaxis_title=f'Variation relative du poids {criterion} (%)',
                      yaxis_title='Score global de la contre-mesure')
    return chart_layout(fig, 280)


def download_csv(title: str, frame: pd.DataFrame, name: str) -> None:
    st.download_button(title, data=frame.to_csv().encode('utf-8-sig'), file_name=name,
                       mime='text/csv')


# -------- Data and state --------
v1, v1_path = load_v1()
v2_valid, v2_invalid = v2_status()
groq_valid, groq_invalid = groq_status()
if v1 is None and len(v2_valid) != 19 and len(groq_valid) != 19:
    st.error('Aucune matrice de scores complète disponible. Vérifie data/llm_evaluations/.')
    st.stop()

crit = criteria()
cm_catalog = catalog()
versions = (['V1 · Baseline (19/19)'] if v1 is not None else [])
if len(v2_valid) == 19:
    versions.append('V2 · Llama local (19/19)')
if len(groq_valid) == 19:
    versions.append('V3 · Groq GPT-OSS 20B (19/19)')

with st.sidebar:
    st.markdown('''<div class="sidebar-logo">
      <div class="sidebar-emblem">◈</div>
      <div class="sidebar-brand"><strong>CounterMeasure<span>AI</span></strong>
      <small>DECISION INTELLIGENCE</small></div></div>''', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">ESPACE DE TRAVAIL</div>', unsafe_allow_html=True)
    navigation = st.radio('Navigation', [
        '◈  Vue d’ensemble', '◫  Decision Lab', '▥  Matrice MCDA',
        '◇  Robustesse', '◉  Analyse scientifique', '◎  Évaluations LLM',
        '▤  Méthodologie',
    ], label_visibility='collapsed', key='cm_navigation')
    st.markdown('<div class="sidebar-caption">EXPÉRIMENTATION</div>', unsafe_allow_html=True)
    st.selectbox('Scénario', ['SC01 · NHS / COVID-19'], help='SC02 et SC03 : données brutes non publiées.')
    preferred = next((i for i, text in enumerate(versions) if text.startswith('V3')), 0)
    version = st.selectbox('Matrice de scores', versions, index=preferred,
                           help='Choisir une matrice complète : V1 Llama, V2 Llama local ou V3 Groq (sans mélanger les modèles).')
    st.markdown('<div class="sidebar-caption">ÉTAT DU MODÈLE</div>', unsafe_allow_html=True)
    progress = len(groq_valid) / 19
    st.markdown(
        '<div class="sidebar-status"><div class="status-heading"><span class="status-pulse"></span>'
        '<span>Research workspace</span></div>'
        f'<div class="status-figure">{len(groq_valid)} <span>/ 19</span></div>'
        '<div class="status-label">Évaluations Groq sauvegardées</div>'
        f'<div class="status-track"><div class="status-fill" style="width:{progress * 100:.2f}%"></div></div>'
        f'<div class="status-foot">V1 : 19/19 · V2 locale : {len(v2_valid)}/19</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-footer">ACADEMIC RESEARCH PROTOTYPE<br>Noronha et al. (2026) · MCDA × LLM</div>', unsafe_allow_html=True)

using_v2 = version.startswith('V2')
using_groq = version.startswith('V3')
matrix = groq_matrix(groq_valid) if using_groq else (matrix_from_v2(v2_valid) if using_v2 else v1)
matrix.index.name = 'id'
rank, normalized, weighted = evaluate_matrix(matrix)
weight_sets, ranks, score_sets, robust = sensitivity(matrix)
comp, rho = comparison_to_table4(robust)
metrics = diversity(matrix)
scenario = read_json('scenarios.json')['scenarios'][0]
base_weights = crit['weight']

# -------- Main navigation shell --------
st.markdown('''<div class="topline"><span>COUNTERMEASUREAI <span class="chevron">/</span> RESEARCH STUDIO</span>
<span class="topline-right"><span class="live-dot"></span> EXPÉRIMENTATION SC01 <span class="top-divider"></span> V2026.11</span>
</div>''', unsafe_allow_html=True)

if navigation.startswith('◈'):
    st.markdown('''<div class="hero">
      <div class="hero-grid"></div><div class="hero-orb one"></div><div class="hero-orb two"></div>
      <div class="hero-content"><div class="hero-badge"><span class="badge-pin"></span> DECISION INTELLIGENCE PLATFORM</div>
      <h1>Des données aux<br><em>décisions éclairées.</em></h1>
      <p>Évaluez, comparez et hiérarchisez les réponses à la désinformation grâce à un modèle explicable associant LLM et analyse multicritère.</p>
      <div class="hero-bottom"><span>◈ &nbsp; 19 contre-mesures</span><span>◌ &nbsp; 5 critères AHP</span><span>↗ &nbsp; Analyse de robustesse</span></div>
      </div><div class="hero-decoration"><div class="hero-radar"><div class="radar-ring r1"></div><div class="radar-ring r2"></div><div class="radar-ring r3"></div><div class="radar-target">✦</div><span class="radar-node n1"></span><span class="radar-node n2"></span><span class="radar-node n3"></span></div></div>
      </div>''', unsafe_allow_html=True)
    k_cols = st.columns(4, gap='medium')
    with k_cols[0]: kpi('19', 'Contre-mesures', 'Catalogue de l’article', '▦')
    with k_cols[1]: kpi('5', 'Critères AHP', 'Poids publiés', '◇', 'blue')
    with k_cols[2]: kpi(str(metrics['unique_vectors']), 'Vecteurs distincts', 'Sur 19 évaluations', '◎', 'orange')
    with k_cols[3]: kpi(f'{robust["Robustness_Index"].mean():.3f}', 'Indice de robustesse', '11 scénarios de poids', '↗', 'green')
    block('Recommandations prioritaires', 'Les trois alternatives ayant obtenu les scores les plus élevés.', '01 · CLASSEMENT MCDA')
    cards = st.columns(3, gap='medium')
    for i, (cm_id, row) in enumerate(rank.head(3).iterrows()):
        with cards[i]:
            st.markdown(
                '<div class="recommend-card"><div class="recommend-top">'
                f'<span class="recommend-order">0{i+1} / 03</span><span class="recommend-tag">RANG {int(row["Rank"])} · {h(cm_id)}</span>'
                '</div><div class="recommend-icon">✦</div>'
                f'<div class="recommend-title">{h(row["name"])}</div>'
                '<div class="recommend-bottom"><span>SCORE MCDA</span>'
                f'<strong>{float(row["Global_Score"]):.6f}</strong></div></div>',
                unsafe_allow_html=True,
            )
    surface_note("Les contre-mesures sont classees par score MCDA decroissant. Plusieurs mesures peuvent etre ex aequo lorsque leurs scores sont identiques.",
                 title='Lecture correcte du Top 3')
    left, right = st.columns([1.5, 1], gap='large')
    with left:
        block('Vue du classement', 'Top 10 des alternatives · survoler pour voir le détail.')
        display_plot(ranking_figure(rank))
    with right:
        block('Priorités du modèle', 'Importance des cinq critères selon l’article.')
        display_plot(weight_figure(base_weights, crit))
        st.markdown(
            f'<div class="insight-tile"><div class="insight-kicker">SIGNAL À SURVEILLER</div>'
            f'<strong>{metrics["repetition_pct"]:.1f}%</strong><span>des alternatives partagent leur vecteur de scores avec une autre.</span></div>',
            unsafe_allow_html=True,
        )
    with st.expander('Voir le contexte NHS et le classement complet'):
        st.write('**Publication analysée :**', scenario['documented_example']['text'])
        st.caption('La fausseté de cette publication n’est pas établie par notre prototype.')
        st.dataframe(rank.reset_index()[['id', 'Rank', 'name', 'Global_Score']],
                     width='stretch', hide_index=True)
    download_csv('↓ Exporter le classement', rank, 'SC01_classement.csv')

elif navigation.startswith('◫'):
    block('Decision Lab', 'Modifie les priorités des critères et visualise instantanément l’impact sur les recommandations.',
          'SIMULATION · WHAT-IF')
    surface_note('Les modifications ci-dessous sont une simulation exploratoire, distincte des poids publiés et des 11 scénarios de l’article.',
                 title='Mode simulation')
    control, results = st.columns([1, 1.55], gap='large')
    with control:
        st.markdown('<div class="workbench-label">CONFIGURATION DES CRITÈRES</div>', unsafe_allow_html=True)
        if st.button('↺ Réinitialiser les poids', key='reset_weights'):
            for cid in CRIT_IDS:
                st.session_state[f'lab_{cid}'] = float(base_weights[cid] * 100)
        raw_weights = {}
        for cid in CRIT_IDS:
            if f'lab_{cid}' not in st.session_state:
                st.session_state[f'lab_{cid}'] = float(base_weights[cid] * 100)
            st.markdown(f'<div class="slider-label"><b>{cid}</b> {h(crit.loc[cid, "name"])}</div>',
                        unsafe_allow_html=True)
            raw_weights[cid] = st.slider(
                f'Importance {cid}', 0.0, 70.0, step=0.1,
                key=f'lab_{cid}', label_visibility='collapsed',
            )
        raw_total = sum(raw_weights.values())
        if raw_total <= 0:
            st.error('Au moins un critère doit recevoir un poids strictement positif.')
            simulation_weights = base_weights
        else:
            simulation_weights = pd.Series(raw_weights, dtype=float) / raw_total
        st.caption('Les curseurs sont automatiquement renormalisés pour totaliser 100 %.')
        st.dataframe(pd.DataFrame({
            'Publié': base_weights, 'Simulation': simulation_weights,
            'Différence (points)': (simulation_weights - base_weights) * 100,
        }).style.format({'Publié':'{:.1%}', 'Simulation':'{:.1%}', 'Différence (points)':'{:+.2f}'}),
            width='stretch')
    sim_rank, _, _ = evaluate_matrix(matrix, simulation_weights)
    base_order = rank['Rank']
    sim_table = sim_rank[['name', 'Global_Score', 'Rank']].copy()
    sim_table['Rang initial'] = base_order.reindex(sim_table.index)
    sim_table['Δ rang (gain)'] = sim_table['Rang initial'] - sim_table['Rank']
    affected = int((sim_table['Rang initial'] != sim_table['Rank']).sum())
    with results:
        st.markdown('<div class="workbench-label">IMPACT SUR LE CLASSEMENT</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a: kpi(str(affected), 'Rangs modifiés', 'Par rapport aux poids publiés', '↕', 'orange')
        with b: kpi(f'{sim_rank["Global_Score"].max():.5f}', 'Meilleur score', 'Avec les poids simulés', '✦', 'purple')
        st.markdown('#### Comparaison des scores')
        display_plot(delta_figure(rank, sim_rank))
    block('Classement simulé', 'Valeurs recalculées en temps réel ; les égalités de rang sont conservées.')
    st.dataframe(sim_table.reset_index().rename(columns={
        'id': 'ID', 'name': 'Contre-mesure', 'Global_Score':'Score', 'Rank':'Nouveau rang',
    }), hide_index=True, width='stretch',
       column_config={'Score': st.column_config.NumberColumn('Score', format='%.6f'),
                      'Δ rang (gain)': st.column_config.NumberColumn('Δ rang (gain)', format='%+d')})
    download_csv('↓ Exporter cette simulation', sim_table, 'SC01_simulation_weights.csv')

elif navigation.startswith('▥'):
    block('Explorateur MCDA', 'Examine la matrice de décision, les contributions pondérées et les critères.',
          '02 · MATRICE 19 × 5')
    a, b, c = st.columns(3)
    with a: kpi('95', 'Évaluations', '19 alternatives × 5 critères', '▦')
    with b: kpi(str(metrics['unique_vectors']), 'Profils uniques', 'Vecteurs de scores distincts', '◎', 'blue')
    with c: kpi(f'{metrics["repetition_pct"]:.1f}%', 'Répétitions', 'Vecteurs partagés', '↗', 'orange')
    plot_col, inspect_col = st.columns([1.55, 1], gap='large')
    with plot_col:
        block('Carte thermique', 'Survole une cellule pour obtenir sa note.')
        display_plot(matrix_figure(matrix))
    with inspect_col:
        block('Inspecter une mesure', 'Consulte les contributions de chaque critère.')
        choice = st.selectbox('Contre-mesure', matrix.index.tolist(),
                              format_func=lambda k: f'{k} · {str(cm_catalog.loc[k,"name"])[:56]}')
        st.markdown(f'<div class="measure-info"><span>{h(choice)}</span><strong>{h(cm_catalog.loc[choice, "name"])}</strong></div>',
                    unsafe_allow_html=True)
        contribution = weighted.loc[choice].sort_values(ascending=True)
        fig = go.Figure(go.Bar(
            x=contribution.values, y=contribution.index.tolist(), orientation='h',
            marker_color=[ACCENT if c == contribution.idxmax() else '#AABBF6' for c in contribution.index],
            text=[f'{v:.4f}' for v in contribution.values], textposition='outside',
            hovertemplate='%{y}<br>Contribution : %{x:.6f}<extra></extra>',
        ))
        fig.update_layout(xaxis_title='Contribution au score global')
        fig.update_xaxes(range=[0, float(contribution.max())*1.37])
        display_plot(chart_layout(fig, 260))
        st.caption(f'Score global : {float(rank.loc[choice,"Global_Score"]):.6f} · '
                   f'Rang : {int(rank.loc[choice,"Rank"])}')
        st.markdown('#### Poids utilisés')
        st.dataframe(crit[['name','weight']].rename(columns={'name':'Critère','weight':'Poids'}),
                     width='stretch')
    with st.expander('Matrice d’évaluation complète'):
        st.dataframe(matrix, width='stretch')
    col_a, col_b = st.columns(2)
    with col_a.expander('Matrice normalisée'):
        st.dataframe(normalized.round(6), width='stretch')
    with col_b.expander('Matrice pondérée'):
        st.dataframe(weighted.round(6), width='stretch')
    download_csv('↓ Télécharger la matrice', matrix, 'SC01_matrice_scores.csv')

elif navigation.startswith('◇'):
    block('Robustesse & scénarios', '11 configurations de poids — une variation relative de ±6 % par critère.',
          '03 · TESTS DE SENSIBILITÉ')
    a, b, c = st.columns(3)
    with a: kpi('11', 'Scénarios', '1 référence + 10 perturbations', '◇')
    with b: kpi(f'{robust["Rank_SD"].mean():.4f}', 'Écart-type moyen', 'Sur les rangs', '≋', 'blue')
    with c: kpi(f'{robust["Robustness_Index"].mean():.4f}', 'Indice moyen RI', 'Stabilité relative', '↗', 'green')
    block('Amplitude des scores', 'Chaque point indique la moyenne, les barres les valeurs minimale et maximale.')
    display_plot(stress_figure(score_sets, rank))
    surface_note('RI = 1 signifie seulement que le classement reste stable sous les perturbations étudiées. Cela ne prouve pas la qualité des notes LLM.',
                 tone='caution', title='Attention à l’interprétation')
    block('Stress test interactif', 'Explore une variation personnalisée sur un seul poids, au-delà du protocole principal.')
    c1, c2, c3 = st.columns([1,1,1])
    with c1: target_cm = st.selectbox('Mesure', rank.index.tolist(), key='stress_cm')
    with c2: target_criterion = st.selectbox('Critère modifié', CRIT_IDS, key='stress_criterion')
    with c3: amplitude = st.slider('Amplitude max. ± (%)', 1, 30, 12, key='stress_amplitude')
    display_plot(sweep_figure(matrix, target_cm, target_criterion, amplitude))
    st.caption('Simulation exploratoire non incluse dans les 11 configurations de l’article.')
    with st.expander('Tableau de robustesse — 19 alternatives'):
        st.dataframe(robust.round(5), width='stretch')
    with st.expander('Les 11 jeux de poids'):
        st.dataframe(weight_sets.round(6), width='stretch')
    with st.expander('Matrice 19 × 11 des rangs'):
        st.dataframe(ranks, width='stretch')
    download_csv('↓ Exporter les rangs', ranks, 'SC01_sensibilite_rangs.csv')

elif navigation.startswith('◉'):
    block('Analyse scientifique', 'Comparer nos rangs moyens expérimentaux au Tableau 4 de Noronha et al. (2026).',
          '04 · BENCHMARK')
    a, b, c = st.columns(3)
    with a: kpi(f'{rho:.4f}', 'Corrélation Spearman', 'Concordance positive faible', 'ρ', 'orange')
    with b: kpi('0.288', 'SD moyen publié', 'Analyse de l’article', '≋', 'blue')
    with c: kpi('0.968', 'RI moyen publié', 'Analyse de l’article', '↗', 'green')
    left, right = st.columns([1.55, 1], gap='large')
    with left:
        block('Concordance des classements', 'La diagonale en pointillés représente des rangs identiques.')
        display_plot(comparison_figure(comp))
    with right:
        block('Lecture du benchmark')
        reference_top = set(comp.nsmallest(3, 'Published_Mean_Rank').index)
        llama_top = set(rank.head(3).index)
        common = sorted(reference_top & llama_top)
        st.markdown(
            f'<div class="comparison-emphasis"><div>TOP 3 COMMUN</div><strong>{len(common)}/3</strong>'
            f'<span>{h(", ".join(common))}</span></div>', unsafe_allow_html=True,
        )
        st.markdown('**Dans le Tableau 4 :** ' + ', '.join(sorted(reference_top)))
        st.markdown('**Notre expérimentation :** ' + ', '.join(sorted(llama_top)))
        surface_note('Les données originales de l’article reposent sur d’autres évaluations. '
                     'La comparaison est descriptive, et ne constitue pas une validation de vérité terrain.',
                     tone='caution', title='Comparabilité limitée')
    with st.expander('Résultats détaillés de la comparaison'):
        st.dataframe(comp.round(4), width='stretch')
    download_csv('↓ Exporter la comparaison', comp, 'SC01_comparaison_scientifique.csv')

elif navigation.startswith('◎'):
    block('Évaluations LLM', 'Auditer les scores et les justifications, sans modifier les données expérimentales.',
          '05 · EXPLICABILITÉ')
    a, b, c = st.columns(3)
    with a: kpi(f'{len(groq_valid)}/19', 'V3 · Groq sauvegardées', 'Scores + justifications', '✦', 'green')
    with b: kpi(f'{len(groq_valid)*5}/95', 'Justifications Groq', 'Paires contre-mesure × critère', '◇', 'blue')
    with c: kpi('19/19' if v1 is not None else '0/19', 'V1 · Baseline', 'Matrice complète', '✓', 'green')
    st.progress(len(groq_valid)/19, text=f'Campagne Groq GPT-OSS 20B enregistrée : {len(groq_valid)} / 19')
    st.caption(f'Expériences séparées : V1 Llama 19/19 · V2 Llama local {len(v2_valid)}/19 (archive) · V3 Groq {len(groq_valid)}/19.')
    if v2_invalid:
        st.error('Fichiers V2 invalides : ' + str(v2_invalid))
    if groq_invalid:
        st.error('Fichiers Groq invalides : ' + str(groq_invalid))
    left, right = st.columns([1.45, 1], gap='large')
    with left:
        block('Audit des justifications', 'Explore les notes et leurs explications criterion par critère.')
        audit_sources = {}
        if groq_valid:
            audit_sources['V3 · Groq GPT-OSS 20B'] = groq_valid
        if v2_valid:
            audit_sources['V2 · Llama local'] = v2_valid
        if audit_sources:
            audit_name = st.selectbox('Campagne expérimentale', list(audit_sources))
            audit_valid = audit_sources[audit_name]
            sel = st.selectbox('Contre-mesure évaluée', sorted(audit_valid),
                               format_func=lambda key: f'{key} · {str(cm_catalog.loc[key, "name"])[:58]}')
            for cid in CRIT_IDS:
                item = audit_valid[sel]['scores_and_justifications'][cid]
                st.markdown(
                    f'<div class="criterion-audit"><div class="audit-head"><strong>{cid} · '
                    f'{h(crit.loc[cid, "name"])}</strong><span>{int(item["score"])}/10</span></div>'
                    f'<p>{h(item["justification"])}</p></div>', unsafe_allow_html=True,
                )
            if v1 is not None:
                values_v1 = [int(v1.loc[sel, i]) for i in CRIT_IDS]
                values_selected = [audit_valid[sel]['scores_and_justifications'][i]['score'] for i in CRIT_IDS]
                st.caption(f'V1 Llama : {values_v1}   |   {audit_name} : {values_selected}')
        else:
            st.info('Aucune évaluation Llama V2 ni Groq V3 sauvegardée dans ce dossier.')
    with right:
        block('Évaluation à la demande', 'Démo Groq temporaire ; la campagne complète enregistrée reste inchangée.')
        if len(groq_valid) == 19:
            st.success('V3 Groq : 19/19 évaluations persistantes. Les matrices et la sensibilité sont disponibles dans le menu.')
        else:
            st.info(f'V3 Groq : {len(groq_valid)}/19. Pour terminer depuis CMD : python run_groq_batch.py')
        pending = ([key for key in cm_catalog.index if key not in v2_valid]
                   if ALLOW_LOCAL_OLLAMA else list(cm_catalog.index))
        if pending:
            target = st.selectbox('Mesure à évaluer en direct', pending,
                                  format_func=lambda key: f'{key} · {str(cm_catalog.loc[key, "name"])[:45]}')
            if ALLOW_LOCAL_OLLAMA:
                st.warning('Mode expérimentation locale : Ollama doit être démarré sur ce PC.')
                if st.button('Lancer cette évaluation', type='primary'):
                    with st.spinner(f'Évaluation de {target}…'):
                        try:
                            path, _ = evaluate_one(target)
                            st.success(f'Évaluation sauvegardée dans {path.name}.')
                            st.rerun()
                        except Exception as exc:
                            st.error(f'Échec Ollama : {exc}')
                st.caption('Pour une exécution séquentielle locale en CMD :')
                st.code('python run_all.py', language='bash')
            elif get_groq_key():
                st.info('Clé Groq détectée · Évaluation à la demande')
                groq_model = st.selectbox(
                    'Modèle Groq',
                    ['openai/gpt-oss-20b', 'openai/gpt-oss-120b'],
                    help='GPT-OSS 20B et 120B : expériences sur des modèles distincts du Llama local V1.',
                )
                if 'groq_results' not in st.session_state:
                    st.session_state['groq_results'] = {}
                if 'groq_requests' not in st.session_state:
                    st.session_state['groq_requests'] = 0
                st.caption('2 évaluations Groq maximum par session. Aucune requête automatique. '
                           'Les nouvelles notes sont expérimentales et distinctes de la baseline V1.')
                if st.button('✨ Évaluer avec Groq', type='primary',
                             disabled=st.session_state['groq_requests'] >= 2):
                    if (target, groq_model) in st.session_state['groq_results']:
                        st.info('Résultat déjà présent dans cette session.')
                    else:
                        st.session_state['groq_requests'] += 1
                        with st.spinner(f'Évaluation Groq de {target}…'):
                            try:
                                response_groq = evaluate_groq(target, api_key=get_groq_key(),
                                                               model=groq_model, timeout=65)
                                st.session_state['groq_results'][(target, groq_model)] = response_groq
                            except Exception as exc:
                                st.error(f'Groq indisponible : {type(exc).__name__}. '
                                         'Si erreur 404, vérifiez le modèle accessible à votre compte. '
                                         'Les résultats V1 restent accessibles.')
                current_groq = st.session_state['groq_results'].get((target, groq_model))
                if current_groq:
                    st.markdown('**Évaluation Groq :** ' + h(target))
                    for cid in CRIT_IDS:
                        item = current_groq['scores_and_justifications'][cid]
                        st.markdown(
                            f'<div class="criterion-audit"><div class="audit-head"><strong>{cid} · '
                            f'{h(crit.loc[cid, "name"])}</strong><span>{int(item["score"])}/10</span></div>'
                            f'<p>{h(item["justification"])}</p></div>',
                            unsafe_allow_html=True,
                        )
                    st.caption('Résultat temporaire de session, non enregistré dans le dépôt GitHub. '
                               'La matrice V1 et le classement publié restent inchangés.')
            else:
                st.info('Mode démonstration publique : les résultats V1 et les justifications V2 déjà enregistrées sont consultables. '
                        'Pour activer Groq, ajouter GROQ_API_KEY dans les secrets Streamlit Cloud. '
                        'Aucun accès au serveur Ollama local n’est nécessaire.')
        else:
            st.success('19/19 évaluations V2 disponibles.')
        surface_note('Les scores sont des évaluations expérimentales LLM et ne constituent pas une validation factuelle. '
                     'La diversité des scores et les résultats de sensibilité doivent être interprétés prudemment.',
                     title='Évaluation critique')
    st.markdown('### Provenance des données')
    st.dataframe(pd.DataFrame({
        'Jeu de données': ['V1 · Llama baseline', 'V2 · Llama local', 'V3 · Groq GPT-OSS 20B'],
        'Statut': ['Complet' if v1 is not None else 'Absent',
                   'Complet' if len(v2_valid)==19 else 'Partiel',
                   'Complet' if len(groq_valid)==19 else 'Partiel'],
        'Évaluations': [19 if v1 is not None else 0, len(v2_valid), len(groq_valid)],
    }), width='stretch', hide_index=True)

elif navigation.startswith('▤'):
    block('Méthodologie & traçabilité', 'Le fonctionnement de la plateforme, des données d’entrée à la décision.',
          '06 · MOTEUR SCIENTIFIQUE')
    steps = [
        ('01', 'Cas d’étude', 'Contexte SC01'), ('02', 'LLM', '95 scores numériques'),
        ('03', 'MCDA', 'Normalisation par colonne'), ('04', 'AHP', 'Poids publiés'),
        ('05', 'Robustesse', '11 scénarios : 1 référence + 10 perturbations'),
    ]
    for col, (num, label, desc) in zip(st.columns(5, gap='medium'), steps):
        with col:
            st.markdown(f'<div class="pipeline-card"><span>{num}</span><strong>{h(label)}</strong>'
                        f'<small>{h(desc)}</small></div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1], gap='large')
    with left:
        block('Calcul du score global')
        st.latex(r'r_{ij}=\frac{x_{ij}}{\sum_{k=1}^{19}x_{kj}}')
        st.caption('Normalisation colonne par colonne (19 alternatives).')
        st.latex(r'S_i=\sum_{j=1}^{5}w_j\,r_{ij}')
        st.caption('Agrégation pondérée et classement décroissant.')
        st.latex(r'RI_i=1-\frac{SD(Rank_{i,1},\dots,Rank_{i,11})}{8.98}')
        st.caption('Indice de robustesse défini dans l’article.')
    with right:
        block('Périmètre et limites')
        st.markdown(
            '**Ce qui est reproduit :** poids publiés, normalisation, somme pondérée et '
            'analyse de sensibilité ±6 %.\n\n'
            '**Ce qui est expérimental :** scores Llama V1/V2 et scores Groq V3, évalués séparément.\n\n'
            '**Ce qui n’est pas disponible :** matrices originales de comparaison par paires '
            'AHP, contexte brut complet SC02/SC03, scores individuels des évaluateurs de l’article.\n\n'
            '**Précaution :** l’outil ne détecte pas automatiquement la véracité d’un contenu '
            'et ne remplace pas une validation humaine.'
        )
        with st.expander('Contexte documenté SC01'):
            st.write(scenario['documented_example']['text'])
            st.write(scenario['documented_example']['context'])
        st.caption('Source : Noronha et al. (2026), Discover Artificial Intelligence 6:260, '
                   'Tables 3–5 et §6.1. DOI : 10.1007/s44163-026-00910-3.')

st.markdown('<div class="studio-footer"><span>◈ COUNTERMEASUREAI</span><span>Academic prototype · LLM + AHP-weighted MCDA · 2026</span><span>RESEARCH BUILD</span></div>',
            unsafe_allow_html=True)
