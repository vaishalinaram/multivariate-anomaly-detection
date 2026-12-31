"""Build a portable Plotly report. No server or internet connection required to view it."""
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from incident_metrics import events

def build_dashboard():
    root = Path('results')
    metrics = pd.read_csv(root/'detector_metrics.csv')
    scores = pd.read_csv(root/'timestamp_scores.csv')
    fig = go.Figure()
    buttons = []
    for i, row in metrics.iterrows():
        name = row.model
        col = name+'_channel'
        hint = '<br>Largest residual · channel %{customdata}' if col in scores else ''
        fig.add_trace(go.Scattergl(x=scores.step, y=scores[name]/row.threshold,
            name=name, visible=i==0, mode='lines', line=dict(color='#0c7684',width=1.4),
            customdata=scores[col] if col in scores else None,
            hovertemplate='Step %{x}<br>Score / threshold %{y:.3f}'+hint+'<extra></extra>'))
        buttons.append(dict(label=name, method='update',args=[{'visible':[j==i for j in range(4)]}]))
    for a,b in events(scores.label.values):
        fig.add_vrect(x0=a+22.5,x1=b+22.5,line_width=0,fillcolor='#f88a52',opacity=.28)
    fig.add_hline(y=1,line_dash='dot',line_color='#943735')
    fig.update_layout(template='plotly_white',height=435,margin=dict(t=65,l=65,r=24,b=55),
        updatemenus=[dict(buttons=buttons,x=0,xanchor='left',y=1.19)],
        xaxis_title='Test timestamp index',yaxis_title='Score / threshold',showlegend=False)
    df = metrics[['model','average_precision','precision','recall','f1','detected','false_alert_points','median_delay_steps']].copy()
    df.columns = ['Detector','AP','Precision','Recall','F1','Events hit','False positives','Median delay']
    df['Events hit'] = df['Events hit'].astype(str)+' / '+metrics.incidents.astype(str)
    table = df.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')
    chart = pio.to_html(fig,full_html=False,include_plotlyjs=True,config={'displaylogo':False,'responsive':True})
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Server anomaly benchmark</title><style>
body{max-width:1100px;margin:3% auto;padding:0 22px;color:#183044;font:16px/1.5 system-ui}h1{font-size:34px;letter-spacing:-1px;margin:5px 0}
small{font-weight:700;color:#0b716c;letter-spacing:2px}table{border-collapse:collapse;width:100%;font-size:14px}
td,th{padding:10px;text-align:right;border-bottom:1px solid #d9e3ea}th{background:#183044;color:white}td:first-child,th:first-child{text-align:left}section{overflow:auto}p{max-width:900px}
</style><small>SERVER MACHINE DATASET &nbsp; / &nbsp; MACHINE 1–1</small>
<h1>Which alerts deserve attention?</h1>
<p>Each model uses its own 99th percentile calibration threshold. AP ranks anomalous timestamps across thresholds. An event counts as detected with just one hit.</p><section>"""+table+"""</section>
<p>False positives count normal timestamps. Median delay counts steps from event start to first alert among detected events only.</p>
<h2>Inspect a detector</h2><p>Orange bands mark labelled incidents. Scores above the dotted line trigger alerts. Drag to zoom and double-click to reset.</p>"""+chart+"""
<p>Hover for the largest squared reconstruction residual, where available. Channel numbers are one-based and indicate model error, not a confirmed cause.</p></html>"""
    Path('server_anomaly_dashboard.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    build_dashboard()
