"""Check saved metrics and separately test event boundaries and window alignment."""
import numpy as np
import pandas as pd
from pathlib import Path
from incident_metrics import evaluate, events
from server_telemetry import windows

def validate_results():
    assert events([1,1,0,1]) == [(0,2),(3,4)]
    assert events([0,0]) == []
    assert np.array_equal(windows(np.arange(10).reshape(-1,1),3)[:,-1,0],np.arange(2,10))
    trial = evaluate(np.array([0,1,1,0,1]),np.array([.8,.1,.9,.3,.1]),.5)
    assert trial['detected']==1 and trial['median_delay_steps']==1 and trial['false_alert_points']==1
    root = Path('results')
    table = pd.read_csv(root/'timestamp_scores.csv',float_precision='round_trip')
    summary = pd.read_csv(root/'detector_metrics.csv',float_precision='round_trip')
    assert list(summary.model)==['PCA','Isolation Forest','LSTM','Transformer']
    assert np.array_equal(table.step,np.arange(23,28479))
    assert len(events(table.label.values))==8
    assert np.isfinite(table.values).all()
    for col in table.filter(like='_channel'):
        assert table[col].between(1,38).all()
    for _,row in summary.iterrows():
        metrics = evaluate(table.label.values,table[row.model].values,row.threshold)
        for key, value in metrics.items():
            assert np.isclose(value,row[key],equal_nan=True), (row.model,key)
    print('Passed window, incident, threshold, channel and saved metric checks.')

if __name__=='__main__':
    validate_results()
