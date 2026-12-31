"""Run from the project root with python benchmark_anomaly_detectors.py."""
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from server_telemetry import telemetry, windows
from temporal_autoencoders import fit_network, channel_errors
from incident_metrics import evaluate

def run_benchmark(width=24, epochs=6, quantile=.99, seed=42):
    torch.set_num_threads(2)
    out = Path('results')
    out.mkdir(exist_ok=True)
    train = telemetry('train')
    split = int(.8 * len(train))
    fit, cal, test = [windows(x,width) for x in
                      (train[:split], train[split:], telemetry('test'))]
    # SMD is already scaled. All models score the same right endpoints.
    scores, thresholds, top, history = {}, {}, {}, []
    for name in ['PCA','Isolation Forest','LSTM','Transformer']:
        if name == 'Isolation Forest':
            forest = IsolationForest(n_estimators=100, random_state=seed).fit(fit[:,-1])
            reference, scores[name] = [-forest.score_samples(x[:,-1]) for x in (cal,test)]
        else:
            if name == 'PCA':
                pca = PCA(n_components=8, svd_solver='full').fit(fit[:,-1])
                def errors(x):
                    point = x[:,-1]
                    return (pca.inverse_transform(pca.transform(point))-point)**2
            else:
                model, losses = fit_network(name,fit[::4],epochs,seed)
                history.extend((name,i+1,loss) for i,loss in enumerate(losses))
                def errors(x):
                    return channel_errors(model,x)
            reference = errors(cal).mean(1)
            residuals = errors(test)
            scores[name] = residuals.mean(1)
            top[name+'_channel'] = 1 + residuals.argmax(1)
        thresholds[name] = float(np.quantile(reference,quantile))
    labels = telemetry('test_label')[width-1:]
    report = pd.DataFrame([dict(model=k,**evaluate(labels,v,thresholds[k]))
                           for k,v in scores.items()])
    pd.DataFrame(dict(step=np.arange(len(labels))+width-1,label=labels,**scores,
                      **top)).to_csv(out/'timestamp_scores.csv',index=False)
    pd.DataFrame(history,columns=['model','epoch','mse']).to_csv(out/'training_loss.csv',index=False)
    report.to_csv(out/'detector_metrics.csv',index=False)
    print(report.to_string(index=False))
    return report

if __name__ == '__main__':
    run_benchmark()
