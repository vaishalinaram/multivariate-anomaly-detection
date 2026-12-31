"""Raw timestamp metrics and contiguous-event diagnostics, without point adjustment."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

def events(labels):
    edges = np.diff(np.r_[0,labels,0])
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))

def evaluate(labels, scores, threshold):
    alerts = scores > threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, alerts, average='binary', zero_division=0)
    incidents = events(labels)
    delays = []
    for start, stop in incidents:
        hits = np.flatnonzero(alerts[start:stop])
        if len(hits):
            delays.append(int(hits[0]))
    return dict(average_precision=average_precision_score(labels,scores),
                precision=precision, recall=recall, f1=f1, threshold=threshold,
                false_alert_points=int((alerts & (labels==0)).sum()),
                detected=len(delays), incidents=len(incidents),
                median_delay_steps=np.median(delays) if delays else np.nan)
