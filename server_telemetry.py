"""Load the public SMD machine-1-1 split, verifying the exact release bytes."""
from pathlib import Path
import hashlib
import urllib.request
import numpy as np

DIGESTS = {
    'train': 'ecebd2933ccdc1126e2abbfb538762dbde16410cebc77257a7b96e1e1fbcf753',
    'test': 'bdb801d8d52ce6b0c4a20c310edf31b5cee9bc82eb84fb38e7d4a19309b16ddb',
    'test_label': 'cddf33441ae480c6074e173c897d4715eb893f24a7078d3d3e1b79b200c7cd19'
}

def telemetry(part):
    path = Path('data') / (part + '.txt')
    path.parent.mkdir(exist_ok=True)
    base = 'https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/'
    if not path.exists():
        with urllib.request.urlopen(base + part + '/machine-1-1.txt', timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != DIGESTS[part]:
            raise ValueError('Unexpected download for ' + part)
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[part]:
        raise ValueError('Invalid cached file: ' + str(path))
    x = np.loadtxt(path, delimiter=',', dtype=np.float32)
    assert np.isfinite(x).all()
    if part == 'test_label':
        assert x.shape == (28479,) and np.isin(x, [0,1]).all()
        return x.astype(int)
    assert x.shape == (28479,38)
    return x

def windows(x, width):
    # The last sample in each window is the timestamp being scored.
    return np.lib.stride_tricks.sliding_window_view(x, width, axis=0).swapaxes(1,2)
