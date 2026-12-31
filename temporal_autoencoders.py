"""Two sequence encoders with the same 12-dimensional bottleneck and decoder."""
import torch
from torch import nn

class WindowAutoencoder(nn.Module):
    def __init__(self, kind, width, channels):
        super().__init__()
        self.kind = kind
        if kind == 'LSTM':
            self.encoder = nn.LSTM(channels, 32, batch_first=True)
        elif kind == 'Transformer':
            self.project = nn.Linear(channels, 32)
            self.position = nn.Parameter(0.02 * torch.randn(1, width, 32))
            self.encoder = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.1,
                                                      batch_first=True)
        else:
            raise ValueError(kind)
        self.decode = nn.Sequential(nn.Linear(32,12), nn.ReLU(), nn.Linear(12,64),
                                    nn.ReLU(), nn.Linear(64,width*channels))

    def forward(self, x):
        if self.kind == 'LSTM':
            state = self.encoder(x)[0][:,-1]
        else:
            state = self.encoder(self.project(x) + self.position)[:,-1]
        return self.decode(state).reshape_as(x)

def fit_network(kind, x, epochs, seed):
    torch.manual_seed(seed)
    model = WindowAutoencoder(kind, *x.shape[1:])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    train = torch.tensor(x.copy())
    order = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(epochs):
        total = 0.
        for idx in torch.randperm(len(train), generator=order).split(128):
            batch = train[idx]
            loss = (model(batch) - batch).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        losses.append(total / len(train))
        print(kind, epoch+1, round(losses[-1],6), flush=True)
    return model.eval(), losses

@torch.no_grad()
def channel_errors(model, x):
    errors = []
    for start in range(0, len(x), 512):
        batch = torch.tensor(x[start:start+512].copy())
        errors.append((model(batch)[:,-1] - batch[:,-1]).square())
    return torch.cat(errors).numpy()
