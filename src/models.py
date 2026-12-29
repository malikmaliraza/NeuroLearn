"""
The three neural networks of NeuroLearn AI (PyTorch).

  Model A  MLP          tabular features  -> probability that the student is "at risk"
  Model B  LSTM         weekly sequence   -> predicted average score of future assessments
  Model C  Autoencoder  tabular features  -> reconstruction; high error = unusual pattern
"""
import torch
from torch import nn

from src import config


class MLP(nn.Module):
    """Input -> [Linear -> ReLU -> Dropout] x N -> Linear (1 logit)."""

    def __init__(self, n_in, hidden=config.MLP_HIDDEN, dropout=config.MLP_DROPOUT):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):                 # x: (batch, n_in)
        return self.net(x).squeeze(-1)    # logits: (batch,)


class LSTMForecaster(nn.Module):
    """Reads the weekly sequence in order and predicts future score / 100."""

    def __init__(self, n_features, hidden=config.LSTM_HIDDEN, layers=config.LSTM_LAYERS,
                 dropout=config.LSTM_DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                 # x: (batch, weeks, n_features)
        _, (h, _) = self.lstm(x)          # h: (layers, batch, hidden) - last time step
        return self.head(self.dropout(h[-1])).squeeze(-1)


class Autoencoder(nn.Module):
    """Compress the feature vector to a small code and rebuild it."""

    def __init__(self, n_in, hidden=config.AE_HIDDEN):
        super().__init__()
        enc, prev = [], n_in
        for h in hidden:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec = []
        for h in list(reversed(hidden[:-1])) + [n_in]:
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec = dec[:-1]                    # no ReLU on the output layer
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    @torch.no_grad()
    def reconstruction_error(self, x):
        """Mean squared error per record."""
        self.eval()
        return ((self(x) - x) ** 2).mean(dim=1)


def build(name, dims):
    """Re-create a model from the saved dimension dictionary."""
    if name == "mlp":
        return MLP(dims["n_in"], dims["hidden"], dims["dropout"])
    if name == "lstm":
        return LSTMForecaster(dims["n_features"], dims["hidden"], dims["layers"], dims["dropout"])
    if name == "autoencoder":
        return Autoencoder(dims["n_in"], dims["hidden"])
    raise ValueError(name)
