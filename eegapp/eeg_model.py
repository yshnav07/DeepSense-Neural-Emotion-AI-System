# eegproj/eegapp/eeg_model.py
import torch
import torch.nn as nn

class EEGCNNLSTM(nn.Module):
    """
    CNN + BiLSTM + Attention for 42-D EEG feature vectors.
    Input:  (B, 1, 42)
    Output: (B, 4)  -> classes: happy, calm, angry, sad
    """
    def __init__(self, n_classes=4):
        super().__init__()

        # 1) Lightweight CNN over feature axis
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),  # -> (B, 64, 21)
        )

        # 2) BiLSTM across the reduced feature sequence
        self.lstm = nn.LSTM(
            input_size=64, hidden_size=96, num_layers=1,
            batch_first=True, bidirectional=True
        )  # output dim per step = 192

        # 3) Additive attention over time steps (sequence length ~21)
        self.attn_score = nn.Sequential(
            nn.Linear(192, 128),
            nn.Tanh(),
            nn.Linear(128, 1)   # scalar score per time step
        )

        self.dropout = nn.Dropout(0.5)

        # 4) Classifier on attention-weighted summary
        self.fc = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # x: (B, 1, 42)
        x = self.cnn(x)                # (B, 64, 21)
        x = x.permute(0, 2, 1)         # (B, 21, 64)

        lstm_out, _ = self.lstm(x)     # (B, 21, 192)

        # attention: compute scores per step, softmax over time
        scores = self.attn_score(lstm_out).squeeze(-1)  # (B, 21)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, 21, 1)

        # weighted sum of time steps -> (B, 192)
        context = (lstm_out * weights).sum(dim=1)
        context = self.dropout(context)

        return self.fc(context)
