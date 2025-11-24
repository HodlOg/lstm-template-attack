import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, input_size=1, hidden_size=256, num_layers=4, num_classes=256):
        super(Net, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True, dropout=0.1)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x shape: (batch_size, seq_length, input_size)
        lstm_out, _ = self.lstm(x)
        # simple attention
        attention_scores = self.attention(lstm_out)  # (batch_size, seq_length, 1)
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch_size, seq_length, 1)
        context = torch.sum(attention_weights * lstm_out, dim=1)  # (batch_size, hidden_size)
        out = self.fc(context)
        return out
