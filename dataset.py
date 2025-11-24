import torch
from torch.utils.data import Dataset
import numpy as np

class SCADataset(Dataset):
    def __init__(self, traces_path, labels_path, mean=None, std=None, transform=None):
        self.traces = np.load(traces_path).astype(np.float32)
        self.labels = np.load(labels_path).astype(np.int64)
        self.transform = transform
        
        if mean is None or std is None:
            self.mean = np.mean(self.traces, axis=0, keepdims=False)
            self.std = np.std(self.traces, axis=0, keepdims=False)
            self.std = np.where(self.std == 0, 1.0, self.std)
        else:
            self.mean = mean
            self.std = std
        
        self.traces = (self.traces - self.mean) / self.std
        
        self.traces = torch.from_numpy(self.traces).float()
        self.labels = torch.from_numpy(self.labels).long()

    def __len__(self):
        return len(self.traces)

    def __getitem__(self, idx):
        trace = self.traces[idx]
        label = self.labels[idx]
        
        trace = trace.unsqueeze(-1)
        
        if self.transform:
            trace = self.transform(trace)
            
        return trace, label
    
    def get_normalization_stats(self):
        return self.mean, self.std
