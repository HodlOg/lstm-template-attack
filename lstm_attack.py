import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import random
from lstm import Net
from dataset import SCADataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def load_data():
    # just to get normalization stats
    train_dataset = SCADataset("traces_train.npy", "label_train.npy")
    mean, std = train_dataset.get_normalization_stats()
    
    test_dataset = SCADataset("traces_test.npy", "label_test.npy", mean=mean, std=std)
    
    return test_dataset

def split_data_by_label(dataset):
    traces = dataset.traces.numpy()
    labels = dataset.labels.numpy()
    
    num_classes = 256
    groups = {k: [] for k in range(num_classes)}
    
    for i in range(len(labels)):
        groups[labels[i]].append(traces[i])
        
    processed_groups = {}
    for k in range(num_classes):
        if groups[k]:
            processed_groups[k] = np.array(groups[k])
        else:
            processed_groups[k] = np.empty((0, traces.shape[1]))
            
    return processed_groups

def calculate_aggregated_accuracy(model, test_dataset, N_values, num_trials=1000):
    model.eval()
    test_groups = split_data_by_label(test_dataset)
    
    accuracies = []
    
    min_traces_per_class = min(len(group) for group in test_groups.values() if len(group) > 0)
    valid_N_values = [n for n in N_values if n <= min_traces_per_class]
    
    print(f"min traces per class: {min_traces_per_class}")
    
    with torch.no_grad():
        for N in valid_N_values:
            hits = 0
            non_empty_classes = [k for k, group in test_groups.items() if len(group) >= N]
            
            if not non_empty_classes:
                accuracies.append(0.0)
                continue
                
            for trial in range(num_trials):
                true_k = random.choice(non_empty_classes)
                
                # select N random traces from class we need
                indices = random.sample(range(len(test_groups[true_k])), N)
                selected_traces = test_groups[true_k][indices]
                
                # (N, seq_len, 1)
                traces_tensor = torch.from_numpy(selected_traces).float().unsqueeze(-1).to(device)
                
                outputs = model(traces_tensor) # (N, num_classes)
                log_probs = F.log_softmax(outputs, dim=1)
                summed_log_probs = torch.sum(log_probs, dim=0) # (num_classes)
                predicted_k = torch.argmax(summed_log_probs).item()
                
                if predicted_k == true_k:
                    hits += 1
            
            accuracy = hits / num_trials
            accuracies.append(accuracy)
            print(f"got {accuracy:.4f} accuracy with {N} traces")
            
    final_accuracies = []
    valid_idx = 0
    for n_orig in N_values:
        if n_orig in valid_N_values and valid_idx < len(accuracies):
            final_accuracies.append(accuracies[valid_idx])
            valid_idx += 1
        else:
            final_accuracies.append(0.0)
            
    return N_values, final_accuracies

def plot_aggregation_results(N_values, accuracies):
    plt.figure(figsize=(8, 6))
    plt.plot(N_values, accuracies, marker='o', linestyle='-')
    plt.title('LSTM Multi-Trace Attack Accuracy')
    plt.xlabel('Number of Aggregated Traces (N)')
    plt.ylabel('Accuracy')
    plt.xticks(N_values)
    plt.grid(True)
    plt.ylim(bottom=0, top=1.05)
    plot_filename = "lstm_attack_aggregation_plot.png"
    plt.savefig(plot_filename)
    print(f"Plot saved to {plot_filename}")

def main():
    test_dataset = load_data()
    
    model = Net(input_size=1, hidden_size=128, num_layers=2, num_classes=256).to(device)
    try:
        model.load_state_dict(torch.load("data/best_model.pth", map_location=device))
    except FileNotFoundError:
        return

    N_values_to_test = list(range(1, 16))
    N_values_out, aggregated_accuracies = calculate_aggregated_accuracy(
        model,
        test_dataset,
        N_values=N_values_to_test,
        num_trials=1000
    )
    
    plot_aggregation_results(N_values_out, aggregated_accuracies)

if __name__ == "__main__":
    main()
