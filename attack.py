#!/usr/bin/env python3
import numpy as np
from scipy.linalg import svd, inv
import matplotlib.pyplot as plt
import random

F_DIMENSIONS = [5, 10, 20, 40]

def load_data():
    try:
        traces_train = np.load("traces_train.npy")
        labels_train = np.load("label_train.npy")
        traces_valid = np.load("traces_valid.npy")
        labels_valid = np.load("label_valid.npy")
        traces_test = np.load("traces_test.npy")
        labels_test = np.load("label_test.npy")
        print(f"training: {traces_train.shape}, labels: {labels_train.shape}")
        print(f"validation: {traces_valid.shape}, labels: {labels_valid.shape}")
        print(f"test: {traces_test.shape}, labels: {labels_test.shape}")
        return (traces_train, labels_train,traces_valid, labels_valid, traces_test, labels_test)
    except Exception as e:
        print(f"load data error: {e}")
        return None

def split_data_by_label(tr, l):
    num_classes = 256
    trace_dim = tr.shape[1]
    groups = {k: [] for k in range(num_classes)}
    for trace, label in zip(tr, l): groups[label].append(trace)

    processed_groups = {}
    for k in range(num_classes):
        if groups[k]:
            processed_groups[k] = np.array(groups[k])
        else:
            processed_groups[k] = np.empty((0, trace_dim))
    return processed_groups

def build_reduced_templates(train_groups):
    num_classes = 256
    trace_dim = 100
    reduced_templates = np.zeros((num_classes, trace_dim))
    for k in range(num_classes):
        if train_groups[k].shape[0] > 0: reduced_templates[k] = np.mean(train_groups[k], axis=0)
    return reduced_templates

def match_reduced_templates(test_traces, test_labels, reduced_templates):
    num_traces = test_traces.shape[0]
    num_classes = reduced_templates.shape[0]
    hits = 0
    hits_order_5 = 0
    for i in range(num_traces):
        trace = test_traces[i]
        true_label = test_labels[i]
        diff = trace - reduced_templates
        scores = np.sum(diff**2, axis=1)
        k_star = np.argmin(scores)
        if k_star == true_label: hits += 1
        top_k_indices = np.argsort(scores)
        top_5_indices = top_k_indices[:min(5, num_classes)]
        if true_label in top_5_indices: hits_order_5 += 1

    accuracy = hits / num_traces
    accuracy_5 = hits_order_5 / num_traces
    return accuracy, accuracy_5

def perform_pca(reduced_templates, f):
    num_classes, num_samples = reduced_templates.shape
    # first, get our mean vector r_bar
    r_bar = np.mean(reduced_templates, axis=0)
    # between-class covariance
    B = np.zeros((num_samples, num_samples))
    valid_classes = 0
    for k in range(num_classes):
        if np.any(reduced_templates[k]):
             diff = (reduced_templates[k] - r_bar).reshape(-1, 1)
             B += diff @ diff.T
             valid_classes += 1

    B /= num_classes
    U, S, Vh = svd(B)
    U_red = U[:, :f]
    return U_red

def project_data(traces, U_red):
    return traces @ U_red

def build_full_templates(train_groups_reduced):
    num_classes = 256
    f = 0
    for k in range(num_classes):
        if train_groups_reduced[k].shape[0] > 0:
            f = train_groups_reduced[k].shape[1]
            break
    if f == 0:
         raise ValueError("Can't build templates - our reduced data is empty!")

    mean_vectors = np.zeros((num_classes, f))
    cov_matrices = []

    for k in range(num_classes):
         if train_groups_reduced[k].shape[0] > 0: mean_vectors[k] = np.mean(train_groups_reduced[k], axis=0)

    for k in range(num_classes):
        group = train_groups_reduced[k]
        n_samples = group.shape[0]
        if n_samples >= 2:
            cov_k = np.cov(group, rowvar=False, ddof=1)
            cov_matrices.append(cov_k)
        else: cov_matrices.append(np.zeros((f, f)))


    pooled_cov = np.mean(cov_matrices, axis=0)
    epsilon = 1e-6 # for numerical stability
    pooled_cov_reg = pooled_cov + np.eye(f) * epsilon
    pooled_cov_inv = inv(pooled_cov_reg)
    return mean_vectors, pooled_cov_inv

def match_full_templates(eval_traces_reduced, eval_labels, mean_vectors, pooled_cov_inv):
    num_traces = eval_traces_reduced.shape[0]
    num_classes = mean_vectors.shape[0]
    hits = 0
    for i in range(num_traces):
        trace = eval_traces_reduced[i]
        true_label = eval_labels[i]

        scores = np.zeros(num_classes)
        for k in range(num_classes):
            diff = trace - mean_vectors[k]
            term = diff @ pooled_cov_inv @ diff.T
            scores[k] = -0.5 * term

        k_star = np.argmax(scores)

        if k_star == true_label:
            hits += 1

    accuracy = hits / num_traces
    return accuracy

def plot_results(results_f, rt_test_accuracy, ft_test_accuracy, best_f):
    f_values = sorted(results_f.keys())
    val_accuracies = [results_f[f]['accuracy'] for f in f_values]
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(f_values, val_accuracies, marker='o', linestyle='-')
    plt.title('full template validation accuracy vs. PCA dimension (f)')
    plt.xlabel('PCA dimension (f)')
    plt.ylabel('validation accuracy')
    plt.xticks(f_values)
    plt.grid(True)
    plt.subplot(1, 2, 2)
    methods = ['Reduced Templates', f'Full Templates (f={best_f})']
    test_accuracies = [rt_test_accuracy, ft_test_accuracy]
    plt.bar(methods, test_accuracies, color=['skyblue', 'lightcoral'])
    plt.title('test set accuracy comparison')
    plt.ylabel('accuracy')
    for i, acc in enumerate(test_accuracies): plt.text(i, acc + 0.01, f'{acc:.4f}', ha='center')
    plt.ylim(0, max(test_accuracies) * 1.2)
    plt.tight_layout()
    plot_filename = "template_attack_accuracy_plots.png"
    plt.savefig(plot_filename)

def calculate_aggregated_accuracy(test_traces_reduced, test_labels, mean_vectors, pooled_cov_inv, N_values, num_trials=1000):
    num_classes = 256
    accuracies = []
    test_groups_reduced = split_data_by_label(test_traces_reduced, test_labels)
    min_traces_per_class = min(len(group) for group in test_groups_reduced.values() if len(group) > 0)
    if not min_traces_per_class: return N_values, [0.0] * len(N_values)

    valid_N_values = [n for n in N_values if n <= min_traces_per_class]
    for N in valid_N_values:
        hits = 0
        non_empty_classes = [k for k, group in test_groups_reduced.items() if len(group) >= N]
        if not non_empty_classes: accuracies.append(0.0)
        for trial in range(num_trials):
            true_k = random.choice(non_empty_classes)
            indices = random.sample(range(len(test_groups_reduced[true_k])), N)
            selected_traces = test_groups_reduced[true_k][indices]

            aggregated_scores = np.zeros(num_classes)
            for j in range(num_classes):
                diff = selected_traces - mean_vectors[j]
                # term = diff @ pooled_cov_inv @ diff.T
                terms = np.einsum('ni,ij,nj->n', diff, pooled_cov_inv, diff)
                scores = -0.5 * terms
                aggregated_scores[j] = np.sum(scores)
            k_star = np.argmax(aggregated_scores)
            if k_star == true_k: hits += 1
        accuracy = hits / num_trials
        accuracies.append(accuracy)
        print(f"got {accuracy:.4f} accuracy with {N} traces")

    final_accuracies = []
    valid_idx = 0
    for n_orig in N_values:
        if n_orig in valid_N_values and valid_idx < len(accuracies):
            final_accuracies.append(accuracies[valid_idx])
            valid_idx += 1
        else: final_accuracies.append(0.0)

    return N_values, final_accuracies

def plot_aggregation_results(N_values, accuracies):
    plt.figure(figsize=(8, 6))
    plt.plot(N_values, accuracies, marker='o', linestyle='-')
    plt.title('full template accuracy vs. number of aggregated traces (N)')
    plt.xlabel('number of aggregated traces (N)')
    plt.ylabel('accuracy')
    plt.xticks(N_values)
    plt.grid(True)
    plt.ylim(bottom=0)
    plot_filename = "template_attack_aggregation_plot.png"
    plt.savefig(plot_filename)

def main():
    (traces_train, labels_train, traces_valid, labels_valid, traces_test, labels_test) = load_data()
    train_groups = split_data_by_label(traces_train, labels_train)
    rt = build_reduced_templates(train_groups)
    rt_test_accuracy, rt_test_accuracy_5 = match_reduced_templates(traces_test, labels_test, rt)
    print(f"reduced template accuracy (test set): {rt_test_accuracy:.4f}")
    print(f"reduced template accuracy-order-5 (test set): {rt_test_accuracy_5:.4f}")
    print("\n--- full templates ---")
    best_f = -1
    best_val_accuracy = -1.0
    results_f = {}
    final_ft_test_accuracy = 0.0

    print("finding optimal PCA dimension 'f' using validation set...")
    for f in F_DIMENSIONS:
        print(f"\nprocessing for f = {f}:")
        U_red = perform_pca(rt, f)
        traces_train_reduced = project_data(traces_train, U_red)
        traces_valid_reduced = project_data(traces_valid, U_red)
        print(f"  reduced training traces shape: {traces_train_reduced.shape}")
        print(f"  reduced validation traces shape: {traces_valid_reduced.shape}")
        train_groups_reduced = split_data_by_label(traces_train_reduced, labels_train)
        mean_vectors, pooled_cov_inv = build_full_templates(train_groups_reduced)
        print(f"  full templates built (Means: {mean_vectors.shape}, Pooled Cov Inv: {pooled_cov_inv.shape})")

        print("  matching full templates on validation set...")
        val_accuracy = match_full_templates(traces_valid_reduced, labels_valid, mean_vectors, pooled_cov_inv)
        print(f"  --> full template accuracy (validation set, f={f}): {val_accuracy:.4f}")

        results_f[f] = {'accuracy': val_accuracy,'U_red': U_red,'means': mean_vectors,'cov_inv': pooled_cov_inv}
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_f = f

    print("\n--- evaluation with optimal 'f' ---")
    traces_test_reduced_best = None
    mean_vectors_best = None
    pooled_cov_inv_best = None
    print(f"best f = {best_f} with validation accuracy {best_val_accuracy:.4f}")
    best_result = results_f[best_f]
    U_red_best = best_result['U_red']
    mean_vectors_best = best_result['means']
    pooled_cov_inv_best = best_result['cov_inv']

    traces_test_reduced_best = project_data(traces_test, U_red_best)
    final_ft_test_accuracy = match_full_templates(traces_test_reduced_best, labels_test, mean_vectors_best, pooled_cov_inv_best)
    print(f"  --> full template accuracy (test set, f={best_f}): {final_ft_test_accuracy:.4f}")


    print("\n--- final results ---")
    print(f"reduced template accuracy (test set): {rt_test_accuracy:.4f}")
    print(f"reduced template accuracy-order-5 (test set): {rt_test_accuracy_5:.4f}")
    print(f"full template accuracy (test set, f={best_f}, N=1): {final_ft_test_accuracy:.4f}")

    print("\n--- aggregated accuracy calculation (full templates) ---")
    N_values_to_test = list(range(1, 16))
    aggregated_accuracies = []
    N_values_out, aggregated_accuracies = calculate_aggregated_accuracy(
        traces_test_reduced_best,
        labels_test,
        mean_vectors_best,
        pooled_cov_inv_best,
        N_values=N_values_to_test,
        num_trials=1000
    )
    plot_results(results_f, rt_test_accuracy, final_ft_test_accuracy, best_f if best_f !=-1 else 'N/A')
    plot_aggregation_results(N_values_out, aggregated_accuracies)

if __name__ == "__main__": main()