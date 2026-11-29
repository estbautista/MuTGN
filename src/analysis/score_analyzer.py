import argparse
import yaml
import pickle
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

#####################################################
# Helper imports
#####################################################
from config import get_config, set_dir 
from data import WindowDataset, collate_single

#####################################################
# Main program
#####################################################
def main():
    # Load config
    config = get_config()

    test_dir = config['paths']['test_dir']
    score_file_path = config['paths']['score_file']
    plot_file_path = config['paths']['plot_file']
    metrics_file_path = config['paths']['metrics_file']
    
    # Dataset
    dataset = WindowDataset(test_dir)

    # Load
    test_dataset = DataLoader(
            dataset,
            batch_size = 1,
            shuffle = False,
            num_workers = 0,
            collate_fn = collate_single,
    )

    # Verify sparse tensors
    torch.sparse.check_sparse_tensor_invariants.enable()

    # Read score files
    with open(score_file_path, "rb") as f:
        anom_scores = pickle.load(f)
 
    # Ground truth
    labels = [sample['label'] for sample in test_dataset]
 
    # Compute AUC
    if any(labels):
        roc_auc = roc_auc_score(labels, anom_scores)
        pr_auc = average_precision_score(labels, anom_scores)
        pr_rnd = sum(labels) / len(test_dataset)
        print(f"- ROC-AUC: {roc_auc:.4f}")
        print(f"- PR-AUC: {pr_auc:.4f} -> gain of {pr_auc / pr_rnd:.3f} times over random")
    else:
        print(f'- score sum: {sum(anom_scores)}') 
        roc_auc = 'None'
        pr_auc = 'None'
        pr_rnd = 'None'
    
    # Ground  truth times
    anom_times = [ix for ix, sample in enumerate(test_dataset) if sample['label'] == 1]

    # Anomaly score timeseries
    plt.figure(figsize=(10,5))
    plt.title(score_file_path)
    for t in anom_times: plt.axvline(t, color='red', linestyle='-', alpha=0.25)
    plt.plot(anom_scores)
    plt.savefig(plot_file_path, dpi=300, format='png', bbox_inches='tight')

    # Save performance metrics
    with open(metrics_file_path, "w") as file:
        file.write(f'ROC AUC: {roc_auc}\n')
        file.write(f'PR AUC : {pr_auc}\n')
        file.write(f'PR RND : {pr_rnd}\n')
    

if __name__ == "__main__":
    main()
