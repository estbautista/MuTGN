import torch
import os
import pickle
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from model_20261030_2351 import MuTGN
from torch.utils.data import Dataset, DataLoader

#####################################################
# Helpers
#####################################################
from config import get_config, set_dir, get_device
from data import WindowDataset, collate_single, move_sample_to_device
from samples import topology_samples, features_samples
from scoring import zscore, modzscore
from losses import sample_loss 

#####################################################
# Testing loop with test-time fine-tuning
#####################################################
def test_model_finetune(
        model, 
        test_dataset, 
        topology_losses_list, 
        features_losses_list,
        device,
        loss_cfg,
        ft_cfg,
        scoring_cfg):

    # Loss config
    alpha = float(loss_cfg['alpha'])

    # Finetune config
    ft_lr = float(ft_cfg['lr'])
    ft_steps = int(ft_cfg['steps'])
    score_threshold = ft_cfg['score_threshold']

    # Scoring config
    running_window_size = int(scoring_cfg['window_size'])
    
    # Data structures
    anomaly_score_modzscore = []
    topology_loss_list = []
    features_loss_list = []
    topology_score_list = []
    features_score_list = []
    total_loss_list = []

    # Val set statistics
    val_topology_losses = list(topology_losses_list)
    val_features_losses = list(features_losses_list)

    running_window_size = len(val_topology_losses)

    init_ix_topo = max(0, len(val_topology_losses) - running_window_size)
    init_ix_feat = max(0, len(val_features_losses) - running_window_size)
    running_topology_losses = val_topology_losses[init_ix_topo:]
    running_features_losses = val_features_losses[init_ix_feat:]

    # Optimizer for online fine-tuning
    optimizer = torch.optim.Adam(model.parameters(), lr=ft_lr)

    for ix, sample in enumerate(test_dataset):

        # Move sample to device
        sample = move_sample_to_device(sample, device)

        # Get test sample
        topology_idx, topology_values = topology_samples(sample)
        features_idx, features_values = features_samples(sample)

        # Skip sample if there are no positive nor negative samples
        if topology_idx[0].numel() == 0 and features_idx[0].numel() == 0: 
            topology_loss_list.append(0)
            features_loss_list.append(0)
            total_loss_list.append(0)

            anomaly_score_modzscore.append(0)
            continue

        #####################################################
        # Inference and scoring BEFORE fine-tuning
        #####################################################
        model.eval()

        with torch.no_grad():

            # Inference
            pred_topology, pred_features = model(
                    features_idx, features_values, 
                    topology_idx, topology_values
            )

            # Loss
            loss, topology_loss, features_loss = sample_loss(
                    topology_idx, topology_values, pred_topology, 
                    features_idx, features_values, pred_features,
                    alpha,
            )

            # Scores with modified z-score and running window
            modzscore_topology = modzscore(topology_loss, running_topology_losses)
            modzscore_features = modzscore(features_loss, running_features_losses)
            mod_zscore = (modzscore_topology.item() + modzscore_features.item())/2

        if topology_loss is not None:
            topology_loss_list.append(topology_loss.item())
        else:
            topology_loss_list.append(0.0)

        if features_loss is not None:
            features_loss_list.append(features_loss.item())
        else:
            features_loss_list.append(0.0)

        total_loss_list.append(loss.item())

        # Save result
        anomaly_score_modzscore.append(mod_zscore)
        topology_score_list.append(modzscore_topology.item())
        features_score_list.append(modzscore_features.item())

        #####################################################
        # Fine-tuning AFTER scoring
        #####################################################
        adapt = True

        # Optional: do not adapt on highly abnormal samples
        if score_threshold is not None:
            adapt = mod_zscore.item() < score_threshold

        if adapt:

            model.train()

            for _ in range(ft_steps):

                optimizer.zero_grad()

                pred_topology, pred_features = model(
                        features_idx, features_values, 
                        topology_idx, topology_values
                )

                ft_loss, _, _ = sample_loss(
                        topology_idx, topology_values, pred_topology, 
                        features_idx, features_values, pred_features,
                        alpha,
                )

                ft_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        #####################################################
        # Update loss data structure
        #####################################################
        if topology_loss is not None:
            running_topology_losses.append(topology_loss.detach())

            if len(running_topology_losses) > running_window_size:
                running_topology_losses.pop(0)
       
        if features_loss is not None:
            running_features_losses.append(features_loss.detach())

            if len(running_features_losses) > running_window_size:
                running_features_losses.pop(0)

    ##### DEBUG
    anom_times = [ix for ix, sample in enumerate(test_dataset) if sample['label'] == 1]
    if len(anom_times) == 0:
        print('Topology loss stats')
        print(f'- Min: {torch.tensor(topology_loss_list).min().item():.4f}')
        print(f'- Max: {torch.tensor(topology_loss_list).max().item():.4f}')
        print(f'- Std: {torch.tensor(topology_loss_list).std().item():.4f}')
        print('\nFeatures loss stats')
        print(f'- Min: {torch.tensor(features_loss_list).min().item():.4f}')
        print(f'- Max: {torch.tensor(features_loss_list).max().item():.4f}')
        print(f'- Std: {torch.tensor(features_loss_list).std().item():.4f}')
        print('\nAnomaly scores stats')
        print(f'- Min: {torch.tensor(anomaly_score_modzscore).min().item():.4f}')
        print(f'- Max: {torch.tensor(anomaly_score_modzscore).max().item():.4f}')
        print(f'- Std: {torch.tensor(anomaly_score_modzscore).std().item():.4f}')
    else:
        order = torch.argsort(torch.tensor(topology_loss_list), descending=True)
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(1, len(topology_loss_list) + 1)
        anomalies_ranks = ranks[anom_times]
        print(f'- Rank of anomalous windows in topology loss: {anomalies_ranks.tolist()} out of {len(topology_loss_list)}')

        order = torch.argsort(torch.tensor(features_loss_list), descending=True)
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(1, len(features_loss_list) + 1)
        anomalies_ranks = ranks[anom_times]
        print(f'- Rank of anomalous windows in features loss: {anomalies_ranks.tolist()} out of {len(features_loss_list)}')

        order = torch.argsort(torch.tensor(anomaly_score_modzscore), descending=True)
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(1, len(anomaly_score_modzscore) + 1)
        anomalies_ranks = ranks[anom_times]
        print(f'- Rank of anomalous windows in anomaly scores: {anomalies_ranks.tolist()} out of {len(anomaly_score_modzscore)}')

    labels = [sample['label'] for sample in test_dataset]
    if sum(labels) > 0:
        from sklearn.metrics import roc_auc_score, average_precision_score
        roc_auc_topo = roc_auc_score(labels, topology_score_list)
        pr_auc_topo = average_precision_score(labels, topology_score_list)
        roc_auc_feat = roc_auc_score(labels, features_score_list)
        pr_auc_feat = average_precision_score(labels, features_score_list)

        print(f'- ROC AUC of Z_A: {roc_auc_topo}')
        print(f'- PR AUC of Z_A: {pr_auc_topo}')
        print(f'- ROC AUC of Z_X: {roc_auc_feat}')
        print(f'- PR AUC of Z_X: {pr_auc_feat}')

    """
    import matplotlib.pyplot as plt
    plt.figure()
    plt.subplot(211)
    plt.title('Topology loss')
    plt.plot(topology_loss_list)
    for t in anom_times: plt.axvline(t, color='red', linestyle='--')
    plt.subplot(212)
    plt.title('Features loss')
    plt.plot(features_loss_list)
    for t in anom_times: plt.axvline(t, color='red', linestyle='--')

    plt.figure()
    plt.subplot(311)
    plt.title('Topology anomaly scores')
    plt.plot(topology_score_list)
    for t in anom_times: plt.axvline(t, color='red', linestyle='--')
    plt.subplot(312)
    plt.title('Features anomaly scores')
    plt.plot(features_score_list)
    for t in anom_times: plt.axvline(t, color='red', linestyle='--')
    plt.subplot(313)
    plt.title('Global anomaly scores')
    plt.plot(anomaly_score_modzscore)
    for t in anom_times: plt.axvline(t, color='red', linestyle='--')

    plt.show()
    """
    #### DEBUG

    return anomaly_score_modzscore


#####################################################
# Main program
#####################################################
def main():
    '''
    Codes relies heavily on toch.einsum which may show epsilon variations due to multithreading.
    For full reproducibility :
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    '''

    # Load config
    config = get_config()

    # Params
    seed = int(config['global']['seed'])

    test_dir = config['paths']['test_dir']
    model_weights_path = config['paths']['model_weights']
    score_file = config['paths']['score_file']

    model_cfg = config['model']
    loss_cfg = config['loss']
    ft_cfg = config['test_finetune']
    scoring_cfg = config['test_scoring']

    # Device
    device = get_device(config)

    # Dirs
    set_dir(os.path.dirname(score_file))

    # Reproducibility
    torch.manual_seed(seed)
    torch.sparse.check_sparse_tensor_invariants.enable()

    # Dataset
    dataset = WindowDataset(test_dir)

    # Data properties
    data_cfg = {
        'A_shape': dataset[0]['A'].shape,
        'X_shape': dataset[0]['X'].shape,
    }

    # Load
    test_loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_single,
    )

    # Load checkpoint
    checkpoint = torch.load(model_weights_path)

    # Recreate model
    model = MuTGN(data_cfg, model_cfg).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Load loss statistics
    topology_losses_list = checkpoint['topology_losses_list']
    features_losses_list = checkpoint['features_losses_list']

    """
    import matplotlib.pyplot as plt
    plt.figure()
    plt.subplot(211)
    plt.title('Val topology loss')
    plt.plot([x.item() for x in topology_losses_list])
    plt.subplot(212)
    plt.title('Val features loss')
    plt.plot([x.item() for x in features_losses_list])
    """

    # Compute anomaly scores
    anomaly_scores = test_model_finetune(
            model=model,
            test_dataset=test_loader,
            topology_losses_list=topology_losses_list, 
            features_losses_list=features_losses_list,
            device=device,
            loss_cfg=loss_cfg,
            ft_cfg=ft_cfg,
            scoring_cfg=scoring_cfg,
    )

    with open(score_file, "wb") as f:
        pickle.dump(anomaly_scores, f)


if __name__ == "__main__":
    main()
