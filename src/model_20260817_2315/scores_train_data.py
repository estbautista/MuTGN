import torch
import os
import copy
import pickle
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from model_20260817_2315 import MuTGN
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.data import random_split

#####################################################
# Helpers
#####################################################
from config import get_config, set_dir, get_device
from data import WindowDataset, collate_single, move_sample_to_device
from samples import topology_samples, features_samples
from scoring import zscore, modzscore
from losses import sample_loss, loss_stats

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
        scoring_cfg):

    # Loss config
    alpha = float(loss_cfg['alpha'])

    # Finetune config
    running_window_size = int(scoring_cfg['window_size'])
    ft_lr = float(scoring_cfg['lr'])
    ft_steps = int(scoring_cfg['steps'])
    score_threshold = scoring_cfg['score_threshold']

    # Data structures
    anomaly_score_modzscore = []
    topology_loss_list = []
    features_loss_list = []
    total_loss_list = []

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
            mod_zscore = (modzscore_topology + modzscore_features) / 2            

        if topology_loss is not None:
            topology_loss_list.append(topology_loss)
        if features_loss is not None:
            features_loss_list.append(features_loss)

        total_loss_list.append(loss.item())
        anomaly_score_modzscore.append(mod_zscore.item())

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
   
    #### DEBUG
    import matplotlib.pyplot as plt
    plt.figure()
    plt.subplot(311)
    plt.title('topology loss')
    plt.plot([x.item() for x in val_topology_losses], label='original')
    plt.plot([x.item() for x in topology_loss_list], label='tuned')
    plt.legend()
    plt.subplot(312)
    plt.title('features loss')
    plt.plot([x.item() for x in val_features_losses])
    plt.plot([x.item() for x in features_loss_list])
    plt.subplot(313)
    plt.title('total loss')
    plt.plot(total_loss_list)
    plt.show()
    #### DEBUG

    print('------------------------------------------')
    print('Avg val_topo_loss with finetuning: ', torch.stack(topology_loss_list).mean())
    print('Avg val_feat_loss with finetuning: ', torch.stack(features_loss_list).mean())
    print('Avg val_loss with finetuning: ', torch.tensor(total_loss_list).mean())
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
    val_ratio = float(config['global']['val_ratio'])

    train_dir = config['paths']['train_dir']
    model_weights_path = config['paths']['model_weights']

    model_cfg = config['model']
    loss_cfg = config['loss']
    scoring_cfg = config['scoring_params']

    # Device
    device = get_device(config)

    # Reproducibility
    g = torch.Generator()
    g.manual_seed(seed)
    torch.manual_seed(seed)
    torch.sparse.check_sparse_tensor_invariants.enable()

    # Dataset
    train_val_dataset = WindowDataset(train_dir)

    # Data properties
    data_cfg = {
        'A_shape': train_val_dataset[0]['A'].shape,
        'X_shape': train_val_dataset[0]['X'].shape,
    }

    # Split train - val
    train_size = int(len(train_val_dataset) * (1 - val_ratio))
    val_size = len(train_val_dataset) - train_size

    train_dataset, val_dataset = random_split(
        train_val_dataset,
        [train_size, val_size],
        generator=g
    )

    val_dataset = Subset(
        train_val_dataset,
        sorted(val_dataset.indices)
    )

    # Load
    train_loader = DataLoader(
            train_dataset,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_single,
            generator=g,
    )

    val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_single,
            generator=g,
    )

    # Load checkpoint
    checkpoint = torch.load(model_weights_path)

    # Recreate model
    model = MuTGN(data_cfg, model_cfg).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
 
    # Val losses
    alpha = float(loss_cfg['alpha'])
    val_topo_loss_noft, val_feat_loss_noft = loss_stats(model, val_dataset, alpha, device) 
    print('-------------------------------')
    print('Avg val_topo_loss without finetuning: ', torch.stack(val_topo_loss_noft).mean())
    print('Avg val_feat_loss without finetuning: ', torch.stack(val_feat_loss_noft).mean())

    # Compute anomaly scores
    anomaly_scores = test_model_finetune(
            model=model,
            test_dataset=val_loader,
            topology_losses_list=val_topo_loss_noft, 
            features_losses_list=val_feat_loss_noft,
            device=device,
            loss_cfg=loss_cfg,
            scoring_cfg=scoring_cfg,
    )

    print('------------------------------------------')
    print(f'score sum: {sum(anomaly_scores)}')

    print('MuTGN scores on train data: done')


if __name__ == "__main__":
    main()
