import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from model_20260817_2315 import MuTGN
from torchinfo import summary
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import random_split

#####################################################
# Helpers
#####################################################
from config import get_config, set_dir, get_device
from data import WindowDataset, collate_single, move_sample_to_device
from samples import topology_samples, features_samples
from losses import sample_loss, loss_stats 

#####################################################
# Training loop
#####################################################
def train_model(
        model,
        train_dataset,
        val_dataset,
        device,
        train_cfg,
        loss_cfg,
        early_stop_cfg,
        log_dir):

    # Train config
    learning_rate   = float(train_cfg['lr'])
    epochs          = int(train_cfg['epochs'])
    batch_size      = min(len(train_dataset), int(train_cfg['batch_size']))

    # Loss config
    alpha = float(loss_cfg['alpha'])

    # Early stop config
    patience        = int(early_stop_cfg['patience'])
    min_delta       = float(early_stop_cfg['min_delta'])

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Tracking
    train_losses = []
    val_losses = []
 
    # Early stopping
    best_val = float('inf')
    early_stopper = EarlyStopping(patience=patience, min_delta=min_delta)

    # Log training
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    final_path = Path(log_dir) / run_id
    writer = SummaryWriter(log_dir=str(final_path))

    # Train over the epochs 
    for epoch in range(epochs):
        train_loss = 0.0
        val_loss = 0.0
        valid_batch = 0

        topology_train_losses = []
        features_train_losses = []
        topology_val_losses = []
        features_val_losses = []

        model.train()
        optimizer.zero_grad()
        for ix, sample in enumerate(train_dataset):
            # Move sample to device
            sample = move_sample_to_device(sample, device)
 
            # Get train sample
            topology_idx, topology_values = topology_samples(sample)
            features_idx, features_values = features_samples(sample)

            # Skip sample if there are no positive nor negative samples
            if topology_idx[0].numel() == 0 and features_idx[0].numel() == 0: 
                continue
            else:
                valid_batch += 1

            # Prediction
            pred_topology, pred_features = model(features_idx, features_values, topology_idx, topology_values)
                     
            # Topology loss                
            loss, topology_loss, features_loss = sample_loss(
                    topology_idx, topology_values, pred_topology, 
                    features_idx, features_values, pred_features,
                    alpha,
            )
            (loss / batch_size).backward()
            train_loss += loss.item()

            if topology_loss is not None:
                topology_train_losses.append( topology_loss.item() )
            if features_loss is not None:
                features_train_losses.append( features_loss.item() )
             
            ### DEBUG
            """
            if ix == 10:
                import matplotlib.pyplot as plt 
                plt.figure()
                plt.subplot(211)
                plt.title('Train')
                plt.plot( topology_values.detach().cpu().numpy() )
                plt.plot( pred_topology.detach().cpu().numpy() )
                plt.subplot(212)
                plt.title('feat loss: ' + str(features_loss.item()) + ' | topo loss: ' + str(topology_loss.item()) )
                plt.plot( features_values[:,0].detach().cpu().numpy() )
                plt.plot( pred_features[:,0].detach().cpu().numpy() )
            """
            ### DEBUG

            # Log weights
            if ix == len(train_dataset) - 1:
                for name, param in model.named_parameters():
                    grad = param.grad
                    if grad is None: continue
                    grad = grad.detach()
                    if not torch.isfinite(grad).all(): continue
                    writer.add_histogram(f"gradients/{name}", grad.cpu(), epoch)

            # Update weights
            if (ix + 1) % batch_size == 0 or (ix + 1) == len(train_dataset):
                if valid_batch > 0: optimizer.step()
                optimizer.zero_grad()
                valid_batch = 0


        # Evaluate generalization
        model.eval()
        valid_val = 0
        with torch.no_grad():
            for ix, sample in enumerate(val_dataset):
                # Move sample to device
                sample = move_sample_to_device(sample, device)

                # Get val sample 
                topology_idx, topology_values = topology_samples(sample)
                features_idx, features_values = features_samples(sample)

                # Skip sample if there are no positive nor negative samples
                if topology_idx[0].numel() == 0 and features_idx[0].numel() == 0: 
                    continue
                else:
                    valid_val += 1

                # Prediction
                pred_topology, pred_features = model(features_idx, features_values, topology_idx, topology_values)

                # Loss
                loss, topology_loss, features_loss = sample_loss(
                        topology_idx, topology_values, pred_topology, 
                        features_idx, features_values, pred_features,
                        alpha,
                )
                val_loss += loss.item()

                if topology_loss is not None:
                    topology_val_losses.append( topology_loss.item() )
                if features_loss is not None:
                    features_val_losses.append( features_loss.item() )

                ### DEBUG
                """
                import matplotlib.pyplot as plt 
                if ix == 1:
                    plt.figure()
                    plt.subplot(211)
                    plt.title('Val')
                    plt.plot( topology_values.detach().cpu().numpy() )
                    plt.plot( pred_topology.detach().cpu().numpy() )
                    plt.subplot(212)
                    plt.title('feat loss: ' + str(features_loss.item()) + ' | topo loss: ' + str(topology_loss.item()) )
                    plt.plot( features_values[:,0].detach().cpu().numpy() )
                    plt.plot( pred_features[:,0].detach().cpu().numpy() )
                    
                    plt.show()
                """
                ### DEBUG

        if valid_val > 0 : val_loss /= valid_val
        else: val_loss = float('inf')

        # Early stop
        if early_stopper.step(val_loss, model):
            print(f"Early stopping at epoch {epoch}. Best val: {early_stopper.best:.6f}")
            break                    

        print(f'epoch: {epoch}')
        table_train_loss = train_loss / len(train_dataset)
        table_val_loss = val_loss
        table_train_topo_loss = sum(topology_train_losses)/len(topology_train_losses)
        table_train_feat_loss = sum(features_train_losses)/len(features_train_losses)
        table_val_topo_loss = sum(topology_val_losses)/len(topology_val_losses)
        table_val_feat_loss = sum(features_val_losses)/len(features_val_losses)

        print('|               | Topology loss         | Features loss         | Loss          |')
        print('|---------------|-----------------------|-----------------------|---------------|')
        print(f'| Train         | {table_train_topo_loss:.4f}                | {table_train_feat_loss:.4f}                | {table_train_loss:.4f}        |')
        print(f'| Val           | {table_val_topo_loss:.4f}                | {table_val_feat_loss:.4f}                | {table_val_loss:.4f}        |')

        ### DEBUG
        """
        plt.figure()
        plt.subplot(411)
        plt.title('Train and feature losses')
        plt.plot( topology_train_losses )
        plt.subplot(412)
        plt.plot( features_train_losses )
        plt.subplot(413)
        plt.plot( topology_val_losses )
        plt.subplot(414)
        plt.plot( features_val_losses )
        plt.show()
        """
        ### DEBUG

    if early_stopper.best_state is not None:
        model.load_state_dict(early_stopper.best_state)

    return model


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.num_bad = 0
        self.best_state = None

    def step(self, val_loss, model):
        # improvement means val_loss < best - min_delta
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.num_bad = 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False  # don't stop
        else:
            self.num_bad += 1
            return self.num_bad >= self.patience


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
    log_dir = config['paths']['log_dir']

    model_cfg = config['model']
    train_cfg = config['training']
    loss_cfg = config['loss']
    early_stop_cfg = config['early_stop']

    # Device
    device = get_device(config)

    # Dirs 
    set_dir( os.path.dirname(model_weights_path) )
    set_dir( os.path.dirname(log_dir) )
 
    # Reproducibility
    g = torch.Generator()
    g.manual_seed(seed)
    torch.manual_seed(seed)
    torch.sparse.check_sparse_tensor_invariants.enable()

    # Dataset
    dataset = WindowDataset(train_dir)

    # Data properties
    data_cfg = {
        'A_shape': dataset[0]['A'].shape,
        'X_shape': dataset[0]['X'].shape,
    }
   
    # Split train - val
    train_size = int(len(dataset) * (1 - val_ratio))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=g
    )

    print('Train size: ' + str(len(train_dataset)) + ' | Val size: ' + str(len(val_dataset)) )
    print('Train config: ', train_cfg, model_cfg)

    # Load
    train_loader = DataLoader(
            train_dataset,
            batch_size = 1,
            shuffle = True,
            num_workers = 0,
            collate_fn = collate_single,
            generator = g,
    )

    val_loader = DataLoader(
            val_dataset,
            batch_size = 1,
            shuffle = False,
            num_workers = 0,
            collate_fn = collate_single,
            generator = g,
    )

    # Initialize model
    model = MuTGN(data_cfg, model_cfg).to(device)

    # Train model
    trained_model = train_model(
            model = model,
            train_dataset = train_loader,
            val_dataset = val_loader,
            device = device,
            train_cfg = train_cfg,
            loss_cfg = loss_cfg,
            early_stop_cfg = early_stop_cfg,
            log_dir = log_dir,
    )

    # get validation set losses
    alpha = float(loss_cfg['alpha'])
    topology_losses_list, features_losses_list = loss_stats(model, val_dataset, alpha, device)

    checkpoint = {
            "model_state_dict": trained_model.state_dict(),
            "topology_losses_list": topology_losses_list,
            "features_losses_list": features_losses_list,
            }

    torch.save(checkpoint, model_weights_path)
    print('Training finished')

if __name__ == "__main__":
    main()
