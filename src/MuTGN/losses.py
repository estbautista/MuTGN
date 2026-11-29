import torch
from samples import topology_samples, features_samples
from data import move_sample_to_device

def sample_loss(topology_idx, topology_values, pred_topology, 
                features_idx, features_values, pred_features,
                alpha):
 
    device = topology_values.device
    # Topology loss
    if topology_idx[0].numel() > 0:
        denom = torch.max(torch.tensor(1, device=device), torch.sum(topology_values ** 2))
        topology_loss = torch.sum((topology_values - pred_topology) ** 2) / denom
    else:
        topology_loss = None

    # Feature loss
    if features_idx[0].numel() > 0:
        denom = torch.max(torch.tensor(1, device=device), torch.sum(features_values ** 2))
        features_loss = torch.sum((features_values - pred_features) ** 2) / denom
    else:
        features_loss = None

    if topology_loss == None: loss = features_loss
    elif features_loss == None: loss = topology_loss
    else: loss = alpha*topology_loss + (1-alpha)*features_loss

    return loss, topology_loss, features_loss


def loss_stats(model, val_dataset, alpha, device):

    # Get losses
    model.eval()
    topology_losses = []
    feature_losses = []
    with torch.no_grad():
        for ix, sample in enumerate(val_dataset):
            # Move sample to device
            sample = move_sample_to_device(sample, device)

            # Topology sample set
            topology_idx, topology_values = topology_samples(sample)

            # Features sample set
            features_idx, features_values = features_samples(sample)

            # Next instance if not sampled indices
            if features_idx[0].numel() == 0 and topology_idx[0].numel() == 0: continue

            # Prediction
            pred_topology, pred_features = model(features_idx, features_values, topology_idx, topology_values)

            # Loss
            loss, loss_topology, loss_features = sample_loss(
                    topology_idx, topology_values, pred_topology, 
                    features_idx, features_values, pred_features,
                    alpha,
            )

            if loss_topology is not None:
                topology_losses.append( loss_topology )
            if loss_features is not None:
                feature_losses.append( loss_features )
             
    return topology_losses, feature_losses
