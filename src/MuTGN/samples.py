import torch

def topology_samples(sample):
    i_pos, j_pos, t_pos = sample['A'].indices()
    i_neg, j_neg, t_neg = sample['i_topo_neg'], sample['j_topo_neg'], sample['t_topo_neg']

    values_pos = sample['A'].values()
    values_neg = sample['values_topo_neg']
    
    pos_neg_idx = (
            torch.cat((i_pos, i_neg)), 
            torch.cat((j_pos, j_neg)),
            torch.cat((t_pos, t_neg)))
    pos_neg_values = torch.cat((values_pos, values_neg))
    return pos_neg_idx, pos_neg_values

def features_samples(sample):
    n_pos, t_pos = sample['X'].indices()
    features_values_pos = sample['X'].values()

    if features_values_pos.numel() > 0 and features_values_pos.shape[1] > 1:
        mean = features_values_pos.mean(dim=1, keepdim=True)
        std = features_values_pos.std(dim=1, keepdim=True)
        features_values_pos = (features_values_pos - mean)/(std + 1e-8)

    n_neg, t_neg = sample['n_feat_neg'], sample['t_feat_neg']
    features_values_neg = sample['values_feat_neg']
    pos_neg_idx = (
            torch.cat((n_pos, n_neg)), 
            torch.cat((t_pos, t_neg)))
    pos_neg_values = torch.cat([features_values_pos, features_values_neg], dim=0)
    return pos_neg_idx, pos_neg_values

