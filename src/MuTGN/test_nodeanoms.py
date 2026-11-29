import torch
import os
import glob
import argparse
import yaml
import pickle
import torch.nn as nn
import torch.nn.functional as F
from model import MuTGN
from torch.utils.data import Dataset, DataLoader

#####################################################
# Helper functions 
#####################################################
def topology_samples(sample):
    i_pos, j_pos, t_pos = sample['A'].indices()
    i_neg, j_neg, t_neg = sample['i_neg'], sample['j_neg'], sample['t_neg']
    values_pos = sample['A'].values()
    values_neg = sample['values_neg']
    pos_neg_idx = (
            torch.cat((i_pos, i_neg)), 
            torch.cat((j_pos, j_neg)),
            torch.cat((t_pos, t_neg))
            )
    pos_neg_values = torch.cat((values_pos, values_neg))
    return pos_neg_idx, pos_neg_values

def features_samples(sample):
    features_idx = sample['X'].indices()
    features_values = sample['X'].values()

    nodes_labels = features_values[:,0].to(torch.long)
    features_vector = features_values[:,1:]
    mean = features_vector.mean(dim=1, keepdim=True)
    std = features_vector.std(dim=1, keepdim=True)
    features_norm = (features_vector - mean)/(std + 1e-8)

    return features_idx, features_norm, nodes_labels


def test_model(model, test_dataset, topology_mean, topology_std, features_mean, features_std):

    anomaly_score_list = []
    loss_list = []
    label_list = []

    nodes_anom_list = []
    nodes_gt = []

    scores_topology_nodes = []
    labels_topology_nodes = []

    model.eval()
    with torch.no_grad():
        for ix, sample in enumerate(test_dataset):

            # Samples
            topology_idx, topology_values = topology_samples(sample)
            features_idx, features_values, nodes_labels = features_samples(sample)

            if features_idx[0].numel() == 0 or topology_idx[0].numel() == 0: 
                continue

            # Inference
            to_print = False
            if sample['label'] == 1: to_print = False
            pred_topology, pred_features = model(features_idx, features_values, topology_idx, topology_values, to_print)

            # Loss
            loss_topology = torch.sum((topology_values - pred_topology)**2)/torch.sum(topology_values**2)
            loss_features = torch.sum((features_values - pred_features)**2)/torch.sum(features_values**2)

            # Node anomalies
            loss_nodes = torch.sum((features_values - pred_features)**2, dim=1)/(torch.sum(features_values**2, dim=1) + 1e-8)
            nodes_anom_list += loss_nodes.tolist()
            nodes_gt += nodes_labels.tolist()

            # Topology contribution
            node_topology_error = dict()
            node_topology_count = dict()
            node_topology_label = dict()
            ts_node_labels = {(int(ts), int(node)): nodes_labels[i].item() for i, (node,ts) in enumerate(zip(features_idx[0], features_idx[1])) } 
            src, dst, ts = topology_idx
            for i in range(len(src)):
                if topology_values[i] == 0: continue
                key_src = (int(ts[i]), int(src[i]))
                key_dst = (int(ts[i]), int(dst[i]))

                if key_src not in node_topology_error: node_topology_error[key_src] = 0
                if key_dst not in node_topology_error: node_topology_error[key_dst] = 0
                if key_src not in node_topology_count: node_topology_count[key_src] = 0
                if key_dst not in node_topology_count: node_topology_count[key_dst] = 0
                if key_src not in node_topology_label: node_topology_label[key_src] = 0
                if key_dst not in node_topology_label: node_topology_label[key_dst] = 0

                node_topology_error[key_src] += (topology_values[i] - pred_topology[i])**2 
                node_topology_count[key_src] += 1
                node_topology_error[key_dst] += (topology_values[i] - pred_topology[i])**2 
                node_topology_count[key_dst] += 1

                if key_src in ts_node_labels:
                    node_topology_label[key_src] = ts_node_labels[key_src]
                if key_dst in ts_node_labels:
                    node_topology_label[key_dst] = ts_node_labels[key_dst]
            
            for key in node_topology_error:
                tmp_loss = node_topology_error[key] / node_topology_count[key]
                scores_topology_nodes.append( tmp_loss.item() )
                labels_topology_nodes.append( node_topology_label[key] )

            # Score of topology
            score_topology = (loss_topology - topology_mean)/(topology_std + 1e-8)

            # Score of features
            score_features = (loss_features - features_mean)/(features_std + 1e-8)

            anomaly_score = (score_topology + score_features)/2
            anomaly_score_list.append(anomaly_score.item())
            loss_list.append( 0.5*loss_topology.item() + 0.5*loss_features.item() )
            label_list.append( sample['label'] )

            print('ix : ' + str(ix) + ' | label: ' + str(sample['label']) + ' | anom score: ' + str(anomaly_score.item()) + ' | topology: ' + str(score_topology.item()) + ' | features: '+ str(score_features.item()))
             
    pos = [k for k, a in enumerate(label_list) if a != 0]
    sorted_vals = sorted(set(anomaly_score_list), reverse=True)
    value_to_rank = {v: r+1 for r, v in enumerate(sorted_vals)}
    ranks = {k: value_to_rank[anomaly_score_list[k]] for k in pos}
    print('Rank position : ', ranks)

    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(label_list, anomaly_score_list)
    print('AUC of model: ', auc)

    auc_nodes = roc_auc_score(nodes_gt, nodes_anom_list)
    print('AUC of nodes: ', auc_nodes)

    auc_nodes_topo = roc_auc_score(labels_topology_nodes, scores_topology_nodes)
    print('AUC of nodes topo: ', auc_nodes_topo)

    print('number of anomalies in nodes : ', sum(labels_topology_nodes))

    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(scores_topology_nodes)
    for i in range(len(labels_topology_nodes)):
        if labels_topology_nodes[i] == 1:
            plt.axvspan(i, i, color="red", alpha=0.3)
    plt.show()
    return anomaly_score_list
    
class WindowDataset(Dataset):
    def __init__(self, folder):
        self.files = sorted(glob.glob(os.path.join(folder, "window_*.pt")))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        sample = torch.load(self.files[idx], map_location="cpu")
        return sample

def collate_single(batch):
    return batch[0]

def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    return config

def set_dir(path):
    if os.path.exists(path):
        return
    else:
        os.makedirs(path)
        return

#####################################################
# Main program
#####################################################
def main():
    
    # Load config
    config = get_config()

    seed = config['global']['seed']
    layer_dims = [tuple(p) for p in config['mutgn']['layer_dims']]
    test_dir = config['data']['test_dir']
    model_weights_path = config['mutgn']['model_weights_path']
    score_file_path = config['mutgn']['score_file_path']
    embed_dim = int(config['mutgn']['embed_dim'])

    # Dirs
    set_dir( os.path.dirname(score_file_path) )

    # Reproducibility
    torch.manual_seed(seed)
    '''
    Codes relies heavily on toch.einsum which may show epsilon variations due to multithreading.
    For full reproducibility :
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    '''

    # Dataset
    dataset = WindowDataset(test_dir)
    test_loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_single)

    # Load checkpoint
    checkpoint = torch.load(model_weights_path)

    # Recreate model
    x_rows, x_cols, x_feat = test_loader.dataset[0]['X'].shape
    model = MuTGN(
        X_size = (x_rows, x_cols, x_feat-1),
        A_size = test_loader.dataset[0]['A'].shape,
        layer_dims=layer_dims,
        embed_dim = embed_dim)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Load loss statistics
    topology_mean = checkpoint['loss_topology_mean']
    topology_std = checkpoint['loss_topology_std']
    features_mean = checkpoint['loss_features_mean']
    features_std = checkpoint['loss_features_std']

    # Compute anomaly scores
    anomaly_scores = test_model(model, test_loader, topology_mean, topology_std, features_mean, features_std)     

    with open(score_file_path, "wb") as f:
        pickle.dump(anomaly_scores, f)

    print('MuTGN test set: done')

if __name__ == "__main__":
    main()
