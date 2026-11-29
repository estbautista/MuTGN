import torch

def zscore(curr_value, history_list, eps=1e-8):
    if curr_value is None: return torch.tensor(0.0)
    hist_tensor = torch.stack(history_list)
    hist_mean = hist_tensor.mean()
    hist_std = hist_tensor.std()
 
    return (curr_value - hist_mean)/(hist_std + eps)

def modzscore(curr_value, history_list, eps=1e-8):
    if curr_value is None: return torch.tensor(0.0)
    hist_tensor = torch.stack(history_list)
    hist_median = hist_tensor.median()
    hist_mad = torch.median(torch.abs(hist_tensor - hist_median))

    return (curr_value - hist_median)/(1.4826 * hist_mad + eps)
