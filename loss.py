import torch

def get_nearest_neighbors(means3d, k=40, batch_size=1000):
    N = means3d.shape[0]

    nearest_indices = torch.zeros((N, k), dtype=torch.long, device=means3d.device)

    for i in range(0, N, batch_size):
        end = min(i + batch_size, N)

        batch_query = means3d[i:end]

        dists = torch.cdist(batch_query, means3d)

        _, indices = torch.topk(dists, k=k + 1, dim=1, largest=False)

        nearest_indices[i:end] = indices[:, 1:]

    return nearest_indices

def compute_rigidity_loss(delta, nearest_indices):
    neighbor_deltas = delta[nearest_indices]

    diff = delta.unsqueeze(1) - neighbor_deltas

    loss = torch.mean(torch.sum(diff ** 2, dim=-1))

    return loss

def compute_jsd_regularization(deformed_xyz, initial_mean, initial_var):
    current_mean = deformed_xyz.mean(dim=0)
    current_var = deformed_xyz.var(dim=0, unbiased=False)

    mu0, gamma0 = initial_mean, initial_var
    mut, gammat = current_mean, current_var

    term1 = 0.5 * torch.log(gamma0 + gammat)
    term2 = -0.25 * torch.log(gamma0)
    term3 = -0.25 * torch.log(gammat)
    term4 = 0.25 * (mut - mu0)**2 / (gamma0 + gammat)

    loss_per_axis = term1 + term2 + term3 + term4
    loss = loss_per_axis.sum()

    return loss