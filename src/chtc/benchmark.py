import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReLURegNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim, bias=True)
        self.output = nn.Linear(hidden_dim, 1, bias=False)
        self.relu   = nn.ReLU()

    def forward(self, x):
        z   = self.hidden(x)
        h   = self.relu(z)
        out = self.output(h)
        return out, z


def count_nonzero(model, eps=1e-6, incl_bias=True):
    """ℓ^0 path norm  Σ_k ||v_k w_k||_0  (Eq. 9)."""
    W = (torch.cat((model.hidden.weight, model.hidden.bias[:, None]), dim=1)
         if incl_bias else model.hidden.weight)
    V = model.output.weight.view(-1, 1)
    return int((W * V).abs().gt(eps).sum().item())


def count_active_neurons(model, eps=1e-6, incl_bias=True):
    """Number of neurons k where v_k w_k ≠ 0."""
    W = (torch.cat((model.hidden.weight, model.hidden.bias[:, None]), dim=1)
         if incl_bias else model.hidden.weight)
    V = model.output.weight.view(-1, 1)
    return int(((W * V).abs().gt(eps).any(dim=1)).sum().item())


def compute_benchmark_sparsity(
    X, y, N, d,
    K=None,
    p=0.4,
    gamma=0.01,
    lambda_reg=0.005,
    num_epochs=None,
    eps=1e-6,
    incl_bias=True,
    seed=None,
    verbose=False,
):
    if K is None:
        K = N
    if num_epochs is None:
        num_epochs = 5_000 if (N <= 20 and d <= 20) else 100_000

    x_tr = torch.from_numpy(X).float() if isinstance(X, np.ndarray) else X.float()
    y_tr = torch.from_numpy(y).float() if isinstance(y, np.ndarray) else y.float()
    if y_tr.ndim == 1:
        y_tr = y_tr.unsqueeze(1)

    criterion = nn.MSELoss()

    torch.manual_seed(seed)
    model = ReLURegNet(d, K)
    opt   = optim.Adam(model.parameters(), lr=gamma)

    for epoch in range(1, num_epochs + 1):
        prev_V = model.output.weight.view(-1, 1).clone()
        prev_W = (torch.cat((model.hidden.weight,
                             model.hidden.bias[:, None]), dim=1).clone()
                  if incl_bias else model.hidden.weight.clone())

        opt.zero_grad()
        y_pred, _ = model(x_tr)
        criterion(y_pred, y_tr).backward()
        opt.step()

        # reweighted ℓ^1 proximal update
        if epoch > 5:
            prev_prod = prev_V * prev_W
            C = lambda_reg * gamma * p * prev_prod.abs().pow(p - 1)

            new_V = model.output.weight.view(-1, 1)
            new_W = (torch.cat((model.hidden.weight,
                                model.hidden.bias[:, None].data.clone()), dim=1)
                     if incl_bias else model.hidden.weight)

            new_prod = new_V * new_W
            sign = new_prod.sign()
            mag  = new_prod.abs()
            u    = torch.where(mag <= C, torch.zeros_like(new_prod),
                               new_prod - C * sign)

            u_norms = torch.linalg.vector_norm(u, dim=1, ord=2)
            mask    = u_norms >= eps
            den     = torch.sqrt(u_norms).masked_fill(~mask, 1.0)
            u_div   = (u.abs() / den[:, None]).masked_fill(~mask[:, None], 0.0)

            model.output.weight.data = (
                torch.sqrt(u_norms).reshape(model.output.weight.data.shape)
                * model.output.weight.data.sign()
            )
            if incl_bias:
                model.hidden.weight.data = (
                    u_div[:, :-1].reshape(model.hidden.weight.data.shape)
                    * model.hidden.weight.data.sign()
                )
                model.hidden.bias.data = (
                    u_div[:, -1].reshape(model.hidden.bias.data.shape)
                    * model.hidden.bias.data.sign()
                )
            else:
                model.hidden.weight.data = (
                    u_div.reshape(model.hidden.weight.data.shape)
                    * model.hidden.weight.data.sign()
                )

    with torch.no_grad():
        y_pred, _ = model(x_tr)
        mse = criterion(y_pred, y_tr).item()

    sparsity       = count_nonzero(model, eps, incl_bias)
    active_neurons = count_active_neurons(model, eps, incl_bias)

    if verbose:
        print(f"  p={p}: sparsity={sparsity}, active={active_neurons}, mse={mse:.2e}")

    # MIP normalises v_k ∈ {-1,+1}, so bounds are on |v_k w_{k,i}| and |v_k b_k|
    with torch.no_grad():
        W   = model.hidden.weight.detach()
        b   = model.hidden.bias.detach()
        v   = model.output.weight.detach().view(-1)
        av  = v.abs()
        w_bound = float((W * av[:, None]).abs().max().item())
        b_bound = float((b * av).abs().max().item())
        max_v   = float(av.max().item())

    if verbose:
        print(f"  w_bound={w_bound:.4f}, b_bound={b_bound:.4f}")

    return {
        'best_sparsity':       sparsity,
        'best_active_neurons': active_neurons,
        'best_mse':            mse,
        'w_bound':             w_bound,
        'b_bound':             b_bound,
        'max_v_original':      max_v,
        'best_model':          model,
    }
