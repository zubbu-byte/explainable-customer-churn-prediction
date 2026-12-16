import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BayesianLinear(nn.Module):
    """Variational Bayesian linear layer using Bayes-by-Backprop."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight_mu, mean=0.0, std=0.1)
        nn.init.constant_(self.weight_rho, -5.0)
        nn.init.normal_(self.bias_mu, mean=0.0, std=0.1)
        nn.init.constant_(self.bias_rho, -5.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_sigma = F.softplus(self.weight_rho)
        bias_sigma = F.softplus(self.bias_rho)
        weight = self.weight_mu + weight_sigma * torch.randn_like(weight_sigma)
        bias = self.bias_mu + bias_sigma * torch.randn_like(bias_sigma)
        return F.linear(x, weight, bias)

    def kl_divergence(self) -> torch.Tensor:
        """Closed-form KL(N(mu, sigma^2) || N(0, 1)) summed over weights and biases."""
        w_sigma = F.softplus(self.weight_rho)
        b_sigma = F.softplus(self.bias_rho)
        kl_w = 0.5 * torch.sum(
            w_sigma.pow(2) + self.weight_mu.pow(2) - 1.0 - 2.0 * torch.log(w_sigma + 1e-8)
        )
        kl_b = 0.5 * torch.sum(
            b_sigma.pow(2) + self.bias_mu.pow(2) - 1.0 - 2.0 * torch.log(b_sigma + 1e-8)
        )
        return kl_w + kl_b


class BayesianChurnNet(nn.Module):
    """MLP Bayesian Neural Network (in -> 64 -> 32 -> 1) outputting churn logits."""

    def __init__(self, in_features: int, hidden1: int = 64, hidden2: int = 32):
        super().__init__()
        self.in_features = in_features
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.fc1 = BayesianLinear(in_features, hidden1)
        self.fc2 = BayesianLinear(hidden1, hidden2)
        self.fc3 = BayesianLinear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h).squeeze(-1)

    def kl_divergence(self) -> torch.Tensor:
        return self.fc1.kl_divergence() + self.fc2.kl_divergence() + self.fc3.kl_divergence()

    @torch.no_grad()
    def predict_mc(
        self, x: np.ndarray | torch.Tensor, n_samples: int = 100, seed: int = 42
    ) -> dict[str, np.ndarray]:
        """Run T stochastic forward passes with fixed seed and return probability stats."""
        if isinstance(x, np.ndarray):
            x_tensor = torch.from_numpy(np.atleast_2d(x).astype(np.float32))
        else:
            x_tensor = x.float()
            if x_tensor.ndim == 1:
                x_tensor = x_tensor.unsqueeze(0)

        self.eval()
        preds = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for _ in range(n_samples):
                logits = self.forward(x_tensor)
                preds.append(torch.sigmoid(logits).cpu().numpy())

        stacked = np.stack(preds, axis=0)
        mean_prob = np.mean(stacked, axis=0)
        std_prob = np.std(stacked, axis=0)
        ci_low = np.percentile(stacked, 2.5, axis=0)
        ci_high = np.percentile(stacked, 97.5, axis=0)
        return {
            "mean": mean_prob,
            "std": std_prob,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }


def save_bnn(model: BayesianChurnNet, path) -> None:
    """Save BNN state_dict and architecture config."""
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_features": model.in_features,
            "hidden1": model.hidden1,
            "hidden2": model.hidden2,
        },
        path,
    )


def load_bnn(path) -> BayesianChurnNet:
    """Load BNN model from checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = BayesianChurnNet(
        in_features=int(ckpt["in_features"]),
        hidden1=int(ckpt["hidden1"]),
        hidden2=int(ckpt["hidden2"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
