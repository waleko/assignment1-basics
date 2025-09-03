import math
from collections.abc import Iterable
from collections.abc import Callable

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn


def cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    inputs -= torch.max(inputs, dim=-1, keepdim=True)[0]
    log_probs = inputs - torch.logsumexp(inputs, dim=-1, keepdim=True)
    return -log_probs[torch.arange(log_probs.shape[0]), targets].mean()

def total_norm(tensor: Tensor) -> float:
    if tensor.ndim == 0:
        return tensor.item()
    elif tensor.ndim == 1:
        return torch.linalg.vector_norm(tensor)
    elif tensor.ndim == 2:
        norms = torch.linalg.vector_norm(tensor, dim=-1)
        return torch.linalg.vector_norm(norms)
    else:
        raise ValueError(f"ndim={tensor.ndim} > 2 not supported")

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    eps = 1e-6
    grads = [p.grad for p in parameters if p.grad is not None]
    norms = [torch.norm(grad) for grad in grads]
    l2 = sum(v ** 2 for v in norms) ** 0.5

    clip_coef = min(1, max_l2_norm / (l2 + eps))
    for grad in grads:
        grad *= clip_coef

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, *, lr: float, betas: tuple[float, float], eps: float, weight_decay: float):
        super().__init__(params, {"lr": lr, "beta1": betas[0], "beta2": betas[1], "eps": eps, "lambda": weight_decay})
        self.lr = lr
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.eps = eps
        self.lambda_ = weight_decay

        # m_dict = {}
        # v_dict = {}
        # for i, group in enumerate(self.param_groups):
        #     for j, p in enumerate(group["params"]):
        #         m_dict[f'{i}:{j}'] = torch.zeros_like(p.data)
        #         v_dict[f'{i}:{j}'] = torch.zeros_like(p.data)
        # self.m = nn.ParameterDict(m_dict)
        # self.v = nn.ParameterDict(v_dict)

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 1) # Get iteration number from the state, or initial value.
                m = state.get("m", torch.zeros_like(p.data))
                v = state.get("v", torch.zeros_like(p.data))

                grad = p.grad.data # Get the gradient of loss with respect to p.
                m = self.beta1 * m + (1 - self.beta1) * grad
                v = self.beta2 * v + (1 - self.beta2) * grad * grad

                a_t = self.lr * math.sqrt(1 - self.beta2 ** t) / (1 - self.beta1 ** t)

                p.data -= a_t * m / (torch.sqrt(v) + self.eps)
                p.data -= self.lr * self.lambda_ * p.data

                state["t"] = t + 1
                state["m"] = m
                state["v"] = v
        return loss

def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int):
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    if it > cosine_cycle_iters:
        return min_learning_rate
    return min_learning_rate + 0.5 * (1 + math.cos((it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi)) * (max_learning_rate - min_learning_rate)