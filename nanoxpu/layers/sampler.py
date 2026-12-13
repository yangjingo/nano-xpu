import torch
from torch import nn


def sample(logits, temperatures):
    greedy = temperatures <= 1e-10
    if bool(greedy.all()):
        return logits.argmax(dim=-1)
    return torch.where(greedy, logits.argmax(dim=-1), random_sample(logits, temperatures))


def random_sample(logits, temperatures):
    scale = torch.where(temperatures <= 1e-10, 1.0, temperatures)
    probs = torch.softmax(logits.float() / scale.unsqueeze(dim=1), dim=-1)
    return (probs / torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)


class Sampler(nn.Module):
    def __init__(self, *, eager=False):
        super().__init__()
        self.eager = eager

    @torch.compile
    def _compiled(self, logits, temperatures):
        greedy = temperatures <= 1e-10
        return torch.where(greedy, logits.argmax(dim=-1), random_sample(logits, temperatures))

    def forward(self, logits, temperatures):
        return sample(logits, temperatures) if self.eager else self._compiled(logits, temperatures)
