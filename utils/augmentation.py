from typing import Tuple, Optional, Dict

import torch


def _word_dropout(inputs: torch.Tensor, lengths: torch.Tensor, p: float, unk_idx: int = 1) -> torch.Tensor:
    if p <= 0:
        return inputs
    device = inputs.device
    batch, max_len = inputs.shape
    # Build mask for valid positions
    arange = torch.arange(max_len, device=device)[None, :]
    valid = arange < lengths[:, None]
    # Bernoulli mask for dropout on valid positions
    drop_mask = (torch.rand_like(inputs, dtype=torch.float, device=device) < p) & valid
    # Replace dropped tokens with <unk>
    out = inputs.clone()
    out[drop_mask] = unk_idx
    return out


def _random_swap(inputs: torch.Tensor, lengths: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0:
        return inputs
    out = inputs.clone()
    batch, max_len = out.shape
    for i in range(batch):
        L = int(lengths[i].item())
        if L <= 2:
            continue
        if torch.rand(1).item() < p:
            a = torch.randint(0, L, (1,)).item()
            b = torch.randint(0, L, (1,)).item()
            if a != b:
                tmp = out[i, a].item()
                out[i, a] = out[i, b]
                out[i, b] = tmp
    return out


def apply_augmentation(
    inputs: torch.Tensor,
    lengths: torch.Tensor,
    labels: torch.Tensor,
    config: Optional[Dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simple token-level augmentations on integer token sequences.

    - word_dropout: randomly replaces tokens with <unk> (index 1)
    - random_swap: randomly swaps two valid positions in a sequence
    """
    if not config or not config.get("enable", False):
        return inputs, lengths, labels

    wd_p = float(config.get("word_dropout", 0.0) or 0.0)
    rs_p = float(config.get("random_swap", 0.0) or 0.0)

    out = _word_dropout(inputs, lengths, p=wd_p, unk_idx=1)
    out = _random_swap(out, lengths, p=rs_p)
    return out, lengths, labels
