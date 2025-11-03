"""Bidirectional LSTM text classifier."""
from __future__ import annotations

from typing import Tuple, Optional

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
        pooling: str = "last",  # 'last' (default, backward compatible) or 'attention' or 'mean'
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.pooling = pooling
        if self.pooling not in {"last", "attention", "mean"}:
            raise ValueError(f"Unsupported pooling: {self.pooling}")
        if self.pooling == "attention":
            self.attn = nn.Linear(hidden_size * 2, 1)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, (hidden, _) = self.lstm(packed)

        if self.pooling == "last":
            # Concatenate final states from both directions
            forward_hidden = hidden[-2]
            backward_hidden = hidden[-1]
            combined = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            outputs, out_lengths = pad_packed_sequence(packed_out, batch_first=True)
            # Build mask: True for valid positions
            max_len = outputs.size(1)
            device = outputs.device
            arange = torch.arange(max_len, device=device)[None, :]
            mask = arange < lengths[:, None]

            if self.pooling == "mean":
                masked_outputs = outputs * mask.unsqueeze(-1)
                sum_vec = masked_outputs.sum(dim=1)
                denom = lengths.clamp(min=1).unsqueeze(-1)
                combined = sum_vec / denom
            elif self.pooling == "attention":
                scores = self.attn(self.dropout(outputs)).squeeze(-1)  # (B, T)
                neg_inf = torch.finfo(scores.dtype).min
                scores = scores.masked_fill(~mask, neg_inf)
                weights = torch.softmax(scores, dim=-1)  # (B, T)
                combined = torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)  # (B, 2H)
            else:
                raise ValueError(f"Unsupported pooling: {self.pooling}")

        combined = self.dropout(combined)
        logits = self.classifier(combined)
        return logits

