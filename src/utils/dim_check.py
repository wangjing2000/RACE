from __future__ import annotations

from typing import Sequence, Tuple

import torch

def check_shape(
    tensor: torch.Tensor,
    expected: Sequence[int],
    name: str = "tensor",
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(tensor)}")

    actual = tuple(tensor.shape)
    if len(actual) != len(expected):
        raise ValueError(
            f"{name} rank mismatch: expected {len(expected)} dims {tuple(expected)}, "
            f"actual {len(actual)} dims {actual}"
        )
    for i, (a, e) in enumerate(zip(actual, expected)):
        if e != -1 and a != e:
            raise ValueError(
                f"{name} dim {i} mismatch: expected {e}, got {a} (full shape {actual})"
            )

def check_dim(tensor: torch.Tensor, ndim: int, name: str = "tensor") -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(tensor)}")
    if tensor.dim() != ndim:
        raise ValueError(
            f"{name} must have {ndim} dims, got {tensor.dim()} dims (shape {tuple(tensor.shape)})"
        )

def check_last_dim(tensor: torch.Tensor, dim: int, name: str = "tensor") -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(tensor)}")
    if tensor.shape[-1] != dim:
        raise ValueError(
            f"{name} last dim must be {dim}, got {tensor.shape[-1]} "
            f"(full shape {tuple(tensor.shape)})"
        )

def check_batch_match(
    tensors: Sequence[torch.Tensor],
    names: Sequence[str] | None = None,
    dim: int = 0,
) -> int:
    if not tensors:
        raise ValueError("check_batch_match received an empty tensor list")
    names = names or [f"tensor{i}" for i in range(len(tensors))]
    sizes = [t.shape[dim] for t in tensors]
    if len(set(sizes)) != 1:
        detail = ", ".join(f"{n}={s}" for n, s in zip(names, sizes))
        raise ValueError(f"tensors differ in size along dim {dim}: {detail}")
    return sizes[0]
