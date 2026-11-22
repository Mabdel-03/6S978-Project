"""Numerically reliable weight deltas and fixed, precision-aware random controls."""
import torch


def norm64(value):
    return value[value != 0].double().norm()


def add_update(original, update):
    dtype = torch.float64 if update.dtype == torch.float64 else torch.float32
    return (original.to(dtype) + update.to(dtype)).to(original.dtype)


def stored_delta(original, proposed):
    target = add_update(original, proposed)
    return target.double() - original.double()


def gaussian_control(value, original, generator):
    support = value != 0
    count = int(support.sum())
    if not count:
        raise ValueError('A control requires nonzero source support.')
    proposed = torch.zeros_like(value, dtype=torch.float64)
    proposed[support] = torch.randn((count,), generator=generator, dtype=torch.float32).double()
    proposed *= norm64(value) / norm64(proposed)
    target = (original.double() + proposed).to(original.dtype)
    rounded_away = support & (target == original)
    if rounded_away.any():
        direction = torch.where(proposed[rounded_away] > 0, float('inf'), -float('inf')).to(original.dtype)
        target[rounded_away] = torch.nextafter(original[rounded_away], direction)
    target[~support] = original[~support]
    result = target.double() - original.double()
    if not torch.equal(result != 0, support):
        raise ValueError('Stored random-control support differs from the source.')
    if not torch.allclose(norm64(result), norm64(value), rtol=1e-6, atol=1e-7):
        raise ValueError('Stored random-control norm differs from the source.')
    return result, int(rounded_away.sum())
