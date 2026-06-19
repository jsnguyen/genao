#!/usr/bin/env python3

"""
Train a temporal surrogate model to predict future AO science frames from existing
GENAO/HCIPy simulation outputs.

Expected files in --data-dir for monochromatic `generate_science_data(p)` output:

    reference_psf.npy
    psf_0000.npy, psf_0001.npy, ...
    dm_act_0000.npy, dm_act_0001.npy, ...          optional
    tt_act_0000.npy, tt_act_0001.npy, ...          optional
    wfs_image_0000.npy, wfs_image_0001.npy, ...    optional, not used by default

For chromatic science data, pass --wl-index N and it will read:

    reference_psf_NN.npy
    psf_NN_0000.npy, psf_NN_0001.npy, ...

This first version trains a simple temporal CNN:

    past N residual/log-residual science frames -> next M residual/log-residual frames

The design is intentionally boring: it gives you a baseline for whether future
speckle statistics are predictable from recent science-frame history. Telemetry
conditioning can be added after this baseline works.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is optional at runtime.
    tqdm = None


# -----------------------------
# Utilities
# -----------------------------


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def progress(iterable, *, enabled: bool, **kwargs):
    if enabled and tqdm is not None:
        return tqdm(iterable, **kwargs)
    return iterable


def progress_write(text: str, *, enabled: bool) -> None:
    if enabled and tqdm is not None:
        tqdm.write(text)
    else:
        print(text)


@dataclass
class DataIndex:
    psf_files: List[Path]
    dm_files: List[Path]
    tt_files: List[Path]
    wfs_files: List[Path]
    chunk_lengths: List[int]
    starts: List[int]
    n_frames: int
    frame_shape: Tuple[int, int]
    reference_file: Path


def _sorted_chunk_files(data_dir: Path, stem: str, wl_index: Optional[int] = None) -> List[Path]:
    if stem == "psf" and wl_index is not None:
        pattern = f"psf_{wl_index:02d}_*.npy"
        regex = re.compile(rf"psf_{wl_index:02d}_(\d{{4}})\.npy$")
    else:
        pattern = f"{stem}_*.npy"
        regex = re.compile(rf"{stem}_(\d{{4}})\.npy$")

    files = []
    for path in data_dir.glob(pattern):
        m = regex.search(path.name)
        if m is not None:
            files.append((int(m.group(1)), path))

    files.sort(key=lambda x: x[0])
    return [p for _, p in files]


def build_index(data_dir: Path, wl_index: Optional[int] = None) -> DataIndex:
    data_dir = Path(data_dir)

    if wl_index is None:
        reference_file = data_dir / "reference_psf.npy"
    else:
        reference_file = data_dir / f"reference_psf_{wl_index:02d}.npy"

    if not reference_file.exists():
        raise FileNotFoundError(f"Could not find reference PSF: {reference_file}")

    psf_files = _sorted_chunk_files(data_dir, "psf", wl_index=wl_index)
    if len(psf_files) == 0:
        raise FileNotFoundError(
            f"No PSF chunks found in {data_dir}. Expected psf_0000.npy or psf_NN_0000.npy."
        )

    dm_files = _sorted_chunk_files(data_dir, "dm_act")
    tt_files = _sorted_chunk_files(data_dir, "tt_act")
    wfs_files = _sorted_chunk_files(data_dir, "wfs_image")

    chunk_lengths = []
    frame_shape = None
    for file in psf_files:
        arr = np.load(file, mmap_mode="r")
        if arr.ndim != 3:
            raise ValueError(f"Expected PSF chunk {file} to have shape (n, ny, nx), got {arr.shape}")
        chunk_lengths.append(arr.shape[0])
        if frame_shape is None:
            frame_shape = tuple(arr.shape[1:])
        elif tuple(arr.shape[1:]) != frame_shape:
            raise ValueError(f"Frame shape mismatch in {file}: {arr.shape[1:]} vs {frame_shape}")

    starts = np.cumsum([0] + chunk_lengths[:-1]).tolist()
    n_frames = int(sum(chunk_lengths))

    return DataIndex(
        psf_files=psf_files,
        dm_files=dm_files,
        tt_files=tt_files,
        wfs_files=wfs_files,
        chunk_lengths=chunk_lengths,
        starts=starts,
        n_frames=n_frames,
        frame_shape=frame_shape,  # type: ignore[arg-type]
        reference_file=reference_file,
    )


class ChunkCache:
    def __init__(self, max_items: int = 8):
        self.max_items = int(max_items)
        self.cache: OrderedDict[Path, np.ndarray] = OrderedDict()

    def get(self, path: Path) -> np.ndarray:
        if self.max_items <= 0:
            return np.load(path, mmap_mode="r")

        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]

        arr = np.load(path, mmap_mode="r")
        self.cache[path] = arr
        while len(self.cache) > self.max_items:
            self.cache.popitem(last=False)
        return arr


# -----------------------------
# Dataset
# -----------------------------


class ScienceFrameDataset(Dataset):
    """Dataset for future-frame prediction from chunked GENA0 science outputs."""

    def __init__(
        self,
        data_dir: str | Path,
        history: int = 20,
        horizon: int = 5,
        stride: int = 1,
        wl_index: Optional[int] = None,
        transform: str = "log_residual",
        eps: float = 1e-12,
        crop: Optional[int] = None,
        cache_items: int = 8,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.history = int(history)
        self.horizon = int(horizon)
        self.stride = int(stride)
        self.wl_index = wl_index
        self.transform = transform
        self.eps = float(eps)
        self.crop = None if crop is None else int(crop)

        if self.history < 1 or self.horizon < 1:
            raise ValueError("history and horizon must both be >= 1")
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        if self.eps <= 0:
            raise ValueError("eps must be > 0")
        if self.crop is not None and self.crop < 1:
            raise ValueError("crop must be >= 1")

        self.index = build_index(self.data_dir, wl_index=wl_index)
        self.index_starts = np.asarray(self.index.starts, dtype=np.int64)
        self.cache = ChunkCache(max_items=cache_items)

        reference = np.load(self.index.reference_file).astype(np.float32, copy=False)
        if self.crop is not None:
            reference = center_crop(reference, self.crop)
        self.reference_linear = reference

        if transform in ("log", "log_residual"):
            self.reference = np.log10(np.maximum(reference, 0.0) + self.eps).astype(np.float32)
        elif transform in ("linear", "linear_residual"):
            self.reference = reference.astype(np.float32)
        else:
            raise ValueError(
                "transform must be one of: log_residual, log, linear_residual, linear"
            )

        last_start = self.index.n_frames - self.history - self.horizon
        if last_start < 0:
            raise ValueError(
                f"Not enough frames: have {self.index.n_frames}, need at least history+horizon="
                f"{self.history + self.horizon}"
            )
        self.sample_starts = np.arange(0, last_start + 1, self.stride, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.sample_starts)

    def _locate(self, i: int) -> Tuple[int, int]:
        # Number of chunks is usually modest, so searchsorted is enough.
        chunk = int(np.searchsorted(self.index_starts, i, side="right") - 1)
        within = int(i - self.index_starts[chunk])
        return chunk, within

    def _get_psf_span(self, start: int, stop: int) -> np.ndarray:
        if start < 0 or stop > self.index.n_frames or start >= stop:
            raise IndexError(f"Invalid PSF frame span [{start}, {stop})")

        pieces = []
        cursor = start
        while cursor < stop:
            chunk, within = self._locate(cursor)
            take = min(stop - cursor, self.index.chunk_lengths[chunk] - within)
            arr = self.cache.get(self.index.psf_files[chunk])[within : within + take]
            arr = np.asarray(arr, dtype=np.float32)
            if self.crop is not None:
                arr = center_crop(arr, self.crop)
            pieces.append(arr)
            cursor += take

        if len(pieces) == 1:
            return pieces[0]
        return np.concatenate(pieces, axis=0)

    def _transform_psf(self, psf: np.ndarray) -> np.ndarray:
        if self.transform in ("log", "log_residual"):
            out = np.log10(np.maximum(psf, 0.0) + self.eps).astype(np.float32)
        else:
            out = psf.astype(np.float32, copy=False)

        if self.transform in ("log_residual", "linear_residual"):
            out = out - self.reference
        return out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = int(self.sample_starts[idx])
        seq = self._transform_psf(self._get_psf_span(start, start + self.history + self.horizon))
        x = np.ascontiguousarray(seq[: self.history])    # (history, ny, nx)
        y = np.ascontiguousarray(seq[self.history :])     # (horizon, ny, nx)

        return {
            "frames": torch.from_numpy(x),
            "target": torch.from_numpy(y),
            "start_index": torch.tensor(start, dtype=torch.long),
        }

    def inverse_transform(self, arr: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Convert model-space frames back to linear PSF counts/intensity."""
        ref = self.reference
        if isinstance(arr, torch.Tensor):
            ref_t = torch.as_tensor(ref, dtype=arr.dtype, device=arr.device)
            while ref_t.ndim < arr.ndim:
                ref_t = ref_t.unsqueeze(0)
            out = arr
            if self.transform in ("log_residual", "linear_residual"):
                out = out + ref_t
            if self.transform in ("log", "log_residual"):
                out = torch.pow(10.0, out)
            return out

        out_np = arr
        ref_np = ref
        while ref_np.ndim < out_np.ndim:
            ref_np = ref_np[None, ...]
        if self.transform in ("log_residual", "linear_residual"):
            out_np = out_np + ref_np
        if self.transform in ("log", "log_residual"):
            out_np = 10.0 ** out_np
        return out_np


def center_crop(im: np.ndarray, size: int) -> np.ndarray:
    ny, nx = im.shape[-2:]
    if size < 1:
        raise ValueError("crop size must be >= 1")
    if size > ny or size > nx:
        raise ValueError(f"crop={size} larger than image shape {(ny, nx)}")
    y0 = (ny - size) // 2
    x0 = (nx - size) // 2
    return im[..., y0 : y0 + size, x0 : x0 + size]


# -----------------------------
# Model
# -----------------------------


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TemporalCNN(nn.Module):
    """Simple baseline: image history channels -> future image channels."""

    def __init__(self, history: int, horizon: int, hidden: int = 64, depth: int = 6):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(history, hidden, 3, padding=1),
            nn.GELU(),
        ]
        for _ in range(depth):
            layers.append(ResidualBlock(hidden))
            layers.append(nn.GELU())
        layers.append(nn.Conv2d(hidden, horizon, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (batch, history, ny, nx)
        return self.net(frames)


# -----------------------------
# Losses / metrics
# -----------------------------


def fft_amplitude_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    pred_fft = torch.fft.fft2(pred, dim=(-2, -1))
    true_fft = torch.fft.fft2(true, dim=(-2, -1))
    return torch.mean(torch.abs(torch.abs(pred_fft) - torch.abs(true_fft)))


def gradient_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    true_dx = true[..., :, 1:] - true[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    true_dy = true[..., 1:, :] - true[..., :-1, :]
    return torch.mean(torch.abs(pred_dx - true_dx)) + torch.mean(torch.abs(pred_dy - true_dy))


def make_radial_bins(ny: int, nx: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.arange(ny, device=device),
        torch.arange(nx, device=device),
        indexing="ij",
    )
    cy = (ny - 1) / 2
    cx = (nx - 1) / 2
    r = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    return r.long()


_RADIAL_CACHE: Dict[
    Tuple[int, int, str, Optional[int], torch.dtype],
    Tuple[torch.Tensor, torch.Tensor, int],
] = {}


def radial_bins_and_counts(
    ny: int,
    nx: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    key = (ny, nx, device.type, device.index, dtype)
    cached = _RADIAL_CACHE.get(key)
    if cached is not None:
        return cached

    bins = make_radial_bins(ny, nx, device)
    nbins = int(bins.max().item()) + 1
    flat_bins = bins.reshape(-1)
    counts = torch.zeros((nbins,), dtype=dtype, device=device)
    counts.scatter_add_(
        0,
        flat_bins,
        torch.ones(flat_bins.shape, dtype=dtype, device=device),
    )

    cached = (flat_bins, counts, nbins)
    _RADIAL_CACHE[key] = cached
    return cached


def radial_profile_torch(im: torch.Tensor) -> torch.Tensor:
    # im: (batch, time, ny, nx)
    b, t, ny, nx = im.shape
    flat_bins, counts, nbins = radial_bins_and_counts(ny, nx, im.device, im.dtype)
    flat = im.reshape(b * t, ny * nx)

    sums = torch.zeros((b * t, nbins), dtype=im.dtype, device=im.device)
    sums.scatter_add_(1, flat_bins[None, :].expand(b * t, -1), flat)
    prof = sums / counts.clamp_min(1)[None, :]
    return prof.reshape(b, t, nbins)


def radial_profile_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(radial_profile_torch(pred) - radial_profile_torch(true)))


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_weights: Dict[str, float],
    *,
    progress_enabled: bool = False,
    desc: str = "val",
) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "l1": 0.0, "fft": 0.0, "grad": 0.0, "radial": 0.0}
    n = 0
    batches = progress(
        loader,
        enabled=progress_enabled,
        total=len(loader),
        desc=desc,
        leave=False,
        dynamic_ncols=True,
    )
    for batch in batches:
        frames = batch["frames"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        pred = model(frames)
        parts = compute_loss_parts(pred, target, loss_weights)
        loss = weighted_loss(parts, loss_weights)
        bs = frames.shape[0]
        totals["loss"] += float(loss.item()) * bs
        for k, v in parts.items():
            totals[k] += float(v.item()) * bs
        n += bs
    return {k: v / max(n, 1) for k, v in totals.items()}


def compute_loss_parts(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, torch.Tensor]:
    zero = pred.new_zeros(())

    def enabled(name: str) -> bool:
        return weights is None or float(weights.get(name, 0.0)) != 0.0

    return {
        "l1": F.l1_loss(pred, target) if enabled("l1") else zero,
        "fft": fft_amplitude_loss(pred, target) if enabled("fft") else zero,
        "grad": gradient_loss(pred, target) if enabled("grad") else zero,
        "radial": radial_profile_loss(pred, target) if enabled("radial") else zero,
    }


def weighted_loss(parts: Dict[str, torch.Tensor], weights: Dict[str, float]) -> torch.Tensor:
    loss = torch.zeros((), dtype=next(iter(parts.values())).dtype, device=next(iter(parts.values())).device)
    for k, v in parts.items():
        loss = loss + float(weights.get(k, 0.0)) * v
    return loss


# -----------------------------
# Training / prediction
# -----------------------------


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_enabled = bool(getattr(args, "progress", True))
    prefetch_factor = int(getattr(args, "prefetch_factor", 2))
    device = torch.device(args.device) if args.device is not None else default_device()

    if args.batch_size < 1:
        raise ValueError("batch-size must be >= 1")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val-fraction must be between 0 and 1")
    if prefetch_factor < 1:
        raise ValueError("prefetch-factor must be >= 1")

    dataset = ScienceFrameDataset(
        data_dir=data_dir,
        history=args.history,
        horizon=args.horizon,
        stride=args.stride,
        wl_index=args.wl_index,
        transform=args.transform,
        eps=args.eps,
        crop=args.crop,
        cache_items=args.cache_items,
    )

    n_val = max(1, int(round(len(dataset) * args.val_fraction)))
    n_train = len(dataset) - n_val
    if n_train < 1:
        raise ValueError("Not enough samples for train/val split")

    # Use chronological split by default. This is safer than random for time series.
    train_indices = range(0, n_train)
    val_indices = range(n_train, len(dataset))
    train_ds = torch.utils.data.Subset(dataset, train_indices)
    val_ds = torch.utils.data.Subset(dataset, val_indices)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        generator=train_generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    model = TemporalCNN(args.history, args.horizon, hidden=args.hidden, depth=args.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    loss_weights = {
        "l1": args.l1_weight,
        "fft": args.fft_weight,
        "grad": args.grad_weight,
        "radial": args.radial_weight,
    }
    if not any(float(weight) != 0.0 for weight in loss_weights.values()):
        raise ValueError("At least one loss weight must be non-zero")

    config = vars(args).copy()
    config["n_frames"] = dataset.index.n_frames
    config["n_samples"] = len(dataset)
    config["frame_shape"] = dataset.index.frame_shape
    config["reference_file"] = str(dataset.index.reference_file)
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    best_val = math.inf
    history_rows = []

    epochs = progress(
        range(args.epochs),
        enabled=progress_enabled,
        total=args.epochs,
        desc="epochs",
        dynamic_ncols=True,
    )
    for epoch in epochs:
        model.train()
        epoch_lr = opt.param_groups[0]["lr"]
        totals = {"loss": 0.0, "l1": 0.0, "fft": 0.0, "grad": 0.0, "radial": 0.0}
        n_seen = 0

        batches = progress(
            train_loader,
            enabled=progress_enabled,
            total=len(train_loader),
            desc=f"epoch {epoch + 1}/{args.epochs} train",
            leave=False,
            dynamic_ncols=True,
        )
        for batch in batches:
            frames = batch["frames"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)

            pred = model(frames)
            parts = compute_loss_parts(pred, target, loss_weights)
            loss = weighted_loss(parts, loss_weights)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            bs = frames.shape[0]
            totals["loss"] += float(loss.item()) * bs
            for k, v in parts.items():
                totals[k] += float(v.item()) * bs
            n_seen += bs
            if hasattr(batches, "set_postfix"):
                batches.set_postfix(loss=f"{totals['loss'] / max(n_seen, 1):.4g}")

        scheduler.step()
        train_metrics = {f"train_{k}": v / max(n_seen, 1) for k, v in totals.items()}
        val_metrics = {
            f"val_{k}": v
            for k, v in evaluate(
                model,
                val_loader,
                device,
                loss_weights,
                progress_enabled=progress_enabled,
                desc=f"epoch {epoch + 1}/{args.epochs} val",
            ).items()
        }

        row = {"epoch": epoch, "lr": epoch_lr, **train_metrics, **val_metrics}
        history_rows.append(row)
        progress_write(json.dumps(row, indent=None), enabled=progress_enabled)
        if hasattr(epochs, "set_postfix"):
            epochs.set_postfix(
                train_loss=f"{train_metrics['train_loss']:.4g}",
                val_loss=f"{val_metrics['val_loss']:.4g}",
            )

        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "config": config,
                "val_loss": val_metrics["val_loss"],
            },
            out_dir / "last.pt",
        )

        if val_metrics["val_loss"] < best_val:
            best_val = val_metrics["val_loss"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "config": config,
                    "val_loss": best_val,
                },
                out_dir / "best.pt",
            )

        with open(out_dir / "history.json", "w") as f:
            json.dump(history_rows, f, indent=2)

    save_example_predictions(
        model,
        dataset,
        val_ds,
        out_dir,
        device,
        args.n_prediction_examples,
        progress_enabled=progress_enabled,
    )


def save_example_predictions(
    model: nn.Module,
    dataset: ScienceFrameDataset,
    val_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    n_examples: int,
    *,
    progress_enabled: bool = False,
) -> None:
    model.eval()
    n_examples = min(n_examples, len(val_ds))
    if n_examples <= 0:
        return

    preds = []
    trues = []
    inputs = []
    starts = []

    with torch.inference_mode():
        examples = progress(
            range(n_examples),
            enabled=progress_enabled,
            total=n_examples,
            desc="saving examples",
            leave=False,
            dynamic_ncols=True,
        )
        for i in examples:
            sample = val_ds[i]
            frames = sample["frames"].unsqueeze(0).to(device)
            target = sample["target"].unsqueeze(0).to(device)
            pred = model(frames)

            # Save linear-space reconstructed PSFs too, since those are what science code wants.
            pred_linear = dataset.inverse_transform(pred.squeeze(0).cpu()).numpy()
            true_linear = dataset.inverse_transform(target.squeeze(0).cpu()).numpy()
            input_linear = dataset.inverse_transform(frames.squeeze(0).cpu()).numpy()

            preds.append(pred_linear)
            trues.append(true_linear)
            inputs.append(input_linear)
            starts.append(int(sample["start_index"]))

    np.savez_compressed(
        out_dir / "example_predictions.npz",
        pred=np.stack(preds),
        true=np.stack(trues),
        input=np.stack(inputs),
        start_index=np.array(starts),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Folder containing existing chunked simulation outputs.")
    parser.add_argument("--out-dir", required=True, help="Folder for checkpoints, config, history, predictions.")
    parser.add_argument("--wl-index", type=int, default=None, help="Chromatic wavelength index, e.g. 0 for psf_00_0000.npy.")

    parser.add_argument("--history", type=int, default=20, help="Number of past frames used as input.")
    parser.add_argument("--horizon", type=int, default=5, help="Number of future frames predicted directly.")
    parser.add_argument("--stride", type=int, default=1, help="Sample stride in frames.")
    parser.add_argument("--crop", type=int, default=None, help="Optional centered crop size to speed training, e.g. 64.")
    parser.add_argument(
        "--transform",
        default="log_residual",
        choices=["log_residual", "log", "linear_residual", "linear"],
        help="Frame transform used for training. log_residual is usually best for speckles.",
    )
    parser.add_argument("--eps", type=float, default=1e-12)

    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--l1-weight", type=float, default=1.0)
    parser.add_argument("--fft-weight", type=float, default=0.1)
    parser.add_argument("--grad-weight", type=float, default=0.02)
    parser.add_argument("--radial-weight", type=float, default=0.05)

    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2, help="DataLoader prefetch factor when num-workers > 0.")
    parser.add_argument("--cache-items", type=int, default=8)
    parser.add_argument("--device", default=None, help="cuda, cpu, mps, etc. Default: best available device.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-prediction-examples", type=int, default=8)
    parser.add_argument("--no-progress", dest="progress", action="store_false", help="Disable tqdm progress bars.")
    parser.set_defaults(progress=True)

    args = parser.parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
