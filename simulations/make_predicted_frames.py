from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from astropy.io import fits

from predictor import ScienceFrameDataset, TemporalCNN, default_device, progress


def load_model(ckpt_path: Path, device: torch.device) -> tuple[dict, TemporalCNN]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]

    model = TemporalCNN(
        cfg["history"],
        cfg["horizon"],
        hidden=cfg["hidden"],
        depth=cfg["depth"],
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return cfg, model


def make_dataset(cfg: dict) -> ScienceFrameDataset:
    return ScienceFrameDataset(
        data_dir=cfg["data_dir"],
        history=cfg["history"],
        horizon=cfg["horizon"],
        stride=1,
        wl_index=cfg["wl_index"],
        transform=cfg["transform"],
        eps=cfg["eps"],
        crop=cfg["crop"],
        cache_items=cfg["cache_items"],
    )


def validate_start_frame(dataset: ScienceFrameDataset, start_frame: int) -> None:
    first = int(dataset.sample_starts[0])
    last = int(dataset.sample_starts[-1])
    if start_frame < first or start_frame > last:
        raise ValueError(f"start-frame must be between {first} and {last}, got {start_frame}")


def inverse_to_numpy(dataset: ScienceFrameDataset, frames: torch.Tensor) -> np.ndarray:
    linear = dataset.inverse_transform(frames.detach())
    if isinstance(linear, torch.Tensor):
        linear = linear.cpu().numpy()
    return linear.astype(np.float32, copy=False)


def predict_rollout(
    model: TemporalCNN,
    dataset: ScienceFrameDataset,
    *,
    start_frame: int,
    n_frames: int,
    rollout_step: int,
    device: torch.device,
    show_progress: bool,
) -> np.ndarray:
    validate_start_frame(dataset, start_frame)
    if rollout_step < 1 or rollout_step > dataset.horizon:
        raise ValueError(f"rollout-step must be between 1 and horizon={dataset.horizon}")

    history = dataset[start_frame]["frames"].to(device)
    predicted = []
    n_saved = 0

    with torch.inference_mode():
        steps = range(int(np.ceil(n_frames / rollout_step)))
        for _ in progress(steps, enabled=show_progress, desc="rollout", dynamic_ncols=True):
            pred = model(history.unsqueeze(0)).squeeze(0)
            n_take = min(rollout_step, n_frames - n_saved)
            predicted.append(inverse_to_numpy(dataset, pred[:n_take]))
            n_saved += n_take
            history = torch.cat([history, pred[:n_take]], dim=0)[-dataset.history :]

    return np.concatenate(predicted, axis=0)[:n_frames]


def predict_conditioned(
    model: TemporalCNN,
    dataset: ScienceFrameDataset,
    *,
    start_frame: int,
    n_frames: int,
    step: int,
    batch_size: int,
    device: torch.device,
    show_progress: bool,
) -> np.ndarray:
    validate_start_frame(dataset, start_frame)
    n_windows = int(np.ceil(n_frames / dataset.horizon))
    start_frames = [start_frame + i * step for i in range(n_windows)]
    max_start = int(dataset.sample_starts[-1])
    if start_frames[-1] > max_start:
        raise ValueError(
            f"Requested range needs start frame {start_frames[-1]}, but max valid start is {max_start}"
        )

    predicted = []
    batches = range(0, len(start_frames), batch_size)
    with torch.inference_mode():
        for batch_start in progress(batches, enabled=show_progress, desc="conditioned", dynamic_ncols=True):
            batch_frames = start_frames[batch_start : batch_start + batch_size]
            inputs = torch.stack([dataset[start]["frames"] for start in batch_frames], dim=0).to(device)
            pred = model(inputs)
            pred_linear = inverse_to_numpy(dataset, pred).reshape(-1, *pred.shape[-2:])
            predicted.append(pred_linear)

    return np.concatenate(predicted, axis=0)[:n_frames]


def write_fits(
    out_path: Path,
    frames: np.ndarray,
    cfg: dict,
    *,
    mode: str,
    start_frame: int,
    step: int,
    rollout_step: int,
) -> None:
    header = fits.Header()
    header["MODE"] = (mode, "Prediction mode")
    header["START"] = (int(start_frame), "First input frame index")
    header["NFRAMES"] = (int(frames.shape[0]), "Predicted frames saved")
    header["HISTORY"] = (int(cfg["history"]), "Input frames used")
    header["HORIZON"] = (int(cfg["horizon"]), "Frames predicted per model call")
    header["STEP"] = (int(step), "Start-frame step for conditioned mode")
    header["ROLLSTEP"] = (int(rollout_step), "Predicted frames fed back per rollout call")
    header["CROP"] = (-1 if cfg["crop"] is None else int(cfg["crop"]), "-1 means uncropped")
    header["TRANSFRM"] = (str(cfg["transform"]), "Training-space transform")
    header["BUNIT"] = ("linear", "Inverse-transformed PSF intensity")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(out_path, frames.astype(np.float32, copy=False), header=header, overwrite=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate predicted PSF frames from a trained predictor checkpoint.")
    parser.add_argument("--ckpt", type=Path, default=Path("data/ml_run/best.pt"))
    parser.add_argument("--out", type=Path, default=None, help="Output FITS path. Defaults beside checkpoint.")
    parser.add_argument("--mode", choices=["rollout", "conditioned"], default="rollout")
    parser.add_argument("--start-frame", type=int, default=100)
    parser.add_argument("--n-frames", type=int, default=100)
    parser.add_argument(
        "--rollout-step",
        type=int,
        default=1,
        help="Predicted frames to feed back per rollout call. 1 is slowest but most stable.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Start-frame step for conditioned mode. Default is checkpoint horizon.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Conditioned-mode batch size.")
    parser.add_argument("--device", default=None, help="cuda, cpu, mps, etc. Default: best available device.")
    parser.add_argument("--no-progress", dest="progress", action="store_false")
    parser.set_defaults(progress=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.n_frames < 1:
        raise ValueError("n-frames must be >= 1")
    if args.batch_size < 1:
        raise ValueError("batch-size must be >= 1")

    device = torch.device(args.device) if args.device is not None else default_device()
    cfg, model = load_model(args.ckpt, device)
    dataset = make_dataset(cfg)
    step = int(args.step if args.step is not None else cfg["horizon"])
    if step < 1:
        raise ValueError("step must be >= 1")
    if args.rollout_step < 1 or args.rollout_step > cfg["horizon"]:
        raise ValueError(f"rollout-step must be between 1 and horizon={cfg['horizon']}")

    if args.out is None:
        args.out = args.ckpt.parent / f"predicted_{args.mode}_{args.n_frames:04d}.fits"

    if args.mode == "rollout":
        frames = predict_rollout(
            model,
            dataset,
            start_frame=args.start_frame,
            n_frames=args.n_frames,
            rollout_step=args.rollout_step,
            device=device,
            show_progress=args.progress,
        )
    else:
        frames = predict_conditioned(
            model,
            dataset,
            start_frame=args.start_frame,
            n_frames=args.n_frames,
            step=step,
            batch_size=args.batch_size,
            device=device,
            show_progress=args.progress,
        )

    write_fits(
        args.out,
        frames,
        cfg,
        mode=args.mode,
        start_frame=args.start_frame,
        step=step,
        rollout_step=args.rollout_step,
    )
    print(f"saved {args.out} with shape {frames.shape}")


if __name__ == "__main__":
    main()
