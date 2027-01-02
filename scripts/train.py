"""Bounded local/Colab fine-tuning. Never selects settings using test images."""

import argparse
import json
import math
from pathlib import Path


def bias_warmup_rate(optimizer, lr0, override=None):
    """Avoid a 0.1 bias LR spike during small-learning-rate AdamW fine-tuning."""
    rate = override if override is not None else min(0.1, lr0) if optimizer == "AdamW" else 0.1
    if not math.isfinite(rate) or rate < 0 or not math.isfinite(lr0) or lr0 <= 0:
        raise ValueError("Learning rates must be finite; lr0 positive and warmup bias LR nonnegative")
    return rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/pcb_with_normals/data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--name", default="pcb_yolo")
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=["auto", "AdamW", "SGD"], default="auto")
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--warmup-bias-lr", type=float, help="Defaults to min(0.1, lr0) for AdamW")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--save-period", type=int, default=-1, help="Save epoch checkpoints for constrained selection"
    )
    args = parser.parse_args()
    warmup_bias_lr = bias_warmup_rate(args.optimizer, args.lr0, args.warmup_bias_lr)
    import torch
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    yolo_settings.update({"sync": False, "wandb": False, "mlflow": False, "comet": False})
    torch.set_num_threads(args.threads)
    model = YOLO(str(args.resume) if args.resume else args.model)
    model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        seed=42,
        deterministic=True,
        project=str(Path("runs").resolve()),
        name=args.name,
        exist_ok=False,
        patience=8,
        freeze=args.freeze,
        lr0=args.lr0,
        optimizer=args.optimizer,
        warmup_epochs=args.warmup_epochs,
        warmup_bias_lr=warmup_bias_lr,
        amp=False,
        plots=True,
        cache=False,
        close_mosaic=5,
        fliplr=0.5,
        flipud=0.5,
        degrees=0,
        mosaic=0.0,
        mixup=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.1,
        resume=bool(args.resume),
        save_period=args.save_period,
    )
    best = Path(model.trainer.best)
    print(
        json.dumps(
            {
                "best": str(best),
                "next": "Run scripts.calibrate then scripts.evaluate before installing the model.",
            }
        )
    )


if __name__ == "__main__":
    main()
