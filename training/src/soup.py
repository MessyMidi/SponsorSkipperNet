"""Create a uniform or weighted Model Soup (weight average) from compatible SponsorSkipperNet checkpoints.

Zero extra inference latency or ONNX size — averages weights of top-K epochs or multi-seed models
with identical architecture config.

Usage:
    python -m src.soup --out checkpoints/sponsorskippernet_v2_soup.pt \
        --ckpts checkpoints/sponsorskippernet_v2_ep10.pt checkpoints/sponsorskippernet_v2_ep11.pt checkpoints/sponsorskippernet_v2_ep12.pt
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
from pathlib import Path
from typing import Any

import torch
from rich.console import Console

console = Console()


def build_model_soup(
    ckpt_paths: list[Path],
    out_path: Path,
    weights: list[float] | None = None,
    arch_rev_suffix: str = "_soup",
) -> Path:
    if len(ckpt_paths) < 2:
        raise ValueError(f"Need at least 2 checkpoints for a soup, got {len(ckpt_paths)}")

    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    base_cfg = ckpts[0]["config"]
    check_keys = (
        "arch",
        "in_dim",
        "acoustic_dim",
        "pos_dim",
        "d_model",
        "nhead",
        "num_transformer_layers",
        "num_classes",
        "multi_horizon",
        "use_conformer",
    )
    for idx, c in enumerate(ckpts[1:], start=1):
        for k in check_keys:
            if c["config"].get(k) != base_cfg.get(k):
                raise ValueError(
                    f"Config mismatch on key '{k}' between {ckpt_paths[0].name} ({base_cfg.get(k)}) "
                    f"and {ckpt_paths[idx].name} ({c['config'].get(k)})"
                )

    if weights is None:
        w = [1.0 / len(ckpts)] * len(ckpts)
    else:
        if len(weights) != len(ckpts):
            raise ValueError("len(weights) must match len(ckpts)")
        s = sum(weights)
        w = [float(x) / s for x in weights]

    base_sd: dict[str, torch.Tensor] = ckpts[0]["model_state_dict"]
    soup_sd: dict[str, torch.Tensor] = {}
    for k, v0 in base_sd.items():
        if v0.is_floating_point():
            acc = v0.to(torch.float64) * w[0]
            for c, wi in zip(ckpts[1:], w[1:]):
                acc = acc + c["model_state_dict"][k].to(torch.float64) * wi
            soup_sd[k] = acc.to(v0.dtype)
        else:
            soup_sd[k] = v0.clone()

    new_cfg: dict[str, Any] = copy.deepcopy(base_cfg)
    rev = str(new_cfg.get("arch_rev", "v2"))
    if not rev.endswith(arch_rev_suffix):
        new_cfg["arch_rev"] = f"{rev}{arch_rev_suffix}"

    epochs = [c.get("epoch") for c in ckpts]
    payload = {
        "model_state_dict": soup_sd,
        "trained_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": new_cfg,
        "best_report": ckpts[0].get("best_report", {}),
        "recommended_threshold": ckpts[0].get("recommended_threshold", 0.88),
        "epoch": f"soup({','.join(str(e) for e in epochs)})",
        "soup_sources": [p.name for p in ckpt_paths],
        "soup_weights": [round(x, 4) for x in w],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    console.print(
        f"[green]Built Model Soup[/green] -> {out_path} from {len(ckpts)} ckpts "
        f"({[p.name for p in ckpt_paths]}, weights={payload['soup_weights']})"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build uniform/weighted Model Soup from SponsorSkipperNet checkpoints.")
    parser.add_argument("--ckpts", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=None)
    args = parser.parse_args()
    build_model_soup(args.ckpts, args.out, weights=args.weights)


if __name__ == "__main__":
    main()
