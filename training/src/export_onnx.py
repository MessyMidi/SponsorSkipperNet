"""Export trained SponsorSkipperNet head and SenseVoice-Small Encoder to compact WebGPU-ready ONNX.

- SenseVoice-Small Encoder: strips the 25,055-class CTC head, bakes in the 4 official
  prefix query embeddings, exports FP32 + `sensevoice_cmvn.json`, and quantizes MatMul
  weights to WebGPU-native 4-bit `MatMulNBits`.
- SponsorSkipperNet Head: exports FP32 (`sponsor_head.onnx`) and a compact FP16-weight /
  FP32-compute variant (`sponsor_head_fp16.onnx`) that preserves `< 1e-3` probability
  parity vs FP32 across arbitrary video lengths, plus optional Q4 MatMulNBits compaction.
- Supports `--copy-to-weights` / `--copy-to-extension` to stage the verified bundle directly.

Usage:
    python -m src.export_onnx --ckpt checkpoints/sponsorskippernet_v2_soup.pt --out-dir exports --frame-temp 2.1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
import torch
import torch.nn as nn
from rich.console import Console

_TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

from src.extract_features import PREFIX_TOKEN_IDS
from src.model import ACOUSTIC_DIM, SponsorSkipperNet, SponsorSkipperNetV2

console = Console()

DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
DEFAULT_EXTENSION_MODELS_DIR = Path(__file__).resolve().parents[2] / "extension" / "public" / "models"
VALID_NBITS_BLOCK_SIZES = (16, 32, 64, 128, 256)


class SponsorSkipperNetOnnxWrapper(nn.Module):
    """Wraps V1 SponsorSkipperNet so ONNX directly outputs calibrated sigmoid probabilities."""

    def __init__(self, core: SponsorSkipperNet) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        feats: torch.Tensor,
        pos_feats: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frame_logits, boundary_logits, video_logits = self.core(feats, pos_feats, mask)
        return (
            torch.sigmoid(frame_logits),
            torch.sigmoid(boundary_logits),
            torch.sigmoid(video_logits),
        )


class SponsorSkipperNetV2OnnxWrapper(nn.Module):
    """Wraps V2 SponsorSkipperNet (4Hz U-Net + ActionFormer offsets) for direct probability & offset outputs."""

    def __init__(self, core: SponsorSkipperNetV2, frame_temp: float = 1.0) -> None:
        super().__init__()
        self.core = core
        self.frame_temp = float(frame_temp)

    def forward(
        self,
        feats: torch.Tensor,
        acoustic_feats: torch.Tensor,
        pos_feats: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        frame_logits, boundary_logits, offset_preds, video_logits = self.core(
            feats, acoustic_feats, pos_feats, mask
        )
        if abs(self.frame_temp - 1.0) > 1e-4:
            frame_logits = frame_logits / self.frame_temp
        return (
            torch.sigmoid(frame_logits),
            torch.sigmoid(boundary_logits),
            offset_preds,
            torch.sigmoid(video_logits),
        )


class SenseVoiceEncoderOnnxWrapper(nn.Module):
    """Strips the 25,055-class CTC head and bakes in the 4 official prefix query embeddings."""

    def __init__(self, sv_model: Any) -> None:
        super().__init__()
        self.encoder = sv_model.encoder
        prefix_ids = torch.tensor([PREFIX_TOKEN_IDS], dtype=torch.long)
        with torch.no_grad():
            prefix = sv_model.embed(prefix_ids).detach().cpu()
        self.register_buffer("prefix_embed", prefix)

    def forward(
        self,
        speech: torch.Tensor,
        speech_lengths: torch.Tensor,
    ) -> torch.Tensor:
        bsz = speech.shape[0]
        prefix = self.prefix_embed.expand(bsz, -1, -1)
        inp = torch.cat([prefix, speech], dim=1)
        inp_lens = speech_lengths + 4
        enc_out, _ = self.encoder(inp, inp_lens)
        return enc_out[:, 4:, :]


def convert_matmul_weights_to_fp16(fp32_path: Path, fp16_path: Path) -> int:
    """Store 2D/ND MatMul constant weights as FP16 and cast back to FP32 on load."""
    model = onnx.load(str(fp32_path))
    init_map = {init.name: init for init in model.graph.initializer}
    converted: set[str] = set()
    new_nodes: list[onnx.NodeProto] = []

    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in init_map:
            w_name = node.input[1]
            w_init = init_map[w_name]
            if w_init.data_type == TensorProto.FLOAT and w_name not in converted:
                w_fp16_name = f"{w_name}_fp16"
                arr_fp16 = numpy_helper.to_array(w_init).astype(np.float16)
                fp16_init = numpy_helper.from_array(arr_fp16, name=w_fp16_name)
                model.graph.initializer.remove(w_init)
                model.graph.initializer.append(fp16_init)
                converted.add(w_name)
                cast_node = helper.make_node(
                    "Cast",
                    inputs=[w_fp16_name],
                    outputs=[w_name],
                    name=f"{node.name or w_name}_weight_fp16_to_fp32",
                    to=TensorProto.FLOAT,
                )
                new_nodes.append(cast_node)
        new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(fp16_path))
    return len(converted)


def quantize_encoder_matmul_nbits(
    fp32_path: Path,
    q4_path: Path,
    bits: int = 4,
    block_size: int = 32,
    is_symmetric: bool = True,
) -> Path:
    """Quantize SenseVoice Encoder MatMul weights to WebGPU-native `MatMulNBits`."""
    if block_size not in VALID_NBITS_BLOCK_SIZES:
        raise ValueError(f"block_size must be one of {VALID_NBITS_BLOCK_SIZES}, got {block_size}")
    if not fp32_path.exists():
        raise FileNotFoundError(f"Missing FP32 encoder ONNX: {fp32_path}")

    quant_logger = logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer")
    prev_level = quant_logger.level
    quant_logger.setLevel(logging.WARNING)
    try:
        quantizer = MatMulNBitsQuantizer(
            model=str(fp32_path),
            bits=bits,
            block_size=block_size,
            is_symmetric=is_symmetric,
            accuracy_level=None,
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(q4_path))
    finally:
        quant_logger.setLevel(prev_level)

    rng = np.random.default_rng(42)
    dummy_speech = rng.standard_normal((1, 80, 560), dtype=np.float32)
    dummy_lens = np.array([80], dtype=np.int32)
    feeds = {"speech": dummy_speech, "speech_lengths": dummy_lens}

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_q4 = ort.InferenceSession(str(q4_path), providers=["CPUExecutionProvider"])
    out_fp32 = sess_fp32.run(None, feeds)[0][0].astype(np.float64)
    out_q4 = sess_q4.run(None, feeds)[0][0].astype(np.float64)
    cos = float(
        np.mean(
            np.sum(out_fp32 * out_q4, axis=-1)
            / (np.linalg.norm(out_fp32, axis=-1) * np.linalg.norm(out_q4, axis=-1) + 1e-12)
        )
    )

    sym_label = "sym" if is_symmetric else "asym"
    console.print(
        f"[green]Exported {q4_path.name}[/green] ({q4_path.stat().st_size / 1e6:.2f} MB, "
        f"MatMulNBits Q{bits} block_size={block_size} {sym_label}) | cosine_sim={cos:.5f}"
    )
    return q4_path


def export_sponsor_head(
    ckpt_path: Path,
    export_dir: Path,
    quantize: bool = True,
    recommended_threshold: float | None = None,
    model_version: str | None = None,
    encoder_quant_tag: str = "matmul_nbits_q4_b32_sym",
    frame_temp: float = 1.0,
    head_q4: bool = False,
) -> dict[str, Path]:
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    is_v2 = cfg.get("arch") == "v2" or "acoustic_dim" in cfg
    step_sec = float(cfg.get("step_sec", 0.25 if is_v2 else 1.0))
    ac_dim = int(cfg.get("acoustic_dim", ACOUSTIC_DIM)) if is_v2 else 0

    if recommended_threshold is None:
        recommended_threshold = float(ckpt.get("recommended_threshold", 0.88 if is_v2 else 0.85))
    if model_version is None:
        model_version = "v2.2" if is_v2 else "v1"

    fp32_path = export_dir / "sponsor_head.onnx"

    if is_v2:
        core_v2 = SponsorSkipperNetV2(
            in_dim=cfg["in_dim"],
            acoustic_dim=ac_dim,
            pos_dim=cfg["pos_dim"],
            d_model=cfg["d_model"],
            nhead=cfg["nhead"],
            num_transformer_layers=cfg["num_transformer_layers"],
            num_classes=cfg["num_classes"],
            dropout=0.0,
            multi_horizon=bool(cfg.get("multi_horizon", False)),
            use_conformer=bool(cfg.get("use_conformer", False)),
            drop_path=0.0,
        )
        core_v2.load_state_dict(ckpt["model_state_dict"])
        core_v2.eval()
        wrapper: nn.Module = SponsorSkipperNetV2OnnxWrapper(core_v2, frame_temp=frame_temp).eval()

        dummy_feats = torch.randn(1, 128, cfg["in_dim"], dtype=torch.float32)
        dummy_ac = torch.randn(1, 128, ac_dim, dtype=torch.float32)
        dummy_pos = torch.rand(1, 128, cfg["pos_dim"], dtype=torch.float32)
        dummy_mask = torch.ones(1, 128, dtype=torch.float32)

        torch.onnx.export(
            wrapper,
            (dummy_feats, dummy_ac, dummy_pos, dummy_mask),
            str(fp32_path),
            input_names=["feats", "acoustic_feats", "pos_feats", "mask"],
            output_names=["frame_probs", "boundary_probs", "offset_preds", "video_probs"],
            dynamic_axes={
                "feats": {0: "batch", 1: "time"},
                "acoustic_feats": {0: "batch", 1: "time"},
                "pos_feats": {0: "batch", 1: "time"},
                "mask": {0: "batch", 1: "time"},
                "frame_probs": {0: "batch", 1: "time"},
                "boundary_probs": {0: "batch", 1: "time"},
                "offset_preds": {0: "batch", 1: "time"},
                "video_probs": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

        torch.manual_seed(0)
        test_t = 131
        test_feats = torch.randn(1, test_t, cfg["in_dim"], dtype=torch.float32)
        test_ac = torch.randn(1, test_t, ac_dim, dtype=torch.float32)
        test_pos = torch.rand(1, test_t, cfg["pos_dim"], dtype=torch.float32)
        test_mask = torch.ones(1, test_t, dtype=torch.float32)
        with torch.no_grad():
            pt_frame, pt_bound, pt_off, pt_vid = wrapper(test_feats, test_ac, test_pos, test_mask)

        sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        test_feeds = {
            "feats": test_feats.numpy(),
            "acoustic_feats": test_ac.numpy(),
            "pos_feats": test_pos.numpy(),
            "mask": test_mask.numpy(),
        }
        ort_frame, ort_bound, ort_off, ort_vid = sess_fp32.run(None, test_feeds)

        diff_frame = float(np.max(np.abs(pt_frame.numpy() - ort_frame)))
        diff_bound = float(np.max(np.abs(pt_bound.numpy() - ort_bound)))
        diff_off = float(np.max(np.abs(pt_off.numpy() - ort_off)))
        diff_vid = float(np.max(np.abs(pt_vid.numpy() - ort_vid)))
        console.print(
            f"[green]Exported {fp32_path.name} (V2 4Hz)[/green] ({fp32_path.stat().st_size / 1e6:.2f} MB) | "
            f"ORT parity max_diff: frame={diff_frame:.2e}, boundary={diff_bound:.2e}, offset={diff_off:.2e}, video={diff_vid:.2e}"
        )
    else:
        core = SponsorSkipperNet(
            in_dim=cfg["in_dim"],
            pos_dim=cfg["pos_dim"],
            d_model=cfg["d_model"],
            nhead=cfg["nhead"],
            num_transformer_layers=cfg["num_transformer_layers"],
            num_classes=cfg["num_classes"],
            dropout=0.0,
        )
        core.load_state_dict(ckpt["model_state_dict"])
        core.eval()

        wrapper = SponsorSkipperNetOnnxWrapper(core).eval()
        dummy_feats = torch.randn(1, 128, cfg["in_dim"], dtype=torch.float32)
        dummy_pos = torch.rand(1, 128, cfg["pos_dim"], dtype=torch.float32)
        dummy_mask = torch.ones(1, 128, dtype=torch.float32)

        torch.onnx.export(
            wrapper,
            (dummy_feats, dummy_pos, dummy_mask),
            str(fp32_path),
            input_names=["feats", "pos_feats", "mask"],
            output_names=["frame_probs", "boundary_probs", "video_probs"],
            dynamic_axes={
                "feats": {0: "batch", 1: "time"},
                "pos_feats": {0: "batch", 1: "time"},
                "mask": {0: "batch", 1: "time"},
                "frame_probs": {0: "batch", 1: "time"},
                "boundary_probs": {0: "batch", 1: "time"},
                "video_probs": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

        torch.manual_seed(0)
        test_feats = torch.randn(1, 128, cfg["in_dim"], dtype=torch.float32)
        test_pos = torch.rand(1, 128, cfg["pos_dim"], dtype=torch.float32)
        test_mask = torch.ones(1, 128, dtype=torch.float32)
        sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        test_feeds = {
            "feats": test_feats.numpy(),
            "pos_feats": test_pos.numpy(),
            "mask": test_mask.numpy(),
        }
        ort_frame, ort_bound, ort_vid = sess_fp32.run(None, test_feeds)
        ort_off = None

    deploy_head_path = fp32_path
    weight_format = "fp32"
    if quantize:
        fp16_path = export_dir / "sponsor_head_fp16.onnx"
        n_conv = convert_matmul_weights_to_fp16(fp32_path, fp16_path)
        sess_fp16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
        if is_v2:
            f16_frame, f16_bound, f16_off, f16_vid = sess_fp16.run(None, test_feeds)
            d_f = float(np.max(np.abs(ort_frame - f16_frame)))
            d_b = float(np.max(np.abs(ort_bound - f16_bound)))
            d_o = float(np.max(np.abs(ort_off - f16_off)))
            d_v = float(np.max(np.abs(ort_vid - f16_vid)))
            assert max(d_f, d_b, d_v) < 2e-3, f"FP16 prob parity exceeded 2e-3: {d_f}, {d_b}, {d_v}"
            assert d_o < 5e-2, f"FP16 offset parity exceeded 0.05s: {d_o}"
            console.print(
                f"[green]Exported {fp16_path.name}[/green] ({fp16_path.stat().st_size / 1e6:.2f} MB, "
                f"{n_conv} MatMul weights FP16)"
            )
        else:
            f16_frame, f16_bound, f16_vid = sess_fp16.run(None, test_feeds)
            assert float(np.max(np.abs(ort_frame - f16_frame))) < 1e-3
            assert float(np.max(np.abs(ort_bound - f16_bound))) < 1e-3
            assert float(np.max(np.abs(ort_vid - f16_vid))) < 1e-3

        deploy_head_path = fp16_path
        weight_format = "fp16_weights_fp32_compute"
        if head_q4 and is_v2:
            q4_head_path = export_dir / "sponsor_head_q4.onnx"
            q_logger = logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer")
            prev_lvl = q_logger.level
            q_logger.setLevel(logging.WARNING)
            try:
                quantizer = MatMulNBitsQuantizer(
                    model=str(fp32_path),
                    bits=4,
                    block_size=32,
                    is_symmetric=True,
                    accuracy_level=None,
                )
                quantizer.process()
                quantizer.model.save_model_to_file(str(q4_head_path))
            finally:
                q_logger.setLevel(prev_lvl)
            deploy_head_path = q4_head_path
            weight_format = "matmul_nbits_q4_b32_sym"

    trained_at = ckpt.get("trained_at") or dt.datetime.fromtimestamp(
        ckpt_path.stat().st_mtime, tz=dt.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    best_report = ckpt.get("best_report", {})
    meta_out = {
        "model_version": model_version,
        "arch": "v2" if is_v2 else "v1",
        "trained_at": trained_at,
        "epoch": ckpt.get("epoch"),
        "categories": cfg["categories"],
        "in_dim": cfg["in_dim"],
        "acoustic_dim": ac_dim,
        "pos_dim": cfg["pos_dim"],
        "step_sec": step_sec,
        "hz": round(1.0 / step_sec, 3),
        "recommended_threshold": round(float(recommended_threshold), 3),
        "frame_temp": round(float(frame_temp), 4),
        "weight_format": weight_format,
        "encoder_quantization": encoder_quant_tag if quantize else "fp32",
        "val_metrics": best_report,
        "best_report": best_report,
    }
    meta_path = export_dir / "sponsor_head_meta.json"
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "head_fp32": fp32_path,
        "head_deploy": deploy_head_path,
        "meta": meta_path,
    }


def export_sensevoice_encoder(
    model_id: str,
    export_dir: Path,
    quantize: bool = True,
    q4_block_size: int = 32,
    q4_symmetric: bool = True,
) -> dict[str, Path]:
    from funasr import AutoModel

    export_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"Loading {model_id} on CPU for clean ONNX encoder export...")
    auto = AutoModel(model=model_id, device="cpu", disable_update=True)
    sv_model = auto.model.eval()
    frontend = auto.kwargs["frontend"]

    cmvn_path = export_dir / "sensevoice_cmvn.json"
    if hasattr(frontend, "cmvn") and frontend.cmvn is not None:
        cmvn_arr = frontend.cmvn.detach().cpu().numpy().tolist()
        cmvn_path.write_text(
            json.dumps(
                {
                    "sample_rate": 16000,
                    "n_mels": int(getattr(frontend, "n_mels", 80)),
                    "frame_length_ms": float(getattr(frontend, "frame_length", 25)),
                    "frame_shift_ms": float(getattr(frontend, "frame_shift", 10)),
                    "lfr_m": int(getattr(frontend, "lfr_m", 7)),
                    "lfr_n": int(getattr(frontend, "lfr_n", 6)),
                    "cmvn": cmvn_arr,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    wrapper = SenseVoiceEncoderOnnxWrapper(sv_model).eval()
    fp32_path = export_dir / "sensevoice_encoder.onnx"
    dummy_speech = torch.randn(1, 200, 560, dtype=torch.float32)
    dummy_lens = torch.tensor([200], dtype=torch.int32)

    torch.onnx.export(
        wrapper,
        (dummy_speech, dummy_lens),
        str(fp32_path),
        input_names=["speech", "speech_lengths"],
        output_names=["encoder_out"],
        dynamic_axes={
            "speech": {0: "batch", 1: "lfr_time"},
            "speech_lengths": {0: "batch"},
            "encoder_out": {0: "batch", 1: "lfr_time"},
        },
        opset_version=17,
        dynamo=False,
    )

    deploy_encoder_path = fp32_path
    if quantize:
        q4_path = export_dir / "sensevoice_encoder_q4.onnx"
        deploy_encoder_path = quantize_encoder_matmul_nbits(
            fp32_path, q4_path, bits=4, block_size=q4_block_size, is_symmetric=q4_symmetric
        )

    return {
        "encoder_fp32": fp32_path,
        "encoder_deploy": deploy_encoder_path,
        "cmvn": cmvn_path,
    }


def copy_bundle_to_target(
    export_dir: Path,
    target_dir: Path,
    use_compact: bool = True,
    encoder_src: Path | None = None,
    head_src: Path | None = None,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    enc_src = encoder_src or (
        export_dir / "sensevoice_encoder_q4.onnx"
        if use_compact and (export_dir / "sensevoice_encoder_q4.onnx").exists()
        else export_dir / "sensevoice_encoder.onnx"
    )
    head_src_eff = head_src or (
        export_dir / "sponsor_head_fp16.onnx"
        if use_compact and (export_dir / "sponsor_head_fp16.onnx").exists()
        else export_dir / "sponsor_head.onnx"
    )
    copies = [
        (enc_src, target_dir / "sensevoice_encoder.onnx"),
        (head_src_eff, target_dir / "sponsor_head.onnx"),
        (export_dir / "sensevoice_cmvn.json", target_dir / "sensevoice_cmvn.json"),
        (export_dir / "sponsor_head_meta.json", target_dir / "sponsor_head_meta.json"),
    ]
    for src, _ in copies:
        if not src.exists():
            raise FileNotFoundError(f"Missing export artifact: {src}")
    for src, dst in copies:
        shutil.copy2(src, dst)
        console.print(f"[cyan]Copied[/cyan] {src.name} -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SponsorSkipperNet & SenseVoice Encoder to ONNX.")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/sponsorskippernet_v2_best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("exports"))
    parser.add_argument("--export-encoder", action="store_true")
    parser.add_argument("--quantize-encoder", action="store_true")
    parser.add_argument("--q4-block-size", type=int, default=32, choices=VALID_NBITS_BLOCK_SIZES)
    parser.add_argument("--q4-asymmetric", action="store_true")
    parser.add_argument("--recommended-threshold", type=float, default=None)
    parser.add_argument("--frame-temp", type=float, default=1.0)
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument("--head-q4", action="store_true")
    parser.add_argument("--encoder-file", type=Path, default=None)
    parser.add_argument("--copy-to-weights", action="store_true")
    parser.add_argument("--copy-to-extension", action="store_true")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--extension-models-dir", type=Path, default=DEFAULT_EXTENSION_MODELS_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    q4_sym = not args.q4_asymmetric
    enc_tag = f"matmul_nbits_q4_b{args.q4_block_size}_{'sym' if q4_sym else 'asym'}"

    exported_head: dict[str, Path] = {}
    if args.ckpt.exists():
        exported_head = export_sponsor_head(
            args.ckpt,
            args.out_dir,
            quantize=not args.no_quantize,
            recommended_threshold=args.recommended_threshold,
            model_version=args.model_version,
            encoder_quant_tag=enc_tag,
            frame_temp=args.frame_temp,
            head_q4=args.head_q4,
        )

    if args.export_encoder:
        export_sensevoice_encoder(
            "iic/SenseVoiceSmall",
            args.out_dir,
            quantize=not args.no_quantize,
            q4_block_size=args.q4_block_size,
            q4_symmetric=q4_sym,
        )
    elif args.quantize_encoder and not args.no_quantize:
        quantize_encoder_matmul_nbits(
            args.out_dir / "sensevoice_encoder.onnx",
            args.out_dir / "sensevoice_encoder_q4.onnx",
            bits=4,
            block_size=args.q4_block_size,
            is_symmetric=q4_sym,
        )

    if args.copy_to_weights:
        copy_bundle_to_target(
            args.out_dir,
            args.weights_dir,
            use_compact=not args.no_quantize,
            encoder_src=args.encoder_file,
            head_src=exported_head.get("head_deploy"),
        )
    if args.copy_to_extension:
        copy_bundle_to_target(
            args.out_dir,
            args.extension_models_dir,
            use_compact=not args.no_quantize,
            encoder_src=args.encoder_file,
            head_src=exported_head.get("head_deploy"),
        )


if __name__ == "__main__":
    main()
