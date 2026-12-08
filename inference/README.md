# Standalone ONNX Inference CLI

Run SponsorSkipperNet offline on any local audio or video file (`.mp4`, `.mkv`, `.webm`, `.mp3`, `.m4a`, `.opus`, `.wav`) using **only `numpy`, `onnxruntime`, and `ffmpeg`** — no PyTorch, FunASR, or cloud APIs required.

## Installation

```bash
pip install -r inference/requirements.txt
```

Make sure `ffmpeg` is available on your `PATH` (optional if passing 16 kHz mono 16-bit `.wav` files directly).

## Model Weights

Place the ONNX model bundle inside `weights/` (or pass `--models-dir <dir>`):

- `sensevoice_encoder.onnx`
- `sponsor_head.onnx`
- `sensevoice_cmvn.json`
- `sponsor_head_meta.json`

## Usage

### 1. JSON Output (default)

```bash
python inference/predict.py path/to/video.mp4 --models-dir weights
```

Example output:

```json
{
  "media": "path/to/video.mp4",
  "duration_sec": 642.5,
  "model_version": "v1.2",
  "sponsor_threshold": 0.85,
  "segments": [
    {
      "category": "sponsor",
      "start": 142.25,
      "end": 198.5,
      "confidence": 0.9412
    }
  ]
}
```

### 2. SubRip (`.srt`) Subtitle Cues

```bash
python inference/predict.py path/to/podcast.mp3 --format srt --output detected.srt
```

### 3. FFmpeg Chapter Metadata

```bash
python inference/predict.py path/to/video.mp4 --format chapters --output chapters.txt
ffmpeg -i path/to/video.mp4 -i chapters.txt -map_metadata 1 -codec copy output_with_chapters.mp4
```

### 4. GPU Acceleration (optional)

Install `onnxruntime-gpu` and pass `--providers`:

```bash
python inference/predict.py path/to/video.mp4 --providers CUDAExecutionProvider CPUExecutionProvider
```
