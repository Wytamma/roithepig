# roithepig

[![PyPI - Version](https://img.shields.io/pypi/v/roithepig.svg)](https://pypi.org/project/roithepig)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/roithepig.svg)](https://pypi.org/project/roithepig)

-----

RoiThePig is a small video-processing pipeline that uses DeepLabCut to detect a body part (e.g., a pig’s ear), crops the region-of-interest around it, splits the video into segments where detections are confident, and renders a grid preview of all segments. It’s packaged as a single command backed by a Snakemake workflow.

- Detect with DeepLabCut (config/model bundled)
- Optional downscaling for faster inference, then rescales keypoints back
- Split video into segments using likelihood threshold, min length, and gap merging
- Crop a square ROI around the body part (or draw a debug ROI on full frames)
- Create a tiled segment grid video for quick QC

**Table of Contents**

- [Requirements](#requirements)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [CLI Options](#cli-options)
- [Outputs](#outputs)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [License](#license)

## Requirements

- Python 3.8–3.12
- ffmpeg available on PATH
- Conda/Mamba recommended. The workflow defines a DeepLabCut environment at `src/roithepig/workflow/envs/deeplabcut.yaml` and will create/use it automatically when the pipeline runs.

## Installation

```console
pip install roithepig
```

## Quickstart

Process one video and produce segments plus a segment grid:

```console
roithepig run --model side --video /path/to/video.mp4
```

Or process every supported video in a directory:

```console
roithepig run --model side --video /path/to/videos
```

Results are written to `output/<VIDEO_STEM>/`.

### Models

`--model` selects the DeepLabCut model:

- `side` — bundled side-view pig model (body parts such as `L ear base`)
- `top` — bundled top-view pig model (body parts such as `L ear base`)
- `superanimal_quadruped` — DeepLabCut's [SuperAnimal-Quadruped](https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html) model zoo model. Its checkpoints (~290 MB) are downloaded on the first run and are not tracked by git. Body parts use SuperAnimal names such as `nose`, `left_earbase`, `front_left_paw`, `tail_base`.

To use SuperAnimal-Quadruped:

```console
roithepig run --model superanimal_quadruped --bodypart nose --video /path/to/video.mp4
```

## CLI Options

The command reads its interface from `snk.yaml`. Common options:

- `--model {side,top,superanimal_quadruped}` (required): Model to run
- `--video PATH` (required): Input video file, or a directory containing videos
- `--bodypart TEXT` (default: "L ear base" for `side`/`top`, "nose" for `superanimal_quadruped`): Body part to track/crop
- `--threshold FLOAT` (default: 0.6): Minimum DLC likelihood to keep frames
- `--downscale-factor FLOAT` (default: 1.0): Downscale before DLC for speed
- `--min-frames INT` (default: 30): Minimum segment length (frames)
- `--include-gap INT` (default: 1): Merge runs separated by ≤ this many low-likelihood frames
- `--cropping "x1,x2,y1,y2"`: Optional pre-cropping passed to DLC
- `--box INT` (default: 50): ROI box size (pixels)
- `--batch-size INT` (default: 2): DLC inference batch size
- `--debug` (flag): Draw ROI rectangle/center instead of cropping
- `--output-dir PATH` (default: `output`): Where to write results

For full help:

```console
roithepig --help
roithepig run --help
```

## Outputs

Given an input `/videos/pig.mp4`, the pipeline writes to `output/pig/`:

- `pig.cleaned.mkv` — ffmpeg-cleaned copy of the input used for DLC and cropping
- `pig.downscaled.mp4` — downscaled video used for DLC (may be a symlink/copy if factor=1.0)
- `pig.csv` — DeepLabCut keypoints rescaled to original resolution
- `segments/` — cropped (or debug-annotated) segment clips and `segments.tsv`
- `segment_grid.mp4` — tiled grid preview of all segments

Given an input directory, the pipeline creates one output directory per video stem. Supported video extensions are `.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, and `.wmv`.

## Examples

- Faster DLC via downscaling, stricter segmenting, larger crop box:

```console
roithepig run \
  --video tests/pig.mp4 \
  --bodypart "L ear base" \
  --threshold 0.7 \
  --min-frames 45 \
  --include-gap 2 \
  --box 128 \
  --downscale-factor 0.5
```

## Troubleshooting

- Missing ffmpeg: install via your package manager (e.g., Homebrew on macOS).
- DeepLabCut env creation: ensure you have Conda/Mamba configured; the workflow will create/use the `DEEPLABCUT` env defined in `envs/deeplabcut.yaml` automatically.
- CPU vs GPU: the shipped environment works on CPU; GPU is optional and depends on your system CUDA stack.

## Development

- Run tests (via Hatch):

```console
hatch run test
```

- Lint types:

```console
hatch run types:check
```

## License

`roithepig` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
