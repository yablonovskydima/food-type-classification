# Usage

All commands run from the repository root.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and, for training, an NVIDIA GPU.

```bash
uv sync --all-extras
cp .env.example .env
```

Put your Kaggle token (https://www.kaggle.com/settings/api) into `KAGGLE_API_TOKEN` in `.env`.

Check the GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Trained models

Downloads both trained ONNX models from the `v1.0` GitHub Release into `checkpoints/`; enough
for prediction, the API, the demo and Docker without the dataset or training:

```bash
uv run --no-project scripts/download_model.py
uv run --no-project scripts/download_model.py --model resnet18_scratch
```

Options: `--force` replaces local models.

## Data

```bash
uv run scripts/download_data.py
uv run scripts/prepare_data.py
```

Options: `download_data.py --force | --verify-only`, `prepare_data.py --size 256`.
After changing the preparation, update the normalisation values in `src/data/constants.py`:

```bash
uv run scripts/compute_stats.py
```

## Training

```bash
uv run scripts/train.py
uv run scripts/train.py --config configs/resnet18_pretrained.yaml
```

Continue an interrupted run:

```bash
uv run scripts/train.py --resume
uv run scripts/train.py --config configs/resnet18_pretrained.yaml --resume
```

Training curves:

```bash
uv run tensorboard --logdir runs
```

Compare both runs (writes `reports/comparison/val_curves.png` and `results.md`):

```bash
uv run scripts/compare_runs.py
```

To retrain an experiment from scratch, delete `checkpoints/<experiment>`, `runs/<experiment>`
and `reports/<experiment>` first.

## Hyper-parameter tuning

Runs every trial of `configs/tuning/scratch.yaml` (30 epochs each, ~1.5 h on an RTX 3050):

```bash
uv run scripts/tune.py
uv run scripts/tune.py --only lr_0.2 mixup
```

Finished trials are skipped and interrupted ones resume when the command is run again.
Results go to `reports/tuning/scratch/` (`results.md`, `val_curves.png`, `best_config.yaml`).
To make the winner the new default, copy the changed values from `best_config.yaml` into
`configs/resnet18_scratch.yaml` and retrain.

## Evaluation

Validation split:

```bash
uv run scripts/evaluate.py --checkpoint checkpoints/resnet18_scratch/best.pt --output-dir reports/resnet18_scratch/val
```

Test split — once per final model:

```bash
uv run scripts/evaluate.py --checkpoint checkpoints/resnet18_scratch/best.pt --split evaluation --output-dir reports/resnet18_scratch/test
```

## Prediction

Training exports each model to ONNX (`checkpoints/<experiment>/onnx/model.onnx`); prediction,
the API, the demo and Docker use that file and do not need PyTorch.

```bash
uv run scripts/predict.py --image path/to/dish.jpg
uv run scripts/predict.py --dir path/to/photos --model checkpoints/resnet18_pretrained/onnx/model.onnx
```

Options: `--top-k N`, `--json`.

To export a checkpoint manually (e.g. one trained before exports were automatic):

```bash
uv run scripts/export_onnx.py --checkpoint checkpoints/resnet18_scratch/best.pt --output-dir checkpoints/resnet18_scratch/onnx
```

## API

```bash
uv run uvicorn app.api.main:app
```

Docs: http://localhost:8000/docs. Another model: set `MODEL_PATH` to a `model.onnx` before starting.

## Demo

```bash
uv run streamlit run app/ui/streamlit_app.py
```

Opens at http://localhost:8501 and lists every `model.onnx` under `checkpoints/`.

For Streamlit Community Cloud, deploy `app/ui/cloud_app.py` (uses `app/ui/requirements.txt`
without PyTorch and downloads the `v1.0` ONNX models on startup).

## Docker

The API serves the model from `MODEL_PATH` in `.env` (default
`checkpoints/resnet18_scratch/onnx/model.onnx`); the demo lists every `model.onnx` under
`checkpoints/`. The images contain no PyTorch.

```bash
docker compose up --build -d --wait
docker compose down
```

API: http://localhost:8000/docs · Demo: http://localhost:8501

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

Docker images and container smoke test:

```bash
docker build --target api -t food-classifier-api:local .
docker build --target demo -t food-classifier-demo:local .
uv run python docker/smoke_test.py
```
