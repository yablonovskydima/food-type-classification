import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def load_script() -> Callable[[str], ModuleType]:
    def load(name: str) -> ModuleType:
        spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS_DIR / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture(scope="session")
def onnx_model(tmp_path_factory) -> Path:
    import torch

    from src.data.constants import CLASSES
    from src.inference.onnx_export import export_checkpoint
    from src.models import build_model

    root = tmp_path_factory.mktemp("onnx_model")
    checkpoint = root / "best.pt"
    with torch.random.fork_rng():
        torch.manual_seed(0)
        state = build_model().state_dict()
    metadata = {
        "image_size": 64,
        "normalization": "food11",
        "classes": list(CLASSES),
        "experiment": "tiny",
        "epoch": 3,
        "metrics": {"macro_f1": 0.5},
    }
    torch.save({"model_state_dict": state, "metadata": metadata}, checkpoint)
    export_checkpoint(checkpoint, root / "onnx", warmup=1, iterations=1)
    return root / "onnx" / "model.onnx"
