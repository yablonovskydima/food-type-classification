import io
from collections.abc import Callable
from pathlib import Path

import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.data.constants import CLASSES

APP_FILE = Path(__file__).resolve().parents[2] / "app" / "ui" / "streamlit_app.py"
CLOUD_APP_FILE = Path(__file__).resolve().parents[2] / "app" / "ui" / "cloud_app.py"
CLOUD_REQUIREMENTS = Path(__file__).resolve().parents[2] / "app" / "ui" / "requirements.txt"

AppFactory = Callable[[], AppTest]


def image_bytes(color: str = "orange") -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    monkeypatch.setenv("MODEL_DIR", str(directory))
    monkeypatch.delenv("MODEL_PATH", raising=False)
    return directory


def add_model(model_dir: Path, experiment: str = "resnet18_scratch") -> Path:
    path = model_dir / experiment / "onnx" / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"stub model")
    return path


@pytest.fixture
def make_app(model_dir: Path):
    st.cache_resource.clear()
    yield lambda: AppTest.from_file(str(APP_FILE), default_timeout=20).run()
    st.cache_resource.clear()


class PredictorStub:
    calls: list[dict] = []
    image_size = 224
    normalization = "food11"
    metadata = {"epoch": 42, "metrics": {"macro_f1": 0.8123}}

    def __init__(self, path):
        PredictorStub.calls.append(path)

    def predict_image(self, image, top_k):
        assert image.mode == "RGB"
        assert top_k == 5
        return [
            {"class": category, "probability": probability, "index": CLASSES.index(category)}
            for category, probability in [
                ("rice", 0.6),
                ("noodles_pasta", 0.2),
                ("bread", 0.1),
                ("soup", 0.06),
                ("dessert", 0.04),
            ]
        ]


@pytest.fixture
def predictor_stub(monkeypatch: pytest.MonkeyPatch) -> type[PredictorStub]:
    PredictorStub.calls = []
    monkeypatch.setattr("src.inference.onnx_predictor.load_onnx_model", PredictorStub)
    return PredictorStub


def test_ui_requires_trained_model(make_app: AppFactory) -> None:
    app = make_app()
    assert not app.exception
    assert "No trained model found" in app.info[0].value
    app.file_uploader[0].upload("dish.png", image_bytes(), "image/png").run()
    assert not app.exception
    assert app.button[0].disabled
    assert not app.metric


def test_only_onnx_models_are_listed(
    make_app: AppFactory,
    model_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    predictor_stub: type[PredictorStub],
) -> None:
    add_model(model_dir, "resnet18_scratch")
    add_model(model_dir, "resnet18_pretrained")
    (model_dir / "resnet18_scratch" / "best.pt").write_bytes(b"pytorch weights")
    env_model = tmp_path / "elsewhere.onnx"
    env_model.write_bytes(b"stub")
    monkeypatch.setenv("MODEL_PATH", str(env_model))

    app = make_app()

    options = app.selectbox[0].options
    assert len(options) == 3
    assert options[0].endswith("elsewhere.onnx")
    assert all(option.endswith(".onnx") for option in options)
    assert not app.info


def test_preprocessing_comes_from_the_model(
    make_app: AppFactory, model_dir: Path, predictor_stub: type[PredictorStub]
) -> None:
    add_model(model_dir)
    app = make_app()
    assert [box.label for box in app.selectbox] == ["Trained model"]
    description = " ".join(caption.value for caption in app.sidebar.caption)
    assert "224 px" in description and "food11" in description
    assert "epoch 42" in description and "0.812" in description


def test_ui_rejects_invalid_image(make_app: AppFactory) -> None:
    app = make_app()
    app.file_uploader[0].upload("dish.jpg", b"broken", "image/jpeg").run()
    assert not app.exception
    assert "valid JPG or PNG" in app.error[0].value
    assert not app.metric


def test_prediction_persists_topk_reruns_and_invalidates_on_input_changes(
    make_app: AppFactory, model_dir: Path, predictor_stub: type[PredictorStub]
) -> None:
    model = add_model(model_dir)
    app = make_app()
    app.file_uploader[0].upload("dish.png", image_bytes(), "image/png").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "Rice"
    assert any("60.0%" in c.value for c in app.caption)
    assert len(predictor_stub.calls) == 1

    app.radio[0].set_value(5).run()
    assert not app.exception
    assert app.metric[0].value == "Rice"
    assert len(predictor_stub.calls) == 1

    app.file_uploader[0].upload("other.png", image_bytes(color="green"), "image/png").run()
    assert not app.metric  # A new photo must never show stale predictions.
    app.button[0].click().run()
    assert app.metric[0].value == "Rice"
    assert len(predictor_stub.calls) == 1  # The model is cached, not reloaded per photo.

    model.write_bytes(b"re-exported model")
    app.run()
    assert not app.metric
    assert len(predictor_stub.calls) == 2


def test_ui_shows_model_load_failure_reason(
    make_app: AppFactory, model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_model(path):
        raise ValueError("invalid ONNX graph")

    monkeypatch.setattr("src.inference.onnx_predictor.load_onnx_model", broken_model)
    add_model(model_dir)
    app = make_app()
    assert not app.exception
    assert "could not be loaded" in app.error[0].value
    assert "invalid ONNX graph" in app.error[0].value
    app.file_uploader[0].upload("dish.png", image_bytes(), "image/png").run()
    assert app.button[0].disabled
    assert not app.metric


def test_cloud_entrypoint_downloads_released_models_once(
    model_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    predictor_stub: type[PredictorStub],
) -> None:
    downloads: list[tuple[str, bool]] = []

    def fake_download(name: str, force: bool) -> None:
        downloads.append((name, force))
        add_model(model_dir, name)

    monkeypatch.setattr("scripts.download_model.download", fake_download)
    st.cache_resource.clear()
    try:
        app = AppTest.from_file(str(CLOUD_APP_FILE), default_timeout=20).run()
        assert not app.exception
        assert not app.info
        assert len(app.selectbox[0].options) == 2
        assert downloads == [
            ("resnet18_scratch", False),
            ("resnet18_pretrained", False),
        ]

        app.run()
        assert not app.exception
        assert len(downloads) == 2
    finally:
        st.cache_resource.clear()


def test_cloud_requirements_exclude_torch() -> None:
    lines = [
        line.strip().lower()
        for line in CLOUD_REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert any(line.startswith("streamlit") for line in lines)
    assert any(line.startswith("onnxruntime") for line in lines)
    assert not any(line.startswith("torch") for line in lines)
