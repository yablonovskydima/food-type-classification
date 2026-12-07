import hashlib
from pathlib import Path

import pytest


@pytest.fixture
def downloader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script):
    module = load_script("download_model")
    release = tmp_path / "release"
    release.mkdir()
    models = {}
    for name in ("resnet18_scratch", "resnet18_pretrained"):
        content = f"onnx bytes of {name}".encode()
        (release / f"{name}.onnx").write_bytes(content)
        models[name] = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(module, "ROOT", tmp_path / "project")
    monkeypatch.setattr(module, "RELEASE_URL", release.as_uri())
    monkeypatch.setattr(module, "MODELS", models)
    return module


def test_downloads_all_models_into_checkpoints(downloader) -> None:
    assert downloader.main([]) == 0
    for name in downloader.MODELS:
        path = downloader.model_path(name)
        assert path == downloader.ROOT / "checkpoints" / name / "onnx" / "model.onnx"
        assert path.read_bytes() == f"onnx bytes of {name}".encode()


def test_selected_model_and_existing_files(downloader, capsys) -> None:
    assert downloader.main(["--model", "resnet18_scratch"]) == 0
    assert not downloader.model_path("resnet18_pretrained").exists()
    assert downloader.main(["--model", "resnet18_scratch"]) == 0
    assert "already downloaded" in capsys.readouterr().out

    local = downloader.model_path("resnet18_scratch")
    local.write_bytes(b"retrained locally")
    assert downloader.main(["--model", "resnet18_scratch"]) == 0
    assert "kept the local model" in capsys.readouterr().out
    assert local.read_bytes() == b"retrained locally"

    assert downloader.main(["--model", "resnet18_scratch", "--force"]) == 0
    assert local.read_bytes() == b"onnx bytes of resnet18_scratch"


def test_checksum_mismatch_leaves_nothing(downloader, monkeypatch, capsys) -> None:
    monkeypatch.setitem(downloader.MODELS, "resnet18_scratch", "0" * 64)
    assert downloader.main(["--model", "resnet18_scratch"]) == 1
    assert "Checksum mismatch" in capsys.readouterr().err
    assert not list(downloader.model_path("resnet18_scratch").parent.iterdir())


def test_missing_release_file_fails(downloader, tmp_path: Path, capsys) -> None:
    (tmp_path / "release" / "resnet18_scratch.onnx").unlink()
    assert downloader.main(["--model", "resnet18_scratch"]) == 1
    assert "Download failed" in capsys.readouterr().err
    assert not downloader.model_path("resnet18_scratch").exists()
