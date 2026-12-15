import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui.streamlit_app import main  # noqa: E402
from scripts.download_model import MODELS, download  # noqa: E402


@st.cache_resource(show_spinner=False)
def ensure_released_models() -> tuple[str, ...]:
    for name in MODELS:
        download(name, force=False)
    return tuple(MODELS)


def run() -> None:
    ensure_released_models()
    main()


if __name__ == "__main__":
    run()
