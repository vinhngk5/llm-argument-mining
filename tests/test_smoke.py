"""Smoke tests verifying package layout, namespace isolation, and core imports."""

from __future__ import annotations

from pathlib import Path

import fastapi
import httpx2
from fastapi.testclient import TestClient

import llm_aes
import llm_aes.api
import llm_aes.argument_mining
import llm_aes.core
import llm_aes.data
import llm_aes.evaluation
import llm_aes.scoring


def test_package_namespace_does_not_collide_with_root_data_dir() -> None:
    """Verify `llm_aes.data` resolves to `src/llm_aes/data/` rather than `./data/`."""
    assert llm_aes.__version__ == "0.1.0"
    data_mod_file = Path(llm_aes.data.__file__ or "").resolve()
    assert data_mod_file.name == "__init__.py"
    assert data_mod_file.parts[-4:] == ("src", "llm_aes", "data", "__init__.py")


def test_subpackages_and_fastapi_httpx2_testclient() -> None:
    """Verify subpackages import cleanly and FastAPI TestClient uses httpx2 without httpx."""
    for mod in (
        llm_aes.core,
        llm_aes.data,
        llm_aes.argument_mining,
        llm_aes.scoring,
        llm_aes.evaluation,
        llm_aes.api,
    ):
        assert hasattr(mod, "__doc__")

    app = fastapi.FastAPI()

    @app.get("/ping")
    def _ping() -> dict[str, str]:
        return {"status": "ok"}

    assert issubclass(TestClient, httpx2.Client)
    with TestClient(app) as client:
        response = client.get("/ping")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
