import pytest

from src.robustness.common import condition_path, load_config, read_jsonl


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["paths"] = {"out_dir": str(tmp_path / "out"), "human_dir": str(tmp_path / "human")}
    return c


@pytest.fixture(scope="session")
def real_cfg():
    return load_config()


@pytest.fixture(scope="session")
def real(real_cfg):
    """Loader for generated conditions; skips when the stage has not been run."""

    def _load(name):
        path = condition_path(real_cfg, name)
        if not path.exists():
            pytest.skip(f"{name} not built yet")
        return read_jsonl(path)

    return _load
