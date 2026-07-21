import json
import yaml

from scripts.generate_memoryarena_configs import (
    render_shopping_config,
    render_search_config,
)


def _load_base_and_grid():
    base = yaml.safe_load(open("configs/base.yaml"))
    grid = yaml.safe_load(open("configs/grid/raw_cosine.yaml"))
    return base, grid


def test_render_shopping_config_uses_grid_memory_system_name():
    base, grid = _load_base_and_grid()
    config = render_shopping_config(base, grid)
    assert config["memory"]["memory_system_name"] == "raw_cosine"
    assert config["agent"]["model_name"] == "gpt-5-mini"
    assert config["task_specific"]["task_category"] == "all"


def test_render_search_config_uses_grid_memory_system_name():
    base, grid = _load_base_and_grid()
    config = render_search_config(base, grid)
    assert config["memory"]["memory_system_name"] == "raw_cosine"
    assert config["agent"]["model_name"] == "gpt-5-mini"


def test_main_writes_all_fifteen_configs_to_both_task_dirs(tmp_path, monkeypatch):
    from scripts import generate_memoryarena_configs as gen

    shopping_out = tmp_path / "shopping"
    search_out = tmp_path / "search"
    monkeypatch.setattr(gen, "SHOPPING_OUT_DIR", shopping_out)
    monkeypatch.setattr(gen, "SEARCH_OUT_DIR", search_out)

    gen.main()

    expected_names = {
        f"{write_strategy}_{retrieval_method}"
        for write_strategy in ("raw", "extracted", "summarized", "hierarchical", "structured")
        for retrieval_method in ("cosine", "bm25", "hybrid")
    }

    shopping_files = {p.stem for p in shopping_out.glob("*.json")}
    search_files = {p.stem for p in search_out.glob("*.json")}
    assert shopping_files == expected_names
    assert search_files == expected_names

    sample = json.loads((shopping_out / "raw_bm25.json").read_text())
    assert sample["memory"]["memory_system_name"] == "raw_bm25"
