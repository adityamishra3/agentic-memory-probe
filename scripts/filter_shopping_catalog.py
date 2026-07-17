"""One-off data-prep utility: filter items_shuffle.json down to a size that
actually loads on this machine.

third_party/MemoryArena/env/env_systems/web_shopping_env/runtime/service/
launch_lite.py hardcodes `"num_products": None` (loads the ENTIRE 1.18M-item,
5.4GB items_shuffle.json on every /create call, taking 2+ hours and causing
severe swap thrashing on a 15GB-RAM machine) -- there is no config knob to
change this. It also does NOT reliably honor a MEMORYARENA_WEBSHOP_ITEMS_FILE
env var override: run_shopping.py itself (line ~410) unconditionally
hardcodes that same env var back to the DEFAULT unfiltered path in the
env_overrides dict it passes when launching the upstream launch_lite
subprocess -- so setting it in .env gets silently clobbered the moment the
real pipeline runs (only works for standalone/direct WebAgentTextEnv tests
that don't go through run_shopping.py). The fix that actually works: replace
the file at the DEFAULT path itself. The original full catalog is preserved
as items_shuffle_full_1181436.json (git-ignored, same as all of data/) for
reference or if this filter is ever re-run.

Correctness constraint: Phase A's 150 test tasks (all 5 categories: baking,
beauty, electronics, grocery, home -- see the cached HF arrow file) embed
free-text "Available Options" descriptions for distractor products alongside
one machine-checkable `target_asin` (the ground-truth answer) per step.
There is no ASIN linkage for the distractor text in the task data, and
resolving free-text descriptions to specific catalog ASINs would require
a fuzzy-matching pass over the very same 5.4GB file we're trying to avoid
loading whole. So this filter guarantees exact correctness for the one
thing that IS checkable (every target_asin actually exists in the filtered
catalog, at its real content), and adds a large random sample of other real
products so BM25/Lucene search queries the agent issues still return
plausible, real results -- not a claim of exact fidelity to each task's
literal distractor list, which is not recoverable from the task data alone.

Usage:
    third_party/MemoryArena/.memoryarena-venv/Scripts/python.exe \\
        scripts/filter_shopping_catalog.py
    # then, to actually take effect (the env var alone does NOT):
    cd third_party/MemoryArena/data/shopping
    mv items_shuffle.json items_shuffle_full_1181436.json   # if not already done
    cp items_shuffle_filtered.json items_shuffle.json
"""

import json
import random
from decimal import Decimal
from pathlib import Path

import ijson
import pyarrow as pa
import pyarrow.ipc as ipc

REPO_ROOT = Path(__file__).resolve().parent.parent
SHOPPING_DATA_DIR = REPO_ROOT / "third_party/MemoryArena/data/shopping"
# The original, full 1.18M-item catalog -- read from the renamed backup if
# the swap described above has already happened, otherwise the file still
# at its original name.
ITEMS_PATH = (
    SHOPPING_DATA_DIR / "items_shuffle_full_1181436.json"
    if (SHOPPING_DATA_DIR / "items_shuffle_full_1181436.json").exists()
    else SHOPPING_DATA_DIR / "items_shuffle.json"
)
OUTPUT_PATH = SHOPPING_DATA_DIR / "items_shuffle_filtered.json"
ARROW_PATH = (
    Path.home()
    / ".cache/huggingface/datasets/ZexueHe___memoryarena/bundled_shopping/0.0.0"
    / "da1a37c8b19280e18627ca01cf368195a5e1d92e/memoryarena-test.arrow"
)
BUFFER_SIZE = 100_000
SEED = 42


def load_target_asins(arrow_path: Path) -> set[str]:
    with pa.memory_map(str(arrow_path), "r") as source:
        table = ipc.open_stream(source).read_all()
    asins = set()
    for row_answers in table.column("answers").to_pylist():
        for answer in row_answers:
            asins.add(answer["target_asin"])
    return asins


def filter_catalog(items_path: Path, target_asins: set[str], buffer_size: int, seed: int) -> list[dict]:
    """Stream items_shuffle.json once (never loading it whole into memory),
    keeping every item whose asin is a target, plus a reservoir-sampled
    buffer of `buffer_size` other items for realistic search coverage."""
    rng = random.Random(seed)
    matched: dict[str, dict] = {}
    reservoir: list[dict] = []
    seen_non_target = 0

    with open(items_path, "rb") as f:
        for item in ijson.items(f, "item"):
            asin = item.get("asin")
            if asin in target_asins:
                matched[asin] = item
                continue

            seen_non_target += 1
            if len(reservoir) < buffer_size:
                reservoir.append(item)
            else:
                j = rng.randint(0, seen_non_target - 1)
                if j < buffer_size:
                    reservoir[j] = item

    missing = target_asins - matched.keys()
    if missing:
        raise RuntimeError(
            f"{len(missing)} target_asin(s) not found in items_shuffle.json: {sorted(missing)[:10]}..."
        )

    return list(matched.values()) + reservoir


def main() -> None:
    target_asins = load_target_asins(ARROW_PATH)
    print(f"Loaded {len(target_asins)} unique target_asin(s) from the Phase A test set.")

    filtered = filter_catalog(ITEMS_PATH, target_asins, BUFFER_SIZE, SEED)
    print(f"Filtered catalog: {len(filtered)} items "
          f"({len(target_asins)} exact targets + up to {BUFFER_SIZE} buffer).")

    def _json_default(obj):
        if isinstance(obj, Decimal):
            return float(obj)
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(filtered, f, default=_json_default)
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1e6:.1f} MB).")


if __name__ == "__main__":
    main()
