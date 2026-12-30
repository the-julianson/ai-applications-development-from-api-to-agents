import os

import pytest

from t6_grounding.t1 import no_grounding
from t6_grounding.t2 import input_api_based


@pytest.fixture(autouse=True)
def reset_token_tracker():
    no_grounding.token_tracker.total_tokens = 0
    no_grounding.token_tracker.batch_tokens = []
    input_api_based.token_tracker.total_tokens = 0
    input_api_based.token_tracker.call_tokens = []


def pytest_collection_modifyitems(config, items):
    run_live = os.environ.get("RUN_LIVE_LLM_TESTS") == "1"
    try:
        run_live = run_live or bool(config.getoption("--run-live"))
    except ValueError:
        pass
    if run_live:
        return

    skip_live = pytest.mark.skip(
        reason="Live LLM test skipped to avoid token cost. Re-run with --run-live or RUN_LIVE_LLM_TESTS=1."
    )
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
