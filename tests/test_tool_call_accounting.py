"""Exercise the real mini parser and accounting with a recorded rejected turn."""

import json
import time

import pytest
from litellm import ModelResponse
from minisweagent.exceptions import FormatError, LimitsExceeded

from miniswerouter.agent.agent import MiniRouterAgent
from miniswerouter.agent.model import RouterAwareModel, ToolCallFormatError
from miniswerouter.agent.prompts import INSTANCE_TEMPLATE, SYSTEM_TEMPLATE
from miniswerouter.harness.run_instance import (
    DEFAULT_POOL,
    DEFAULT_PRICING,
    DEFAULT_TTL,
)
from swerouter.agent.loop import load_model_pool
from swerouter.cache import TTLPolicy
from swerouter.pricing import load_pricing_table
from swerouter.routers.always_model import AlwaysModelRouter


def test_rejected_response_counts_toward_budget_and_trace(tmp_path):
    # Recorded SWE-bench turn, django-12273, step 9. Only the assistant
    # envelope and token counts are needed. Omit prompts and reasoning.
    model_id = "minimax/minimax-m2.7"
    response = ModelResponse(
        model=model_id,
        choices=[{"message": {"role": "assistant", "content": None}}],
        usage={
            "prompt_tokens": 7950,
            "completion_tokens": 4096,
            "total_tokens": 12046,
            "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        },
    )
    model = RouterAwareModel(
        load_model_pool(DEFAULT_POOL),
        load_pricing_table(DEFAULT_PRICING),
        base_url="",
        api_key="",
    )
    router = AlwaysModelRouter(model_id, "replay")
    trace = tmp_path / "trace.jsonl"
    price = model.pricing_table.get(model_id)
    cost = (7950 * price.input_per_m + 4096 * price.output_per_m) / 1_000_000
    agent = MiniRouterAgent(
        model,
        None,
        router=router,
        instance_id="django__django-12273",
        trace_path=trace,
        ttl=TTLPolicy.load(DEFAULT_TTL),
        system_template=SYSTEM_TEMPLATE,
        instance_template=INSTANCE_TEMPLATE,
        budget_usd=cost,
        cost_limit=cost,
    )

    ctx = agent._build_router_context(agent.n_calls)
    decision = router.select(ctx)
    with pytest.raises(ToolCallFormatError) as caught:
        model._submodels[model_id]._parse_actions(response)
    error = caught.value
    assert isinstance(error.__cause__, FormatError)
    assert error.messages == error.__cause__.messages
    message = error.rejected_message
    model._record_response(
        message, model_id, ctx.step_index, time.time(), time.perf_counter()
    )
    agent._account_call(ctx, decision, message, error=error)
    with pytest.raises(LimitsExceeded):
        agent.query()
    agent._write_loop_summary()

    row, summary = map(json.loads, trace.read_text().splitlines())
    assert row["error"]["messages"] == [m["content"] for m in error.messages]
    assert row["raw_usage"]["completion_tokens"] == 4096
    assert row["step_cost_usd"] == row["cumulative_cost_usd"] == cost
    assert summary["step_count"] == len(model.step_log) == 1
    assert summary["total_router_cost_usd"] == agent.cost == cost
    assert summary["model_distribution"] == {model_id: 1}
