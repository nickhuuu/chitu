# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from chitu.serve.responses_api import ResponsesCreateRequest, build_internal_messages


@pytest.mark.parametrize("kind", ["function_call", "custom_tool_call"])
def test_ignored_reasoning_preserves_parallel_tool_calls(kind):
    """Ignored replay items must not split an assistant's parallel calls."""
    arguments = {"arguments": "{}"} if kind == "function_call" else {"input": "text"}
    calls = [
        {"type": kind, "call_id": key, "name": "lookup", **arguments}
        for key in ("a", "b")
    ]
    outputs = [
        {"type": f"{kind}_output", "call_id": key, "output": key} for key in ("a", "b")
    ]
    user = {"role": "user", "content": "Look up both records"}
    history = [user, *calls, *outputs]
    expected = build_internal_messages(ResponsesCreateRequest(input=history))
    assert [message["role"] for message in expected] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [call["id"] for call in expected[1]["tool_calls"]] == ["a", "b"]

    # Replay before, between and after calls should yield the same prompt.
    for position in (1, 2, 3):
        replay = history.copy()
        replay.insert(position, {"type": "reasoning", "summary": []})
        assert build_internal_messages(ResponsesCreateRequest(input=replay)) == expected
