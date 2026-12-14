# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from chitu.tool_call.parse import (
    ContentParser,
    FallbackTriggeredParser,
    FunctionParser,
    NameParser,
    SequenceParser,
    ToolsInfo,
    parse_stream,
    parse_string,
)

PREFIX = "\n<function="
PING = "<tool_call>\n<function=ping></tool_call>"
TOOLS = ToolsInfo([{"function": {"name": "ping"}}])
PARSER = FallbackTriggeredParser(
    "<tool_call>{}</tool_call>",
    parser=FunctionParser(SequenceParser(PREFIX + "{}>", parsers=[NameParser()])),
    outside_parser=ContentParser(),
)


async def _stream(text):
    async def chunks():
        for char in text:
            yield char

    return [delta async for delta in parse_stream(PARSER, TOOLS, chunks())]


@pytest.mark.parametrize("prior_call", ["", PING])
def test_truncated_function_prefix_remains_content(prior_call):
    """EOF before the name must not create a call or undo a previous one."""
    expected = [("ping", "{}")] if prior_call else []
    for end in range(len(PREFIX)):
        tail = "text<tool_call>" + PREFIX[:end]
        text = prior_call + tail
        content, calls = parse_string(PARSER, TOOLS, text)
        assert content == tail
        assert [(c.function.name, c.function.arguments) for c in calls] == expected

        deltas = asyncio.run(_stream(text))
        assert "".join(d.content or "" for d in deltas) == tail
        parts = [c for d in deltas for c in d.tool_calls or []]
        assert {c.index for c in parts} == ({0} if prior_call else set())
        if prior_call:
            assert "".join(c.function.name for c in parts) == "ping"
            assert "".join(c.function.arguments for c in parts) == "{}"
