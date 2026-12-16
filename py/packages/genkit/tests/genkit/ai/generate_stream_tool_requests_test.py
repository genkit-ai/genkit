# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""A generate stream shows every tool request before its tool response.

Not every model streams its tool requests; some only return them in the final
message. Those are streamed for the model, once, before the tools run.
"""

import pytest

from genkit import FinishReason, Genkit, Message, ModelResponse, ModelResponseChunk, Part, Role
from genkit.testing import ScriptedModel, define_scripted_model


def _calls(*tools: tuple[str, str | None]) -> ModelResponse:
    """A final model message requesting each ``(name, ref)`` tool."""
    return ModelResponse(
        finish_reason=FinishReason.STOP,
        message=Message(
            role=Role.MODEL,
            content=[Part.from_tool_request(name=name, input={}, ref=ref) for name, ref in tools],
        ),
    )


def _says(text: str) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.STOP,
        message=Message(role=Role.MODEL, content=[Part.from_text(text)]),
    )


def _request_chunk(*tools: tuple[str, str | None]) -> ModelResponseChunk:
    """A chunk in which the model streams each ``(name, ref)`` tool request."""
    return ModelResponseChunk(
        role=Role.MODEL,
        content=[Part.from_tool_request(name=name, input={}, ref=ref) for name, ref in tools],
    )


def _setup(*tool_names: str) -> tuple[Genkit, ScriptedModel, list[str]]:
    """A Genkit with a scripted default model and tools that record their calls."""
    ai = Genkit(model='scriptedModel')
    pm, _ = define_scripted_model(ai)
    ran: list[str] = []

    def register(name: str) -> None:
        @ai.tool(name=name)
        async def tool() -> str:
            ran.append(name)
            return f'{name} done'

    for name in tool_names:
        register(name)
    return ai, pm, ran


Shape = tuple[Role | None, int, list[tuple[str, str | None]], list[tuple[str, str | None]]]


def _shape(chunk: ModelResponseChunk) -> Shape:
    """Role, message index, tool requests and tool responses of a chunk, as ``(name, ref)`` pairs."""
    requests = [(p.tool_request.name, p.tool_request.ref) for p in chunk.content if p.tool_request is not None]
    responses = [(p.tool_response.name, p.tool_response.ref) for p in chunk.content if p.tool_response is not None]
    return (chunk.role, int(chunk.index or 0), requests, responses)


async def _stream(ai: Genkit, tools: list[str], *, return_tool_requests: bool = False) -> list[Shape]:
    stream = ai.generate_stream(prompt='go', tools=tools, return_tool_requests=return_tool_requests)
    shapes = [_shape(chunk) async for chunk in stream]
    await stream.response
    return shapes


@pytest.mark.asyncio
async def test_unstreamed_tool_request_is_streamed_before_its_response() -> None:
    ai, pm, ran = _setup('lookup')
    pm.responses = [_calls(('lookup', 'r1')), _says('done')]

    assert await _stream(ai, ['lookup']) == [
        (Role.MODEL, 0, [('lookup', 'r1')], []),
        (Role.TOOL, 1, [], [('lookup', 'r1')]),
    ]
    assert ran == ['lookup']


@pytest.mark.asyncio
async def test_unstreamed_tool_request_follows_the_model_text_in_the_same_message() -> None:
    ai, pm, _ = _setup('lookup')
    pm.responses = [_calls(('lookup', 'r1')), _says('done')]
    pm.chunks = [
        [ModelResponseChunk(role=Role.MODEL, content=[Part.from_text('thinking')])],
        [ModelResponseChunk(role=Role.MODEL, content=[Part.from_text('done')])],
    ]

    assert await _stream(ai, ['lookup']) == [
        (Role.MODEL, 0, [], []),
        (Role.MODEL, 0, [('lookup', 'r1')], []),
        (Role.TOOL, 1, [], [('lookup', 'r1')]),
        (Role.MODEL, 2, [], []),
    ]


@pytest.mark.asyncio
async def test_streamed_tool_request_is_not_repeated() -> None:
    ai, pm, _ = _setup('lookup')
    pm.responses = [_calls(('lookup', 'r1')), _says('done')]
    pm.chunks = [[_request_chunk(('lookup', 'r1'))]]

    assert await _stream(ai, ['lookup']) == [
        (Role.MODEL, 0, [('lookup', 'r1')], []),
        (Role.TOOL, 1, [], [('lookup', 'r1')]),
    ]


@pytest.mark.asyncio
async def test_tool_request_streamed_without_its_ref_is_not_repeated() -> None:
    ai, pm, _ = _setup('lookup')
    pm.responses = [_calls(('lookup', 'r1')), _says('done')]
    pm.chunks = [[_request_chunk(('lookup', None))]]

    assert await _stream(ai, ['lookup']) == [
        (Role.MODEL, 0, [('lookup', None)], []),
        (Role.TOOL, 1, [], [('lookup', 'r1')]),
    ]


@pytest.mark.asyncio
async def test_only_the_unstreamed_tool_request_is_streamed() -> None:
    ai, pm, ran = _setup('lookup', 'book')
    pm.responses = [_calls(('lookup', 'r1'), ('book', 'r2')), _says('done')]
    pm.chunks = [[_request_chunk(('lookup', 'r1'))]]

    assert await _stream(ai, ['lookup', 'book']) == [
        (Role.MODEL, 0, [('lookup', 'r1')], []),
        (Role.MODEL, 0, [('book', 'r2')], []),
        (Role.TOOL, 1, [], [('lookup', 'r1'), ('book', 'r2')]),
    ]
    assert sorted(ran) == ['book', 'lookup']


@pytest.mark.asyncio
async def test_unstreamed_tool_requests_keep_message_order_in_one_chunk() -> None:
    ai, pm, _ = _setup('lookup', 'book')
    pm.responses = [_calls(('lookup', 'r1'), ('book', 'r2')), _says('done')]

    assert await _stream(ai, ['lookup', 'book']) == [
        (Role.MODEL, 0, [('lookup', 'r1'), ('book', 'r2')], []),
        (Role.TOOL, 1, [], [('lookup', 'r1'), ('book', 'r2')]),
    ]


@pytest.mark.asyncio
async def test_streamed_tool_requests_are_tracked_per_turn() -> None:
    """A request streamed on the first turn does not hide the same one returned unstreamed on the second."""
    ai, pm, _ = _setup('lookup')
    pm.responses = [_calls(('lookup', 'r1')), _calls(('lookup', 'r1')), _says('done')]
    pm.chunks = [[_request_chunk(('lookup', 'r1'))]]

    assert await _stream(ai, ['lookup']) == [
        (Role.MODEL, 0, [('lookup', 'r1')], []),
        (Role.TOOL, 1, [], [('lookup', 'r1')]),
        (Role.MODEL, 2, [('lookup', 'r1')], []),
        (Role.TOOL, 3, [], [('lookup', 'r1')]),
    ]


@pytest.mark.asyncio
async def test_returned_tool_requests_are_streamed_without_running_the_tool() -> None:
    ai, pm, ran = _setup('lookup')
    pm.responses = [_calls(('lookup', 'r1'))]

    assert await _stream(ai, ['lookup'], return_tool_requests=True) == [
        (Role.MODEL, 0, [('lookup', 'r1')], []),
    ]
    assert ran == []


@pytest.mark.asyncio
async def test_interrupted_tool_request_is_streamed() -> None:
    ai, pm, _ = _setup()
    ai.define_interrupt(name='confirm')
    pm.responses = [_calls(('confirm', 'r1'))]

    stream = ai.generate_stream(prompt='go', tools=['confirm'])
    shapes = [_shape(chunk) async for chunk in stream]
    response = await stream.response

    assert shapes == [(Role.MODEL, 0, [('confirm', 'r1')], [])]
    assert response.finish_reason == FinishReason.INTERRUPTED


@pytest.mark.asyncio
async def test_without_a_streaming_callback_nothing_changes() -> None:
    ai, pm, ran = _setup('lookup')
    pm.responses = [_calls(('lookup', 'r1')), _says('done')]

    response = await ai.generate(prompt='go', tools=['lookup'])

    assert response.text == 'done'
    assert ran == ['lookup']
    assert [message.role for message in response.messages] == [Role.USER, Role.MODEL, Role.TOOL, Role.MODEL]
    assert pm.request_count == 2


@pytest.mark.asyncio
async def test_empty_ref_counts_as_no_ref() -> None:
    ai, pm, _ = _setup('lookup', 'book')
    pm.responses = [_calls(('lookup', ''), ('book', '')), _says('done')]
    pm.chunks = [[_request_chunk(('lookup', ''))]]

    shapes = await _stream(ai, ['lookup', 'book'])

    # book shares the empty ref with the streamed lookup, but was not streamed.
    role, index, requests, _ = shapes[1]
    assert (role, index) == (Role.MODEL, 0)
    assert [name for name, _ in requests] == ['book']
