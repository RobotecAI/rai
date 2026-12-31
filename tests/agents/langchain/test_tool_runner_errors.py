# Copyright (C) 2027 Robotec.AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from threading import Event

from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langchain_core.tools import ToolException, tool
from rai.agents.langchain.core import ToolRunner


def test_tool_exception_details_stay_in_logs(caplog):
    @tool
    def failing_tool() -> str:
        """Simulate a tool failure with private diagnostic information."""
        raise RuntimeError("Failed to reach private.example with token=test-secret")

    runner = ToolRunner(tools=[failing_tool])
    call = ToolCall(name=failing_tool.name, args={}, id="call_1")
    state = {"messages": [AIMessage(content="", tool_calls=[call])]}

    message = runner.invoke(state)["messages"][-1]

    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.tool_call_id == call["id"]
    assert "private.example" not in message.content
    assert "test-secret" not in message.content
    assert any(record.exc_info for record in caplog.records)


def test_interrupted_tool_warns_without_disclosing_exception():
    interrupt = Event()

    @tool
    def interrupted_tool() -> str:
        """Simulate a tool that loses its result during interruption."""
        interrupt.set()
        raise ToolException("Result unavailable from private.example")

    runner = ToolRunner(tools=[interrupted_tool])
    call = ToolCall(name=interrupted_tool.name, args={}, id="call_1")
    state = {"messages": [AIMessage(content="", tool_calls=[call])]}
    config = {"configurable": {"rai_interrupt_event": interrupt}}

    message = runner.invoke(state, config)["messages"][-1]

    assert message.status == "error"
    assert "not confirmed" in message.content
    assert "private.example" not in message.content
