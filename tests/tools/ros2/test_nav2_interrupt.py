# Copyright (C) 2026 Robotec.AI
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

"""Exercise the real agent and ToolRunner threads with controllable Nav2 replies."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("rclpy")

from action_msgs.msg import GoalStatus
from langchain_core.messages import AIMessage, ToolCall
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import ToolException
from langchain_core.tools import tool as make_tool
from rai.agents.langchain.agent import LangChainAgent
from rai.agents.langchain.core import ToolRunner
from rai.communication.hri_connector import HRIMessage
from rai.tools.ros2.navigation import nav2_blocking

from tests.communication.ros2.helpers import create_mock_connector_with_clock


class Goal:
    def __init__(self):
        self.sent = Event()
        self.running = Event()
        self.acceptance = Future()
        self.result = Future()
        self.cancel_reply = Future()
        self.handle = MagicMock(accepted=True)
        self.handle.get_result_async.side_effect = self.get_result
        self.handle.cancel_goal_async.return_value = self.cancel_reply
        self.destroy = MagicMock()

    def send_goal_async(self, goal):
        self.sent.set()
        return self.acceptance

    def send_goal(self, goal):
        # Model rclpy's synchronous path on the original implementation.
        handle = self.send_goal_async(goal).result()
        return handle.get_result_async().result()

    def get_result(self):
        self.running.set()
        return self.result

    def finish(self):
        if not self.acceptance.done():
            self.acceptance.set_result(self.handle)
        if not self.result.done():
            self.result.set_result(
                SimpleNamespace(
                    status=GoalStatus.STATUS_SUCCEEDED,
                    result=SimpleNamespace(error_code=0, error_msg=""),
                )
            )


@pytest.fixture
def navigation(monkeypatch):
    goals = []
    clients = deque()
    agents = []
    monkeypatch.setattr(nav2_blocking, "ActionClient", lambda *args: clients.popleft())
    monkeypatch.setattr("rai.agents.langchain.agent.get_tracing_callbacks", lambda: [])
    tool = nav2_blocking.NavigateToPoseBlockingTool(
        connector=create_mock_connector_with_clock()
    )
    runner = ToolRunner(tools=[tool])

    def navigate(state, config):
        call = ToolCall(
            name=tool.name, args=dict(x=1.0, y=2.0, z=0.0, yaw=0.5), id="go"
        )
        state["messages"].append(AIMessage(content="", tool_calls=[call]))
        return runner.invoke(state, config)

    def start(*requests, behavior="interrupt_keep_last"):
        goals.extend(requests)
        clients.extend(requests)
        agent = LangChainAgent(
            {}, RunnableLambda(navigate), new_message_behavior=behavior
        )
        agents.append(agent)
        agent.run()
        agent(HRIMessage(text="go"))
        assert requests[0].sent.wait(2)
        return agent

    with ThreadPoolExecutor() as pool:
        yield start, pool
        # Release blocked callers even when an assertion failed.
        for goal in goals:
            goal.finish()
    for agent in agents:
        agent.stop()


def test_stop_cancels_only_its_own_goal(navigation):
    start, pool = navigation
    first, other = Goal(), Goal()
    agent = start(first)
    second_agent = start(other)
    for goal in (first, other):
        goal.acceptance.set_result(goal.handle)
        assert goal.running.wait(2)

    pool.submit(agent.stop).result(timeout=2)
    agent.stop()
    first.handle.cancel_goal_async.assert_called_once_with()
    assert "not confirmed" in agent.state["messages"][-1].content
    assert agent.state["messages"][-1].status == "error"
    # The result may reach us before the cancel reply, or that reply may be lost.
    first.finish()
    first.destroy.assert_called_once_with()
    first.cancel_reply.set_result(SimpleNamespace(goals_canceling=[object()]))
    first.destroy.assert_called_once_with()

    other.finish()
    pool.submit(second_agent.wait).result(timeout=2)
    other.handle.cancel_goal_async.assert_not_called()
    assert second_agent.state["messages"][-1].content == "Navigate to pose successful."
    assert second_agent.state["messages"][-1].status == "success"
    other.destroy.assert_called_once_with()


@pytest.mark.parametrize("behavior", ["interrupt_keep_last", "interrupt_take_all"])
def test_preemption_does_not_interrupt_replacement(navigation, behavior):
    start, pool = navigation
    first, replacement = Goal(), Goal()
    agent = start(first, replacement, behavior=behavior)
    first.acceptance.set_result(first.handle)
    assert first.running.wait(2)
    agent(HRIMessage(text="new destination"))
    assert replacement.sent.wait(2)
    first.handle.cancel_goal_async.assert_called_once_with()
    first.cancel_reply.set_exception(RuntimeError("late cancel failure"))
    first.destroy.assert_called_once_with()

    replacement.finish()
    pool.submit(agent.wait).result(timeout=2)
    replacement.handle.cancel_goal_async.assert_not_called()
    assert agent.state["messages"][-1].content == "Navigate to pose successful."


@pytest.mark.parametrize("accepted", [True, False])
def test_stop_before_goal_response(navigation, accepted):
    start, pool = navigation
    goal = Goal()
    agent = start(goal)
    pool.submit(agent.stop).result(timeout=2)
    goal.destroy.assert_not_called()
    goal.handle.accepted = accepted
    goal.acceptance.set_result(goal.handle)
    if accepted:
        goal.handle.cancel_goal_async.assert_called_once_with()
        goal.finish()
        goal.destroy.assert_called_once_with()
        goal.cancel_reply.set_result(SimpleNamespace(goals_canceling=[]))
    else:
        goal.handle.cancel_goal_async.assert_not_called()
    goal.destroy.assert_called_once_with()


def test_completed_result_wins_over_stop(navigation):
    start, pool = navigation
    goal = Goal()
    agent = start(goal)
    goal.acceptance.set_result(goal.handle)
    assert goal.running.wait(2)
    goal.finish()
    pool.submit(agent.stop).result(timeout=2)
    goal.handle.cancel_goal_async.assert_not_called()
    assert agent.state["messages"][-1].content == "Navigate to pose successful."


def test_cancel_exception_does_not_claim_success(navigation):
    start, pool = navigation
    goal = Goal()
    goal.handle.cancel_goal_async.side_effect = RuntimeError("cannot cancel")
    agent = start(goal)
    goal.acceptance.set_result(goal.handle)
    assert goal.running.wait(2)
    pool.submit(agent.stop).result(timeout=2)
    goal.handle.cancel_goal_async.assert_called_once_with()
    assert "not confirmed" in agent.state["messages"][-1].content
    assert agent.state["messages"][-1].status == "error"
    goal.destroy.assert_called_once_with()


def test_interrupted_batch_skips_follow_up_call():
    interrupt = Event()
    fired = Event()

    @make_tool
    def first() -> str:
        """Simulate a tool returning after the agent requested a stop."""
        interrupt.set()
        return "interrupted"

    @make_tool
    def second() -> str:
        """This action depends on successful navigation."""
        fired.set()
        return "published"

    calls = [ToolCall(name=t.name, args={}, id=t.name) for t in (first, second)]
    state = {"messages": [AIMessage(content="", tool_calls=calls)]}
    ToolRunner(tools=[first, second]).invoke(
        state, {"configurable": {"rai_interrupt_event": interrupt}}
    )
    assert not fired.is_set()
    assert [m.tool_call_id for m in state["messages"][1:]] == ["first", "second"]
    assert state["messages"][-1].status == "error"


def test_stop_during_setup(monkeypatch):
    interrupt = Event()
    client = MagicMock()

    def create_client(*args):
        interrupt.set()
        return client

    monkeypatch.setattr(nav2_blocking, "ActionClient", create_client)
    tool = nav2_blocking.NavigateToPoseBlockingTool(
        connector=create_mock_connector_with_clock()
    )
    with pytest.raises(ToolException, match="before sending"):
        tool.invoke(
            dict(x=1.0, y=2.0, z=0.0, yaw=0.5),
            {"configurable": {"rai_interrupt_event": interrupt}},
        )
    client.send_goal_async.assert_not_called()
    client.destroy.assert_called_once_with()


@pytest.mark.parametrize("immediate", [True, False])
def test_stop_with_unavailable_result(monkeypatch, immediate):
    interrupt = Event()
    goal = Goal()
    goal.acceptance.set_result(goal.handle)

    def fail():
        interrupt.set()
        if immediate:
            raise RuntimeError("result unavailable")
        goal.result.set_exception(RuntimeError("result unavailable"))
        return goal.result

    goal.handle.get_result_async.side_effect = fail
    monkeypatch.setattr(nav2_blocking, "ActionClient", lambda *args: goal)
    tool = nav2_blocking.NavigateToPoseBlockingTool(
        connector=create_mock_connector_with_clock()
    )
    with pytest.raises(ToolException, match="not confirmed.*result unavailable"):
        tool.invoke(
            dict(x=1.0, y=2.0, z=0.0, yaw=0.5),
            {"configurable": {"rai_interrupt_event": interrupt}},
        )
    goal.handle.cancel_goal_async.assert_called_once_with()
    goal.destroy.assert_not_called()
    goal.cancel_reply.set_result(SimpleNamespace(goals_canceling=[object()]))
    goal.destroy.assert_called_once_with()
