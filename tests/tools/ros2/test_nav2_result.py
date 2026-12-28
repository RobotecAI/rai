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

"""The feedback and result tools must speak about the current goal only, and say
how it ended."""

import pytest

try:
    import rclpy  # noqa: F401

    _ = rclpy  # noqa: F841
except ImportError:
    pytest.skip("ROS2 is not installed", allow_module_level=True)

from types import SimpleNamespace
from unittest.mock import MagicMock

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rai.communication.ros2.connectors import ROS2Connector
from rai.tools.ros2.navigation import nav2
from rai.tools.ros2.navigation.nav2 import Nav2Toolkit


@pytest.fixture
def connector(monkeypatch):
    monkeypatch.setattr(nav2, "current_goal", None)
    connector = MagicMock(spec=ROS2Connector)
    connector.start_action.side_effect = ["goal-1", "goal-2"]
    return connector


@pytest.fixture
def tools(connector):
    return {tool.name: tool for tool in Nav2Toolkit(connector=connector).get_tools()}


def navigate(tools, connector):
    """Start a goal and return the callbacks that were registered for it."""
    tools["navigate_to_pose"]._run(x=1.0, y=2.0, z=0.0, yaw=0.0)
    return connector.start_action.call_args.kwargs


def finish(callbacks, status):
    response = SimpleNamespace(status=status, result=NavigateToPose.Result())
    callbacks["on_done"](MagicMock(result=lambda: response))


def test_new_goal_does_not_report_the_previous_one(tools, connector):
    first = navigate(tools, connector)
    first["on_feedback"]("near the first goal")
    finish(first, GoalStatus.STATUS_SUCCEEDED)
    assert "SUCCEEDED" in tools["get_navigate_to_pose_result"]._run()

    navigate(tools, connector)
    assert tools["get_navigate_to_pose_result"]._run() == "Action is not done yet"
    assert tools["get_navigate_to_pose_feedback"]._run() == "None"


def test_late_callbacks_of_a_replaced_goal_are_ignored(tools, connector):
    first = navigate(tools, connector)
    navigate(tools, connector)
    first["on_feedback"]("near the first goal")
    finish(first, GoalStatus.STATUS_ABORTED)
    assert tools["get_navigate_to_pose_result"]._run() == "Action is not done yet"
    assert tools["get_navigate_to_pose_feedback"]._run() == "None"


@pytest.mark.parametrize(
    "status,name",
    [
        (GoalStatus.STATUS_SUCCEEDED, "SUCCEEDED"),
        (GoalStatus.STATUS_CANCELED, "CANCELED"),
        (GoalStatus.STATUS_ABORTED, "ABORTED"),
    ],
)
def test_result_says_how_the_goal_ended(tools, connector, status, name):
    finish(navigate(tools, connector), status)
    assert f"Status: {name}." in tools["get_navigate_to_pose_result"]._run()


def test_refused_goal_leaves_the_running_one_in_place(tools, connector):
    connector.start_action.side_effect = ["goal-1", RuntimeError("not accepted")]
    navigate(tools, connector)
    with pytest.raises(RuntimeError):
        navigate(tools, connector)
    tools["cancel_navigate_to_pose"]._run()
    connector.terminate_action.assert_called_once_with("goal-1")
