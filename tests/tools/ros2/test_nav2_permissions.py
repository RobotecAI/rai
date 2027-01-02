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

import pytest

try:
    import rclpy  # noqa: F401

    _ = rclpy  # noqa: F841
except ImportError:
    pytest.skip("ROS2 is not installed", allow_module_level=True)

from unittest.mock import MagicMock

from rai.communication.ros2.connectors import ROS2Connector
from rai.tools.ros2.navigation.nav2 import Nav2Toolkit, NavigateToPoseTool


@pytest.fixture
def connector():
    return MagicMock(spec=ROS2Connector)


def test_toolkit_forwards_permissions_to_all_tools(connector):
    toolkit = Nav2Toolkit(
        connector=connector,
        readable=["/scan"],
        writable=["navigate_to_pose"],
        forbidden=["/cmd_vel"],
    )
    tools = toolkit.get_tools()
    assert len(tools) == 4
    for tool in tools:
        assert tool.readable == ["/scan"]
        assert tool.writable == ["navigate_to_pose"]
        assert tool.forbidden == ["/cmd_vel"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"forbidden": ["navigate_to_pose"]},
        {"writable": ["other_action"]},
    ],
)
def test_navigate_to_pose_refuses_non_writable_action(connector, kwargs):
    tool = NavigateToPoseTool(connector=connector, **kwargs)
    with pytest.raises(ValueError, match="not writable"):
        tool._run(x=0.0, y=0.0, z=0.0, yaw=0.0)
    connector.start_action.assert_not_called()
