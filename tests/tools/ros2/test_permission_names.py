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

"""readable/writable/forbidden must match every spelling ROS 2 resolves to the same name."""

import pytest

try:
    import rclpy  # noqa: F401
except ImportError:
    pytest.skip("ROS2 is not installed", allow_module_level=True)

from typing import Generator
from unittest.mock import MagicMock

from rai.communication.ros2.connectors import ROS2Connector
from rai.communication.ros2.waiters import wait_for_ros2_topics
from rai.tools.ros2 import (
    CallROS2ServiceTool,
    GetROS2TopicsNamesAndTypesTool,
    PublishROS2MessageTool,
    ReceiveROS2MessageTool,
    StartROS2ActionTool,
)
from rclpy.node import Node

from tests.communication.ros2.helpers import (
    MessagePublisher,
    multi_threaded_spinner,
    ros_setup,
    shutdown_executors_and_threads,
)

_ = ros_setup  # Explicitly use the fixture to prevent pytest warnings


@pytest.fixture
def connector(ros_setup: None) -> Generator[ROS2Connector, None, None]:
    connector = ROS2Connector()
    try:
        yield connector
    finally:
        connector.shutdown()


@pytest.fixture
def namespaced_connector(ros_setup: None) -> Generator[MagicMock, None, None]:
    """A connector whose node lives in the /robot1 namespace."""
    node = Node("permission_names_test", namespace="/robot1")
    connector = MagicMock(spec=ROS2Connector)
    connector.node = node
    try:
        yield connector
    finally:
        node.destroy_node()


@pytest.mark.parametrize(
    ("listed", "requested"),
    [("/cmd_vel", "cmd_vel"), ("cmd_vel", "/cmd_vel")],
)
def test_forbidden_matches_other_slash_spelling(
    connector: ROS2Connector, listed: str, requested: str
) -> None:
    tool = PublishROS2MessageTool(connector=connector, forbidden=[listed])
    assert not tool.is_writable(requested)
    assert not tool.is_readable(requested)
    with pytest.raises(ValueError, match="is not writable"):
        tool._run(
            topic=requested,
            message={"data": "test"},
            message_type="std_msgs/msg/String",
        )


@pytest.mark.parametrize(
    ("listed", "requested"),
    [("/cmd_vel", "cmd_vel"), ("cmd_vel", "/cmd_vel")],
)
def test_allowlists_match_other_slash_spelling(
    connector: ROS2Connector, listed: str, requested: str
) -> None:
    tool = ReceiveROS2MessageTool(
        connector=connector, readable=[listed], writable=[listed]
    )
    assert tool.is_readable(requested)
    assert tool.is_writable(requested)
    assert not tool.is_readable("/other_topic")
    assert not tool.is_writable("other_topic")


def test_forbidden_service_matches_other_slash_spelling(
    connector: ROS2Connector,
) -> None:
    tool = CallROS2ServiceTool(connector=connector, forbidden=["/reset_world"])
    with pytest.raises(ValueError, match="is not writable"):
        tool._run(
            service_name="reset_world",
            service_type="std_srvs/srv/SetBool",
            service_args={},
        )


def test_forbidden_action_matches_other_slash_spelling(
    connector: ROS2Connector,
) -> None:
    tool = StartROS2ActionTool(connector=connector, forbidden=["/navigate_to_pose"])
    with pytest.raises(ValueError, match="is not writable"):
        tool._run(  # type: ignore
            action_name="navigate_to_pose",
            action_type="nav2_msgs/action/NavigateToPose",
            action_args={},
        )


def test_topic_listing_hides_forbidden_topic_listed_without_slash(
    ros_setup: None, request: pytest.FixtureRequest
) -> None:
    allowed_topic = f"/{request.node.originalname}_allowed"  # type: ignore
    forbidden_topic = f"/{request.node.originalname}_forbidden"  # type: ignore
    publishers = [
        MessagePublisher(topic=allowed_topic),
        MessagePublisher(topic=forbidden_topic),
    ]
    executors, threads = multi_threaded_spinner(publishers)
    connector = ROS2Connector()
    try:
        wait_for_ros2_topics(
            connector, [allowed_topic, forbidden_topic], time_interval=0.1
        )
        tool = GetROS2TopicsNamesAndTypesTool(
            connector=connector, forbidden=[forbidden_topic.lstrip("/")]
        )
        response = tool._run()
        assert allowed_topic in response
        assert forbidden_topic not in response
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_namespaced_node_relative_name_is_not_the_absolute_one(
    namespaced_connector: MagicMock,
) -> None:
    # In /robot1, "cmd_vel" is /robot1/cmd_vel, so an allowlist of /cmd_vel must not let it through.
    tool = PublishROS2MessageTool(connector=namespaced_connector, writable=["/cmd_vel"])
    assert tool.is_writable("/cmd_vel")
    assert not tool.is_writable("cmd_vel")


def test_namespaced_node_forbidden_relative_name(
    namespaced_connector: MagicMock,
) -> None:
    tool = PublishROS2MessageTool(connector=namespaced_connector, forbidden=["cmd_vel"])
    assert not tool.is_writable("cmd_vel")
    assert not tool.is_writable("/robot1/cmd_vel")
    assert tool.is_writable("/cmd_vel")


def test_invalid_names_do_not_raise(connector: ROS2Connector) -> None:
    tool = PublishROS2MessageTool(
        connector=connector, writable=["not a valid name"], forbidden=["/a//b"]
    )
    assert tool.is_writable("not a valid name")
    assert not tool.is_writable("also invalid!")
    assert not tool.is_writable("/a//b")
    assert not tool.is_writable("/cmd_vel")
