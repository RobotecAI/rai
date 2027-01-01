# Copyright (C) 2024 Robotec.AI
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

import threading
import time
from contextlib import ExitStack
from multiprocessing import Pool, get_context
from typing import Any, List, Literal
from unittest.mock import MagicMock, patch

import pytest
import rclpy.executors
from nav2_msgs.action import NavigateToPose
from PIL import Image
from pydub import AudioSegment
from rai.communication.ros2 import (
    ROS2Connector,
    ROS2HRIConnector,
    ROS2HRIMessage,
    ROS2Message,
)
from rai.communication.ros2.connectors import base
from rclpy.callback_groups import (
    CallbackGroup,
    MutuallyExclusiveCallbackGroup,
    ReentrantCallbackGroup,
)
from std_msgs.msg import String
from std_srvs.srv import SetBool

from .helpers import (
    HRIMessageSubscriber,
    MessagePublisher,
    MessageSubscriber,
    ServiceServer,
    TestActionClient,
    TestActionServer,
    TestServiceClient,
    multi_threaded_spinner,
    ros_setup,
    shutdown_executors_and_threads,
)

_ = ros_setup  # Explicitly use the fixture to prevent pytest warnings


def test_executor_warns_once_then_recovers_after_delay(ros_setup: None):
    connector = ROS2Connector(executor_type="single_threaded")
    try:
        # Drive the callback ourselves without changing the clock for ROS threads.
        connector._executor_performance_timer.cancel()
        connector.last_executor_performance_time = 10.0
        with (
            patch.object(base, "time") as clock,
            patch.object(connector, "logger") as log,
        ):
            clock.time.side_effect = [13.0, 14.0]
            connector._executor_performance_callback()
            assert connector.last_executor_performance_time == 13.0
            connector._executor_performance_callback()
            assert connector.last_executor_performance_time == 14.0

        log.warning.assert_called_once()
        warning = log.warning.call_args.args[0]
        assert "SingleThreadedExecutor is 2.00 seconds behind" in warning
        assert "MultiThreadedExecutor" in warning
    finally:
        connector.shutdown()


def test_wait_for_transform_retries_until_available():
    buffer = MagicMock(spec=base.Buffer)
    buffer.can_transform.side_effect = [False, True]
    with patch.object(base, "time") as clock:
        clock.time.side_effect = [0.0, 0.0, 0.1]
        assert ROS2Connector.wait_for_transform(buffer, "map", "base_link")

    clock.sleep.assert_called_once_with(0.1)
    assert buffer.can_transform.call_count == 2
    for call in buffer.can_transform.call_args_list:
        assert call.args[:2] == ("map", "base_link")


def test_ros2_connector_send_message(ros_setup: None, request: pytest.FixtureRequest):
    topic_name = f"{request.node.originalname}_topic"  # type: ignore
    message_receiver = MessageSubscriber(topic_name)
    executors, threads = multi_threaded_spinner([message_receiver])
    connector = ROS2Connector()
    try:
        message = ROS2Message(
            payload={"data": "Hello, world!"},
            metadata={"msg_type": "std_msgs/msg/String"},
        )
        connector.send_message(
            message=message, target=topic_name, msg_type="std_msgs/msg/String"
        )
        time.sleep(1)  # wait for the message to be received
        assert message_receiver.received_messages == [String(data="Hello, world!")]
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_ros2_connector_receive_message(
    ros_setup: None, request: pytest.FixtureRequest
):
    topic_name = f"{request.node.originalname}_topic"  # type: ignore
    message_publisher = MessagePublisher(topic_name)
    executors, threads = multi_threaded_spinner([message_publisher])
    connector = ROS2Connector()
    try:
        message = connector.receive_message(topic_name, timeout_sec=1.0)
        assert message.payload == String(data="Hello, ROS2!")
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def service_call_helper(service_name: str, connector: ROS2Connector):
    message = ROS2Message(payload={"data": True})
    response = connector.service_call(
        message, target=service_name, msg_type="std_srvs/srv/SetBool"
    )
    assert response.payload == SetBool.Response(
        success=True, message="Test service called"
    )


@pytest.mark.parametrize(
    "callback_group",
    [MutuallyExclusiveCallbackGroup(), ReentrantCallbackGroup()],
    ids=["MutuallyExclusiveCallbackGroup", "ReentrantCallbackGroup"],
)
def test_ros2_connector_service_call(
    ros_setup: None, request: pytest.FixtureRequest, callback_group: CallbackGroup
):
    service_name = f"{request.node.originalname}_service"  # type: ignore
    message_receiver = ServiceServer(service_name, callback_group)
    executors, threads = multi_threaded_spinner([message_receiver])
    connector = ROS2Connector()
    try:
        service_call_helper(service_name, connector)
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


@pytest.mark.parametrize(
    "callback_group",
    [MutuallyExclusiveCallbackGroup(), ReentrantCallbackGroup()],
    ids=["MutuallyExclusiveCallbackGroup", "ReentrantCallbackGroup"],
)
def test_ros2_connector_service_call_multiple_calls(
    ros_setup: None, request: pytest.FixtureRequest, callback_group: CallbackGroup
):
    service_name = f"{request.node.originalname}_service"  # type: ignore
    message_receiver = ServiceServer(service_name, callback_group)
    executors, threads = multi_threaded_spinner([message_receiver])
    connector = ROS2Connector()
    try:
        for _ in range(3):
            service_call_helper(service_name, connector)
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


@pytest.mark.parametrize(
    "callback_group",
    [MutuallyExclusiveCallbackGroup(), ReentrantCallbackGroup()],
    ids=["MutuallyExclusiveCallbackGroup", "ReentrantCallbackGroup"],
)
def test_ros2_connector_service_call_multiple_calls_at_the_same_time_threading(
    ros_setup: None, request: pytest.FixtureRequest, callback_group: CallbackGroup
):
    service_name = f"{request.node.originalname}_service"  # type: ignore
    message_receiver = ServiceServer(service_name, callback_group)
    executors, threads = multi_threaded_spinner([message_receiver])
    connector = ROS2Connector()
    try:
        service_threads: List[threading.Thread] = []
        for _ in range(10):
            thread = threading.Thread(
                target=service_call_helper, args=(service_name, connector)
            )
            service_threads.append(thread)
            thread.start()

        for thread in service_threads:
            thread.join()
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


@pytest.mark.skip(reason="As of now, multiprocessing does not work with ROS2Connector.")
@pytest.mark.parametrize(
    "callback_group",
    [MutuallyExclusiveCallbackGroup(), ReentrantCallbackGroup()],
    ids=["MutuallyExclusiveCallbackGroup", "ReentrantCallbackGroup"],
)
def test_ros2_connector_service_call_multiple_calls_at_the_same_time_multiprocessing(
    ros_setup: None, request: pytest.FixtureRequest, callback_group: CallbackGroup
):
    service_name = f"{request.node.originalname}_service"  # type: ignore
    message_receiver = ServiceServer(service_name, callback_group)
    executors, threads = multi_threaded_spinner([message_receiver])
    connector = ROS2Connector()
    try:
        with Pool(10) as pool:
            pool.map(lambda _: service_call_helper(service_name, connector), range(10))
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_ros2_connector_send_goal(ros_setup: None, request: pytest.FixtureRequest):
    action_name = f"{request.node.originalname}_action"  # type: ignore
    action_server = TestActionServer(action_name)
    executors, threads = multi_threaded_spinner([action_server])
    connector = ROS2Connector()
    try:
        message = ROS2Message(
            payload={},
        )
        handle = connector.start_action(
            action_data=message,
            target=action_name,
            msg_type="nav2_msgs/action/NavigateToPose",
        )
        assert handle is not None
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_ros2_connector_send_goal_and_terminate_action(
    ros_setup: None, request: pytest.FixtureRequest
):
    action_name = f"{request.node.originalname}_action"  # type: ignore
    action_server = TestActionServer(action_name)
    executors, threads = multi_threaded_spinner([action_server])
    connector = ROS2Connector()
    feedbacks: List[Any] = []
    try:
        message = ROS2Message(payload={})
        handle = connector.start_action(
            action_data=message,
            target=action_name,
            on_feedback=lambda feedback: feedbacks.append(feedback),
            msg_type="nav2_msgs/action/NavigateToPose",
        )
        assert handle is not None
        feedbacks_before = feedbacks
        connector.terminate_action(handle)
        time.sleep(0.2)
        feedbacks_after = feedbacks
        assert len(feedbacks_after) == len(feedbacks_before)
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_ros2_connector_send_goal_erroneous_callback(
    ros_setup: None, request: pytest.FixtureRequest
):
    action_name = f"{request.node.originalname}_action"  # type: ignore
    action_server = TestActionServer(action_name)
    executors, threads = multi_threaded_spinner([action_server])
    connector = ROS2Connector()
    try:
        message = ROS2Message(payload={})
        handle = connector.start_action(
            action_data=message,
            target=action_name,
            on_feedback=lambda feedback: 1 / 0,  # trigger ZeroDivisionError
            msg_type="nav2_msgs/action/NavigateToPose",
        )
        assert handle is not None
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_ros2hri_default_message_publish(
    ros_setup: None, request: pytest.FixtureRequest
):
    topic_name = f"{request.node.originalname}_topic"  # type: ignore
    connector = ROS2HRIConnector()
    hri_message_receiver = HRIMessageSubscriber(topic_name)
    executors, threads = multi_threaded_spinner([hri_message_receiver])

    try:
        images = [Image.new("RGB", (100, 100), color="red")]
        audios = [AudioSegment.silent(duration=1000)]
        text = "Hello, HRI!"
        message = ROS2HRIMessage(
            text=text,
            images=images,
            audios=audios,
            message_author="ai",
            communication_id=ROS2HRIMessage.generate_conversation_id(),
        )
        connector.send_message(message, target=topic_name)
        time.sleep(1)  # wait for the message to be received

        assert len(hri_message_receiver.received_messages) > 0
        recreated_message = ROS2HRIMessage.from_ros2(
            hri_message_receiver.received_messages[0], message_author="ai"
        )

        assert message.text == recreated_message.text
        assert message.message_author == recreated_message.message_author
        assert len(message.images) == len(recreated_message.images)
        assert len(message.audios) == len(recreated_message.audios)
        assert all(
            [
                image_a == image_b
                for image_a, image_b in zip(message.images, recreated_message.images)
            ]
        )
        assert all(
            [
                audio_a == audio_b
                for audio_a, audio_b in zip(message.audios, recreated_message.audios)
            ]
        )
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_ros2_connector_create_service(ros_setup: None, request: pytest.FixtureRequest):
    connector = ROS2Connector()
    mock_callback = MagicMock()
    mock_callback.return_value = SetBool.Response()

    try:
        handle = connector.create_service(
            service_name="set_bool",
            service_type="std_srvs/srv/SetBool",
            on_request=mock_callback,
        )
        assert handle is not None
        # Give the connector's executor time to register the service in the ROS2 graph
        time.sleep(0.005)
        service_client = TestServiceClient()
        executors, threads = multi_threaded_spinner([service_client])
        service_client.send_request()
        time.sleep(0.2)
        assert mock_callback.called
    finally:
        connector.shutdown()
        shutdown_executors_and_threads(executors, threads)


def test_ros2_connector_action_call(ros_setup: None, request: pytest.FixtureRequest):
    action_name = "navigate_to_pose"
    connector = ROS2Connector()
    mock_callback = MagicMock()
    mock_callback.return_value = NavigateToPose.Result()

    try:
        action_server_handle = connector.create_action(
            action_name,
            generate_feedback_callback=mock_callback,
            action_type="nav2_msgs/action/NavigateToPose",
        )
        assert action_server_handle is not None
        action_client = TestActionClient()
        executors, threads = multi_threaded_spinner([action_client])
        action_client.send_goal()
        time.sleep(0.02)
        assert mock_callback.called
    finally:
        shutdown_executors_and_threads(executors, threads)


def test_ros2_connector_unique_names(ros_setup: None):
    connector1 = ROS2Connector()
    connector2 = ROS2Connector()
    try:
        name1 = connector1.node.get_name()
        name2 = connector2.node.get_name()
        assert name1 != name2
        assert "rai_ros2_connector_" in name1
        assert "rai_ros2_connector_" in name2
    finally:
        connector1.shutdown()
        connector2.shutdown()


@pytest.mark.timeout(60)
@pytest.mark.parametrize("executor_type", ["single_threaded", "multi_threaded"])
def test_ros2_connector_shutdown_does_not_hang(
    ros_setup: None, executor_type: Literal["single_threaded", "multi_threaded"]
):
    for _ in range(100):
        connector = ROS2Connector(executor_type=executor_type)
        connector.shutdown()
        assert not connector._thread.is_alive()


def _shutdown_during_wait_set_construction() -> None:
    rclpy.init()
    connector = ROS2Connector(executor_type="multi_threaded")
    handle = connector.node.create_subscription(
        String, "shutdown_wait_set", lambda msg: None, 1
    ).handle
    spin = connector._thread
    acquired = threading.Event()
    resume = threading.Event()
    errors = []

    class PausedWaitSet(ExitStack):
        def enter_context(self, cm):
            result = super().enter_context(cm)
            if cm is handle and threading.current_thread() is spin:
                # Keep a silent subscription alive, but let shutdown run before
                # the executor acquires its wake guards. Without a guard the
                # wait set can block forever, even after node destruction.
                acquired.set()
                assert resume.wait(5), (
                    "Shutdown did not reach join or guard destruction"
                )
            return result

    # Resume at whichever happens first. The old shutdown order destroyed
    # the guard before joining spin, leaving no way to wake the wait set.
    join = spin.join
    guard = connector._executor._guard
    destroy = guard.destroy

    def join_spin(*args, **kwargs):
        resume.set()
        return join(*args, **kwargs)

    def destroy_guard():
        destroy()
        resume.set()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            threading, "excepthook", lambda args: errors.append(args.exc_value)
        )
        patch.setattr(spin, "join", join_spin)
        patch.setattr(guard, "destroy", destroy_guard)
        patch.setattr(rclpy.executors, "ExitStack", PausedWaitSet)
        connector._executor.wake()
        try:
            assert acquired.wait(5), "Spin did not acquire the subscription"
        finally:
            connector.shutdown()
    assert not spin.is_alive()
    assert not errors, errors
    rclpy.shutdown()


def test_shutdown_during_wait_set_construction() -> None:
    # A regression leaves a non-daemon thread stuck in rcl_wait. Isolate it
    # so the rest of the test suite can still finish.
    process = get_context("spawn").Process(
        target=_shutdown_during_wait_set_construction
    )
    process.start()
    try:
        process.join(timeout=15)
        assert not process.is_alive(), (
            "Connector shutdown hung while building the wait set"
        )
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()


@pytest.mark.timeout(15)
def test_shutdown_drains_workers_before_destroying_guard_and_publishers(
    ros_setup: None, monkeypatch: pytest.MonkeyPatch
):
    connector = ROS2Connector(executor_type="multi_threaded")
    started = threading.Event()
    draining = threading.Event()
    published = threading.Event()
    pool = connector._executor._executor
    shutdown = pool.shutdown

    class PausedGroup(MutuallyExclusiveCallbackGroup):
        def beginning_execution(self, entity):
            # Pause a real timer handler just before it triggers the executor
            # guard. Both the guard and the publisher must outlive the handler.
            started.set()
            assert draining.wait(5)
            return super().beginning_execution(entity)

    def drain_workers(*args, **kwargs):
        draining.set()
        return shutdown(*args, **kwargs)

    def publish():
        connector.send_message(
            ROS2Message(payload={"data": "test"}),
            target="/shutdown_test",
            msg_type="std_msgs/msg/String",
        )

    def callback():
        publish()
        published.set()

    try:
        publish()  # Cache a publisher that the worker will reuse during shutdown.
        monkeypatch.setattr(pool, "shutdown", drain_workers)
        connector.node.create_timer(0.001, callback, callback_group=PausedGroup())
        assert started.wait(5)
    finally:
        connector.shutdown()

    assert published.is_set()
