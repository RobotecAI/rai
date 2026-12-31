# Copyright (C) 2025 Robotec.AI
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

import logging
from functools import partial
from threading import Event, Lock
from typing import Type

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Quaternion
from langchain_core.runnables.config import ensure_config
from langchain_core.tools import ToolException
from nav2_msgs.action import NavigateToPose
from pydantic import BaseModel, Field
from rclpy.action import ActionClient
from rclpy.task import Future
from tf_transformations import quaternion_from_euler

from rai.tools.ros2.base import BaseROS2Tool
from rai.tools.ros2.navigation.bounds import WorkspaceBounds

logger = logging.getLogger(__name__)

_INTERRUPTED = (
    "Stopped waiting for navigation. Goal cancellation not confirmed. "
    "The robot may still be moving."
)


def _wait_for_reply(future: Future, interrupt: Event) -> bool:
    """Let the connector's executor spin, giving a completed reply priority."""
    while not future.done() and not future.cancelled():
        if interrupt.wait(0.05):
            return future.done() or future.cancelled()
    return True


def _terminal(reply) -> bool:
    return getattr(reply, "status", None) in (
        GoalStatus.STATUS_SUCCEEDED,
        GoalStatus.STATUS_ABORTED,
        GoalStatus.STATUS_CANCELED,
    )


def _cancel_goal(
    client: ActionClient,
    goal_future: Future,
    result: Future | None = None,
    *,
    late: bool = False,
) -> None:
    """Cancel only this call's goal and keep its client alive for the reply."""
    lock = Lock()
    released = False

    def release() -> None:
        # The terminal result can arrive before (or instead of) the cancel reply.
        nonlocal released
        with lock:
            if released:
                return
            released = True
        client.destroy()

    def on_result(reply: Future) -> None:
        try:
            terminal = _terminal(reply.result())
        except Exception:
            return  # Still waiting for the cancellation reply.
        if terminal:
            release()

    def on_cancel(reply: Future) -> None:
        try:
            if not reply.result().goals_canceling:
                logger.warning(
                    "Nav2 declined cancellation. The goal may still be active."
                )
        except Exception:
            logger.exception("Nav2 cancellation failed. The goal may still be active.")
        finally:
            release()

    try:
        handle = goal_future.result()
        if handle is not None and handle.accepted:
            cancel = handle.cancel_goal_async()
            if late:
                # Late acceptance: no result was requested by the waiting tool.
                try:
                    result = handle.get_result_async()
                except Exception:
                    logger.exception("Could not track the late Nav2 goal's result.")
            cancel.add_done_callback(on_cancel)
            if result is not None:
                result.add_done_callback(on_result)
            return
    except Exception:
        logger.exception("Could not cancel the Nav2 goal. It may still be active.")
    release()


def _get_status_string(status: int) -> str:
    """Convert GoalStatus to human-readable string.

    Reference: https://github.com/ros2/rcl_interfaces/blob/rolling/action_msgs/msg/GoalStatus.msg
    """
    status_map = {
        GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
        GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
        GoalStatus.STATUS_EXECUTING: "EXECUTING",
        GoalStatus.STATUS_CANCELING: "CANCELING",
        GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
        GoalStatus.STATUS_CANCELED: "CANCELED",
        GoalStatus.STATUS_ABORTED: "ABORTED",
    }
    return status_map.get(status, f"UNKNOWN_STATUS_{status}")


def _get_error_message(result_response) -> str:
    """Extract error message from NavigateToPose result response.

    Args:
        result_response: GetResultService.Response containing status and result fields
            - status (int8): GoalStatus value (how action ended)
            - result.error_msg (string): Nav2 error details (why it failed)
    """
    status_str = _get_status_string(result_response.status)

    if result_response.result.error_msg:
        return f"Status: {status_str}. {result_response.result.error_msg}"

    return f"Status: {status_str}"


class GetCurrentPoseToolInput(BaseModel):
    pass


class GetCurrentPoseTool(BaseROS2Tool):
    name: str = "get_current_pose"
    description: str = "Get the current pose of the robot"
    frame_id: str = Field(
        default="map", description="The frame id of the Nav2 stack (map, odom, etc.)"
    )
    robot_frame_id: str = Field(
        default="base_link",
        description="The frame id of the robot's base frame (base_link, base_footprint, etc.)",
    )
    args_schema: Type[GetCurrentPoseToolInput] = GetCurrentPoseToolInput

    def _run(self) -> str:
        transform_stamped = self.connector.get_transform(
            self.frame_id, self.robot_frame_id
        )
        return str(transform_stamped)


class NavigateToPoseBlockingToolInput(BaseModel):
    x: float = Field(
        ..., allow_inf_nan=False, description="The x coordinate of the pose"
    )
    y: float = Field(
        ..., allow_inf_nan=False, description="The y coordinate of the pose"
    )
    z: float = Field(
        ..., allow_inf_nan=False, description="The z coordinate of the pose"
    )
    yaw: float = Field(
        ..., allow_inf_nan=False, description="The yaw angle of the pose"
    )


class NavigateToPoseBlockingTool(WorkspaceBounds, BaseROS2Tool):
    name: str = "navigate_to_pose_blocking"
    description: str = "Navigate to a specific pose"
    frame_id: str = Field(
        default="map", description="The frame id of the Nav2 stack (map, odom, etc.)"
    )
    action_name: str = Field(
        default="navigate_to_pose", description="The name of the Nav2 action"
    )
    args_schema: Type[NavigateToPoseBlockingToolInput] = NavigateToPoseBlockingToolInput

    def _run(self, x: float, y: float, z: float, yaw: float) -> str:
        self.reject_out_of_bounds(x, y, z)
        interrupt = ensure_config().get("configurable", {}).get("rai_interrupt_event")
        if interrupt is not None and interrupt.is_set():
            raise ToolException("Navigation interrupted before sending the goal.")

        pose = PoseStamped()
        pose.header.frame_id = self.frame_id
        pose.header.stamp = self.connector.node.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z
        quat = quaternion_from_euler(0, 0, yaw)
        pose.pose.orientation = Quaternion(x=quat[0], y=quat[1], z=quat[2], w=quat[3])

        goal = NavigateToPose.Goal()
        goal.pose = pose

        action_client = ActionClient(
            self.connector.node, NavigateToPose, self.action_name
        )
        defer_destroy = False
        try:
            if interrupt is None:
                result_response = action_client.send_goal(goal)
            else:
                if interrupt.is_set():
                    raise ToolException(
                        "Navigation interrupted before sending the goal."
                    )
                sent = action_client.send_goal_async(goal)
                if not _wait_for_reply(sent, interrupt):
                    # A goal can still be accepted after the agent has returned.
                    sent.add_done_callback(
                        partial(_cancel_goal, action_client, late=True)
                    )
                    defer_destroy = True
                    raise ToolException(_INTERRUPTED)

                handle = sent.result()
                if handle is None:
                    raise ToolException(
                        "Navigate to pose action failed. Goal acceptance unknown."
                    )
                if not handle.accepted:
                    raise ToolException(
                        "Navigate to pose action failed. Goal rejected."
                    )
                try:
                    result = handle.get_result_async()
                    ready = _wait_for_reply(result, interrupt)
                    result_response = result.result() if ready else None
                except Exception as error:
                    if not interrupt.is_set():
                        raise
                    # Failure to retrieve the result does not mean the goal ended.
                    _cancel_goal(action_client, sent)
                    defer_destroy = True
                    raise ToolException(
                        f"{_INTERRUPTED} {type(error).__name__}: {error}"
                    ) from error

                if interrupt.is_set() and not _terminal(result_response):
                    _cancel_goal(action_client, sent, result)
                    defer_destroy = True
                    raise ToolException(_INTERRUPTED)
        except ToolException:
            # ToolRunner must record an interrupted action as an error, not a success.
            raise
        except Exception as e:
            return f"Navigate to pose action failed with exception: {type(e).__name__}: {e}"
        finally:
            if not defer_destroy:
                action_client.destroy()

        if result_response is None:
            return "Navigate to pose action failed. Please try again."

        # Validate response structure for debugging
        try:
            # Check status field (used for success/failure)
            if not hasattr(result_response, "status"):
                return (
                    f"Navigate to pose action failed. Response missing 'status' field. "
                    f"Response type: {type(result_response).__name__}"
                )

            # Check error_code field (original error source)
            if hasattr(result_response, "result") and not hasattr(
                result_response.result, "error_code"
            ):
                return (
                    f"Navigate to pose action failed. Result missing 'error_code' field. "
                    f"Result type: {type(result_response.result).__name__}"
                )

            # Check goal status (SUCCEEDED = 4)
            if result_response.status != GoalStatus.STATUS_SUCCEEDED:
                error_msg = _get_error_message(result_response)
                return f"Navigate to pose action failed. {error_msg}"

        except AttributeError as e:
            return (
                f"Navigate to pose action failed. AttributeError: {e}. "
                f"Response type: {type(result_response).__name__}"
            )

        return "Navigate to pose successful."
