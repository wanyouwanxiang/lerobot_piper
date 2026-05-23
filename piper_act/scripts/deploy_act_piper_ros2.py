#!/usr/bin/env python3
# coding: utf-8

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge


def import_act_policy():
    """
    兼容不同 LeRobot 版本的 ACTPolicy import 路径。
    """
    try:
        from lerobot.policies.act.modeling_act import ACTPolicy
        return ACTPolicy
    except Exception:
        pass

    try:
        from lerobot.common.policies.act.modeling_act import ACTPolicy
        return ACTPolicy
    except Exception:
        pass

    raise ImportError(
        "找不到 ACTPolicy。请确认已 conda activate lerobot，且当前环境能 import lerobot。"
    )


def load_action_minmax(stats_json: str):
    """
    从 LeRobotDataset 的 meta/stats.json 读取 action min/max。
    用于把模型输出限制在训练数据分布范围内。
    """
    if not stats_json:
        return None, None

    p = Path(stats_json).expanduser()
    if not p.exists():
        print(f"[WARN] stats_json 不存在: {p}")
        return None, None

    with open(p, "r") as f:
        stats = json.load(f)

    if "action" not in stats:
        print("[WARN] stats.json 里没有 action，跳过 action 分布限幅")
        return None, None

    amin = np.asarray(stats["action"]["min"], dtype=np.float32).reshape(-1)
    amax = np.asarray(stats["action"]["max"], dtype=np.float32).reshape(-1)

    if amin.shape[0] < 7 or amax.shape[0] < 7:
        print("[WARN] action min/max 维度小于 7，跳过 action 分布限幅")
        return None, None

    amin = amin[:7]
    amax = amax[:7]

    print("[INFO] action min:", amin)
    print("[INFO] action max:", amax)

    return amin, amax


class ACTPiperDeploy(Node):
    def __init__(self):
        super().__init__("act_piper_deploy")

        # 路径参数
        self.declare_parameter(
            "policy_path",
            "/home/xiang/pika_models/act_piper_full_chunk5_step1",
        )
        self.declare_parameter(
            "stats_json",
            "/home/xiang/pika_models/pika_act_stats.json",
        )

        # ROS topic 参数
        self.declare_parameter("image_topic", "/gripper/camera/color/image_raw")
        self.declare_parameter("joint_topic", "/joint_states_single")
        self.declare_parameter("command_topic", "/joint_states_gripper")

        # 控制参数
        self.declare_parameter("rate_hz", 5.0)
        self.declare_parameter("execute", False)

        # 图像尺寸，必须和训练数据一致：480x640
        self.declare_parameter("image_width", 640)
        self.declare_parameter("image_height", 480)

        # 真机安全参数：第一次一定保守
        self.declare_parameter("max_step_rad", 0.003)
        self.declare_parameter("max_step_gripper", 0.01)
        self.declare_parameter("alpha", 0.10)

        # 第一次建议固定夹爪
        self.declare_parameter("freeze_gripper", True)

        # 如果 JointState 顺序不是 joint0~joint6，可以通过该参数重排
        self.declare_parameter("joint_names", [])

        self.policy_path = str(self.get_parameter("policy_path").value)
        self.stats_json = str(self.get_parameter("stats_json").value)

        self.image_topic = str(self.get_parameter("image_topic").value)
        self.joint_topic = str(self.get_parameter("joint_topic").value)
        self.command_topic = str(self.get_parameter("command_topic").value)

        self.rate_hz = float(self.get_parameter("rate_hz").value)
        self.execute = bool(self.get_parameter("execute").value)

        self.image_width = int(self.get_parameter("image_width").value)
        self.image_height = int(self.get_parameter("image_height").value)

        self.max_step_rad = float(self.get_parameter("max_step_rad").value)
        self.max_step_gripper = float(self.get_parameter("max_step_gripper").value)
        self.alpha = float(self.get_parameter("alpha").value)
        self.freeze_gripper = bool(self.get_parameter("freeze_gripper").value)

        self.joint_names = list(self.get_parameter("joint_names").value)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bridge = CvBridge()

        self.latest_image_rgb = None
        self.latest_q = None
        self.latest_joint_names = None

        self.last_cmd = None
        self.last_log_time = 0.0

        self.action_min, self.action_max = load_action_minmax(self.stats_json)

        self.get_logger().info(f"Loading policy from: {self.policy_path}")
        self.get_logger().info(f"Device: {self.device}")

        ACTPolicy = import_act_policy()
        self.policy = ACTPolicy.from_pretrained(self.policy_path)
        self.policy.to(self.device)
        self.policy.eval()

        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10,
        )

        self.joint_sub = self.create_subscription(
            JointState,
            self.joint_topic,
            self.joint_callback,
            10,
        )

        # 关键：这里发布的是 JointState 到 /joint_states_gripper
        self.cmd_pub = self.create_publisher(
            JointState,
            self.command_topic,
            10,
        )

        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_loop)

        self.get_logger().info("============================================")
        self.get_logger().info("ACT Piper deploy node started")
        self.get_logger().info(f"image_topic   : {self.image_topic}")
        self.get_logger().info(f"joint_topic   : {self.joint_topic}")
        self.get_logger().info(f"command_topic : {self.command_topic}")
        self.get_logger().info(f"rate_hz       : {self.rate_hz}")
        self.get_logger().info(f"execute       : {self.execute}")
        self.get_logger().info(f"freeze_gripper: {self.freeze_gripper}")
        self.get_logger().info(f"max_step_rad  : {self.max_step_rad}")
        self.get_logger().info(f"alpha         : {self.alpha}")
        self.get_logger().info("============================================")

        if self.execute:
            self.get_logger().warn(
                "execute=true：节点会向 command_topic 发布 JointState，请确认没有其他 publisher 抢 /joint_states_gripper！"
            )

    def image_callback(self, msg: Image):
        try:
            # ROS 图像通常转成 bgr8，再转 RGB。
            # 你的训练数据已经 BGR->RGB 修正过，所以部署输入也必须是 RGB。
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            if bgr.shape[1] != self.image_width or bgr.shape[0] != self.image_height:
                bgr = cv2.resize(bgr, (self.image_width, self.image_height))

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.latest_image_rgb = rgb

        except Exception as e:
            self.get_logger().error(f"image_callback failed: {e}")

    def joint_callback(self, msg: JointState):
        try:
            q = np.asarray(msg.position, dtype=np.float32)

            if q.shape[0] < 7:
                self.get_logger().warn(f"JointState position 维度小于 7: {q.shape}")
                return

            # 如果用户指定了 joint_names，就按名字重排
            if self.joint_names:
                name_to_idx = {name: i for i, name in enumerate(msg.name)}
                ordered = []

                for name in self.joint_names:
                    if name not in name_to_idx:
                        self.get_logger().error(f"JointState 缺少关节名: {name}")
                        return
                    ordered.append(q[name_to_idx[name]])

                q = np.asarray(ordered, dtype=np.float32)
            else:
                # 默认直接取前 7 维，对应 joint0~joint6
                q = q[:7]

            self.latest_q = q
            self.latest_joint_names = list(msg.name)

        except Exception as e:
            self.get_logger().error(f"joint_callback failed: {e}")

    def make_batch(self, image_rgb: np.ndarray, q: np.ndarray):
        """
        构造 LeRobot ACTPolicy 需要的 batch。
        key 必须和训练时 LeRobotDataset 的 features 一致：
        observation.images.front
        observation.state
        """
        img = image_rgb.astype(np.float32) / 255.0
        img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)

        state_t = torch.from_numpy(q.astype(np.float32)).unsqueeze(0).to(self.device)

        batch = {
            "observation.images.front": img_t,
            "observation.state": state_t,
        }

        return batch

    def safe_action(self, pred: np.ndarray, current_q: np.ndarray):
        """
        安全层：
        1. 检查 NaN/Inf
        2. 限制到训练 action min/max
        3. 固定夹爪
        4. 限制单步最大变化
        5. 低通滤波
        """
        pred = np.asarray(pred, dtype=np.float32)
        pred = np.squeeze(pred)

        if pred.ndim == 2:
            # 兼容 [T, 7]，只取第一步
            pred = pred[0]

        pred = pred.reshape(-1)

        if pred.shape[0] < 7:
            raise RuntimeError(f"policy 输出维度小于 7: {pred.shape}")

        pred = pred[:7]

        finite_mask = np.isfinite(pred)
        pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

        # 如果某维原本不是有限数，回退到当前关节值
        for i in range(7):
            if not finite_mask[i]:
                pred[i] = current_q[i]

        # 限制在训练 action 分布范围
        if self.action_min is not None and self.action_max is not None:
            pred = np.clip(pred, self.action_min, self.action_max)

        # 第一次真机建议固定夹爪
        if self.freeze_gripper:
            pred[6] = current_q[6]

        max_step = np.array(
            [
                self.max_step_rad,
                self.max_step_rad,
                self.max_step_rad,
                self.max_step_rad,
                self.max_step_rad,
                self.max_step_rad,
                self.max_step_gripper,
            ],
            dtype=np.float32,
        )

        delta = pred - current_q
        delta = np.clip(delta, -max_step, max_step)

        target = current_q + delta

        # 初始化滤波器
        if self.last_cmd is None:
            self.last_cmd = current_q.copy()

        # 低通滤波：alpha 越小越稳，但是越慢
        safe = (1.0 - self.alpha) * self.last_cmd + self.alpha * target
        self.last_cmd = safe.copy()

        return safe, pred, delta

    def publish_joint_command(self, q_cmd: np.ndarray):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()

        msg.name = [
            "joint0",
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        ]

        msg.position = q_cmd.astype(float).tolist()
        msg.velocity = [0.0] * 7
        msg.effort = [0.0] * 7

        self.cmd_pub.publish(msg)

    def control_loop(self):
        if self.latest_image_rgb is None or self.latest_q is None:
            now = time.time()
            if now - self.last_log_time > 2.0:
                self.get_logger().info("等待图像和关节状态...")
                self.last_log_time = now
            return

        image_rgb = self.latest_image_rgb.copy()
        current_q = self.latest_q.copy()

        batch = self.make_batch(image_rgb, current_q)

        try:
            with torch.no_grad():
                # 关键：每帧 reset，只执行第一步 action
                if hasattr(self.policy, "reset"):
                    self.policy.reset()

                action = self.policy.select_action(batch)

            if isinstance(action, dict):
                if "action" not in action:
                    raise RuntimeError(f"policy 输出 dict 但没有 action key: {action.keys()}")
                action = action["action"]

            action_np = action.detach().cpu().float().numpy()
            safe, raw_pred, delta = self.safe_action(action_np, current_q)

        except Exception as e:
            self.get_logger().error(f"policy inference failed: {e}")
            return

        now = time.time()
        if now - self.last_log_time > 1.0:
            self.get_logger().info(
                "execute={} q={} raw={} delta={} safe={}".format(
                    self.execute,
                    np.round(current_q, 4),
                    np.round(raw_pred, 4),
                    np.round(delta, 5),
                    np.round(safe, 4),
                )
            )
            self.last_log_time = now

        if not self.execute:
            return

        self.publish_joint_command(safe)


def main():
    rclpy.init()
    node = ACTPiperDeploy()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt, shutting down.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
