#!/usr/bin/env python3
import time
import cv2
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge


def import_act_policy():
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

    raise ImportError("找不到 ACTPolicy")


class CheckPolicy(Node):
    def __init__(self):
        super().__init__("check_policy_uses_image")

        self.bridge = CvBridge()
        self.img = None
        self.q = None

        self.sub_img = self.create_subscription(
            Image,
            "/gripper/camera/color/image_raw",
            self.cb_img,
            10,
        )
        self.sub_q = self.create_subscription(
            JointState,
            "/joint_states_single",
            self.cb_q,
            10,
        )

    def cb_img(self, msg):
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.img = rgb

    def cb_q(self, msg):
        q = np.asarray(msg.position, dtype=np.float32)
        if q.shape[0] >= 7:
            self.q = q[:7]


def make_batch(img_rgb, q, device):
    img = img_rgb.astype(np.float32) / 255.0
    img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
    q_t = torch.from_numpy(q.astype(np.float32)).unsqueeze(0).to(device)

    return {
        "observation.images.front": img_t,
        "observation.state": q_t,
    }


def main():
    policy_path = "/home/xiang/piper_act/piper_act_model/5_1_80000/pretrained_model/"

    rclpy.init()
    node = CheckPolicy()

    print("[INFO] 等待图像和关节状态...")
    t0 = time.time()
    while rclpy.ok() and (node.img is None or node.q is None):
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - t0 > 10:
            print("[ERROR] 10秒内没收到图像或关节状态")
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ACTPolicy = import_act_policy()
    policy = ACTPolicy.from_pretrained(policy_path)
    policy.to(device)
    policy.eval()

    real_img = node.img.copy()
    black_img = np.zeros_like(real_img)
    white_img = np.ones_like(real_img) * 255
    q = node.q.copy()

    cv2.imwrite("/home/xiang/piper_act/check_real_image.jpg", cv2.cvtColor(real_img, cv2.COLOR_RGB2BGR))

    with torch.no_grad():
        if hasattr(policy, "reset"):
            policy.reset()
        a_real = policy.select_action(make_batch(real_img, q, device))

        if hasattr(policy, "reset"):
            policy.reset()
        a_black = policy.select_action(make_batch(black_img, q, device))

        if hasattr(policy, "reset"):
            policy.reset()
        a_white = policy.select_action(make_batch(white_img, q, device))

    a_real = a_real.detach().cpu().float().numpy().reshape(-1)[:7]
    a_black = a_black.detach().cpu().float().numpy().reshape(-1)[:7]
    a_white = a_white.detach().cpu().float().numpy().reshape(-1)[:7]

    print("q:", np.round(q, 4))
    print("a_real :", np.round(a_real, 4))
    print("a_black:", np.round(a_black, 4))
    print("a_white:", np.round(a_white, 4))

    print("diff real-black:", np.round(a_real - a_black, 6))
    print("diff real-white:", np.round(a_real - a_white, 6))
    print("norm real-black:", np.linalg.norm(a_real - a_black))
    print("norm real-white:", np.linalg.norm(a_real - a_white))

    print("[INFO] saved image: /home/xiang/piper_act/check_real_image.jpg")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
