#!/usr/bin/env python3
"""Mark the floor the robot can drive on.

In:  /camera/image   (sensor_msgs/Image)
Out: /floor/mask     (sensor_msgs/Image, mono8: 255 = floor, 0 = anything else)
"""
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from ultralytics import YOLO


class Floor(Node):
    def __init__(self):
        super().__init__('floor')
        weights = self.declare_parameter('weights', '/ws/weights/floor_yolo11n-seg.pt').value
        self.conf = self.declare_parameter('conf', 0.4).value
        # The floor changes slowly, so not every frame is needed
        self.every = self.declare_parameter('every', 3).value
        if not Path(weights).exists():
            raise SystemExit(f'{weights} not found. Run tools/train_floor.py first.')

        self.gpu = torch.cuda.is_available()
        self.model = YOLO(weights)
        self.bridge = CvBridge()
        self.frame_no = 0
        self.times = []
        self.last_report = time.perf_counter()
        self.pub = self.create_publisher(Image, 'floor/mask', 1)
        self.create_subscription(Image, 'camera/image', self.on_image,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def on_image(self, msg):
        self.frame_no += 1
        if self.frame_no % self.every:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        start = time.perf_counter()
        masks = self.model.predict(
            frame, conf=self.conf, retina_masks=True, half=self.gpu,
            device=0 if self.gpu else 'cpu', verbose=False)[0].masks
        floor = np.zeros(frame.shape[:2], np.uint8)
        if masks is not None:
            floor = (masks.data > 0).any(dim=0).cpu().numpy().astype(np.uint8) * 255
        self.times.append((time.perf_counter() - start) * 1000)
        out = self.bridge.cv2_to_imgmsg(floor, 'mono8')
        out.header = msg.header
        self.pub.publish(out)

        now = time.perf_counter()
        if now - self.last_report > 5:
            self.get_logger().info(
                f'{len(self.times) / (now - self.last_report):.1f} masks per second, '
                f'{np.mean(self.times):.1f} ms each, floor covers {100 * (floor > 0).mean():.0f}% of the view')
            self.times, self.last_report = [], now


def main():
    rclpy.init()
    node = Floor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
