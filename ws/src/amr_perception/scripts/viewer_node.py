#!/usr/bin/env python3
"""Draw the results of all perception nodes on the camera feed.

In:  /camera/image, /detections, /floor/mask
Out: /perception/image
"""
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

GREEN = (90, 200, 70)
COLOURS = [(0, 140, 255), (235, 120, 30), (200, 60, 200), (40, 60, 230), (190, 170, 0), (0, 190, 230)]


def key(msg):
    return msg.header.stamp.sec, msg.header.stamp.nanosec


class Viewer(Node):
    def __init__(self):
        super().__init__('viewer')
        self.bridge = CvBridge()
        self.frames = {}
        self.mask = None
        self.fps = None
        self.last = None
        self.pub = self.create_publisher(Image, 'perception/image', 1)
        self.create_subscription(Image, 'camera/image', self.on_image, 5)
        self.create_subscription(Image, 'floor/mask', self.on_mask, 1)
        self.create_subscription(Detection2DArray, 'detections', self.on_detections, 5)

    def on_image(self, msg):
        self.frames[key(msg)] = msg
        while len(self.frames) > 30:
            self.frames.pop(next(iter(self.frames)))

    def on_mask(self, msg):
        self.mask = self.bridge.imgmsg_to_cv2(msg, 'mono8') > 0

    def on_detections(self, msg):
        image = self.frames.get(key(msg))  # draw on the exact frame that was detected
        if image is None:
            return
        frame = self.bridge.imgmsg_to_cv2(image, 'bgr8').copy()
        if self.mask is not None and self.mask.shape == frame.shape[:2]:
            tint = cv2.addWeighted(frame, 0.65, np.full_like(frame, GREEN), 0.35, 0)
            frame[self.mask] = tint[self.mask]
        for det in msg.detections:
            c, w, h = det.bbox.center.position, det.bbox.size_x, det.bbox.size_y
            p1, p2 = (int(c.x - w / 2), int(c.y - h / 2)), (int(c.x + w / 2), int(c.y + h / 2))
            colour = COLOURS[int(det.id or 0) % len(COLOURS)]
            label = f'ID {det.id}  {det.results[0].hypothesis.score:.2f}'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = max(p1[1], th + 8)
            cv2.rectangle(frame, p1, p2, colour, 2)
            cv2.rectangle(frame, (p1[0], top - th - 8), (p1[0] + tw + 6, top), colour, -1)
            cv2.putText(frame, label, (p1[0] + 3, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        now = time.perf_counter()
        if self.last is not None:
            fps = 1 / max(now - self.last, 1e-3)
            self.fps = fps if self.fps is None else 0.95 * self.fps + 0.05 * fps
            cv2.putText(frame, f'{self.fps:.0f} FPS', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (40, 40, 40), 2, cv2.LINE_AA)
        self.last = now
        out = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        out.header = msg.header
        self.pub.publish(out)


def main():
    rclpy.init()
    node = Viewer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
