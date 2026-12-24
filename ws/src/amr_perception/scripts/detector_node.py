#!/usr/bin/env python3
"""Detect people with YOLO and follow each one with ByteTrack.

In:  /camera/image   (sensor_msgs/Image)
Out: /detections     (vision_msgs/Detection2DArray, the id field holds the track ID)
"""
import time

import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class Detector(Node):
    def __init__(self):
        super().__init__('detector')
        weights = self.declare_parameter('weights', '/ws/weights/yolo11n.pt').value
        wanted = self.declare_parameter('classes', ['person']).value
        self.tracker = self.declare_parameter(
            'tracker', get_package_share_directory('amr_perception') + '/config/bytetrack.yaml').value

        self.gpu = torch.cuda.is_available()
        self.model = YOLO(weights)  # downloaded on the first run
        self.class_ids = [i for i, name in self.model.names.items() if name in wanted]
        self.bridge = CvBridge()
        self.ms = None
        self.count = 0
        self.seen = set()
        self.last_report = time.perf_counter()

        self.pub = self.create_publisher(Detection2DArray, 'detections', 5)
        # Only the newest frame is kept, so detection never falls behind the robot
        self.create_subscription(Image, 'camera/image', self.on_image,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.get_logger().info(
            f'Running {weights} on {torch.cuda.get_device_name(0) if self.gpu else "CPU"}')

    def on_image(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        start = time.perf_counter()
        # Low-score boxes go in too: ByteTrack uses them to hold on to hidden people
        boxes = self.model.track(
            frame, persist=True, tracker=self.tracker, conf=0.1, classes=self.class_ids,
            half=self.gpu, device=0 if self.gpu else 'cpu', verbose=False)[0].boxes
        ms = (time.perf_counter() - start) * 1000
        self.ms = ms if self.ms is None else 0.9 * self.ms + 0.1 * ms

        out = Detection2DArray(header=msg.header)
        if boxes.id is not None:
            for (x, y, w, h), score, cls, track in zip(
                    boxes.xywh.tolist(), boxes.conf.tolist(),
                    boxes.cls.int().tolist(), boxes.id.int().tolist()):
                det = Detection2D(header=msg.header, id=str(track))
                det.bbox.center.position.x, det.bbox.center.position.y = x, y
                det.bbox.size_x, det.bbox.size_y = w, h
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = self.model.names[cls]
                hyp.hypothesis.score = score
                det.results.append(hyp)
                out.detections.append(det)
                self.seen.add(track)
        self.pub.publish(out)

        self.count += 1
        now = time.perf_counter()
        if now - self.last_report > 5:
            self.get_logger().info(
                f'{self.count / (now - self.last_report):.1f} FPS, {self.ms:.1f} ms per frame, '
                f'{len(out.detections)} people in view, {len(self.seen)} IDs used so far')
            self.count, self.last_report = 0, now


def main():
    rclpy.init()
    node = Detector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
