#!/usr/bin/env python3
"""Detect people in the camera feed with a pretrained YOLO model.

In:  /camera/image       (sensor_msgs/Image)
Out: /detections         (vision_msgs/Detection2DArray)
     /perception/image   (sensor_msgs/Image, camera feed with boxes drawn on it)
"""
import time

import cv2
import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class Detector(Node):
    def __init__(self):
        super().__init__('detector')
        weights = self.declare_parameter('weights', '/ws/weights/yolo11n.pt').value
        self.conf = self.declare_parameter('conf', 0.4).value
        wanted = self.declare_parameter('classes', ['person']).value

        self.gpu = torch.cuda.is_available()
        self.model = YOLO(weights)  # downloaded on the first run
        self.class_ids = [i for i, name in self.model.names.items() if name in wanted]
        self.bridge = CvBridge()
        self.ms = None
        self.count = 0
        self.last_report = time.perf_counter()

        self.det_pub = self.create_publisher(Detection2DArray, 'detections', 5)
        self.img_pub = self.create_publisher(Image, 'perception/image', 1)
        # Only the newest frame is kept, so detection never falls behind the robot
        qos = qos_profile_sensor_data
        qos.depth = 1
        self.create_subscription(Image, 'camera/image', self.on_image, qos)
        self.get_logger().info(
            f'Running {weights} on {torch.cuda.get_device_name(0) if self.gpu else "CPU"}')

    def on_image(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        start = time.perf_counter()
        # FP16 halves the memory the model needs on the GPU
        result = self.model.predict(
            frame, conf=self.conf, classes=self.class_ids, half=self.gpu,
            device=0 if self.gpu else 'cpu', verbose=False)[0]
        ms = (time.perf_counter() - start) * 1000
        self.ms = ms if self.ms is None else 0.9 * self.ms + 0.1 * ms

        out = Detection2DArray(header=msg.header)
        for (x1, y1, x2, y2), score, cls in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                result.boxes.cls.int().tolist()):
            det = Detection2D(header=msg.header)
            det.bbox.center.position.x = (x1 + x2) / 2
            det.bbox.center.position.y = (y1 + y2) / 2
            det.bbox.size_x = x2 - x1
            det.bbox.size_y = y2 - y1
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.model.names[cls]
            hyp.hypothesis.score = score
            det.results.append(hyp)
            out.detections.append(det)

            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, (0, 140, 255), 2)
            cv2.putText(frame, f'{self.model.names[cls]} {score:.2f}', (p1[0], max(p1[1] - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 90, 220), 2, cv2.LINE_AA)
        cv2.putText(frame, f'{self.ms:.1f} ms', (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (40, 40, 40), 2, cv2.LINE_AA)
        self.det_pub.publish(out)
        img = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        img.header = msg.header
        self.img_pub.publish(img)

        self.count += 1
        now = time.perf_counter()
        if now - self.last_report > 5:
            self.get_logger().info(
                f'{self.count / (now - self.last_report):.1f} FPS, {self.ms:.1f} ms per frame, '
                f'{len(out.detections)} people in view')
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
