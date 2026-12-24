#!/usr/bin/env python3
"""Collect floor images that Gazebo labels by itself.

Shuffles the factory into new layouts, places a camera at random robot positions and
saves each picture with its floor mask. Validation uses a layout that training never sees,
and the test set is the factory the robot actually works in.
"""
import argparse
import math
import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import Image

FLOOR = 1  # label of the floor in factory.sdf
RIG = '''<model name="rig"><static>true</static><pose>-8 0 0.72 0 0 0</pose><link name="link">
<sensor name="rgb" type="camera"><topic>rig/image</topic><always_on>true</always_on>
<update_rate>10</update_rate><camera>{cam}</camera></sensor>
<sensor name="seg" type="segmentation"><topic>rig/seg</topic><always_on>true</always_on>
<update_rate>10</update_rate><camera><segmentation_type>semantic</segmentation_type>{cam}</camera></sensor>
</link></model>'''
CAM = ('<horizontal_fov>1.2</horizontal_fov><image><width>640</width><height>480</height></image>'
       '<clip><near>0.1</near><far>20</far></clip>')


def fmt(values):
    return ' '.join(f'{v:.3f}' for v in values)


def recolour(model, colour):
    for material in model.iter('material'):
        for tag in ('ambient', 'diffuse'):
            material.find(tag).text = fmt([*colour, 1])


def make_world(base, out, seed):
    """Write a world with the camera rig. seed=None keeps the original factory."""
    root = ET.parse(base).getroot()
    world = root.find('world')
    models = {m.get('name'): m for m in world.findall('model')}
    rng = random.Random(seed)
    if seed is not None:
        placed = []
        for name, model in models.items():
            if name.startswith('pallet') or name == 'forklift':
                for _ in range(500):
                    x = rng.uniform(-8.5, 8.5)
                    # Sometimes leave a load inside the aisle, as happens in real factories
                    y = rng.uniform(-1.6, 1.6) if rng.random() < 0.2 else (
                        rng.uniform(1.9, 3.3) if rng.random() < 0.5 else rng.uniform(-3.6, -1.9))
                    gap = 2.4 if name == 'forklift' else 1.6
                    if all(math.dist((x, y), p[:2]) > max(gap, p[2]) for p in placed):
                        break
                placed.append((x, y, gap))
                model.find('pose').text = fmt([x, y, 0, 0, 0, rng.uniform(-3.14, 3.14)])
        grey = rng.uniform(0.25, 0.65)
        floor_colour = [min(max(grey + rng.uniform(-0.06, 0.06), 0), 1) for _ in range(3)]
        first = models['factory_floor'].find('.//visual[@name="floor"]')
        recolour(first, floor_colour)
        wall = rng.uniform(0.35, 0.9)
        recolour(models['walls'], [wall, wall * rng.uniform(0.9, 1), wall * rng.uniform(0.85, 1)])
        ambient = rng.uniform(0.3, 0.75)
        world.find('scene/ambient').text = fmt([ambient] * 3 + [1])
        sun = world.find('light')
        power = rng.uniform(0.35, 0.95)
        sun.find('diffuse').text = fmt([power, power, power * rng.uniform(0.8, 1), 1])
        sun.find('direction').text = fmt([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), -0.9])
        for actor in world.findall('actor'):
            shift = rng.uniform(-2, 2)
            for pose in actor.iter('pose'):
                v = [float(t) for t in pose.text.split()]
                pose.text = fmt([v[0] + shift] + v[1:])
    world.append(ET.fromstring(RIG.format(cam=CAM)))
    ET.ElementTree(root).write(out)
    solid = []
    for name, model in models.items():
        if name.startswith('pallet') or name == 'forklift':
            x, y = [float(t) for t in model.find('pose').text.split()][:2]
            solid.append((x, y, 1.9 if name == 'forklift' else 1.1))
    return solid


def camera_pose(rng, solid):
    """A spot the robot could stand on, usually in the aisle and looking along it."""
    while True:
        x = rng.uniform(-9, 9)
        y = rng.uniform(-1.3, 1.3) if rng.random() < 0.8 else rng.uniform(-3.6, 3.4)
        if all(math.dist((x, y), s[:2]) > s[2] for s in solid):
            break
    yaw = rng.uniform(-math.pi, math.pi)
    if rng.random() < 0.6:
        yaw = rng.gauss(0 if x < 0 else math.pi, 0.35)
    pitch = rng.gauss(0, 0.03)
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, 0.72 + rng.uniform(-0.05, 0.05)
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    p.orientation.w, p.orientation.x = cy * cp, -sy * sp
    p.orientation.y, p.orientation.z = cy * sp, sy * cp
    return p


def mask_to_polygons(mask, min_share=0.002):
    """Floor mask -> YOLO polygons. A hole is joined to its outline by a thin cut."""
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    h, w = mask.shape
    lines = []
    for i, contour in enumerate(contours):
        if tree[0][i][3] != -1 or cv2.contourArea(contour) < min_share * h * w:
            continue
        poly = cv2.approxPolyDP(contour, 1.0, True)[:, 0]
        child = tree[0][i][2]
        while child != -1:
            if cv2.contourArea(contours[child]) > 60:
                hole = cv2.approxPolyDP(contours[child], 1.0, True)[:, 0]
                d = np.linalg.norm(poly[:, None].astype(float) - hole[None], axis=2)
                a, b = np.unravel_index(d.argmin(), d.shape)
                poly = np.concatenate([poly[:a + 1], np.roll(hole, -b, axis=0), hole[b:b + 1], poly[a:]])
            child = tree[0][child][0]
        if len(poly) >= 3:
            lines.append('0 ' + ' '.join(f'{x / w:.5f} {y / h:.5f}' for x, y in poly))
    return lines


class Collector(Node):
    def __init__(self):
        super().__init__('floor_collector')
        self.bridge = CvBridge()
        self.frames = {'rgb': {}, 'seg': {}}
        self.now = 0.0
        for key, topic in (('rgb', '/rig/image'), ('seg', '/rig/seg/labels_map')):
            self.create_subscription(Image, topic, lambda m, k=key: self.keep(k, m), 10)
        self.client = self.create_client(SetEntityPose, '/world/factory/set_pose')

    def keep(self, key, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.now = max(self.now, t)
        self.frames[key][round(t, 3)] = msg
        while len(self.frames[key]) > 20:
            self.frames[key].pop(min(self.frames[key]))

    def wait(self, ready, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            value = ready()
            if value:
                return value
        return None

    def pair(self, after):
        both = [t for t in self.frames['rgb'] if t in self.frames['seg'] and t > after]
        return min(both) if both else None

    def capture(self, pose):
        future = self.client.call_async(
            SetEntityPose.Request(entity=Entity(name='rig', type=Entity.MODEL), pose=pose))
        if not self.wait(future.done, 10) or not future.result().success:
            raise RuntimeError('Gazebo did not move the camera')
        # Read everything already queued, so that no picture from the old position is used
        self.wait(lambda: False, 0.2)
        moved = self.now
        t = self.wait(lambda: self.pair(moved + 0.15), 30)
        if t is None:
            raise RuntimeError('No camera images arrived')
        image = self.bridge.imgmsg_to_cv2(self.frames['rgb'][t], 'bgr8')
        seg = self.bridge.imgmsg_to_cv2(self.frames['seg'][t], 'passthrough')
        return image, ((seg if seg.ndim == 2 else seg[:, :, 0]) == FLOOR).astype(np.uint8)


def collect(world, solid, count, split, prefix, out, seed):
    for sub in ('images', 'labels', 'masks'):
        (out / sub / split).mkdir(parents=True, exist_ok=True)
    gz = ['gz', 'sim', '-s', '-r', str(world)]
    if not os.environ.get('DISPLAY'):
        gz.insert(3, '--headless-rendering')
    log = open(out / 'gazebo.log', 'a')
    procs = [subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True) for cmd in (gz, [
        'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
        '/rig/image@sensor_msgs/msg/Image[gz.msgs.Image',
        '/rig/seg/labels_map@sensor_msgs/msg/Image[gz.msgs.Image',
        '/world/factory/set_pose@ros_gz_interfaces/srv/SetEntityPose'])]
    node = Collector()
    rng = random.Random(1000 + seed)
    saved = 0
    try:
        if not node.wait(lambda: node.client.service_is_ready() and node.pair(0), 180):
            raise RuntimeError(f'Gazebo did not start, see {out / "gazebo.log"}')
        for _ in range(count * 3):
            if saved == count:
                break
            image, mask = node.capture(camera_pose(rng, solid))
            if mask.mean() < 0.05:  # facing a wall or a shelf
                continue
            name = f'{prefix}_{saved:03d}'
            cv2.imwrite(str(out / 'images' / split / f'{name}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / 'masks' / split / f'{name}.png'), mask * 255)
            (out / 'labels' / split / f'{name}.txt').write_text('\n'.join(mask_to_polygons(mask)))
            saved += 1
    finally:
        node.destroy_node()
        for p in procs:
            for sig in (signal.SIGINT, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                    p.wait(8)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        log.close()
    print(f'{split}: {saved} images from layout "{prefix}"', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--world', type=Path, default='/ws/src/amr_perception/worlds/factory.sdf')
    ap.add_argument('--out', type=Path, default='/ws/data/floor')
    ap.add_argument('--layouts', type=int, default=6, help='shuffled layouts for training')
    ap.add_argument('--per-layout', type=int, default=100)
    a = ap.parse_args()
    # Keeps this run apart from any other simulation on the laptop
    os.environ['GZ_PARTITION'] = f'collect_{os.getpid()}'
    shutil.rmtree(a.out, ignore_errors=True)
    a.out.mkdir(parents=True)
    rclpy.init()
    jobs = [('train', f'layout{i}', i) for i in range(1, a.layouts + 1)]
    jobs += [('val', 'unseen', 99), ('test', 'factory', None)]
    with tempfile.TemporaryDirectory() as tmp:
        for split, prefix, seed in jobs:
            world = Path(tmp) / f'{prefix}.sdf'
            solid = make_world(a.world, world, seed)
            collect(world, solid, a.per_layout, split, prefix, a.out, seed or 0)
    rclpy.shutdown()
    (a.out / 'floor.yaml').write_text(
        f'path: {a.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n'
        'names:\n  0: floor\n')
    print(f"Ready: {a.out / 'floor.yaml'}")


if __name__ == '__main__':
    main()
