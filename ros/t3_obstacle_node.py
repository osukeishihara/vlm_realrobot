#!/usr/bin/env python3
"""ROS 1 publisher for the simulator's timestamped T3 protocol."""
import io
import json
from pathlib import Path
import sys
import threading
import time

from cv_bridge import CvBridge
from PIL import Image as PILImage
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from t3_client import DEFAULT_CONFIG, INVALID, infer, load_config


def main():
    rospy.init_node('t3_obstacle_check')
    config = load_config(rospy.get_param('~config', str(DEFAULT_CONFIG)))
    url = rospy.get_param('~url', config['url'])
    camera = rospy.get_param('~camera_topic', '/camera_center/image_raw')
    publisher = rospy.Publisher('/vlm/obstacle_check', String, queue_size=10)
    bridge = CvBridge()
    lock = threading.Lock()
    frame = None

    def on_image(message):
        nonlocal frame
        with lock:
            frame = message

    subscriber = rospy.Subscriber(camera, Image, on_image, queue_size=1, buff_size=2**22)
    last_stamp = rospy.Time()
    interval = 1.0 / config['frequency_hz']
    next_tick = time.monotonic()
    while not rospy.is_shutdown():
        now = time.monotonic()
        if now < next_tick:
            time.sleep(min(0.025, next_tick - now))
            continue
        next_tick = now + interval
        with lock:
            message = frame
        if message is None:
            continue
        stamp = message.header.stamp
        if stamp <= last_stamp or not 0 <= (rospy.Time.now() - stamp).to_sec() <= 0.5:
            continue
        last_stamp = stamp
        try:
            if (message.width, message.height) != (640, 480):
                raise ValueError('Expected 640x480 RGB input for simulator parity')
            buffer = io.BytesIO()
            PILImage.fromarray(bridge.imgmsg_to_cv2(message, 'rgb8')).save(buffer, format='PNG')
            answer, _ = infer(buffer.getvalue(), config, url)
        except Exception as exc:
            rospy.logwarn_throttle(5.0, 'T3 inference error: %s', str(exc))
            answer = INVALID
        if not rospy.is_shutdown():
            publisher.publish(String(data=json.dumps(
                {'answer': answer, 'stamp': [stamp.secs, stamp.nsecs]}, ensure_ascii=False)))
    subscriber.unregister()


if __name__ == '__main__':
    main()
