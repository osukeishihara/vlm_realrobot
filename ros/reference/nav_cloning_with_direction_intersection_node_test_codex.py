#!/usr/bin/env python3
from __future__ import print_function
import sys,json
sys.path.insert(0,'/home/osuke/gamma_ws/src/nav_cloning/scripts/with_direction')

from numpy import dtype
import roslib
roslib.load_manifest('nav_cloning')
import rospy
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from nav_cloning_with_direction_net_branch_fast import *
# from nav_cloning_with_direction_net_off import *
from skimage.transform import resize
from geometry_msgs.msg import Twist
from geometry_msgs.msg import PoseArray
from std_msgs.msg import Int8, Bool, String
from std_srvs.srv import Trigger
from nav_msgs.msg import Path
from std_msgs.msg import Int8MultiArray
#from waypoint_nav.msg import cmd_dir_intersection
from scenario_navigation_msgs.msg import cmd_dir_intersection
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_srvs.srv import Empty
from std_srvs.srv import SetBool, SetBoolResponse
import csv
import os
import time
import copy
import sys
import tf
from nav_msgs.msg import Odometry

class nav_cloning_node:
    def __init__(self):
        rospy.init_node('nav_cloning_node', anonymous=True)
        self._codex_camera_count=0
        self._codex_camera_pub=rospy.Publisher('/codex/e2e_camera_observation', String, queue_size=1)
        self.mode = rospy.get_param("/nav_cloning_node/mode", "selected_training")
        self.action_num = 1
        self.dl = deep_learning(n_action = self.action_num)
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber("/camera_center/image_raw", Image, self.callback)
        self.nav_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.replanning_active = False
        self.replanning_sub = rospy.Subscriber(
            '/replanning_active', Bool, self.callback_replanning,
            queue_size=1)
        # self.nav_pub = rospy.Publisher('/icart_mini/cmd_vel', Twist, queue_size=10)
        self.cmd_dir_sub = rospy.Subscriber("/cmd_dir_intersection", cmd_dir_intersection, self.callback_cmd,queue_size=1)
        self.action = 0.0
        self.episode = 0
        self.vel = Twist()
        self.cv_image = np.zeros((480,640,3), np.uint8)
        self.learning = False
        self.load_path = rospy.get_param('~checkpoint', roslib.packages.get_pkg_dir('nav_cloning') + '/data/model_with_dir_'+str(self.mode)+'/cit3f/branch/20260723_01:40:58/model.pt')

        self.cmd_dir_data = (0, 0, 0)

    def callback(self, data):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            self._codex_camera_count += 1
            self._codex_camera_pub.publish(String(json.dumps(dict(camera_ros_s=data.header.stamp.to_sec(),count=self._codex_camera_count,width=data.width,height=data.height,converted_size=int(self.cv_image.size)))))
        except CvBridgeError as e:
            print(e)

    def callback_cmd(self, data):
        self.cmd_dir_data = data.cmd_dir

    def callback_replanning(self, data):
        """Yield /cmd_vel control to scenario_manager during replanning."""
        self.replanning_active = data.data
        if self.replanning_active:
            self.vel = Twist()
            self.nav_pub.publish(self.vel)
    
    def loop(self):
        if self.replanning_active:
            return
        # print('\033[32m'+'test_mode'+'\033[0m')
        if self.cv_image.size != 640 * 480 * 3:
            return
        img = resize(self.cv_image, (48, 64), mode='constant')
        ros_time = str(rospy.Time.now())

        if self.episode == 0:
            self.learning = False
            self.dl.load(self.load_path)
            print("load model",self.load_path)
        
        print('\033[32m'+'test_mode'+'\033[0m')
        # stop
        if self.cmd_dir_data == (0, 0, 0):
            print('\033[32m'+'stop'+'\033[0m')
            self.vel.linear.x = 0.0
            self.vel.angular.z = 0.0
            target_action = 0.0
        else:
            print('\033[32m'+'move'+'\033[0m')
            target_action = self.dl.act(img, self.cmd_dir_data)
            self.vel.linear.x = 0.2
            self.vel.angular.z = target_action
            # if abs(target_action) >1.82:
            #     target_action=1.82
            # else:
            #     pass

        print(str(self.episode) + ", test, angular:" + str(target_action) + ", self.cmd_dir_data: " + str(self.cmd_dir_data))

        self.episode += 1
        self.nav_pub.publish(self.vel)

if __name__ == '__main__':
    rg = nav_cloning_node()
    DURATION = 0.2
    r = rospy.Rate(1 / DURATION)
    while not rospy.is_shutdown():
        rg.loop()
        r.sleep()
