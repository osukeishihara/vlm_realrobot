#!/usr/bin/env python3

import sys,json,time,threading
sys.path.insert(0,'/home/osuke/gamma_ws/src/intersection_detector/scripts/lrcn')
from numpy import dtype
import roslib
roslib.load_manifest('intersection_detector')
import rospy
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
# from intersection_detect_mobilenetv2 import *
# from intersection_detect_LRCN import *
# from intersection_detect_LRCN_no_buffer import *
# from intersection_detect_LRCN_all import *
from intersection_detect_LRCN_mean_off_diff_detailed_v3 import *
from skimage.transform import resize
from geometry_msgs.msg import Twist
from geometry_msgs.msg import PoseArray
from std_msgs.msg import Bool, Header, Int8, String
from std_srvs.srv import Trigger
from std_msgs.msg import Int8MultiArray
# from waypoint_nav.msg import cmd_dir_intersection
from scenario_navigation_msgs.msg import cmd_dir_intersection
# from geometry_msgs.msg import PoseWithCovarianceStamped
from std_srvs.srv import Empty
from std_srvs.srv import SetBool, SetBoolResponse
import os
import time
import sys
import tf
from nav_msgs.msg import Odometry

class intersection_detector_node:
    def __init__(self):
        rospy.init_node('intersection_detector_node', anonymous=True)
        self._codex_lock = threading.Lock()
        self._codex_frame_stamp = -1.
        self._codex_processed_stamp = -1.
        self._codex_model_forward_count = 0
        self._codex_observation_pub = rospy.Publisher('/codex/intersection_observation', String, queue_size=10)
        self.class_num = 8
        self.dl = deep_learning(class_num = self.class_num)
        if rospy.get_param("~cache_frame_features",False):
            from cached_frame_features_codex import install
            install(self.dl.net)
        self._codex_hook = self.dl.net.register_forward_hook(lambda *args: setattr(self, '_codex_model_forward_count', self._codex_model_forward_count + 1))
        self.bridge = CvBridge()
        self._generation = 0
        self._model_generation = 0
        self._replanning = False
        self._resume_time = rospy.Time(0)
        self._passage_pub = rospy.Publisher('/fresh_passage_type', Header, queue_size=1)
        self._replan_sub = rospy.Subscriber('/replanning_active', Bool, self.replan_state, queue_size=1)
        self.intersection_pub = rospy.Publisher("passage_type",cmd_dir_intersection,queue_size=1)
        self.image_sub = rospy.Subscriber("/camera_center/image_raw", Image, self.callback)
        # self.image_sub = rospy.Subscriber("/image_center", Image, self.callback)
        # Codex inference-only: training/save services are not exposed.
        # Codex inference-only: training/save services are not exposed.
        
        # Codex inference-only: training/save services are not exposed.
        self.cmd_dir_sub = rospy.Subscriber("/cmd_dir_intersection", cmd_dir_intersection, self.callback_cmd,queue_size=1)
        self.min_distance = 0.0
        self.action = 0.0
        self.episode = 0
        self.intersection = cmd_dir_intersection()
        self.path_pose = PoseArray()
        self.cv_image = np.zeros((480,640,3), np.uint8)
        self.cv_left_image = np.zeros((480,640,3), np.uint8)
        self.cv_right_image = np.zeros((480,640,3), np.uint8)
        self.learning = True
        self.start_learning = False
        self.select_dl = False
        self.start_time = time.strftime("%Y%m%d_%H:%M:%S")
        self.path = '/home/osuke/vlm_scenario_navigation_test/results/intersection_result_codex'
        self.save_path = '/home/osuke/vlm_scenario_navigation_test/results/intersection_model_codex/'

        self.load_path =rospy.get_param('~checkpoint',roslib.packages.get_pkg_dir('intersection_detector') + '/data/model/lrcn/sim/h/model_gpu.pt')
       
        self.previous_reset_time = 0
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.pos_the = 0.0
        self.is_started = False
        self.cmd_dir_data = [0,0,0,0,0,0,0,0]
        self.intersection_list = ["straight_road","dead_end","corner_right","corner_left","cross_road","3_way_right","3_way_center","3_way_left"]
        #self.cmd_dir_data = [0, 0, 0]
        self.start_time_s = rospy.get_time()
        # os.makedirs(self.path + self.start_time)

        self.target_dataset = 12000
        print("target_dataset :" , self.target_dataset)

    def callback(self, data):
        try:
            # self.cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            image = self.bridge.imgmsg_to_cv2(data, "rgb8")
            with self._codex_lock:
                self.cv_image = image
                self._codex_frame_stamp = data.header.stamp.to_sec()
                self._image_stamp = data.header.stamp
        except CvBridgeError as e:
            print(e)

    def callback_cmd(self, data):
        self.cmd_dir_data = data.intersection_label

    def callback_dl_training(self, data):
        resp = SetBoolResponse()
        self.start_learning = data.data
        resp.message = "Training: " + str(self.learning)
        resp.success = True
        return resp

    def callback_model_save(self, data):
        model_res = SetBoolResponse()
        self.dl.save(self.save_path)
        model_res.message ="model_save"
        model_res.success = True
        return model_res

    def replan_state(self, msg):
        with self._codex_lock:
            if not msg.data and self._replanning:
                self._resume_time = rospy.Time.now()
                self._generation += 1
            self._replanning = msg.data

    def loop(self):
        with self._codex_lock:
            image = self.cv_image
            frame_stamp = self._codex_frame_stamp
            if not self._replanning and frame_stamp <= self._resume_time.to_sec():
                return
            stamp = self._image_stamp
            generation = self._generation
            turning_at_capture = self._replanning
        if frame_stamp <= self._codex_processed_stamp:
            return
        self._codex_processed_stamp = frame_stamp
        if rospy.Time.now().to_sec() - frame_stamp > .5:
            return
        if self.cv_image.size != 640 * 480 * 3:
            return
        img = resize(image, (48, 64), mode='constant')
        ros_time = str(rospy.Time.now())

        if self.episode == 0:
            # self.learning = False
            self.dl.load(self.load_path)
            print("load model: ",self.load_path)
        
        if generation != self._model_generation:
            if not self.dl.first_test_flag:
                self.dl.x_cat_test = self.dl.x_cat_test[:0]
            self._model_generation = generation
            rospy.loginfo('Cleared LRCN temporal image history after U-turn')
        forwards_before = self._codex_model_forward_count
        intersection = self.dl.test(img)
        inference_ready = forwards_before != self._codex_model_forward_count
        intersection_name = self.intersection_list[intersection]
        self.intersection.intersection_name = self.intersection_list[intersection]
        print(self.intersection.intersection_name)
        with self._codex_lock:
            current = generation == self._generation
            eligible = current and not turning_at_capture and not self._replanning and (not generation or inference_ready)
            # Continue watchdog observations during the turn and temporal warm-up.
            # Only the navigation streams must wait for a fresh valid result.
            self._codex_observation_pub.publish(String(json.dumps(dict(
                camera_ros_s=frame_stamp, output_ros_s=rospy.Time.now().to_sec(),
                label=intersection_name if inference_ready else "",
                model_forward_count=self._codex_model_forward_count,
                model_forward_ready=inference_ready, navigation_eligible=eligible,
                episode=self.episode))))
            if eligible:
                self.intersection_pub.publish(self.intersection)
                self._passage_pub.publish(Header(seq=generation, stamp=stamp, frame_id=intersection_name))
        print("test" + str(self.episode) +", intersection_name: " + str(self.intersection.intersection_name))

        self.episode +=1

if __name__ == '__main__':
    rg = intersection_detector_node()
    r= rospy.Rate(8.0)
    while not rospy.is_shutdown():
        rg.loop()
        r.sleep()
