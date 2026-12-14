"""Route-edge handoff and capture-time VLM gating."""
import json
import threading
from functools import wraps

import rospy
from std_msgs.msg import Bool, Int32


def locked(callback):
    @wraps(callback)
    def run(self, *args, **kwargs):
        with self.handoff_lock:
            return callback(self, *args, **kwargs)
    return run


class EdgeHandoff:
    def _init_handoff(self):
        self.handoff_lock = threading.RLock()
        self.turn_command_active = False
        self.capture_after = rospy.Time.now()
        self.last_vlm_capture = self.capture_after

    def _clear_vlm(self):
        self.capture_after = rospy.Time.now()
        self.last_vlm_capture = self.capture_after
        self.vlm_history.clear()
        self.vlm_armed = True

    def _set_vlm_detection_enabled(self, enabled, reason):
        self._clear_vlm()
        self.vlm_detection_enabled = enabled
        self.vlm_detection_enabled_pub.publish(Bool(data=enabled))
        rospy.loginfo('VLM decisions %s: %s', 'enabled' if enabled else 'disabled', reason)

    @locked
    def _production_vlm_cb(self, msg):
        try:
            packet = json.loads(msg.data)
            token = packet['answer']
            stamp = rospy.Time(*packet['stamp'])
            if not isinstance(token, str):
                return
        except (ValueError, TypeError, KeyError, OverflowError):
            rospy.logwarn_throttle(5.0, 'Ignoring VLM result without valid image timestamp')
            return
        if (not self.vlm_detection_enabled or self.replanning or
                self.current_edge_id in self.blocked_edges or
                stamp <= self.last_vlm_capture or stamp > rospy.Time.now()):
            return
        self.last_vlm_capture = stamp
        self.vlm_history.append(token.strip() in ('はい', 'yes', 'true', '1'))
        if len(self.vlm_history) != self.vlm_history.maxlen:
            return
        if not any(self.vlm_history):
            self.vlm_armed = True
        if self.vlm_armed and all(self.vlm_history):
            self.vlm_armed = False
            self._start_replanning()

    def _planned_turn(self):
        index = self.active_edge_index
        if index + 2 >= len(self.last_path):
            return None
        a, b, c = self.last_path[index:index + 3]
        incoming = self.edge_info_dict[a, self.G[a][b]['edge_id']]
        outgoing = self.edge_info_dict[b, self.G[b][c]['edge_id']]
        change = (outgoing - incoming) % 360
        if change < 20 or change > 340:
            return None
        return 'left' if 45 < change < 180 else 'right'

    @locked
    def command_cb(self, msg):
        if self.replanning or not self.last_path:
            return
        forward, left, right = msg.cmd_dir
        if left or right:
            if not self.turn_command_active:
                self.turn_command_active = True
                self.commanded_turn = 'left' if left else 'right'
                self._set_vlm_detection_enabled(False, self.commanded_turn + ' turn started')
        elif forward and self.turn_command_active:
            self.turn_command_active = False
            self.stable_passage = None
            self.passage_candidate = None
            self.passage_candidate_count = 0
            if self._planned_turn() == self.commanded_turn:
                self._advance_current_edge()
                self._set_vlm_detection_enabled(True, 'turn finished; planned edge activated')
            else:
                rospy.logerr('Turn finished with inconsistent route edge %s; VLM remains inhibited',
                             self.current_edge_id)

    def _advance_current_edge(self):
        edge_ids = self._path_edge_ids()
        if self.active_edge_index + 1 >= len(edge_ids):
            return
        self.active_edge_index += 1
        self.current_edge_id = edge_ids[self.active_edge_index]
        self._clear_vlm()
        self.current_edge_pub.publish(Int32(data=self.current_edge_id))
        rospy.loginfo('Entered edge %s (%s/%s)', self.current_edge_id,
                      self.active_edge_index + 1, len(edge_ids))

    @locked
    def passage_cb(self, msg):
        if self.replanning or self.turn_command_active or not self.last_path:
            return
        name = msg.intersection_name
        if name == self.passage_candidate:
            self.passage_candidate_count += 1
        else:
            self.passage_candidate = name
            self.passage_candidate_count = 1
        if self.passage_candidate_count != self.passage_stable_count:
            return
        previous = self.stable_passage
        self.stable_passage = name
        if (self._planned_turn() is None and self._is_topological_node(previous)
                and name == 'straight_road'):
            self._advance_current_edge()

    @locked
    def edge_cb(self, msg):
        # The plan owns edge assignment once activated. Ignore echoes of old publishes.
        if not self.last_path:
            self.current_edge_id = msg.data
