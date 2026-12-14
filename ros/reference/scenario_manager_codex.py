#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
sys.path.insert(0,'/home/osuke/gamma_ws/src/vlm_evaluation/red_signed_cone_pilot_20261214')
from manager_telemetry import attach
import rospy
import yaml
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import os
import tempfile
import math
import threading
from collections import deque
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Int32, String
from std_srvs.srv import Trigger
from scenario_navigation_msgs.msg import cmd_dir_intersection

from edge_handoff import EdgeHandoff, locked

class ScenarioManagerNode(EdgeHandoff):
    def __init__(self):
        rospy.init_node('scenario_manager', anonymous=True)
        generator_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        default_map = '/home/osuke/gamma_ws/src/vlm_evaluation/red_signed_cone_pilot_20261214/configs/topo_cit3f_sotsuron.yaml'
        default_output = '/home/osuke/gamma_ws/src/vlm_evaluation/red_signed_cone_pilot_20261214/runs/S01E03_pilot/results/scenario_generator_codex.txt'
        self.yaml_path = os.path.abspath(rospy.get_param('~map_file', default_map))
        self.save_path = os.path.abspath(rospy.get_param('~output_file', default_output))
        if not self.save_path.startswith('/home/osuke/gamma_ws/src/vlm_evaluation/red_signed_cone_pilot_20261214/runs/S01E03_pilot/'):
            raise RuntimeError('Codex scenario output must remain inside experiment directory')
        self.current_edge_id = None
        self.target_node_id = None
        self.last_path = []
        self.active_edge_index = 0
        self.stable_passage = None
        self.passage_candidate = None
        self.passage_candidate_count = 0
        self.passage_stable_count = int(
            rospy.get_param('~passage_stable_count', 3))
        self._init_handoff()
        self.replanning = False
        self.blocked_edges = set()
        self.vlm_history = deque(maxlen=int(rospy.get_param('~vlm_window', 3)))
        self.vlm_armed = True
        self.vlm_detection_enabled = True
        self.yaw = None
        self.cmd_vel_topic = rospy.get_param('~cmd_vel_topic', '/cmd_vel')
        self.turn_speed = abs(float(rospy.get_param('~turn_speed', 0.35)))
        self.turn_tolerance = float(rospy.get_param('~turn_tolerance', 0.08))
        
        self.type_color_dict = {
            "straight_road": "blue",
            "dead_end": "blueviolet",
            "corner": "aqua",
            "3way": "lime"
        }
        
        self.load_map(self.yaml_path)
        self.routing_graph = self.G.copy()
        self.pos = self._calculate_positions()

        self.current_edge_pub = rospy.Publisher(
            '/current_edge_id', Int32, queue_size=1, latch=True)
        self.vlm_detection_enabled_pub = rospy.Publisher(
            '/vlm_detection_enabled', Bool, queue_size=1, latch=True)
        self.stop_pub = rospy.Publisher('/stop', Bool, queue_size=1, latch=True)
        self.replanning_pub = rospy.Publisher(
            '/replanning_active', Bool, queue_size=1, latch=True)
        self.cmd_vel_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
        self.vlm_detection_enabled_pub.publish(Bool(data=True))

        rospy.Subscriber('/current_edge_id', Int32, self.edge_cb)
        rospy.Subscriber('/request_replanning', Bool, self.replan_cb)
        rospy.Subscriber('/vlm/obstacle_check', String, self.vlm_cb, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/passage_type', cmd_dir_intersection,
                         self.passage_cb, queue_size=1)
        rospy.Subscriber('/cmd_dir_intersection', cmd_dir_intersection,
                         self.command_cb, queue_size=1)
        rospy.loginfo("ScenarioManager: Initialized.")

    def load_map(self, yaml_path):
        with open(yaml_path, 'r') as f:
            self.raw_data = yaml.safe_load(f)
        self.topomap = self.raw_data['topomap']
        self.edge_info_dict = {(n['node']['id'], e['edge_id']): e['deg'] 
                               for n in self.topomap for e in n['node']['edge']}
        self.G = self._build_graph()

    def _build_graph(self):
        G = nx.Graph()
        for item in self.topomap:
            node = item['node']
            G.add_node(node['id'], type=node['type'])
            for e in node['edge']:
                # --- 修正箇所：エッジIDが11の場合はグラフに追加しない ---
                if e['edge_id'] == 11:
                    continue
                # --------------------------------------------------
                target = self._find_target(e['edge_id'], node['id'])
                if target:
                    G.add_edge(node['id'], target, edge_id=e['edge_id'], weight=1.0)
        return G

    def _find_target(self, edge_id, current_id):
        for item in self.topomap:
            node = item['node']
            if node['id'] == current_id: continue
            if any(e['edge_id'] == edge_id for e in node['edge']): return node['id']
        return None

    def _calculate_positions(self):
        pos = {1: (0, 0)}
        edge_to_nodes = {}
        for item in self.topomap:
            for e in item['node']['edge']:
                edge_to_nodes.setdefault(e['edge_id'], []).append(item['node']['id'])
        for _ in range(len(self.topomap) * 2):
            for (node_id, edge_id), deg in self.edge_info_dict.items():
                if node_id in pos:
                    rad = np.radians(deg)
                    for other in edge_to_nodes[edge_id]:
                        if node_id != other and other not in pos:
                            pos[other] = (round(pos[node_id][0] + 3 * np.cos(rad), 2),
                                          round(pos[node_id][1] + 3 * np.sin(rad), 2))
        return pos

    def show_map(self):
        plt.figure(figsize=(10, 8))
        plt.title("Topological Map - Close this window to enter IDs")
        node_colors = [self.type_color_dict.get(self.G.nodes[n].get('type', "straight_road"), "gray") for n in self.G.nodes()]
        nx.draw_networkx_nodes(self.G, self.pos, node_color=node_colors, edgecolors='black', node_size=600)
        nx.draw_networkx_labels(self.G, self.pos, font_size=12)
        nx.draw_networkx_edges(self.G, self.pos, edge_color='black', width=1)
        edge_labels = {(u, v): d['edge_id'] for u, v, d in self.G.edges(data=True)}
        nx.draw_networkx_edge_labels(self.G, self.pos, edge_labels=edge_labels, font_color='blue', font_size=10)
        plt.axis('off')
        plt.show()

    def generate_and_save(self, is_replan=False, start_node_candidate=None):
        if not is_replan:
            edge_nodes = []
            for u, v in self.routing_graph.edges():
                self.routing_graph[u][v]['weight'] = 1.0

            for u, v, d in self.routing_graph.edges(data=True):
                if d['edge_id'] == self.current_edge_id:
                    edge_nodes = [u, v]
                    break
            if not edge_nodes: return False
            
            start_node = max(edge_nodes, key=lambda n: nx.shortest_path_length(self.routing_graph, n, self.target_node_id))
            self.routing_graph[edge_nodes[0]][edge_nodes[1]]['weight'] = 0.1
        else:
            start_node = start_node_candidate

        try:
            route_graph = self.routing_graph if not is_replan else self.routing_graph
            self.last_path = nx.shortest_path(route_graph, start_node, self.target_node_id, weight='weight')
            self._activate_path(self.last_path, self.current_edge_id)
            scenario = self.describe_route(self.last_path)
            
            print(f"\n[{'REPLANNING' if is_replan else 'INITIAL'}] Path: {self.last_path}")
            print(f"Instructions: {scenario}\n")

            self._save_scenario(scenario)
            rospy.loginfo("Scenario saved: %s", self.save_path)
            if is_replan:
                rospy.logwarn(
                    "Scenario was regenerated. Restart navigation_cmd_detailed.launch "
                    "to load it: scenario_file:=%s", self.save_path)
            return True
        except Exception as e:
            rospy.logerr(f"Generate Error: {e}")
            return False

    def _save_scenario(self, scenario):
        """Write a complete scenario atomically, never exposing a partial file."""
        output_dir = os.path.dirname(self.save_path)
        os.makedirs(output_dir, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(
            prefix='.scenario_', suffix='.tmp', dir=output_dir, text=True)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as scenario_file:
                scenario_file.write(scenario.rstrip() + '\n')
                scenario_file.flush()
                os.fsync(scenario_file.fileno())
            os.replace(temporary_path, self.save_path)
        except Exception:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
            raise

    def describe_route(self, path):
        instructions = []
        node_count = 0
        edges_in_path = [self.G[path[i]][path[i+1]]['edge_id'] for i in range(len(path)-1)]

        for i in range(len(path) - 1):
            curr_node = path[i]
            target_node = path[i+1]
            moving_deg = self.edge_info_dict[(curr_node, edges_in_path[i])]
            
            is_dead_end = self._is_actually_dead_end(target_node, moving_deg)
            node_count += 1

            should_output = False
            if i == len(path) - 2:
                should_output = True
            else:
                next_edge_deg = self.edge_info_dict[(target_node, edges_in_path[i+1])]
                deg_change = (next_edge_deg - moving_deg) % 360
                if not (abs(deg_change) < 20 or abs(deg_change) > 340):
                    should_output = True

            if should_output:
                if is_dead_end:
                    instructions.append("突き当りまで直進")
                elif i == len(path) - 2:
                    # "end" matches corner_left, corner_right and dead_end in the
                    # navigation executor, so the goal does not require a turn side.
                    instructions.append("突き当りまで直進")
                else:
                    turn_delta = (self.edge_info_dict[(target_node, edges_in_path[i+1])] - moving_deg) % 360
                    qualifier = ("左手の" if 45 < turn_delta < 180 else "右手の") if rospy.get_param('~direction_qualified', False) else ""
                    instructions.append(
                        f"{max(1, node_count)}つ目の{qualifier}角が見えるまで直進")
                
                if i < len(path) - 2:
                    deg_change = (self.edge_info_dict[(target_node, edges_in_path[i+1])] - moving_deg) % 360
                    instructions.append("左折" if 45 < deg_change < 180 else "右折")
                    node_count = 0
                else:
                    instructions.append("停止．")
                    
        return "．".join(instructions)

    def _is_actually_dead_end(self, node_id, incoming_deg):
        for (n_id, e_id), out_deg in self.edge_info_dict.items():
            if n_id == node_id:
                diff = abs((out_deg % 360) - (incoming_deg % 360))
                if diff < 15.0 or diff > 345.0:
                    return False
        return True

    def replan_cb(self, msg):
        if msg.data:
            self._start_replanning()

    def vlm_cb(self, msg):
        gate = self.vlm_detection_enabled
        was_replanning = self.replanning
        edge_at_receipt = self.current_edge_id
        self._production_vlm_cb(msg)
        if hasattr(self, '_t3_measurement_event'):
            self._t3_measurement_event('vlm_received', message=msg.data, gate_open=gate,
                edge_at_receipt=edge_at_receipt, consecutive=self._vlm_consecutive_positive_count(),
                window=self.vlm_history.maxlen, armed=self.vlm_armed,
                before_replanning=was_replanning, replanning_active=self.replanning)

    def _vlm_consecutive_positive_count(self):
        count = 0
        for positive in reversed(self.vlm_history):
            if not positive:
                break
            count += 1
        return count

    def odom_cb(self, msg):
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny, cosy)

    @staticmethod
    def _is_topological_node(passage_name):
        return passage_name in {
            'dead_end', 'corner_right', 'corner_left', 'cross_road',
            '3_way_right', '3_way_center', '3_way_left'
        }

    def _path_edge_ids(self, path=None):
        path = self.last_path if path is None else path
        return [self.G[u][v]['edge_id'] for u, v in zip(path, path[1:])]

    def _activate_path(self, path, current_edge_id=None):
        """Install a path and align the automatic edge tracker with it."""
        self.last_path = list(path)
        edge_ids = self._path_edge_ids(path)
        if not edge_ids:
            self.current_edge_id = None
            return
        try:
            self.active_edge_index = edge_ids.index(current_edge_id)
        except (ValueError, TypeError):
            self.active_edge_index = 0
        self.current_edge_id = edge_ids[self.active_edge_index]
        self._clear_vlm()
        self.current_edge_pub.publish(Int32(data=self.current_edge_id))
        rospy.loginfo('Current edge automatically set to %s (%s/%s)',
                      self.current_edge_id, self.active_edge_index + 1,
                      len(edge_ids))

    @locked
    def _start_replanning(self):
        if (self.replanning or self.turn_command_active or not self.vlm_detection_enabled
                or self.current_edge_id in self.blocked_edges):
            return
        if self.current_edge_id is None:
            rospy.logerr('Cannot replan: /current_edge_id has not been received')
            return
        self.replanning = True
        self._set_vlm_detection_enabled(False, 'replanning')
        threading.Thread(target=self._replanning_sequence, daemon=True).start()

    def _directed_current_edge(self, edge_id):
        """Recover travel direction from the currently active planned path."""
        for index in range(len(self.last_path) - 1):
            u, v = self.last_path[index], self.last_path[index + 1]
            if self.G[u][v]['edge_id'] == edge_id:
                return u, v
        raise ValueError('edge {} is not in active path {}'.format(edge_id, self.last_path))

    @staticmethod
    def _angle_distance(start, current):
        return abs(math.atan2(math.sin(current - start), math.cos(current - start)))

    def _turn_around(self):
        if self.yaw is None:
            raise RuntimeError('/odom has not been received; cannot measure 180 degree turn')
        start_yaw = self.yaw
        rate = rospy.Rate(20)
        command = Twist()
        command.angular.z = self.turn_speed
        deadline = rospy.Time.now() + rospy.Duration(20.0)
        while not rospy.is_shutdown():
            if self._angle_distance(start_yaw, self.yaw) >= math.pi - self.turn_tolerance:
                break
            if rospy.Time.now() > deadline:
                raise RuntimeError('180 degree turn timed out')
            self.cmd_vel_pub.publish(command)
            rate.sleep()
        self.cmd_vel_pub.publish(Twist())

    def _replanning_sequence(self):
        blocked_edge = self.current_edge_id
        resumed = False
        self.replanning_pub.publish(Bool(data=True))
        self.stop_pub.publish(Bool(data=True))
        self.cmd_vel_pub.publish(Twist())
        try:
            from_node, toward_node = self._directed_current_edge(blocked_edge)
            rospy.logwarn('Blocked edge %s while travelling %s -> %s',
                          blocked_edge, from_node, toward_node)
            self._turn_around()

            # Keep self.G intact for the one-time physical return. Only the
            # graph used by future route searches loses the blocked edge.
            if self.routing_graph.has_edge(from_node, toward_node):
                self.routing_graph.remove_edge(from_node, toward_node)
            self.blocked_edges.add(blocked_edge)

            route = nx.shortest_path(
                self.routing_graph, from_node, self.target_node_id, weight='weight')
            # Prefix the route with the reverse traversal of the blocked edge.
            # describe_route can then generate the turn at from_node correctly.
            replanned_path = [toward_node, from_node] + route[1:]
            scenario = self.describe_route(replanned_path)
            self._activate_path(replanned_path, blocked_edge)
            self._save_scenario(scenario)
            rospy.loginfo('Replanned path: %s', replanned_path)
            rospy.loginfo('Replanned scenario: %s', scenario)

            rospy.wait_for_service('/reset_scenario', timeout=10.0)
            reset_result = rospy.ServiceProxy('/reset_scenario', Trigger)()
            if not reset_result.success:
                raise RuntimeError(reset_result.message)
            rospy.wait_for_service('/scenario_parser/reload_scenario', timeout=10.0)
            reload_result = rospy.ServiceProxy(
                '/scenario_parser/reload_scenario', Trigger)()
            if not reload_result.success:
                raise RuntimeError(reload_result.message)
            resumed = True
            rospy.loginfo('Replanning complete; navigation resumed')
        except Exception as error:
            rospy.logerr('Replanning failed: %s', error)
            self.stop_pub.publish(Bool(data=True))
        finally:
            self.cmd_vel_pub.publish(Twist())
            self.stable_passage = None
            self.passage_candidate = None
            self.passage_candidate_count = 0
            self.replanning_pub.publish(Bool(data=False))
            with self.handoff_lock:
                self.turn_command_active = False
                self.replanning = False
                if resumed:
                    self._set_vlm_detection_enabled(True, 'replanned scenario loaded after U-turn')

    def get_initial_input(self):
        self.current_edge_id = int(rospy.get_param('~start_edge'))
        self.target_node_id = int(rospy.get_param('~target_node'))
        if self.target_node_id not in self.G:
            raise RuntimeError('Unknown target node')
        explicit_file = rospy.get_param('~explicit_path_file', '')
        if explicit_file:
            import json
            cases = json.load(open(explicit_file))
            chosen = next(v for v in cases if v['scenario_id'] == int(rospy.get_param('~explicit_scenario_id')))
            path = chosen['path']
            if path[-1] != self.target_node_id or self.G[path[0]][path[1]]['edge_id'] != self.current_edge_id:
                raise RuntimeError('Explicit requested route does not match selected start/goal')
            if not all(self.routing_graph.has_edge(u,v) for u,v in zip(path,path[1:])):
                raise RuntimeError('Explicit requested route includes unavailable edge')
            self._activate_path(path, self.current_edge_id)
            self._save_scenario(self.describe_route(path))
        elif not self.generate_and_save(is_replan=False):
            raise RuntimeError('Scenario generation failed')
        import json
        with open(rospy.get_param('~route_metadata'), 'w') as f:
            json.dump(dict(start_edge=self.current_edge_id, target_node=self.target_node_id,
                           path=self.last_path, edge_ids=self._path_edge_ids(),
                           scenario_file=self.save_path), f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    mgr = ScenarioManagerNode()
    attach(mgr)
    mgr.get_initial_input()

    rospy.spin()
