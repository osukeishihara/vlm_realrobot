import json
from pathlib import Path

import rospy
from std_msgs.msg import String

def attach(manager):
    result=Path(rospy.get_param('~route_metadata')).parent
    route=rospy.Publisher('/codex/active_route_nodes',String,queue_size=2,latch=True)
    manager_event=rospy.Publisher('/codex/vlm_manager_events',String,queue_size=30)
    base_activate=manager._activate_path
    base_turn=manager._turn_around
    base_start=manager._start_replanning

    def event(kind, **data):
        row=dict(kind=kind,sim_s=rospy.Time.now().to_sec(),edge=manager.current_edge_id,**data)
        line=json.dumps(row,ensure_ascii=False)
        with (result/'vlm_manager_events.jsonl').open('a') as f:
            f.write(line+'\n')
        manager_event.publish(String(data=line))

    class ObservedSet(set):
        def add(self,value):
            already=value in self
            super().add(value)
            event('blocked_edge_registered',blocked_edge=value,already_present=already)

    def activated(*args,**kwargs):
        value=base_activate(*args,**kwargs)
        path=list(manager.last_path)
        route.publish(String(data=json.dumps(path)))
        event('route_activated',path=path,following_replan=manager.replanning)
        return value

    def turned():
        event('uturn_start',yaw=manager.yaw)
        value=base_turn()
        event('uturn_end',yaw=manager.yaw)
        return value

    def requested():
        event('replan_requested',replanning_active=manager.replanning,
              has_edge=manager.current_edge_id is not None)
        return base_start()

    manager._activate_path=activated
    manager._turn_around=turned
    manager._start_replanning=requested
    manager.blocked_edges=ObservedSet(manager.blocked_edges)
    manager._t3_measurement_event=event
    event('native_manager_ready',actuation_enabled=True,window=manager.vlm_history.maxlen)
