import base64
from collections import deque
from datetime import datetime,timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

import numpy as np
import psutil
import rospy
from cv_bridge import CvBridge
from PIL import Image
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool,String
from input_archive import InputArchive

ROOT=Path(__file__).resolve().parent

def utc():
    return datetime.now(timezone.utc).isoformat()

class ActiveT3:
    def __init__(self, globals_):
        self.g=globals_
        self.config=json.loads((ROOT/'vlm_settings.json').read_text())
        self.prompt=self.config['prompt']
        self.run=globals_['run']
        self.input_archive=InputArchive(self.run)
        self.bridge=CvBridge()
        self.cv_pub=rospy.Publisher('/vlm/obstacle_check',String,queue_size=10)
        self.enabled=None
        self.replanning=False
        self.last_path=None
        self.streak=0
        self.spool=deque(maxlen=7)
        self.keep_until=0.
        self.server=None
        self.worker=None
        self.stop_flag=threading.Event()
        self.started=None
        self.prev_req=None
        self.route_lock=threading.Lock()
        self.url=self.config['url']
        self.samples=0
        self.valid=0
        self.http_errors=0
        self.log_paths=('vlm_samples.jsonl','vlm_responses.jsonl')
        self.subs=[
            rospy.Subscriber('/vlm_detection_enabled',Bool,self.set_gate,queue_size=5),
            rospy.Subscriber('/replanning_active',Bool,self.set_replanning,queue_size=5),
            rospy.Subscriber('/codex/active_route_nodes',String,self.path,queue_size=2),
        ]
        self.stats=threading.Thread(target=self.measure,daemon=True)
        self.stats.start()

    def set_gate(self,msg):
        self.enabled=msg.data

    def set_replanning(self,msg):
        self.replanning=msg.data
        self.g['log']('replanning_ros',dict(wall_s=time.monotonic()-self.g['t0'],sim_s=rospy.Time.now().to_sec(),active=msg.data))

    def path(self,msg):
        edge_path=json.loads(msg.data)
        if len(edge_path)>1:
            nodes=self.g['registry']['goal_nodes_world']
            self.g['route_nodes']=[nodes[str(n)] for n in edge_path]
            self.last_path=edge_path

    def measure(self):
        previous=psutil.cpu_percent(interval=None)
        while not self.stop_flag.is_set() and not self.g['stop'].is_set():
            gpu=''
            proc_gpu=''
            pid=self.server.pid if self.server else None
            try:
                if pid:
                    out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],
                                                text=True,timeout=2)
                    for line in out.splitlines():
                        fields=[w.strip() for w in line.split(',')]
                        if fields[0]==str(pid):
                            proc_gpu=float(fields[1])
                            break
                    process=psutil.Process(pid)
                    gpu=process.memory_info().rss/2**20
            except (OSError,ValueError,IndexError,psutil.Error,subprocess.SubprocessError):
                pass
            mem=psutil.virtual_memory()
            self.g['log']('vlm_resource',dict(phase=self.g['phase'],wall_s=time.monotonic()-self.g['t0'],cpu_pct=psutil.cpu_percent(interval=None),
                       ram_used_mib=mem.used/2**20,ram_available_mib=mem.available/2**20,vlm_pid=pid or '',
                       vlm_rss_mib=gpu,vlm_gpu_mib=proc_gpu))
            self.stop_flag.wait(.5)

    def write(self,name,row):
        with (self.run/name).open('a') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')

    def infer(self,index,frame,phase):
        received,msg=frame
        stamp=msg.header.stamp.to_sec()
        pose=self.g['pose_values']()
        edge=self.g['current_edge']
        gate=self.enabled
        raw=''
        error=''
        blob=b''
        timings={}
        response={}
        pipeline_started=time.monotonic()
        image_captured_utc=''
        requested_utc=''
        request_wall=None
        request_sim=None
        try:
            assert (msg.width,msg.height)==(640,480)
            byte_stream=io.BytesIO()
            Image.fromarray(self.bridge.imgmsg_to_cv2(msg,'rgb8')).save(byte_stream,format='PNG')
            blob=byte_stream.getvalue()
            request_body=dict(self.config['request'])
            request_body['messages']=[dict(role='user',content=[
              dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(blob).decode())),
              dict(type='text',text=self.prompt)])]
            request=urllib.request.Request(self.url+'/v1/chat/completions',data=json.dumps(request_body).encode(),
                                           headers={'Content-Type':'application/json'})
            request_wall=time.monotonic()
            request_sim=rospy.Time.now().to_sec()
            requested_utc=utc()
            with urllib.request.urlopen(request,timeout=self.config['timeout_s']) as reply:
                response=json.load(reply)
            content=response['choices'][0]['message'].get('content')
            raw=content if isinstance(content,str) else ''
            if response.get('usage',{}).get('prompt_tokens_details',{}).get('cached_tokens',0):
                raise RuntimeError('Unexpected prefix cache reuse')
            timings=response.get('timings',{})
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'
        answer_wall=time.monotonic()
        answer_sim=rospy.Time.now().to_sec()
        normalized=raw.strip() if not error and raw.strip() in ('はい','いいえ') else ''
        if phase=='driving':
            self.streak=self.streak+1 if normalized=='はい' else 0
        marker=dict(index=index,camera_ros_s=stamp,phase=phase,pose_at_capture_sample=pose,
                    capture_edge=edge,answer_edge=self.g['current_edge'],gate_at_capture=gate,gate_at_answer=self.enabled,
                    image_receipt_wall_s=received-self.g['t0'],request_wall_s=request_wall-self.g['t0'] if request_wall is not None else None,
                    answer_wall_s=answer_wall-self.g['t0'],request_ros_s=request_sim,answer_ros_s=answer_sim,
                    request_utc=requested_utc,answer_utc=utc(),http_s=answer_wall-request_wall if request_wall is not None else None,
                    pipeline_s=answer_wall-pipeline_started,request_period_s=request_wall-self.prev_req if request_wall is not None and self.prev_req is not None and phase=='driving' else None,
                    raw_response=raw,normalized_response=normalized,error=error,invalid_format=not normalized and not error,
                    consecutive_positive=self.streak,three_consecutive_first=self.streak==3,
                    ros_message='',image_sha256=sha256(blob).hexdigest() if blob else '',image_file='',server_timings=timings)
        if phase=='driving':
            if request_wall is not None:self.prev_req=request_wall
            self.spool.append((index,blob))
            if self.streak==3:
                self.keep_until=answer_wall+4
                for ident,image in self.spool:
                    self.image(ident,image)
            if normalized=='はい' or answer_wall<=self.keep_until:
                marker['image_file']=self.image(index,blob)
            if self.g['active']:
                # The production callback receives every classification while driving.
                # Invalid and transport-error samples break the existing window without
                # becoming valid negative answers in the experiment.
                msg_value=normalized or '__t3_invalid__'
                packet = dict(answer=msg_value, stamp=[msg.header.stamp.secs, msg.header.stamp.nsecs])
                self.cv_pub.publish(String(data=json.dumps(packet, ensure_ascii=False)))
                marker['ros_message']=msg_value
            self.samples+=1
            self.valid+=int(bool(normalized))
            self.http_errors+=int(bool(error))
        if phase=='driving':
            marker['exact_vlm_input']=self.input_archive.save(index,blob)
        self.write('vlm_samples.jsonl',marker)
        self.write('vlm_responses.jsonl',dict(index=index,phase=phase,response=response,error=error))
        return marker

    def image(self,index,blob):
        if not blob:return ''
        p=self.run/'vlm_positive_images'/f'{index:06}.png'
        p.write_bytes(blob)
        return str(p.relative_to(self.run))

    def initial(self):
        self.started=time.monotonic()
        self.server=self.g['launch'](self.config['command'],'llama_server_codex')
        end=time.monotonic()+45
        while time.monotonic()<end:
            if self.server.poll() is not None:
                raise RuntimeError('llama-server exited before health check')
            try:
                with urllib.request.urlopen(self.url+'/health',timeout=1) as f:
                    if f.status==200:
                        break
            except (OSError,ValueError):
                pass
            time.sleep(.2)
        else:
            raise RuntimeError('llama-server health timeout')
        (self.run/'vlm_positive_images').mkdir()
        (self.run/'vlm_runtime.json').write_text(json.dumps(dict(config=self.config,pid=self.server.pid,
            load_wall_s=time.monotonic()-self.started),ensure_ascii=False,indent=2)+'\n')
        deadline=time.monotonic()+8
        while time.monotonic()<deadline and (self.cv_pub.get_num_connections()==0 or self.enabled is None):
            time.sleep(.05)
        if not self.cv_pub.get_num_connections() or self.enabled is None:
            raise RuntimeError('No connected scenario-manager VLM input')
        warmup=self.infer(-1,self.g['last_camera'],'load_validation')
        if warmup['error'] or not warmup['normalized_response']:
            raise RuntimeError('No valid T3 warm-up response: '+repr(warmup['error'] or warmup['raw_response']))
        self.g['state']['vlm_connected']=True
        self.worker=threading.Thread(target=self.loop,daemon=True)
        self.worker.start()

    def loop(self):
        index=0
        stamp=None
        next_tick=time.monotonic()
        while not self.stop_flag.is_set() and not self.g['stop'].is_set():
            now=time.monotonic()
            if now<next_tick:
                self.stop_flag.wait(min(.025,next_tick-now))
                continue
            if not self.g['active'] or self.g['phase']!='baseline_E_running':
                self.stop_flag.wait(.02)
                continue
            next_tick=max(next_tick+1, now+1)
            frame=self.g['last_camera']
            if not frame:continue
            timestamp=frame[1].header.stamp.to_sec()
            if timestamp==stamp or not 0<=rospy.Time.now().to_sec()-timestamp<=.5:
                self.write('vlm_skipped.jsonl',dict(camera_ros_s=timestamp,sim_s=rospy.Time.now().to_sec(),wall_s=now-self.g['t0'],
                           reason='duplicate_or_stale_frame'))
                continue
            stamp=timestamp
            self.infer(index,frame,'driving')
            index+=1

    def finish(self):
        self.stop_flag.set()
        if self.worker is not None:self.worker.join(4)
        self.stats.join(3)
        self.input_archive.finish()
        (self.run/'vlm_end.json').write_text(json.dumps(dict(samples=self.samples,valid=self.valid,http_errors=self.http_errors))+'\n')
