#!/usr/bin/env python3
"""Read-only image evaluation using a private CUDA llama-server process."""
import argparse
import base64
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
import urllib.request
ROOT=Path(__file__).resolve().parent


def csv_write(path,rows,fields=None):
    rows=list(rows)
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def gpu():
    p=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
    if p.returncode:raise RuntimeError(p.stderr)
    v=p.stdout.splitlines()[0].split(',');return dict(used_MiB=float(v[0]),total_MiB=float(v[1]),util_pct=float(v[2]))


def request(url,payload=None):
    data=json.dumps(payload,ensure_ascii=False).encode() if payload is not None else None
    req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=120) as f:return json.load(f)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/run_01');p.add_argument('--manifest',type=Path,default=ROOT/'manifest.csv');p.add_argument('--repeats',type=int,default=3);p.add_argument('--runtime-verbosity',type=int,default=3)
    a=p.parse_args()
    if a.repeats<1:p.error('repeats must be positive')
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    prompts=json.loads((ROOT/'prompts.json').read_text())
    with a.manifest.open() as f:images=list(csv.DictReader(f))
    for row in images:
        row['image_file']=str((a.manifest.resolve().parent/row['image_file']).resolve())
        if not Path(row['image_file']).is_file():raise ValueError('Image missing')
    csv_write(out/'dataset.csv',images)
    model=ROOT/'models/Qwen3.5-2B-Q4_K_M.gguf';projector=ROOT/'models/mmproj-F16.gguf'
    if sha(model)!='aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223':raise ValueError('Model hash mismatch')
    if sha(projector)!='7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7':raise ValueError('Projector hash mismatch')
    before=gpu()
    if before['total_MiB']-before['used_MiB']<3500:raise RuntimeError('Less than 3500 MiB free; existing processes unchanged')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    url='http://127.0.0.1:'+str(port)
    command=[str(ROOT/'build/bin/llama-server'),'-m',str(model),'--mmproj',str(projector),'--alias','qwen35-gguf','--host','127.0.0.1','--port',str(port),'-ngl','99','-c','2048','--parallel','1','-b','512','-ub','512','--flash-attn','off','--no-warmup','--jinja','--reasoning','off','--image-min-tokens','256','--image-max-tokens','512','--seed','42']
    command += ['--verbosity',str(a.runtime_verbosity)]
    meta=dict(started_utc=datetime.now(timezone.utc).isoformat(),status='starting',llama_commit=(ROOT/'sources/llama_commit.txt').read_text().strip(),command=command,prompts=prompts,model_sha256=sha(model),mmproj_sha256=sha(projector),quantization='Q4_K_M (4bit-dominant mixed quantization) + F16 vision projector',gpu_before=before,model_loaded=False,image_recognition_verified=False,source_image_sha256={r['image_id']:sha(r['image_file']) for r in images},label_source='User confirmed P1 A=no B/C/D=yes, earlier S4 A/B=no C/D=yes',timing='Wall HTTP request-response; image base64 prepared before timer; includes server vision encoding, prefill, generate, serialization. Server timings saved separately.')
    save(out/'metadata.json',meta);(out/'benchmark_source.py').write_text(Path(__file__).read_text())
    samples=[];process_samples=[];answers=[];stop=threading.Event();phase='loading';server=None;monitor=None
    t0=time.monotonic()
    def sample():
        while not stop.is_set():
            try:
                row=dict(wall_s=time.monotonic()-t0,phase=phase,**gpu());samples.append(row)
                if server:
                    q=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
                    for line in q.stdout.splitlines():
                        parts=line.split(',')
                        if len(parts)==2 and parts[0].strip()==str(server.pid):process_samples.append(dict(wall_s=row['wall_s'],phase=phase,pid=server.pid,used_MiB=float(parts[1])))
            except Exception as e:meta['monitor_error']=repr(e)
            stop.wait(.15)
    try:
        log=(out/'server.log').open('w')
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['LD_LIBRARY_PATH']=str(ROOT/'build/bin')+':/usr/local/cuda-12.2/lib64'
        start=time.perf_counter();server=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        meta['server_pid']=server.pid
        monitor=threading.Thread(target=sample,daemon=True);monitor.start()
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            if server.poll() is not None:raise RuntimeError('Private server exited; see server.log')
            try:
                health=request(url+'/health')
                if health.get('status')=='ok':break
            except Exception:pass
            time.sleep(.2)
        else:raise RuntimeError('Server load timed out')
        meta['model_load_wall_s']=time.perf_counter()-start;meta['model_loaded']=True;meta['gpu_loaded']=gpu()
        meta['models_endpoint']=request(url+'/v1/models');meta['properties']=request(url+'/props');meta['status']='running';save(out/'metadata.json',meta)
        def infer(image,pid,repeat,part):
            nonlocal phase
            phase=part
            raw_image=Path(image['image_file']).read_bytes()
            media='data:image/png;base64,'+base64.b64encode(raw_image).decode('ascii')
            body=dict(model='qwen35-gguf',messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=media)),dict(type='text',text=prompts[pid])])],temperature=0,top_k=1,seed=42,max_tokens=8,stream=False,cache_prompt=False,chat_template_kwargs=dict(enable_thinking=False))
            start=time.perf_counter();response=request(url+'/v1/chat/completions',body);elapsed=time.perf_counter()-start
            raw=response['choices'][0]['message'].get('content')
            if raw is None:raw=''
            expected=image.get('expected_'+pid,'')
            identifier=image['condition']+'_'+pid+'_'+str(repeat)
            save(out/(identifier+'_response.json'),response)
            row=dict(image_id=image['image_id'],condition=image['condition'],image_file=image['image_file'],image_sha256=meta['source_image_sha256'][image['image_id']],prompt_id=pid,repeat=repeat,phase=part,expected=expected,raw_response=raw,correct=raw==expected if expected else '',valid_format=raw in ('はい','いいえ') if pid!='COUNT' else raw in ('0','1','2'),elapsed_wall_s=elapsed,server_timings=json.dumps(response.get('timings',{})),usage=json.dumps(response.get('usage',{})),gpu_after_MiB=gpu()['used_MiB'],finish_reason=response['choices'][0].get('finish_reason'))
            answers.append(row);csv_write(out/'predictions.csv',answers)
            print(image['condition'],pid,repeat,repr(raw),round(elapsed,3),flush=True)
        # Paired image-dependent evidence, separate from the unchanged-P1 task.
        diagnostic=[r for r in images if r['condition']=='D']+[r for r in images if r['condition']!='D']
        for i,image in enumerate(diagnostic):infer(image,'COUNT',0,'diagnostic_cold' if i==0 else 'diagnostic')
        for repeat in [1,2]:infer(diagnostic[0],'COUNT',repeat,'diagnostic_warm')
        counts=[r for r in answers if r['prompt_id']=='COUNT' and r['repeat']==0]
        meta['image_recognition_verified']=all(r['correct'] for r in counts) and len({r['raw_response'] for r in counts})>1
        for pid in ['P1','S4']:
            for repeat in range(a.repeats):
                for image in images:infer(image,pid,repeat,'benchmark')
        meta['status']='completed'
    except Exception as e:
        meta['status']='failed';meta['error']=repr(e);raise
    finally:
        stop.set()
        if server and server.poll() is None:
            os.killpg(server.pid,signal.SIGINT)
            try:server.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGTERM);server.wait(timeout=5)
        if monitor:monitor.join(timeout=6)
        if 'log' in locals():log.close()
        if samples:
            csv_write(out/'gpu.csv',samples);meta['gpu_whole_observed_peak_MiB']=max(r['used_MiB'] for r in samples)
        if process_samples:
            csv_write(out/'process_memory.csv',process_samples);meta['server_observed_peak_MiB']=max(r['used_MiB'] for r in process_samples)
        meta['finished_utc']=datetime.now(timezone.utc).isoformat();save(out/'metadata.json',meta)
    summary=[]
    for pid in ['COUNT','P1','S4']:
        rs=[r for r in answers if r['prompt_id']==pid];unique=[r for r in rs if r['repeat']==0]
        summary.append(dict(prompt_id=pid,n_trials=len(rs),n_unique_images=len(unique),first_pass_correct=sum(r['correct'] for r in unique),first_pass_accuracy=sum(r['correct'] for r in unique)/len(unique),all_correct=sum(r['correct'] for r in rs),invalid=sum(not r['valid_format'] for r in rs),mean_wall_s=sum(r['elapsed_wall_s'] for r in rs)/len(rs)))
    csv_write(out/'summary.csv',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
