"""Finite 64K BF16 vLLM admission on the existing GPU; no precision/context fallback."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.request

BASE=Path('/workspace/mini-coder-verified-002')
OUT=BASE/'evidence'
PY='/workspace/verified-vllm-venv/bin/python'
MODEL='/workspace/models/mini-coder-4b-c87892d'
NAME='ricdomolm/mini-coder-4b'
ENDPOINT='http://127.0.0.1:8002'


def request(path, data=None, timeout=120):
    req=urllib.request.Request(ENDPOINT+path,
        data=None if data is None else json.dumps(data).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        return json.load(response)


def sample(stop):
    with (OUT/'gpu-memory.jsonl').open('a',buffering=1) as stream:
        while not stop.is_set():
            result=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,power.draw',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
            stream.write(json.dumps({'epoch':time.time(),'values':result.stdout.strip()})+'\n')
            stop.wait(1)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # Model bytes must be verified by the migration controller before this is run.
    assert (BASE/'migration-verified.json').exists()
    stop=threading.Event()
    threading.Thread(target=sample,args=(stop,),daemon=True).start()
    env=os.environ.copy()
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1')
    candidates=[(4,.90,4096),(1,.90,2048),(1,.95,1024)]
    errors=[]
    for index,(seqs,util,batch) in enumerate(candidates):
        command=[PY,'-m','vllm.entrypoints.openai.api_server','--model',MODEL,'--served-model-name',NAME,
            '--host','127.0.0.1','--port','8002','--dtype','bfloat16','--max-model-len','65536',
            '--max-num-seqs',str(seqs),'--gpu-memory-utilization',str(util),'--max-num-batched-tokens',str(batch),
            '--enable-chunked-prefill','--enable-prefix-caching','--enforce-eager','--generation-config','vllm']
        log=(OUT/f'vllm-{index}.log').open('x')
        server=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (OUT/f'vllm-{index}-launch.json').write_text(json.dumps({'epoch':time.time(),'pid':server.pid,'command':command}))
        try:
            deadline=time.monotonic()+900
            while time.monotonic()<deadline:
                if server.poll() is not None:
                    raise RuntimeError('vLLM exited at startup, code='+str(server.returncode))
                try:
                    models=request('/v1/models',timeout=5)
                    break
                except Exception:
                    threading.Event().wait(3)
            else:
                raise TimeoutError('vLLM readiness deadline')
            assert models['data'][0]['max_model_len']==65536
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
            token=tokenizer.encode('hello',add_special_tokens=False)[0]
            started=time.time()
            # Exactly 61,440 prompt + 4,096 generated tokens, reaching the
            # configured 65,536 boundary. No truncation/quantization is allowed.
            payload={'model':NAME,'prompt':[token]*61440,'max_tokens':4096,'ignore_eos':True,
                'temperature':.7,'top_p':.8,'top_k':20,'seed':2026102902}
            result=request('/v1/completions',payload,timeout=900)
            assert result['usage']['prompt_tokens']==61440,result['usage']
            assert result['usage']['completion_tokens']==4096,result['usage']
            (OUT/'64k-generation.json').write_text(json.dumps({'request':payload,'response':result,
                'seconds':time.time()-started},indent=2))
            (OUT/'server-ready.json').write_text(json.dumps({'epoch':time.time(),'pid':server.pid,
                'models':models,'max_num_seqs':seqs,'gpu_memory_utilization':util,'max_num_batched_tokens':batch,
                'context':65536,'dtype':'bfloat16','64k_usage':result['usage'],'prior_attempts':errors},indent=2))
            # Remain independent of the coding agent; memory telemetry follows
            # the server lifetime, and the outer guard is stop-only and bounded.
            server.wait()
            stop.set()
            return
        except Exception as exc:
            errors.append({'candidate':index,'type':type(exc).__name__,'error':str(exc)})
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
                try:server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid,signal.SIGKILL)
                    server.wait()
            (OUT/'admission-attempts.json').write_text(json.dumps(errors,indent=2))
        finally:
            log.close()
    stop.set()
    (OUT/'gpu-admission-failure.json').write_text(json.dumps({'epoch':time.time(),'attempts':errors,
        'context_preserved':65536,'precision_preserved':'bfloat16','stop_required':True},indent=2))
    raise RuntimeError('All finite 64K scheduling candidates failed; stop without switching GPU/precision')


if __name__=='__main__':
    main()
