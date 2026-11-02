"""Remote stop-only lease; contains no account private key or Start capability.

Mac renews a small lease file. If it sleeps/disconnects, a pre-signed request
limited to StopCompShareInstance for the existing target stops GPU billing.
The capability file is chmod 0600 and excluded from scientific archives.
"""
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request

ROOT=Path('/workspace/mini-coder-agentic-rl-004')


def main():
    capability=ROOT/'.stop-capability.json'
    payload=json.loads(capability.read_text())
    assert payload['Action']=='StopCompShareInstance'
    assert payload['UHostId']=='gpu-instance-38e4d58d'
    while True:
        resource=ROOT/'resource-control.json'
        if resource.exists() and json.loads(resource.read_text()).get('mode')=='manual':return
        lease=json.loads((ROOT/'controller-lease.json').read_text())
        if lease.get('disabled'):return
        if time.time()<lease['deadline']:
            time.sleep(10)
            continue
        for attempt in range(3):
            if resource.exists() and json.loads(resource.read_text()).get('mode')=='manual':return
            try:
                request=urllib.request.Request('https://api.compshare.cn',
                    data=urllib.parse.urlencode(payload).encode(),
                    headers={'Content-Type':'application/x-www-form-urlencoded'},method='POST')
                with urllib.request.urlopen(request,timeout=30) as response:result=json.load(response)
                receipt=dict(epoch=time.time(),attempt=attempt+1,RetCode=result.get('RetCode'),
                    stop_only=True,reason='Mac controller lease expired')
                (ROOT/'lease-stop-receipt.json').write_text(json.dumps(receipt))
                if result.get('RetCode')==0:return
            except Exception as exc:
                (ROOT/'lease-stop-receipt.json').write_text(json.dumps(dict(epoch=time.time(),
                    attempt=attempt+1,error_type=type(exc).__name__,stop_only=True)))
            time.sleep(10)


if __name__=='__main__':main()
