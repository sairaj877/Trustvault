import hashlib, json, os, time
from . import paths as P
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def chain_log(event, pid, extra=None):
    """Append-only JSON-lines log. Each line hashes the previous one, so edits to earlier lines are detectable.
    Limitation: someone who can rewrite the whole file can rebuild the chain. Keep a copy of the last hash elsewhere."""
    f = P.d('logs') / 'redaction_activity.log'; prev = '0' * 64
    if f.exists():
        lines = f.read_text().strip().splitlines()
        if lines: prev = json.loads(lines[-1])['hash']
    e = {'time': now(), 'event': event, 'processing_id': pid, 'extra': extra or {}, 'prev': prev}
    e['hash'] = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()
    with open(f, 'a') as fh: fh.write(json.dumps(e) + '\n')
def verify_chain():
    f = P.d('logs') / 'redaction_activity.log'; prev = '0' * 64
    if not f.exists(): return True
    for line in f.read_text().strip().splitlines():
        e = json.loads(line); h = e.pop('hash')
        if e['prev'] != prev or hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest() != h: return False
        prev = h
    return True
def write(rep):
    p = P.d('Redaction_Reports') / (rep['processing_id'] + '.json')
    with open(p, 'x') as f: json.dump(rep, f, indent=2)
    os.chmod(p, 0o444); return p
