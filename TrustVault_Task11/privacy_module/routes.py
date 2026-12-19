import os, re, uuid, json, sqlite3, threading, time
from flask import Blueprint, request, jsonify, send_file, render_template, current_app
from . import paths as P, integrity, report, processor, detector
bp = Blueprint('privacy', __name__, template_folder='templates', static_folder='static', static_url_path='/privacy-static')
IMG = {'jpg', 'jpeg', 'png', 'bmp', 'webp'}; VID = {'mp4', 'avi', 'mov', 'mkv'}; SEM = threading.Semaphore(2)
ID = re.compile(r'^TV-PRIVACY-[0-9A-F]{8}$')
CREATE = '''CREATE TABLE IF NOT EXISTS privacy_jobs(id TEXT PRIMARY KEY, kind TEXT, orig_name TEXT, orig_file TEXT, red_file TEXT, orig_sha TEXT, red_sha TEXT,
 settings TEXT, manual TEXT, remove TEXT, status TEXT, frame INT DEFAULT 0, total INT DEFAULT 0, faces INT DEFAULT 0, plates INT DEFAULT 0, warnings TEXT, error TEXT,
 meta TEXT, size INT, created TEXT, finished TEXT)'''
def db():
    c = sqlite3.connect(P.DATA / 'privacy.db', timeout=30); c.row_factory = sqlite3.Row; return c
def init_privacy(app, data_dir=None):
    P.setup(data_dir); app.config.setdefault('MAX_CONTENT_LENGTH', 1024 ** 3)
    with db() as c: c.execute(CREATE)
@bp.before_request
def _auth():
    hook = current_app.config.get('PRIVACY_AUTH_HOOK')   # plug the existing TrustVault login check in here
    return hook() if hook else None
def err(msg, code=400): return jsonify(error=msg), code
def job(pid):
    if not ID.match(pid or ''): return None
    with db() as c: return c.execute('SELECT * FROM privacy_jobs WHERE id=?', (pid,)).fetchone()
def upd(pid, **kw):
    with db() as c: c.execute('UPDATE privacy_jobs SET ' + ','.join(k + '=?' for k in kw) + ' WHERE id=?', (*kw.values(), pid))
def public(r):
    d = dict(r)
    for k in ('settings', 'manual', 'remove', 'warnings', 'meta'): d[k] = json.loads(d[k]) if d.get(k) else None
    for k in ('orig_file', 'red_file'): d.pop(k)   # never expose filesystem names
    return d
@bp.get('/privacy')
def page(): return render_template('privacy_sharing.html')
@bp.get('/api/privacy/models')
def models(): return jsonify(detector.status())
@bp.post('/api/privacy/upload')
def upload():
    f = request.files.get('file')
    if not f or not f.filename: return err('No file received.')
    ext = f.filename.rsplit('.', 1)[-1].lower() if '.' in f.filename else ''
    kind = 'image' if ext in IMG else 'video' if ext in VID else None
    if not kind: return err('Unsupported format. Images: JPG, PNG, BMP, WEBP. Videos: MP4, AVI, MOV, MKV.')
    pid = 'TV-PRIVACY-' + uuid.uuid4().hex[:8].upper(); dest = P.d('Original_Evidence') / ('%s_original.%s' % (pid, ext))
    integrity.save_original(f, dest)
    try: meta = processor.probe(dest, kind)
    except Exception as e:
        os.chmod(dest, 0o666); dest.unlink(); return err(str(e))
    sha = integrity.sha256(dest); name = re.sub(r'[\x00-\x1f/\\]', '', os.path.basename(f.filename))[:120]
    with db() as c: c.execute('INSERT INTO privacy_jobs(id,kind,orig_name,orig_file,orig_sha,status,meta,size,created) VALUES(?,?,?,?,?,?,?,?,?)',
                              (pid, kind, name, dest.name, sha, 'Uploaded', json.dumps(meta), dest.stat().st_size, report.now()))
    report.chain_log('upload', pid, {'sha256': sha})
    return jsonify(id=pid, kind=kind, name=name, size=dest.stat().st_size, sha256=sha, **meta)
def settings_from(b):
    s = {'faces': bool(b.get('faces')), 'plates': bool(b.get('plates')), 'method': b.get('method', 'gaussian'), 'intensity': b.get('intensity', 'high'),
         'fallback': bool(b.get('fallback'))}
    try: s['confidence'] = float(b.get('confidence', 0.5))
    except (TypeError, ValueError): raise ValueError('Confidence must be a number.')
    if s['method'] not in ('gaussian', 'pixelate', 'strong'): raise ValueError('Unknown redaction method.')
    if s['intensity'] not in ('low', 'medium', 'high'): raise ValueError('Unknown intensity.')
    if not 0.1 <= s['confidence'] <= 0.95: raise ValueError('Confidence must be between 0.1 and 0.95.')
    return s
def clean_manual(items, kind):
    out = []
    for m in items or []:
        try: box = [int(v) for v in m['box']]
        except (KeyError, TypeError, ValueError): raise ValueError('Invalid manual region.')
        if len(box) != 4 or box[2] <= 0 or box[3] <= 0: raise ValueError('Invalid manual region size.')
        out.append({'box': box, 'start': int(m.get('start', 0)), 'end': int(m.get('end', 10 ** 9))} if kind == 'video' else box)
    return out
@bp.post('/api/privacy/analyze')
def analyze():
    b = request.get_json(force=True, silent=True) or {}; r = job(b.get('id'))
    if not r: return err('Unknown processing ID.', 404)
    if r['kind'] != 'image': return jsonify(kind='video', models=detector.status())
    try: s = settings_from(b); detector.check(s['faces'], s['plates'], s['fallback'])
    except ValueError as e: return err(str(e))
    except detector.ModelUnavailable as e: return err(str(e), 503)
    import cv2, numpy as np
    img = cv2.imdecode(np.fromfile(str(P.d('Original_Evidence') / r['orig_file']), np.uint8), cv2.IMREAD_COLOR)
    return jsonify(detections=detector.detect(img, s))
@bp.post('/api/privacy/manual-redaction')
def manual():
    b = request.get_json(force=True, silent=True) or {}; r = job(b.get('id'))
    if not r: return err('Unknown processing ID.', 404)
    if r['status'] != 'Uploaded': return err('This item was already processed.', 409)
    try: man = clean_manual(b.get('manual'), r['kind'])
    except ValueError as e: return err(str(e))
    upd(b['id'], manual=json.dumps(man), remove=json.dumps([int(i) for i in b.get('remove', [])]))
    report.chain_log('manual_corrections', b['id'], {'added': len(man), 'removed': len(b.get('remove', []))})
    return jsonify(ok=True, manual=len(man))
@bp.post('/api/privacy/process')
def process():
    b = request.get_json(force=True, silent=True) or {}; r = job(b.get('id'))
    if not r: return err('Unknown processing ID.', 404)
    if r['status'] != 'Uploaded': return err('Already processed. Upload the file again to use different settings.', 409)
    try: s = settings_from(b)
    except ValueError as e: return err(str(e))
    s['manual'] = json.loads(r['manual'] or '[]'); s['remove'] = json.loads(r['remove'] or '[]')
    if not (s['faces'] or s['plates'] or s['manual']): return err('Enable faces, number plates or add a manual region.')
    try: detector.check(s['faces'], s['plates'], s['fallback'])
    except detector.ModelUnavailable as e: return err(str(e), 503)
    upd(b['id'], settings=json.dumps(s), status='Processing')
    threading.Thread(target=run, args=(b['id'], s), daemon=True).start()
    return jsonify(id=b['id'], status='Processing'), 202
def run(pid, s):
    r = job(pid); orig = P.d('Original_Evidence') / r['orig_file']; kind = r['kind']; t0 = time.time(); started = report.now(); out = None
    ext = r['orig_file'].rsplit('.', 1)[-1] if kind == 'image' else 'mp4'; out = P.d('Privacy_Protected') / ('%s_redacted.%s' % (pid, ext))
    def prog(i, n, fa, pl): upd(pid, frame=i, total=n, faces=fa, plates=pl)
    try:
        with SEM:
            if integrity.sha256(orig) != r['orig_sha']: raise RuntimeError('INTEGRITY: original changed before processing.')
            res = (processor.process_image if kind == 'image' else processor.process_video)(orig, out, s, prog)
            processor.validate_output(out, kind, res['frames'])
            verified = integrity.sha256(orig) == r['orig_sha']
            if not verified: raise RuntimeError('INTEGRITY: original evidence hash changed during processing.')
            red_sha = integrity.sha256(out); warns = res['warnings']
            status = 'Completed with warnings' if warns else 'Completed'
            rep = {'processing_id': pid, 'file_type': kind, 'original_filename': r['orig_name'], 'original_stored_as': r['orig_file'], 'redacted_filename': out.name,
                   'original_sha256': r['orig_sha'], 'redacted_sha256': red_sha, 'original_integrity_verified': verified, 'media_metadata': json.loads(r['meta']),
                   'redaction_settings': {'faces_enabled': s['faces'], 'number_plates_enabled': s['plates'], 'method': s['method'], 'intensity': s['intensity'],
                                          'confidence_threshold': s['confidence'], 'fallback_detectors_allowed': s['fallback'],
                                          'plate_confidence_threshold': min(s['confidence'], detector.PLATE_CONFIDENCE_CEILING),
                                          'video_detection_every_n_frames': processor.VIDEO_EVERY if kind == 'video' else None},
                   'detection_summary': {'faces_redacted': res['faces'], 'number_plates_redacted': res['plates'], 'detections_total': res['detections_total'], 'frames_processed': res['frames']},
                   'detection_models': detector.model_info(s['fallback']), 'manual_corrections': s['manual'], 'removed_detection_indexes': s['remove'],
                   'warnings': warns, 'processing_started': started, 'processing_completed': report.now(), 'processing_seconds': round(time.time() - t0, 2),
                   'processing_status': status,
                   'coverage_statement': 'Automated detection can miss faces or plates. This report does not certify complete anonymisation; review the output before release.'}
            report.write(rep); report.chain_log('processed', pid, {'status': status, 'redacted_sha256': red_sha})
            rep['log_chain_valid'] = report.verify_chain()
            upd(pid, status=status, red_file=out.name, red_sha=red_sha, faces=res['faces'], plates=res['plates'], warnings=json.dumps(warns), finished=report.now())
    except Exception as e:
        try:
            if out and out.exists(): out.unlink()           # remove the partial derivative only, never the original
        except OSError: pass
        status = 'Integrity failure' if 'INTEGRITY' in str(e) else 'Failed'
        upd(pid, status=status, error=str(e)[:500], finished=report.now()); report.chain_log('failed', pid, {'error': str(e)[:200]})
@bp.get('/api/privacy/status/<pid>')
def status(pid):
    r = job(pid); return jsonify(public(r)) if r else err('Unknown processing ID.', 404)
@bp.get('/api/privacy/report/<pid>')
def get_report(pid):
    r = job(pid); p = P.d('Redaction_Reports') / (pid + '.json')
    if not r or not p.exists(): return err('Report not available.', 404)
    return send_file(p, mimetype='application/json', as_attachment=True, download_name=pid + '_report.json')
def _send(folder, name, inline):
    return send_file(P.d(folder) / name, as_attachment=not inline, conditional=True)
@bp.get('/api/privacy/download/<pid>')
def download(pid):
    r = job(pid)
    if not r or not r['red_file']: return err('Redacted file not available.', 404)
    return _send('Privacy_Protected', r['red_file'], request.args.get('inline') == '1')
@bp.get('/api/privacy/original/<pid>')
def original(pid):
    r = job(pid)   # preview only; protect with PRIVACY_AUTH_HOOK in the real application
    return _send('Original_Evidence', r['orig_file'], True) if r else err('Unknown processing ID.', 404)
@bp.get('/api/privacy/history')
def history():
    with db() as c:
        rows = c.execute('SELECT * FROM privacy_jobs ORDER BY created DESC LIMIT 50').fetchall()
        t = c.execute("SELECT COUNT(*) n, COALESCE(SUM(faces),0) f, COALESCE(SUM(plates),0) p FROM privacy_jobs WHERE status LIKE 'Completed%'").fetchone()
    return jsonify(items=[public(r) for r in rows], total=t['n'], faces=t['f'], plates=t['p'], last=rows[0]['status'] if rows else 'None')
