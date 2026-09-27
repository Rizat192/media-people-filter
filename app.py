"""
Flask dashboard that scans a media folder, detects which images/videos
contain NO people (no body / pose / hands) and MOVES those to a destination
folder. Files that do contain people are left in place.

- All paths and options are editable live from the dashboard.
- Progress is checkpointed in a SQLite DB, so the scan is resumable and every
  move is reversible (Undo).
"""

import os
import sys
import json
import time
import shutil
import sqlite3
import threading
import collections
import webbrowser
from datetime import datetime

from flask import Flask, request, jsonify, render_template


# Cap native thread pools BEFORE numpy / torch load, otherwise a scan
# saturates every CPU core and starves the browser. The value comes from
# config.json (cpu_threads).
def _early_thread_cap():
    n = None
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json'),
                  'r', encoding='utf-8') as f:
            n = json.load(f).get('cpu_threads')
    except Exception:
        pass
    if not isinstance(n, int) or n < 1:
        n = max(1, (os.cpu_count() or 4) // 2)
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = str(n)
    return n


CPU_THREADS = _early_thread_cap()

from detector import MediaClassifier, IMAGE_EXTS, VIDEO_EXTS


def set_low_priority(enable):
    """On Windows, run below normal priority so the browser stays responsive."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        BELOW_NORMAL, NORMAL = 0x00004000, 0x00000020
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL if enable else NORMAL)
    except Exception:
        pass


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, 'config.json')
DB_PATH = os.path.join(BASE_DIR, 'sorter.db')
PORT = 8795


def resolve(path):
    # relative paths in the config are relative to the project folder
    return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)


def reason_bucket(info):
    return 'mv_hand' if (info or '').startswith('hand') else 'mv_no_people'


# which destination folder each move reason goes to
DEST_KEYS = {'mv_no_people': 'dest_no_people', 'mv_hand': 'dest_hand'}


def dest_for_reason(cfg, info):
    return resolve(cfg[DEST_KEYS[reason_bucket(info)]])


DEFAULT_CONFIG = {
    'source_dir': 'input',
    # sorted destinations, one folder per move reason
    'dest_no_people': 'output/no_people',
    'dest_hand': 'output/hand_only',
    'recursive': True,
    'model': 'yolo11s.pt',
    'conf': 0.30,                   # YOLO body confidence
    'imgsz': 640,
    'move_mode': 'move',            # 'move' or 'copy'
    'preserve_structure': False,    # keep sub-folder tree inside destination
    'video_preview_pos': 0.25,      # which frame: fraction of video length (0..0.9)
    # CPU budget (keep the browser responsive)
    'cpu_threads': max(1, (os.cpu_count() or 4) // 2),
    'low_priority': True,           # run below normal OS priority
    'use_mediapipe': True,          # pose + hand detectors
    'hand_conf': 0.5,
    'pose_conf': 0.4,
    # rules: what gets moved out
    'rule_move_no_people': True,
    'rule_move_hand_only': False,   # off by default: too risky
    'image_exts': sorted(IMAGE_EXTS),
    'video_exts': sorted(VIDEO_EXTS),
    'force_rescan': False,          # re-analyze files already recorded
}

app = Flask(__name__)


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #
def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


def save_config(cfg):
    with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
#  DB
# --------------------------------------------------------------------------- #
def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute('PRAGMA journal_mode=WAL')
    return conn


def db_init():
    conn = db_connect()
    conn.execute('''CREATE TABLE IF NOT EXISTS records (
        src   TEXT PRIMARY KEY,
        size  INTEGER,
        mtime REAL,
        result TEXT,
        moved INTEGER DEFAULT 0,
        dest  TEXT,
        info  TEXT,
        ts    TEXT
    )''')
    conn.commit()
    conn.close()


# --------------------------------------------------------------------------- #
#  Controller
# --------------------------------------------------------------------------- #
class Controller:
    def __init__(self):
        self.cfg = load_config()
        self.thread = None
        self.pause_event = threading.Event()   # set => paused
        self.stop_event = threading.Event()    # set => stop asap
        self.lock = threading.Lock()
        self.log_lines = collections.deque(maxlen=500)
        self.clf = None
        self._reset_run()

    def _reset_run(self):
        self.run = {
            'running': False, 'paused': False, 'phase': 'idle',
            'started_at': None, 'finished_at': None,
            'total': 0, 'processed': 0, 'moved': 0,
            'kept': 0, 'errors': 0, 'skipped': 0,
            'mv_no_people': 0, 'mv_hand': 0,
            'current': '', 'rate': 0.0,
        }

    def log(self, msg):
        line = f'[{datetime.now():%H:%M:%S}] {msg}'
        with self.lock:
            self.log_lines.append(line)
        print(line, flush=True)

    # ---- lifecycle ----
    def start(self):
        if self.thread and self.thread.is_alive():
            return False, 'already running'
        self.stop_event.clear()
        self.pause_event.clear()
        self._reset_run()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        return True, 'started'

    def pause(self):
        self.pause_event.set()
        self.run['paused'] = True

    def resume(self):
        self.pause_event.clear()
        self.run['paused'] = False

    def stop(self):
        self.stop_event.set()
        self.pause_event.clear()

    def _wait_if_paused(self):
        while self.pause_event.is_set() and not self.stop_event.is_set():
            time.sleep(0.2)

    # ---- helpers ----
    def _enabled_exts(self):
        return set(x.lower() for x in self.cfg['image_exts']) | \
               set(x.lower() for x in self.cfg['video_exts'])

    def _iter_files(self):
        src = resolve(self.cfg['source_dir'])
        exts = self._enabled_exts()
        if self.cfg['recursive']:
            for root, _dirs, files in os.walk(src):
                for name in files:
                    if os.path.splitext(name)[1].lower() in exts:
                        yield os.path.join(root, name)
        else:
            for name in os.listdir(src):
                p = os.path.join(src, name)
                if os.path.isfile(p) and os.path.splitext(name)[1].lower() in exts:
                    yield p

    def _unique_dest(self, dest_dir, filename):
        base, ext = os.path.splitext(filename)
        cand = os.path.join(dest_dir, filename)
        i = 1
        while os.path.exists(cand):
            cand = os.path.join(dest_dir, f'{base} ({i}){ext}')
            i += 1
        return cand

    def _target_dir(self, src_path, base_dest):
        dest = base_dest
        if self.cfg['preserve_structure']:
            rel = os.path.relpath(os.path.dirname(src_path), resolve(self.cfg['source_dir']))
            if rel and rel != '.':
                dest = os.path.join(dest, rel)
        return dest

    # ---- worker ----
    def _worker(self):
        try:
            self.run['running'] = True
            self.run['phase'] = 'init'
            self.run['started_at'] = time.time()

            cfg = self.cfg
            if not os.path.isdir(resolve(cfg['source_dir'])):
                self.log(f"source folder not found: {cfg['source_dir']}")
                self.run['phase'] = 'error'
                return
            for key in DEST_KEYS.values():
                os.makedirs(resolve(cfg[key]), exist_ok=True)

            set_low_priority(cfg.get('low_priority', True))
            self.clf = MediaClassifier(cfg, log=self.log)

            self.run['phase'] = 'scanning'
            self.log('indexing files...')
            files = list(self._iter_files())
            self.run['total'] = len(files)
            self.log(f'{len(files)} media files found; starting analysis')

            conn = db_connect()
            cur = conn.cursor()
            force = cfg['force_rescan']

            for path in files:
                if self.stop_event.is_set():
                    self.log('stop requested')
                    break
                self._wait_if_paused()
                if self.stop_event.is_set():
                    break

                self.run['current'] = path
                try:
                    st = os.stat(path)
                except OSError:
                    self.run['processed'] += 1
                    continue

                if not force:
                    row = cur.execute(
                        'SELECT size, mtime, result, moved FROM records WHERE src=?',
                        (path,)).fetchone()
                    if row and row[2] in ('keep', 'move') \
                            and int(row[0]) == st.st_size and abs(row[1] - st.st_mtime) < 1:
                        self.run['skipped'] += 1
                        self.run['processed'] += 1
                        continue

                action, info = self.clf.classify(path)

                ts = datetime.now().isoformat(timespec='seconds')
                if action == 'error':
                    self.run['errors'] += 1
                    cur.execute(
                        'REPLACE INTO records VALUES (?,?,?,?,?,?,?,?)',
                        (path, st.st_size, st.st_mtime, 'error', 0, None, info, ts))
                elif action == 'keep':
                    self.run['kept'] += 1
                    cur.execute(
                        'REPLACE INTO records VALUES (?,?,?,?,?,?,?,?)',
                        (path, st.st_size, st.st_mtime, 'keep', 0, None, info, ts))
                else:  # move
                    dest_final = self._move_file(path, info)
                    self.run['moved'] += 1
                    self.run[reason_bucket(info)] += 1
                    cur.execute(
                        'REPLACE INTO records VALUES (?,?,?,?,?,?,?,?)',
                        (path, st.st_size, st.st_mtime, 'move',
                         1, dest_final, info, ts))

                self.run['processed'] += 1
                if self.run['processed'] % 25 == 0:
                    conn.commit()
                    elapsed = max(0.001, time.time() - self.run['started_at'])
                    self.run['rate'] = self.run['processed'] / elapsed

            conn.commit()
            conn.close()
            elapsed = max(0.001, time.time() - self.run['started_at'])
            self.run['rate'] = self.run['processed'] / elapsed
            self.run['phase'] = 'stopped' if self.stop_event.is_set() else 'done'
            self.log(f"finished: moved={self.run['moved']} "
                     f"(no_people={self.run['mv_no_people']} hand={self.run['mv_hand']}) "
                     f"kept={self.run['kept']} errors={self.run['errors']} "
                     f"skipped={self.run['skipped']}")
        except Exception as e:
            self.run['phase'] = 'error'
            self.log(f'worker crashed: {e}')
        finally:
            self.run['running'] = False
            self.run['paused'] = False
            self.run['finished_at'] = time.time()
            self.run['current'] = ''

    def _move_file(self, path, info):
        dest_dir = self._target_dir(path, dest_for_reason(self.cfg, info))
        os.makedirs(dest_dir, exist_ok=True)
        target = self._unique_dest(dest_dir, os.path.basename(path))
        if self.cfg['move_mode'] == 'copy':
            shutil.copy2(path, target)
        else:
            shutil.move(path, target)
        return target

    # ---- undo ----
    def undo(self, limit=None):
        conn = db_connect()
        cur = conn.cursor()
        q = 'SELECT src, dest FROM records WHERE moved=1 ORDER BY ts DESC'
        if limit:
            q += f' LIMIT {int(limit)}'
        rows = cur.execute(q).fetchall()
        restored = 0
        for src, dest in rows:
            try:
                if dest and os.path.exists(dest):
                    os.makedirs(os.path.dirname(src), exist_ok=True)
                    if not os.path.exists(src):
                        shutil.move(dest, src)
                    restored += 1
                cur.execute("UPDATE records SET moved=0, result='undone', dest=NULL "
                            "WHERE src=?", (src,))
            except Exception as e:
                self.log(f'undo failed for {os.path.basename(str(dest))}: {e}')
        conn.commit()
        conn.close()
        self.log(f'undo: restored {restored} file(s)')
        return restored

    # ---- stats ----
    def db_stats(self):
        try:
            conn = db_connect()
            cur = conn.cursor()
            out = {'keep': 0, 'move': 0, 'error': 0, 'undone': 0, 'moved_now': 0}
            for res, n in cur.execute('SELECT result, COUNT(*) FROM records GROUP BY result'):
                out[res if res in out else 'error'] = n
            out['moved_now'] = cur.execute(
                'SELECT COUNT(*) FROM records WHERE moved=1').fetchone()[0]
            conn.close()
            return out
        except Exception:
            return {}


ctrl = Controller()


# --------------------------------------------------------------------------- #
#  Routes
# --------------------------------------------------------------------------- #
@app.route('/')
def index():
    return render_template('index.html', port=PORT)


@app.route('/status')
def status():
    run = dict(ctrl.run)
    eta = None
    if run['running'] and run['rate'] > 0:
        remaining = max(0, run['total'] - run['processed'])
        eta = remaining / run['rate']
    return jsonify({
        'run': run,
        'eta_seconds': eta,
        'config': ctrl.cfg,
        'db': ctrl.db_stats(),
        'hand_ready': bool(ctrl.clf and ctrl.clf.hand_ready),
        'pose_ready': bool(ctrl.clf and ctrl.clf.pose_ready),
        'log': list(ctrl.log_lines)[-200:],
    })


@app.route('/config', methods=['POST'])
def set_config():
    if ctrl.run['running']:
        return jsonify({'ok': False, 'error': 'stop the scan before changing settings'})
    data = request.get_json(force=True)
    cfg = ctrl.cfg
    for key in ('source_dir', 'dest_no_people', 'dest_hand', 'model', 'move_mode'):
        if key in data and str(data[key]).strip():
            cfg[key] = str(data[key]).strip()
    for key in ('recursive', 'use_mediapipe', 'preserve_structure', 'force_rescan',
                'low_priority', 'rule_move_no_people', 'rule_move_hand_only'):
        if key in data:
            cfg[key] = bool(data[key])
    if 'low_priority' in data:
        set_low_priority(cfg['low_priority'])
    for key in ('conf', 'hand_conf', 'pose_conf', 'video_preview_pos'):
        if key in data:
            try:
                cfg[key] = float(data[key])
            except (TypeError, ValueError):
                pass
    for key in ('imgsz', 'cpu_threads'):
        if key in data:
            try:
                cfg[key] = max(1, int(data[key]))
            except (TypeError, ValueError):
                pass
    for key in ('image_exts', 'video_exts'):
        if key in data and isinstance(data[key], list):
            cfg[key] = [str(x).lower().strip() for x in data[key] if str(x).strip()]
    save_config(cfg)
    return jsonify({'ok': True, 'config': cfg})


@app.route('/start', methods=['POST'])
def start():
    ok, msg = ctrl.start()
    return jsonify({'ok': ok, 'message': msg})


@app.route('/pause', methods=['POST'])
def pause():
    ctrl.pause()
    return jsonify({'ok': True})


@app.route('/resume', methods=['POST'])
def resume():
    ctrl.resume()
    return jsonify({'ok': True})


@app.route('/stop', methods=['POST'])
def stop():
    ctrl.stop()
    return jsonify({'ok': True})


@app.route('/undo', methods=['POST'])
def undo():
    if ctrl.run['running']:
        return jsonify({'ok': False, 'error': 'stop the scan first'})
    data = request.get_json(silent=True) or {}
    n = ctrl.undo(limit=data.get('limit'))
    return jsonify({'ok': True, 'restored': n})


def open_browser():
    time.sleep(1.2)
    try:
        webbrowser.open(f'http://127.0.0.1:{PORT}/')
    except Exception:
        pass


if __name__ == '__main__':
    db_init()
    set_low_priority(ctrl.cfg.get('low_priority', True))
    if '--no-browser' not in sys.argv:
        threading.Thread(target=open_browser, daemon=True).start()
    print(f'Dashboard: http://127.0.0.1:{PORT}/')
    app.run(host='127.0.0.1', port=PORT, threaded=True)
