"""
MediaClassifier: decide whether a photo / video should be MOVED out of the
source folder or KEPT in place.

Rules (each toggleable via config):
  move  -> no people at all              (rule_move_no_people)
  move  -> only a hand / fingers visible (rule_move_hand_only)
  keep  -> any body or pose signal
Videos are judged by one preview frame from inside the clip.

Engines (all CPU):
  YOLO (ultralytics)       -> is there a human body in the frame
  MediaPipe PoseLandmarker -> body fallback for crops and odd angles
  MediaPipe HandLandmarker -> hand / fingers close-ups

Unicode-safe on Windows: images decoded via np.fromfile + cv2.imdecode, models
loaded from in-memory buffers, videos opened through the 8.3 short path.
"""

import os
import ctypes
import urllib.request
import numpy as np

# Silence MediaPipe's native C++ logging before mediapipe is imported anywhere.
os.environ.setdefault('GLOG_minloglevel', '3')
os.environ.setdefault('GLOG_logtostderr', '0')

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tif', '.tiff'}
VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.flv', '.wmv', '.mpg', '.mpeg'}

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
HAND_MODEL = ('hand_landmarker.task',
              'https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
              'hand_landmarker/float16/1/hand_landmarker.task')
POSE_MODEL = ('pose_landmarker_lite.task',
              'https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
              'pose_landmarker_lite/float16/1/pose_landmarker_lite.task')


def short_path(path):
    if os.name != 'nt':
        return path
    try:
        _GetShort = ctypes.windll.kernel32.GetShortPathNameW
        buf = ctypes.create_unicode_buffer(len(path) + 300)
        if _GetShort(path, buf, len(buf)) and buf.value and os.path.exists(buf.value):
            return buf.value
    except Exception:
        pass
    return path


class MediaClassifier:
    def __init__(self, cfg, log=None):
        self.cfg = cfg
        self.log = log or (lambda *a, **k: None)
        self._yolo = None
        self._hand = None
        self._pose = None
        self._mplib = None
        self.hand_ready = False
        self.pose_ready = False

    # ------------------------------------------------------------------ loaders
    def _load_yolo(self):
        if self._yolo is None:
            import torch
            from ultralytics import YOLO
            try:
                n = int(self.cfg.get('cpu_threads') or max(1, (os.cpu_count() or 4) // 2))
                torch.set_num_threads(max(1, n))
                try:
                    torch.set_num_interop_threads(1)
                except Exception:
                    pass
            except Exception:
                pass
            model = self.cfg['model']
            if not os.path.dirname(model):      # plain name -> keep weights in models/
                os.makedirs(MODELS_DIR, exist_ok=True)
                model = os.path.join(MODELS_DIR, model)
            self.log(f"loading body model {self.cfg['model']} (first run downloads it)")
            self._yolo = YOLO(model)
        return self._yolo

    def _ensure_model(self, spec):
        os.makedirs(MODELS_DIR, exist_ok=True)
        fname, url = spec
        dest = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(dest) or os.path.getsize(dest) < 1024:
            self.log(f'downloading {fname} ...')
            tmp = dest + '.part'
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dest)
        return dest

    def _load_hand(self):
        if self._hand is not None:
            return self._hand
        if not self.cfg.get('use_mediapipe', True):
            self._hand = False
            return False
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision, BaseOptions
            with open(self._ensure_model(HAND_MODEL), 'rb') as fh:
                buf = fh.read()
            self._mplib = mp
            self._hand = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=buf),
                    running_mode=vision.RunningMode.IMAGE, num_hands=2,
                    min_hand_detection_confidence=self.cfg.get('hand_conf', 0.5)))
            self.hand_ready = True
            self.log('mediapipe hand detector ready')
        except Exception as e:
            self._hand = False
            self.log(f'hand detector unavailable ({e})')
        return self._hand

    def _load_pose(self):
        if self._pose is not None:
            return self._pose
        if not self.cfg.get('use_mediapipe', True):
            self._pose = False
            return False
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision, BaseOptions
            with open(self._ensure_model(POSE_MODEL), 'rb') as fh:
                buf = fh.read()
            self._mplib = mp
            self._pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=buf),
                    running_mode=vision.RunningMode.IMAGE, num_poses=1,
                    min_pose_detection_confidence=self.cfg.get('pose_conf', 0.4)))
            self.pose_ready = True
            self.log('mediapipe pose detector ready (body fallback)')
        except Exception as e:
            self._pose = False
            self.log(f'pose detector unavailable ({e})')
        return self._pose

    # -------------------------------------------------------------- primitives
    def _decode(self, path):
        try:
            data = np.fromfile(path, dtype=np.uint8)
        except Exception:
            return None
        if data.size == 0:
            return None
        import cv2
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def _preview_frame(self, path):
        import cv2
        cap = cv2.VideoCapture(short_path(path))
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return None
        frame = None
        # Judge by a "preview" frame from inside the video (like the thumbnail
        # explorer shows): the very first frames are often black / intro / not
        # representative. Position is a fraction of the video length.
        pos = self.cfg.get('video_preview_pos', 0.25)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 10 and 0 < pos < 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * pos))
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
        except Exception:
            pass
        if frame is None:           # fallback: first readable of the initial frames
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            except Exception:
                pass
            for _ in range(5):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
                    break
        cap.release()
        return frame

    def _yolo_person(self, img):
        model = self._load_yolo()
        res = model.predict(source=img, imgsz=self.cfg['imgsz'], conf=self.cfg['conf'],
                            classes=[0], device='cpu', verbose=False)
        return any(r.boxes is not None and len(r.boxes) for r in res)

    def _mp_detect(self, detector, img):
        import cv2
        mp = self._mplib
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    def _has_pose(self, img):
        pose = self._load_pose()
        if not pose:
            return False
        try:
            return bool(self._mp_detect(pose, img).pose_landmarks)
        except Exception:
            return False

    def _has_hand(self, img):
        hand = self._load_hand()
        if not hand:
            return False
        try:
            return bool(self._mp_detect(hand, img).hand_landmarks)
        except Exception:
            return False

    # -------------------------------------------------------------- decision
    # returns (action, reason): action in {'move', 'keep', 'error'}
    #
    # Biased toward KEEP: moving a photo with a person in it is a costly
    # mistake, keeping an empty frame is cheap. So a file is moved only when
    # EVERY human signal (body, pose, hand) is absent.
    def classify_image(self, img):
        cfg = self.cfg
        if self._yolo_person(img):
            return 'keep', 'person'
        if self._has_pose(img):
            return 'keep', 'pose'
        if self._has_hand(img):
            if cfg['rule_move_hand_only']:
                return 'move', 'hand_only'
            return 'keep', 'hand'
        if cfg['rule_move_no_people']:
            return 'move', 'no_people'
        return 'keep', 'no_people(rule off)'

    def classify(self, path):
        ext = os.path.splitext(path)[1].lower()
        if ext in VIDEO_EXTS:
            img = self._preview_frame(path)
            if img is None:
                return 'error', 'open_failed'
            action, reason = self.classify_image(img)
            return action, reason + ' (preview)'
        img = self._decode(path)
        if img is None:
            return 'error', 'decode_failed'
        return self.classify_image(img)
