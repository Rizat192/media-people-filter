# Media People Filter

A local tool that scans a folder of photos and videos and moves out the files that have no people in them. Files with people stay where they are.

![Dashboard](docs/dashboard.png)

## How it works

Each file goes through three checks, all on CPU:

1. **YOLO11** (ultralytics) looks for a person in the frame.
2. If YOLO finds nothing, **MediaPipe Pose** checks for a body, which helps with crops and odd angles.
3. If there is still nothing, **MediaPipe Hands** checks for hands.

A file is moved only when all three find nothing. The logic leans towards keeping: moving a photo that has a person in it is a worse mistake than keeping an empty one.

Videos are judged by one frame taken from inside the clip (25% of the length by default), because the first frames are often black or an intro.

## Example

A test run on 10 free photos and 1 video:

![Result](docs/result.png)

All 4 photos with people were kept, including the one where the face is cut off and only the hands are clear. 5 of 6 empty landscapes and the video were moved. The waterfall was kept by mistake: the pose check saw a body in the rocks. This is the price of leaning towards keeping.

## Features

- Web dashboard to set folders, thresholds and rules, with live progress and a log
- Start, pause, resume and stop
- Resumable scans: results are saved in SQLite, so files that were already checked are skipped
- Undo: every move is recorded and can be reverted
- Copy mode to test the rules without touching the originals
- Optional "hand only" rule for frames where only a hand is visible
- Limits CPU threads and runs at low priority so the computer stays usable
- Works with non-ASCII paths on Windows

## Run

Tested on Python 3.12, Windows.

```bash
pip install -r requirements.txt
python app.py
```

On Windows you can just run `run_dashboard.bat`, which creates a virtual environment and installs everything.

The dashboard opens at http://127.0.0.1:8795. By default it scans the `input` folder and moves files into `output/no_people`. You can change the folders in the dashboard. The YOLO and MediaPipe models are downloaded into `models/` on the first run.

## Files

- `app.py` - Flask server, scan loop, SQLite log and undo
- `detector.py` - the YOLO and MediaPipe checks
- `templates/index.html` - the dashboard
