# Media People Filter

A local tool that scans a folder of photos and videos and moves out the files with no people in them. Files with people stay where they are.

![Dashboard](docs/dashboard.png)

## How it works

Each file goes through three checks on the CPU. YOLO11 looks for a person, MediaPipe Pose then looks for a body, which helps with crops and odd angles, and MediaPipe Hands finally looks for hands. A file is moved only when all three find nothing, because moving a photo with a person in it is a worse mistake than keeping an empty one. A video is judged by one frame taken a quarter of the way in, since the first frames are often black.

The web dashboard sets folders, thresholds and rules and shows live progress. Scans can be paused and resumed, finished files are remembered in SQLite, every move can be undone, and a copy mode tests the rules without touching the originals.

## Example

In a test on 10 photos and 1 video, all 4 photos with people were kept, including one where only the hands are visible. 5 of 6 empty landscapes and the video were moved. A waterfall was kept by mistake because the pose check saw a body in the rocks.

![Result](docs/result.png)

## Run

Tested with Python 3.12 on Windows.

```bash
pip install -r requirements.txt
python app.py
```

On Windows run_dashboard.bat sets everything up. The dashboard opens at http://127.0.0.1:8795, and the models download on the first run.
