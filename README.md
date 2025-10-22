# People Occupancy Monitor

Real-time people occupancy monitoring system using YOLOv8 and OpenCV.  

The project detects and tracks people from a video file or webcam, displaying the **current number of people** in the environment.

## Features

- Real-time people counting.
- Supports both video files and webcam input.
- Visualization with bounding boxes and unique IDs for each person.
- Modular code for future implementation of entry/exit line counting.

## Prerequisites

- Python 3.9+
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- OpenCV

Install dependencies:
```bash
pip install -r requirements.txt
