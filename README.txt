Project: Assistive AI for Visually Impaired Users

Overview
This project implements a prototype assistive vision system for visually impaired users. It analyses images or a live webcam stream, detects relevant objects, estimates their spatial position, calculates a simple risk score, generates a natural-language scene description, and optionally speaks the result aloud.

Main Features
- Object detection using YOLO via Ultralytics
- Spatial reasoning: left / centre / right and near / medium / far
- Risk scoring for assistive navigation
- Natural language scene summary generation
- Text-to-speech output
- Image demo and webcam demo
- CSV logging for evaluation
- Unit tests for the assistive decision layer

Installation
1. Create and activate a Python environment.

   Windows:
   python -m venv .venv
   .venv\Scripts\activate

   macOS/Linux:
   python3 -m venv .venv
   source .venv/bin/activate

2. Install dependencies:
   pip install -r requirements.txt

3. Optional: If YOLO weights are not already present, Ultralytics will download them automatically when first run.

Run Image Demo
python demo_image.py --image data/sample_images/demo_room.jpg

If you do not have a sample image yet, use:
python demo_image.py --image path/to/your/image.jpg

Run Webcam Demo
python demo_webcam.py

Run Tests
pytest tests/

Outputs
- Annotated images are saved in outputs/annotated_images/
- Logs are saved in outputs/logs/detections.csv

Recommended Viva Demonstrations
Prepare 5-6 images or webcam scenes:
1. Chair blocking a path
2. Person standing ahead
3. Door visible on one side
4. Bottle or cup on a table
5. Outdoor road scene with vehicle
6. Cluttered indoor scene

System Pipeline
Input image or webcam frame
-> YOLO object detection
-> Spatial position estimation
-> Proximity estimation from bounding-box size
-> Risk scoring
-> Natural language summary
-> Optional text-to-speech
-> Annotated output and CSV log

Project Contribution
This project does not claim to invent a new object detector. The contribution is the assistive interpretation layer: it converts raw computer-vision detections into spatial, risk-aware, spoken guidance designed around visually impaired user scenarios.

Limitations
- Distance is estimated approximately from bounding-box size, not from true depth.
- Detection quality depends on lighting, camera quality, and the pretrained model classes.
- The system has not been clinically evaluated with visually impaired users.
- Text-to-speech and webcam access vary across operating systems.

Future Work
- Add depth estimation or stereo camera support.
- Fine-tune detection on accessibility-specific objects such as stairs, kerbs, doors, and tactile paving.
- Add user testing with visually impaired participants.
- Deploy on a mobile phone or wearable device.
