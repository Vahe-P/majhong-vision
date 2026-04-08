# 🀄 MahjongVision

**Real-time Mahjong AI assistant powered by computer vision and deep learning.**

MahjongVision uses YOLO object detection to recognize Mahjong tiles from video or live screen capture, reconstructs the full game state, and provides AI-powered decision recommendations in real time — complete with voice announcements.

---

## ✨ Features

- **🔍 Tile Detection** — Custom-trained YOLOv8 model detects all 34 Mahjong tile types from video frames
- **🧠 AI Decision Engine** — Deep learning models (ResNet-based) predict optimal plays: discard, chi, peng, gang, hu
- **📹 Video Analysis** — Upload recorded game videos for batch analysis and training data generation
- **📱 Live Screen Capture** — Real-time analysis via Android phone screen mirroring (scrcpy)
- **🔊 Voice Announcements** — TTS service announces AI decisions during live gameplay
- **🌐 Web Interface** — FastAPI backend with Server-Sent Events (SSE) for real-time browser updates
- **📊 Training Data Pipeline** — Automated pipeline to generate supervised learning datasets from game videos

---

## 🏗️ Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Video / Screen  │────▶│  Vision Pipeline  │────▶│  Decision Service│
│  (Upload/scrcpy) │     │  (YOLO + State    │     │  (PyTorch Models)│
│                  │     │   Tracking)       │     │                  │
└─────────────────┘     └──────────────────┘     └──────────────────┘
                               │                          │
                               ▼                          ▼
                        ┌──────────────────┐     ┌──────────────────┐
                        │  Data Transformer │     │  Web Frontend    │
                        │  (Format Convert) │     │  (SSE + TTS)     │
                        └──────────────────┘     └──────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Object Detection | YOLOv8 (Ultralytics) |
| Neural Networks | PyTorch |
| API Framework | FastAPI |
| Real-time Streaming | Server-Sent Events (SSE) |
| Screen Capture | scrcpy + Quartz (macOS) / pygetwindow (Windows) |
| Voice Synthesis | pyttsx3 + ffmpeg |
| Image Processing | OpenCV, Pillow, NumPy |
| HTTP Client | httpx |
| Configuration | YAML |

---

## 📁 Project Structure

```
mahjong-vision/
├── src/                          # Vision pipeline — tile detection & state tracking
│   ├── __init__.py               # Package init with lazy imports
│   ├── main.py                   # CLI entry point for batch processing
│   ├── models.py                 # Data models (Detection, GameState, DecisionRecord, etc.)
│   ├── parser.py                 # JSON data parser for YOLO detection output
│   ├── region_detector.py        # Classifies tile positions into game regions
│   ├── state_tracker.py          # Tracks game state changes across frames
│   ├── action_recognizer.py      # Recognizes player actions from state transitions
│   ├── game_splitter.py          # Splits continuous video into individual game rounds
│   ├── exporter.py               # Exports training data to JSON / JSONL / CSV
│   ├── transformer.py            # Converts old event format to new API schema
│   └── tts_service.py            # Text-to-speech service for voice announcements
│
├── mh_service3/mh_service/       # Decision service — neural network inference API
│   ├── api/
│   │   ├── __init__.py           # Package version
│   │   ├── main.py               # FastAPI app with /v1/mahjong/decision endpoint
│   │   ├── models.py             # Pydantic request/response schemas
│   │   ├── decision_engine.py    # Coordinates model predictions into final decisions
│   │   ├── model_loader.py       # Loads PyTorch model checkpoints
│   │   ├── feature_encoder.py    # Encodes game state into tensor features
│   │   ├── converter.py          # Converts API requests to model input format
│   │   ├── constants.py          # Tile mappings and game constants
│   │   ├── data_types.py         # Internal data type definitions
│   │   └── nn_models/            # Neural network architectures
│   │       ├── base.py           # Shared ResBlock building block
│   │       ├── discard_model.py  # Predicts which tile to discard (34-class)
│   │       ├── furo_model.py     # Predicts chi / peng / gang / pass actions
│   │       └── hu_model.py       # Predicts win (hu) decisions
│   ├── output/                   # Pre-trained model checkpoints & test metrics
│   │   ├── discard-model/
│   │   ├── furo-model/
│   │   └── hu-model/
│   └── requirements.txt
│
├── config/                       # Region detection configuration
│   ├── regions.yaml              # Screen region boundaries for tile classification
│   ├── 1regions.yaml             # Alternate region config (layout 1)
│   └── 2regions.yaml             # Alternate region config (layout 2)
│
├── templates/
│   └── index.html                # Web demo frontend
│
├── transformer.py                # Data format converter (vision output → API input)
├── web_demo.py                   # Web demo — video upload mode
├── web_demo_realtime.py          # Web demo — live scrcpy screen capture mode
├── image_demo.py                 # Single-image YOLO detection demo
├── scrcpy_demo.py                # Standalone scrcpy capture demo
├── best.pt                       # YOLO model weights
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites

- **Python** 3.10+
- **PyTorch** 2.x (with CUDA recommended for GPU acceleration)
- **ffmpeg** (optional, for TTS audio conversion)
- **scrcpy** (optional, for live Android screen capture)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/mahjong-vision.git
cd mahjong-vision

# Create virtual environment
python -m venv venv
source venv/bin/activate      # macOS/Linux
# venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt

# Install the decision service dependencies
pip install -r mh_service3/mh_service/requirements.txt
```

---

## 🚀 How to Run

### 1. Start the Decision Service (AI API)

```bash
cd mh_service3/mh_service
python -m api.main
```

The decision API will be available at `http://127.0.0.1:8000`.

- API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 2. Run the Web Demo (Video Upload)

```bash
# From the project root
python web_demo.py
```

Open `http://localhost:8081` in your browser. Upload a Mahjong game video and watch the AI analyze it in real time.

### 3. Run the Web Demo (Live Screen Capture)

```bash
# Connect your Android phone via USB with scrcpy installed
python web_demo_realtime.py
```

Open `http://localhost:8081` — the system will capture your phone screen via scrcpy and analyze the Mahjong game live.

### 4. Batch Process Videos (CLI)

```bash
python -m src.main \
    --input data/detections.json \
    --output output/training_data \
    --config config/regions.yaml \
    --format json,jsonl,csv \
    --verbose
```

---

## 🔧 Configuration

### Region Configuration (`config/regions.yaml`)

Defines screen regions for tile classification. Each region specifies pixel boundaries and confidence thresholds:

```yaml
regions:
  hand:
    x_min: 0
    x_max: 1450
    y_min: 450
    y_max: 648
    description: "Player's hand area"
  discard_self:
    x_min: 500
    x_max: 950
    y_min: 380
    y_max: 508
    description: "Player's discard pile"
  # ... more regions
```

### Web Demo Configuration

Edit the `AppConfig` dataclass at the top of `web_demo.py` or `web_demo_realtime.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `yolo_pt_path` | `best.pt` | Path to YOLO model weights |
| `regions_yaml` | `config/regions.yaml` | Region config file |
| `ai_api_url` | `http://127.0.0.1:8000/v1/mahjong/decision` | Decision API URL |
| `yolo_conf` | `0.2` | YOLO confidence threshold |
| `yolo_imgsz` | `1440` | YOLO input image size |
| `capture_fps` | `5.0` | Screen capture frame rate (realtime mode) |

---

## 🧠 Models

### YOLO Tile Detection

- **Architecture**: YOLOv8
- **Classes**: 34 Mahjong tile types (9 Characters + 9 Bamboo + 9 Dots + 4 Winds + 3 Dragons)
- **Input**: 1440px scaled game screenshots
- **Weights**: `best.pt`

### Decision Neural Networks

Three specialized PyTorch models in `mh_service3/mh_service/output/`:

| Model | Task | Architecture | Output |
|-------|------|-------------|--------|
| `discard-model` | Which tile to discard | 20-layer ResNet (Conv1D) | 34-class softmax |
| `furo-model` | Chi / Peng / Gang / Pass | ResNet + multi-head | Action probabilities |
| `hu-model` | Win (Hu) decision | ResNet classifier | Win/Pass binary |

---

## 📊 API Reference

### `POST /v1/mahjong/decision`

Request body:

```json
{
  "request_id": "uuid",
  "game_id": "game_001",
  "turn_id": 15,
  "rule": { "variant": "shenzhou", "mode": "3p" },
  "phase": "discarding",
  "current_player": "P0",
  "state": {
    "hand": ["1C", "2C", "3C", "5B", "5B", "7D", "8D", "9D", "EW", "EW", "RD", "RD", "GD", "GD"],
    "melds": [],
    "discards": { "P0": ["4C"], "P1": ["NW"], "P2": ["WD"] },
    "caisheng": "GD",
    "remaining_tiles": 72,
    "dealer": "P0",
    "scores": { "P0": 0, "P1": 0, "P2": 0 }
  },
  "options": { "return_candidates": true, "max_candidates": 5 }
}
```

Response:

```json
{
  "decision": {
    "action": "discard",
    "tile": "7D",
    "confidence": 0.87
  },
  "candidates": [
    { "action": { "type": "discard", "tile": "7D" }, "score": 0.87 },
    { "action": { "type": "discard", "tile": "EW" }, "score": 0.09 }
  ],
  "model": { "name": "mahjong-v1", "latency_ms": 12 }
}
```

---

## 🎮 Game Variant

This project is built for **Shengzhou Mahjong** (嵊州麻将), a 3-player variant with 110 tiles featuring:

- Character (万), Bamboo (条), Dot (筒) suited tiles (1–9 each)
- Wind tiles (East, South, West, North)
- Dragon tiles (Red, Green, White)
- A special "Caisheng" (财神) wild tile mechanic

---

## 📄 License

This project is provided for educational and portfolio purposes.
