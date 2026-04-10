# BaccaratVision

A real-time baccarat prediction overlay that monitors your game screen, reads the bead plate history, and displays an adaptive Banker/Player prediction — learning from every hand you play.

---

## Features

- **Live screen capture** — monitors any secondary display running a live baccarat game
- **Bead plate reader** — uses HSV color detection to extract Banker/Player/Tie history from the dot grid
- **Adaptive prediction engine** — combines streak detection, chop pattern recognition, frequency bias, and house-edge weighting
- **Self-learning accuracy tracker** — records every prediction vs actual result; adjusts strategy weights based on a rolling 20-hand window
- **Clean overlay UI** — always-on-top, draggable, dark-themed with neon accents; no titlebar clutter
- **One-click result logging** — BANKER / PLAYER / TIE buttons let you record each hand outcome instantly

---

## Requirements

```
python >= 3.9
mss
opencv-python
numpy
tkinter  (included with Python on Windows)
```

Install dependencies:

```bash
pip install mss opencv-python numpy
```

---

## Usage

```bash
python main.py
```

**First run:** A setup screen will appear on your second monitor — drag a rectangle over the bead plate (the coloured dot grid on the left side of the game). The region is saved and reused automatically.

**During play:**
- The overlay predicts **BANKER** or **PLAYER** before each hand
- After the result, press the matching button to record accuracy
- Press **TIE** to skip scoring for that hand
- Click **Re-select Bead Plate Region** anytime the game window moves

---

## How It Works

### Color Detection
The bead plate is sampled at each grid cell using HSV thresholds:
- Red hue → Banker
- Blue hue → Player
- Green hue → Tie

### Prediction Algorithm
A weighted vote across three signals:
1. **Streak** — consecutive same results carry increasing weight
2. **Chop** — alternating pattern triggers opposite prediction
3. **Frequency** — recent B/P ratio nudges toward the dominant side
4. **House edge** — permanent small Banker bias (50.68% of non-tie hands)

### Adaptive Learning
After each hand, the recorded outcome updates a rolling accuracy window. The strategy weights scale up when signals are hitting and dampen when they miss — the algorithm recalibrates itself continuously.

---

## File Structure

```
├── main.py         # Overlay UI, refresh loop, region selector
├── capture.py      # Screen capture and bead plate color reader
├── predictor.py    # Prediction algorithm and learning tracker
├── .gitignore
└── README.md
```

---

## Disclaimer

This tool is built for educational and analytical purposes. It does not guarantee any gambling outcomes. Baccarat is a game of chance — no prediction system can overcome the house edge over the long run.
