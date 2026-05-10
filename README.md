# Task 3: Music Generation with AI

Standalone CodeAlpha AI internship project for training an LSTM model on symbolic music and generating new melodies.

## Features

- Collects symbolic music data from the `music21` Bach corpus
- Converts notes and rests into token sequences
- Trains a PyTorch LSTM model for next-note prediction
- Saves a reusable model checkpoint
- Generates new music with temperature sampling
- Exports generated output as MIDI
- Creates a WAV preview for playback in the Streamlit app
- Instrument and tempo controls
- Pitch activity statistics and generated-token preview
- Downloadable generation report

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run App

```powershell
.\.venv\Scripts\streamlit run app.py
```

## Train From Command Line

```powershell
.\.venv\Scripts\python scripts\train_model.py --epochs 5 --dataset-limit 50 --sequence-length 24
```

## Assignment Mapping

- Collect MIDI or symbolic data: uses the `music21` Bach corpus.
- Preprocess data: extracts notes and rests into timed tokens.
- Deep learning model: PyTorch LSTM sequence model.
- Train model: available in the UI and CLI.
- Generate music: samples new token sequences.
- Convert to MIDI/audio: exports `.mid` and `.wav` files into `artifacts/outputs`.
- Presentation polish: shows training loss, melody statistics, pitch activity, instrument choice, and a downloadable generation report.

## Demo Suggestion

Train for one quick epoch during the demo to show the pipeline works, then generate a melody and download both MIDI and WAV files. For a stronger result, train for 5 or more epochs before recording.
