from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import random
import wave

import numpy as np
import streamlit as st
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from music21 import converter, corpus, instrument, note, stream, tempo


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "artifacts" / "models"
OUTPUT_DIR = ROOT / "artifacts" / "outputs"
CHECKPOINT_PATH = MODEL_DIR / "music_lstm.pt"
MIDI_PATH = OUTPUT_DIR / "generated_melody.mid"
WAV_PATH = OUTPUT_DIR / "generated_melody.wav"
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
INSTRUMENTS = {
    "Piano": instrument.Piano,
    "Violin": instrument.Violin,
    "Cello": instrument.Violoncello,
    "Flute": instrument.Flute,
    "Acoustic Guitar": instrument.AcousticGuitar,
}


@dataclass
class TrainingConfig:
    dataset_limit: int = 40
    sequence_length: int = 24
    batch_size: int = 64
    embedding_dim: int = 96
    hidden_dim: int = 192
    num_layers: int = 2
    dropout: float = 0.20
    learning_rate: float = 0.001
    epochs: int = 3
    min_tokens_per_score: int = 40
    seed: int = 42


class MelodyDataset(Dataset):
    def __init__(self, sequences: list[list[int]], sequence_length: int) -> None:
        self.samples: list[tuple[list[int], int]] = []
        for sequence in sequences:
            if len(sequence) <= sequence_length:
                continue
            for index in range(len(sequence) - sequence_length):
                self.samples.append(
                    (sequence[index : index + sequence_length], sequence[index + sequence_length])
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, target = self.samples[index]
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(target, dtype=torch.long)


class MelodyLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(inputs)
        outputs, _ = self.lstm(embedded)
        return self.head(self.norm(outputs[:, -1, :]))


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f7f7f4; color: #151515; }
        [data-testid="stHeader"] { background: transparent; }
        .header {
            border-bottom: 1px solid #d8d4c8;
            padding-bottom: 1rem;
            margin-bottom: 1rem;
        }
        .header h1 { margin: 0; font-size: 2.1rem; letter-spacing: 0; }
        .header p { margin: 0.35rem 0 0; color: #5f625e; max-width: 780px; }
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 6px;
            background: #31572c;
            border: 1px solid #31572c;
            color: white;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_dirs() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def element_to_token(element: note.NotRest | note.Rest) -> str:
    duration = round(float(element.duration.quarterLength), 2)
    if isinstance(element, note.Rest):
        return f"REST|{duration}"
    if hasattr(element, "pitches"):
        midi_value = max(pitch.midi for pitch in element.pitches)
    else:
        midi_value = int(element.pitch.midi)
    return f"{midi_value}|{duration}"


def score_to_tokens(score: stream.Score) -> list[str]:
    return [element_to_token(element) for element in score.flatten().notesAndRests]


def load_symbolic_music(limit: int, min_tokens: int) -> list[list[str]]:
    sequences: list[list[str]] = []
    for score_path in corpus.getComposer("bach")[:limit]:
        parsed_score = converter.parse(score_path)
        tokens = score_to_tokens(parsed_score)
        if len(tokens) >= min_tokens:
            sequences.append(tokens)
    return sequences


def build_vocab(sequences: list[list[str]]) -> tuple[dict[str, int], list[str]]:
    counts = Counter(token for sequence in sequences for token in sequence)
    index_to_token = [PAD_TOKEN, UNK_TOKEN] + sorted(counts, key=counts.get, reverse=True)
    token_to_index = {token: index for index, token in enumerate(index_to_token)}
    return token_to_index, index_to_token


def encode(sequences: list[list[str]], token_to_index: dict[str, int]) -> list[list[int]]:
    unknown = token_to_index[UNK_TOKEN]
    return [[token_to_index.get(token, unknown) for token in sequence] for sequence in sequences]


def train_model(config: TrainingConfig) -> dict[str, object]:
    ensure_dirs()
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    token_sequences = load_symbolic_music(config.dataset_limit, config.min_tokens_per_score)
    if not token_sequences:
        raise RuntimeError("No training sequences were extracted from the music corpus.")

    token_to_index, index_to_token = build_vocab(token_sequences)
    encoded = encode(token_sequences, token_to_index)
    dataset = MelodyDataset(encoded, config.sequence_length)
    if len(dataset) == 0:
        raise RuntimeError("The selected dataset is too small for this sequence length.")

    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    model = MelodyLSTM(
        len(index_to_token),
        config.embedding_dim,
        config.hidden_dim,
        config.num_layers,
        config.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    history: list[float] = []
    for _ in range(config.epochs):
        model.train()
        total_loss = 0.0
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        history.append(total_loss / max(1, len(loader)))

    checkpoint = {
        "config": asdict(config),
        "model_state": model.cpu().state_dict(),
        "token_to_index": token_to_index,
        "index_to_token": index_to_token,
        "seed_tokens": token_sequences[0][: config.sequence_length],
        "history": history,
        "num_scores": len(token_sequences),
        "num_samples": len(dataset),
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    return {
        "device": str(device),
        "num_scores": len(token_sequences),
        "num_samples": len(dataset),
        "vocab_size": len(index_to_token),
        "final_loss": history[-1],
    }


def load_checkpoint() -> dict[str, object]:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Train the model first to create a checkpoint.")
    return torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)


def sample_logits(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    scaled = logits / temperature
    values, indices = torch.topk(scaled, k=min(top_k, scaled.shape[-1]))
    probabilities = torch.softmax(values, dim=-1)
    sampled = torch.multinomial(probabilities, 1)
    return int(indices[sampled].item())


def generate_tokens(length: int, temperature: float, top_k: int) -> list[str]:
    checkpoint = load_checkpoint()
    config = TrainingConfig(**checkpoint["config"])
    token_to_index: dict[str, int] = checkpoint["token_to_index"]
    index_to_token: list[str] = checkpoint["index_to_token"]
    seed_tokens: list[str] = checkpoint["seed_tokens"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MelodyLSTM(
        len(index_to_token),
        config.embedding_dim,
        config.hidden_dim,
        config.num_layers,
        config.dropout,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    generated = list(seed_tokens)
    window = [token_to_index.get(token, token_to_index[UNK_TOKEN]) for token in seed_tokens]
    for _ in range(length):
        inputs = torch.tensor([window[-config.sequence_length :]], dtype=torch.long, device=device)
        with torch.no_grad():
            next_index = sample_logits(model(inputs)[0], temperature, top_k)
        generated.append(index_to_token[next_index])
        window.append(next_index)
    return generated


def parse_token(token: str) -> tuple[int | None, float]:
    pitch_text, duration_text = token.split("|")
    if pitch_text == "REST":
        return None, float(duration_text)
    return int(pitch_text), float(duration_text)


def melody_statistics(tokens: list[str]) -> dict[str, object]:
    pitches: list[int] = []
    rests = 0
    total_beats = 0.0
    pitch_counts: Counter[str] = Counter()
    for token in tokens:
        pitch_value, duration = parse_token(token)
        total_beats += duration
        if pitch_value is None:
            rests += 1
        else:
            pitches.append(pitch_value)
            pitch_counts[str(pitch_value)] += 1

    return {
        "notes": len(pitches),
        "rests": rests,
        "total_beats": round(total_beats, 2),
        "lowest_pitch": min(pitches) if pitches else None,
        "highest_pitch": max(pitches) if pitches else None,
        "pitch_counts": dict(sorted(pitch_counts.items(), key=lambda item: int(item[0]))),
    }


def token_table(tokens: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, token in enumerate(tokens[:80], start=1):
        pitch_value, duration = parse_token(token)
        rows.append(
            {
                "step": index,
                "event": "rest" if pitch_value is None else "note",
                "pitch": "" if pitch_value is None else pitch_value,
                "duration": duration,
            }
        )
    return rows


def build_generation_report(tokens: list[str], stats: dict[str, object], instrument_name: str, bpm: int) -> str:
    return "\n".join(
        [
            "CodeAlpha Task 3 - Music Generation Report",
            f"Instrument: {instrument_name}",
            f"Tempo: {bpm} BPM",
            f"Generated events: {len(tokens)}",
            f"Notes: {stats['notes']}",
            f"Rests: {stats['rests']}",
            f"Total beats: {stats['total_beats']}",
            f"Pitch range: {stats['lowest_pitch']} to {stats['highest_pitch']}",
            "",
            "Generated token sequence:",
            " ".join(tokens),
        ]
    )


def write_midi(tokens: list[str], instrument_name: str = "Piano", bpm: int = 120) -> Path:
    ensure_dirs()
    melody = stream.Stream()
    melody.append(tempo.MetronomeMark(number=bpm))
    melody.append(INSTRUMENTS.get(instrument_name, instrument.Piano)())
    for token in tokens:
        pitch_value, duration = parse_token(token)
        if pitch_value is None:
            melody.append(note.Rest(quarterLength=duration))
        else:
            melody.append(note.Note(pitch_value, quarterLength=duration))
    melody.write("midi", fp=str(MIDI_PATH))
    return MIDI_PATH


def write_wav(tokens: list[str], tempo_bpm: int = 120) -> Path:
    ensure_dirs()
    sample_rate = 22050
    seconds_per_beat = 60.0 / tempo_bpm
    segments: list[np.ndarray] = []

    for token in tokens:
        pitch_value, duration = parse_token(token)
        seconds = max(0.14, duration * seconds_per_beat)
        total_samples = max(1, int(sample_rate * seconds))
        timeline = np.linspace(0, seconds, total_samples, endpoint=False)

        if pitch_value is None:
            segment = np.zeros(total_samples, dtype=np.float32)
        else:
            frequency = 440.0 * math.pow(2.0, (pitch_value - 69) / 12.0)
            base = np.sin(2 * np.pi * frequency * timeline)
            harmonic = 0.30 * np.sin(2 * np.pi * frequency * 2 * timeline)
            attack = np.minimum(np.linspace(0.0, 1.0, total_samples) * 5, 1.0)
            release = np.minimum(np.linspace(1.0, 0.0, total_samples) * 5, 1.0)
            segment = 0.32 * (base + harmonic) * attack * release
        segments.append(segment.astype(np.float32))

    audio = np.concatenate(segments) if segments else np.zeros(sample_rate, dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype(np.int16)

    with wave.open(str(WAV_PATH), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return WAV_PATH


def main() -> None:
    st.set_page_config(page_title="CodeAlpha Task 3 - Music Generation", layout="wide")
    apply_styles()
    ensure_dirs()

    st.markdown(
        """
        <div class="header">
            <h1>Music Generation with AI</h1>
            <p>Train an LSTM on symbolic music, generate a new melody, and export the result as MIDI and playable audio.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    train_col, output_col = st.columns([1.05, 0.95], gap="large")

    with train_col:
        st.subheader("Train Model")
        with st.form("training"):
            dataset_limit = st.slider("Training scores", 20, 100, 40, step=10)
            sequence_length = st.slider("Sequence length", 16, 48, 24, step=4)
            epochs = st.slider("Epochs", 1, 12, 3)
            submitted = st.form_submit_button("Train LSTM", use_container_width=True)

        if submitted:
            with st.spinner("Training model on symbolic music sequences..."):
                try:
                    stats = train_model(
                        TrainingConfig(
                            dataset_limit=dataset_limit,
                            sequence_length=sequence_length,
                            epochs=epochs,
                        )
                    )
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
                else:
                    st.session_state.training_stats = stats
                    st.success("Training completed.")

        if CHECKPOINT_PATH.exists():
            checkpoint = load_checkpoint()
            st.metric("Training samples", checkpoint["num_samples"])
            st.metric("Vocabulary size", len(checkpoint["index_to_token"]))
            st.line_chart(checkpoint["history"])
        else:
            st.info("No checkpoint yet. Train once to enable generation.")

    with output_col:
        st.subheader("Generate Music")
        with st.form("generation"):
            length = st.slider("Generated notes", 24, 128, 64, step=8)
            temperature = st.slider("Creativity", 0.30, 1.50, 0.95, step=0.05)
            top_k = st.slider("Top-k sampling", 3, 20, 8)
            bpm = st.slider("Tempo BPM", 72, 168, 120, step=4)
            instrument_name = st.selectbox("MIDI instrument", list(INSTRUMENTS), index=0)
            generate = st.form_submit_button("Generate melody", use_container_width=True)

        if generate:
            if not CHECKPOINT_PATH.exists():
                st.warning("Train the model first.")
            else:
                with st.spinner("Sampling melody and writing output files..."):
                    try:
                        tokens = generate_tokens(length, temperature, top_k)
                        stats = melody_statistics(tokens)
                        midi_path = write_midi(tokens, instrument_name, bpm)
                        wav_path = write_wav(tokens, bpm)
                    except Exception as exc:
                        st.error(f"Generation failed: {exc}")
                    else:
                        st.session_state.midi_path = str(midi_path)
                        st.session_state.wav_path = str(wav_path)
                        st.session_state.generated_tokens = tokens
                        st.session_state.generation_stats = stats
                        st.session_state.generation_report = build_generation_report(
                            tokens,
                            stats,
                            instrument_name,
                            bpm,
                        )
                        st.success("Melody generated.")

        stats = st.session_state.get("generation_stats")
        if stats:
            metric_cols = st.columns(4)
            metric_cols[0].metric("Notes", stats["notes"])
            metric_cols[1].metric("Rests", stats["rests"])
            metric_cols[2].metric("Beats", stats["total_beats"])
            metric_cols[3].metric("Range", f"{stats['lowest_pitch']} - {stats['highest_pitch']}")
            if stats["pitch_counts"]:
                st.write("Pitch activity")
                st.bar_chart({"count": stats["pitch_counts"]})

        wav_value = st.session_state.get("wav_path")
        midi_value = st.session_state.get("midi_path")
        wav_path = Path(wav_value) if wav_value else None
        midi_path = Path(midi_value) if midi_value else None
        if wav_path and wav_path.exists():
            st.audio(wav_path.read_bytes(), format="audio/wav")
            st.download_button(
                "Download WAV",
                data=wav_path.read_bytes(),
                file_name="generated_melody.wav",
                mime="audio/wav",
                use_container_width=True,
            )
        if midi_path and midi_path.exists():
            st.download_button(
                "Download MIDI",
                data=midi_path.read_bytes(),
                file_name="generated_melody.mid",
                mime="audio/midi",
                use_container_width=True,
            )
        if st.session_state.get("generation_report"):
            st.download_button(
                "Download generation report",
                data=st.session_state.generation_report,
                file_name="music_generation_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
            with st.expander("Generated token preview"):
                st.dataframe(token_table(st.session_state.generated_tokens), use_container_width=True)


if __name__ == "__main__":
    main()
