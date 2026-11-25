
"""
AI Audio Noise Cancellation - Inference Pipeline

Workflow:
    1. Record noisy audio.
    2. Load trained UNetANC model.
    3. Load and preprocess audio.
    4. Perform batched model inference.
    5. Save denoised audio.
    6. Generate waveform and spectrogram comparisons.
"""

from pathlib import Path
from typing import Optional, Tuple

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch

from model import UNetANC


# =========================================================
# CONFIGURATION
# =========================================================

class Config:
    """Centralized inference configuration."""

    SAMPLE_RATE = 16_000
    RECORD_DURATION = 15

    RECORD_FILE = Path("recorded_noisy.wav")
    OUTPUT_FILE = Path("denoised_output.wav")
    MODEL_PATH = Path("best_model.pth")
    PLOT_FILE = Path("audio_comparison.png")

    # Must match the training configuration.
    CHUNK_SIZE = 32_000
    INFERENCE_BATCH_SIZE = 8

    INPUT_CHANNELS = 1
    BASE_CHANNELS = 64

    DROPOUT = 0.2

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# =========================================================
# AUDIO RECORDING
# =========================================================

def record_audio(
    filename: Path = Config.RECORD_FILE,
    duration: int = Config.RECORD_DURATION,
    sample_rate: int = Config.SAMPLE_RATE,
) -> None:
    """
    Record mono audio from the default microphone.

    Args:
        filename: Destination WAV file.
        duration: Recording duration in seconds.
        sample_rate: Audio sampling frequency.
    """

    if duration <= 0 or sample_rate <= 0:
        raise ValueError("Duration and sample rate must be positive.")

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nRecording audio for {duration} seconds...")

    try:
        recording = sd.rec(
            frames=int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )

        sd.wait()

        audio = recording[:, 0]

        sf.write(
            str(filename),
            audio,
            sample_rate,
            subtype="PCM_16",
        )

        print(f"Recording saved: {filename}")

    except Exception as exc:
        raise RuntimeError(
            f"Audio recording failed: {exc}"
        ) from exc


# =========================================================
# MODEL LOADING
# =========================================================

def load_model(
    model_path: Path = Config.MODEL_PATH,
    device: Optional[torch.device] = None,
) -> Tuple[UNetANC, torch.device]:
    """
    Load the trained UNetANC model from a checkpoint.

    The checkpoint must contain model_state_dict,
    unless it is a raw state dictionary.
    """

    device = device or Config.DEVICE
    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    print(f"\nLoading model: {model_path}")

    model = UNetANC(
        in_channels=Config.INPUT_CHANNELS,
        base_channels=Config.BASE_CHANNELS,
        dropout=Config.DROPOUT,
    ).to(device)

    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True,
        )

        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict)
            and "model_state_dict" in checkpoint
            else checkpoint
        )

        model.load_state_dict(state_dict, strict=True)

    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model checkpoint: {exc}"
        ) from exc

    model.eval()

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print("Model loaded successfully.")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    print(f"Parameters: {model.count_parameters():,}")
    print(f"Model size: {model.get_model_size()[1]}")

    return model, device


# =========================================================
# AUDIO LOADING
# =========================================================

def load_audio(
    filename: Path,
    sample_rate: int = Config.SAMPLE_RATE,
) -> np.ndarray:
    """
    Load audio as mono float32 and resample if necessary.
    """

    filename = Path(filename)

    if not filename.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {filename}"
        )

    audio, _ = librosa.load(
        str(filename),
        sr=sample_rate,
        mono=True,
        dtype=np.float32,
    )

    if audio.size == 0:
        raise ValueError("Audio file contains no samples.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    print("\nAudio loaded successfully.")
    print(f"Duration: {len(audio) / sample_rate:.2f} seconds")
    print(f"Samples: {len(audio):,}")
    print(f"Sample rate: {sample_rate} Hz")

    return audio


# =========================================================
# AUDIO CHUNKING
# =========================================================

def create_audio_chunks(
    audio: np.ndarray,
    chunk_size: int,
) -> Tuple[np.ndarray, int]:
    """
    Split audio into fixed-size chunks.

    The last chunk is zero-padded when necessary.

    Returns:
        chunks: Array of shape (num_chunks, chunk_size).
        original_length: Original number of samples.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    original_length = len(audio)

    if original_length == 0:
        raise ValueError("Cannot process empty audio.")

    num_chunks = (
        original_length + chunk_size - 1
    ) // chunk_size

    padded_length = num_chunks * chunk_size

    padding = padded_length - original_length

    if padding:
        audio = np.pad(
            audio,
            (0, padding),
            mode="constant",
        )

    chunks = audio.reshape(
        num_chunks,
        chunk_size,
    )

    return chunks, original_length


# =========================================================
# AUDIO INFERENCE
# =========================================================

def process_audio(
    model: torch.nn.Module,
    audio: np.ndarray,
    device: torch.device,
    chunk_size: int = Config.CHUNK_SIZE,
    batch_size: int = Config.INFERENCE_BATCH_SIZE,
) -> np.ndarray:
    """
    Perform batched audio denoising inference.

    Input:
        audio: One-dimensional noisy audio signal.

    Returns:
        One-dimensional denoised audio signal.
    """

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if audio.ndim != 1:
        raise ValueError("Expected mono audio with shape (samples,).")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    chunks, original_length = create_audio_chunks(
        audio,
        chunk_size,
    )

    num_chunks = len(chunks)

    print(f"\nProcessing {num_chunks} chunks...")
    print(f"Chunk size: {chunk_size:,}")
    print(f"Inference batch size: {batch_size}")

    denoised_chunks = []

    model.eval()

    # Process chunks in smaller batches to control GPU memory.
    with torch.inference_mode():

        for start in range(0, num_chunks, batch_size):

            end = min(start + batch_size, num_chunks)

            batch = chunks[start:end]

            # NumPy -> PyTorch
            audio_tensor = torch.from_numpy(
                np.ascontiguousarray(batch)
            ).unsqueeze(1).to(device)

            # GPU mixed precision.
            if device.type == "cuda":

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    output = model(audio_tensor)

            else:
                output = model(audio_tensor)

            if output.ndim != 3:
                raise RuntimeError(
                    f"Unexpected model output shape: {output.shape}"
                )

            if output.shape[0] != len(batch):
                raise RuntimeError(
                    "Model output batch size does not match input."
                )

            if output.shape[-1] != chunk_size:
                raise RuntimeError(
                    "Model output length does not match chunk size."
                )

            # PyTorch -> NumPy
            batch_output = (
                output[:, 0, :]
                .float()
                .cpu()
                .numpy()
            )

            denoised_chunks.append(batch_output)

            print(
                f"\rProcessed {end}/{num_chunks} chunks",
                end="",
                flush=True,
            )

    print("\nInference completed.")

    # Reconstruct complete audio signal.
    denoised_audio = np.concatenate(
        denoised_chunks,
        axis=0,
    ).reshape(-1)

    # Remove final chunk padding.
    denoised_audio = denoised_audio[:original_length]

    return denoised_audio.astype(np.float32, copy=False)


# =========================================================
# AUDIO SAVING
# =========================================================

def save_audio(
    audio: np.ndarray,
    filename: Path,
    sample_rate: int = Config.SAMPLE_RATE,
) -> None:
    """Save denoised audio as a WAV file."""

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    if not np.isfinite(audio).all():
        raise ValueError("Cannot save audio containing invalid values.")

    sf.write(
        str(filename),
        audio,
        sample_rate,
        subtype="PCM_16",
    )

    print(f"\nDenoised audio saved: {filename}")


# =========================================================
# AUDIO VISUALIZATION
# =========================================================

def plot_audio_comparison(
    noisy_audio: np.ndarray,
    denoised_audio: np.ndarray,
    sample_rate: int = Config.SAMPLE_RATE,
    save_path: Path = Config.PLOT_FILE,
) -> None:
    """
    Generate waveform and spectrogram comparisons.

    Layout:
        1. Noisy waveform
        2. Denoised waveform
        3. Noisy spectrogram
        4. Denoised spectrogram
    """

    if len(noisy_audio) != len(denoised_audio):
        raise ValueError(
            "Noisy and denoised audio lengths must match."
        )

    print("\nGenerating audio comparison plots...")

    time_axis = (
        np.arange(len(noisy_audio)) / sample_rate
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 9),
    )

    try:
        # Waveform comparison
        axes[0, 0].plot(
            time_axis,
            noisy_audio,
            linewidth=0.7,
        )

        axes[0, 0].set_title("Noisy Audio Waveform")
        axes[0, 0].set_xlabel("Time (seconds)")
        axes[0, 0].set_ylabel("Amplitude")
        axes[0, 0].grid(alpha=0.3)

        axes[0, 1].plot(
            time_axis,
            denoised_audio,
            linewidth=0.7,
        )

        axes[0, 1].set_title("Denoised Audio Waveform")
        axes[0, 1].set_xlabel("Time (seconds)")
        axes[0, 1].set_ylabel("Amplitude")
        axes[0, 1].grid(alpha=0.3)

        # Calculate STFT.
        noisy_stft = librosa.stft(noisy_audio)
        denoised_stft = librosa.stft(denoised_audio)

        reference_amplitude = max(
            float(np.max(np.abs(noisy_stft))),
            np.finfo(np.float32).eps,
        )

        noisy_db = librosa.amplitude_to_db(
            np.abs(noisy_stft),
            ref=reference_amplitude,
        )

        denoised_db = librosa.amplitude_to_db(
            np.abs(denoised_stft),
            ref=reference_amplitude,
        )

        # Noisy spectrogram
        noisy_img = librosa.display.specshow(
            noisy_db,
            sr=sample_rate,
            x_axis="time",
            y_axis="hz",
            ax=axes[1, 0],
        )

        axes[1, 0].set_title("Noisy Audio Spectrogram")

        fig.colorbar(
            noisy_img,
            ax=axes[1, 0],
            format="%+2.0f dB",
        )

        # Denoised spectrogram
        denoised_img = librosa.display.specshow(
            denoised_db,
            sr=sample_rate,
            x_axis="time",
            y_axis="hz",
            ax=axes[1, 1],
        )

        axes[1, 1].set_title("Denoised Audio Spectrogram")

        fig.colorbar(
            denoised_img,
            ax=axes[1, 1],
            format="%+2.0f dB",
        )

        fig.suptitle(
            "AI Audio Noise Cancellation",
            fontsize=15,
        )

        plt.tight_layout()

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight",
        )

        print(f"Comparison plot saved: {save_path}")

    finally:
        plt.close(fig)


# =========================================================
# MAIN PIPELINE
# =========================================================

def main() -> None:
    """Execute the complete audio denoising pipeline."""

    print("\n" + "=" * 60)
    print("          AI AUDIO DENOISING PIPELINE")
    print("=" * 60)

    # 1. Load model
    model, device = load_model()

    # 2. Record audio
    record_audio()

    # 3. Load audio
    noisy_audio = load_audio(
        Config.RECORD_FILE,
        Config.SAMPLE_RATE,
    )

    # 4. Run denoising inference
    print("\nRunning audio denoising...")

    denoised_audio = process_audio(
        model=model,
        audio=noisy_audio,
        device=device,
        chunk_size=Config.CHUNK_SIZE,
        batch_size=Config.INFERENCE_BATCH_SIZE,
    )

    # 5. Save denoised audio
    save_audio(
        denoised_audio,
        Config.OUTPUT_FILE,
        Config.SAMPLE_RATE,
    )

    # 6. Generate visualizations
    plot_audio_comparison(
        noisy_audio=noisy_audio,
        denoised_audio=denoised_audio,
        sample_rate=Config.SAMPLE_RATE,
        save_path=Config.PLOT_FILE,
    )

    # 7. Pipeline summary
    print("\n" + "=" * 60)
    print("                 PIPELINE COMPLETE")
    print("=" * 60)

    print(f"Input audio : {Config.RECORD_FILE}")
    print(f"Output audio: {Config.OUTPUT_FILE}")
    print(f"Comparison  : {Config.PLOT_FILE}")
    print(f"Device      : {device}")
    print(f"Duration    : {len(noisy_audio) / Config.SAMPLE_RATE:.2f}s")

    print("=" * 60)


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")

    except Exception as exc:
        print(f"\nPipeline failed: {exc}")
        raise
