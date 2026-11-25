
"""
Audio Dataset for 1D U-Net Noise Cancellation.

Loads paired noisy and clean WAV files, applies consistent
preprocessing, and returns PyTorch tensors.

Input:
    Noisy audio: (1, target_length)

Target:
    Clean audio: (1, target_length)
"""

from pathlib import Path
from typing import List, Tuple, Dict, Union

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset


class AudioDataset(Dataset):
    """
    PyTorch Dataset for paired audio denoising.

    Expected directory structure:

        dataset/
        ├── clean/
        │   ├── audio_001.wav
        │   └── audio_002.wav
        │
        └── noisy/
            ├── audio_001.wav
            └── audio_002.wav
    """

    def __init__(
        self,
        clean_folder: Union[str, Path],
        noisy_folder: Union[str, Path],
        sample_rate: int = 16_000,
        target_length: int = 32_000,
        random_crop: bool = True,
    ) -> None:
        super().__init__()

        self.clean_folder = Path(clean_folder)
        self.noisy_folder = Path(noisy_folder)

        self.sample_rate = sample_rate
        self.target_length = target_length
        self.random_crop = random_crop

        self._validate_config()
        self.file_pairs = self._build_file_pairs()

    # =====================================================
    # VALIDATION
    # =====================================================

    def _validate_config(self) -> None:
        """Validate dataset configuration and directories."""

        if not self.clean_folder.is_dir():
            raise FileNotFoundError(
                f"Clean audio directory not found: {self.clean_folder}"
            )

        if not self.noisy_folder.is_dir():
            raise FileNotFoundError(
                f"Noisy audio directory not found: {self.noisy_folder}"
            )

        if self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        if self.target_length <= 0:
            raise ValueError("Target length must be positive.")

    # =====================================================
    # FILE DISCOVERY
    # =====================================================

    def _build_file_pairs(self) -> List[Dict[str, Path]]:
        """
        Discover matching clean and noisy audio files.

        Matching is performed using filenames.
        """

        noisy_files = sorted(
            self.noisy_folder.glob("*.wav")
        )

        file_pairs = []

        for noisy_file in noisy_files:

            clean_file = self.clean_folder / noisy_file.name

            if clean_file.is_file():

                file_pairs.append({
                    "noisy": noisy_file,
                    "clean": clean_file,
                })

        if not file_pairs:
            raise ValueError(
                "No matching clean/noisy WAV file pairs found."
            )

        print(f"Dataset initialized: {len(file_pairs)} audio pairs")

        return file_pairs

    # =====================================================
    # AUDIO LOADING
    # =====================================================

    def _load_audio(self, filepath: Path) -> np.ndarray:
        """
        Load audio as mono float32 at the configured sample rate.
        """

        try:
            audio, _ = librosa.load(
                str(filepath),
                sr=self.sample_rate,
                mono=True,
                dtype=np.float32,
            )

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load audio: {filepath}"
            ) from exc

        if audio.size == 0:
            raise ValueError(
                f"Audio file is empty: {filepath}"
            )

        if not np.isfinite(audio).all():
            raise ValueError(
                f"Audio contains invalid values: {filepath}"
            )

        return audio

    # =====================================================
    # AUDIO PREPROCESSING
    # =====================================================

    def _process_audio(
        self,
        audio: np.ndarray,
        start: int = 0,
    ) -> np.ndarray:
        """
        Pad or crop audio to the configured target length.

        Args:
            audio: Input audio waveform.
            start: Starting sample for cropping.

        Returns:
            Processed audio with fixed length.
        """

        audio_length = len(audio)

        if audio_length < self.target_length:

            padding = self.target_length - audio_length

            return np.pad(
                audio,
                (0, padding),
                mode="constant",
            )

        if audio_length > self.target_length:

            max_start = audio_length - self.target_length

            if self.random_crop:
                start = np.random.randint(
                    0,
                    max_start + 1,
                )
            else:
                start = min(max(start, 0), max_start)

            return audio[
                start:start + self.target_length
            ]

        return audio

    # =====================================================
    # TENSOR CONVERSION
    # =====================================================

    @staticmethod
    def _to_tensor(audio: np.ndarray) -> torch.Tensor:
        """
        Convert waveform to PyTorch tensor.

        Output shape: (1, samples)
        """

        return torch.from_numpy(
            np.ascontiguousarray(audio, dtype=np.float32)
        ).unsqueeze(0)

    # =====================================================
    # DATASET INTERFACE
    # =====================================================

    def __len__(self) -> int:
        return len(self.file_pairs)

    def __getitem__(
        self,
        index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve a paired noisy and clean audio sample.

        Returns:
            noisy_tensor: (1, target_length)
            clean_tensor: (1, target_length)
        """

        if index < 0 or index >= len(self):
            raise IndexError(
                f"Index {index} out of range. "
                f"Dataset size: {len(self)}"
            )

        pair = self.file_pairs[index]

        try:
            # Load paired audio.
            noisy_audio = self._load_audio(
                pair["noisy"]
            )

            clean_audio = self._load_audio(
                pair["clean"]
            )

            # Apply the same crop offset to both signals.
            # This preserves temporal alignment.
            if self.random_crop:

                max_start = max(
                    0,
                    min(
                        len(noisy_audio),
                        len(clean_audio),
                    ) - self.target_length,
                )

                crop_start = np.random.randint(
                    0,
                    max_start + 1,
                ) if max_start > 0 else 0

            else:
                crop_start = 0

            noisy_audio = self._process_audio(
                noisy_audio,
                start=crop_start,
            )

            clean_audio = self._process_audio(
                clean_audio,
                start=crop_start,
            )

            # Convert to tensors.
            noisy_tensor = self._to_tensor(noisy_audio)
            clean_tensor = self._to_tensor(clean_audio)

            return noisy_tensor, clean_tensor

        except Exception as exc:
            raise RuntimeError(
                f"Failed to process audio pair at index {index}: "
                f"{pair['noisy'].name}"
            ) from exc
