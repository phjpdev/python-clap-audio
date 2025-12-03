import sys
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import warnings

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout,
    QLabel, QTextEdit
)
from PyQt6.QtCore import Qt

import torch
import soundfile as sf
from laion_clap.hook import CLAP_Module as CLAPModule


class DragDropWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)

        # Optional: silence the meshgrid warning noise from torch
        warnings.filterwarnings(
            "ignore",
            message="torch.meshgrid: in an upcoming release, it will be required to pass the indexing argument",
            category=UserWarning,
        )

        self.label = QLabel("Drag & Drop a folder of audio files here")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.log = QTextEdit()
        self.log.setReadOnly(True)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.log)
        self.setLayout(layout)

        self.model = None
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.log.append(f"Using device: {self.device}")

        self.load_clap_model()

    def load_clap_model(self):
        try:
            self.log.append("Loading CLAP model (first run may download ~2GB)...")

            orig_torch_load = torch.load

            def patched_load(f, *args, **kwargs):
                kwargs["weights_only"] = False
                return orig_torch_load(f, *args, **kwargs)

            torch.load = patched_load

            # Create CLAP model and load its default checkpoint
            self.model = CLAPModule(enable_fusion=False).to(self.device)
            self.model.load_ckpt()
            self.model.eval()

            # restore torch.load if you want, but not strictly necessary:
            torch.load = orig_torch_load

            self.log.append("✅ CLAP loaded on device: " + self.device)

        except Exception as e:
            self.log.append("❌ Error loading CLAP model:")
            self.log.append(str(e))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        paths = [url.toLocalFile() for url in urls]

        for path in paths:
            if os.path.isdir(path):
                self.log.append(f"\n --Dropped folder: {path}")
                self.handle_folder(path)
            else:
                self.log.append(f"Not a folder: {path}")

    def handle_folder(self, folder):
        wavs = []
        for root, dirs, files in os.walk(folder):
            for f in files:
                if f.lower().endswith((".wav", ".aiff", ".flac")):
                    wavs.append(os.path.join(root, f))

        self.log.append(f"Found {len(wavs)} audio files.")

        if wavs:
            self.test_inference(wavs[0])
        else:
            self.log.append("No supported audio files found.")

    def test_inference(self, audio_path):
        if self.model is None:
            self.log.append("❌ CLAP model not loaded. Aborting inference.")
            return

        self.log.append(f"\nRunning CLAP inference on:\n{audio_path}")

        try:
            audio, sr = sf.read(audio_path)

            # Convert to torch
            audio = torch.tensor(audio, dtype=torch.float32)

            # Case 1 — mono (samples,)
            if audio.ndim == 1:
                pass  # shape = (samples,) OK

            # Case 2 — stereo (samples, channels)
            elif audio.ndim == 2:
                # transpose to (channels, samples)
                audio = audio.transpose(0, 1)

                # convert to mono
                audio = audio.mean(dim=0)

            # Now shape MUST be (samples,)
            if audio.ndim != 1:
                raise ValueError(f"Unexpected waveform shape after processing: {audio.shape}")

            # Final shape for CLAP: (batch=1, samples)
            audio = audio.unsqueeze(0).to(self.device)  # shape = (1, samples)

            with torch.no_grad():
                emb = self.model.get_audio_embedding_from_data(audio, use_tensor=True)

            self.log.append(f"✅ Embedding shape: {emb.shape}")
            self.log.append("Inference finished.\n")

        except Exception as e:
            self.log.append("❌ Error during inference:")
            self.log.append(str(e))
            
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DragDropWidget()
    window.setWindowTitle("CLAP macOS ARM Test App")
    window.resize(700, 500)
    window.show()
    sys.exit(app.exec())
