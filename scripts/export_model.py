
import json
from pathlib import Path

import torch

from weird_ai.config import SAMPLE_LYRICS_FILE
from weird_ai.model import WeirdAIModel
from weird_ai.tokenizer import SimpleCharacterTokenizer

# Run this script from the repository root.
# Change these values to match the checkpoint location and destination folder you want gradio to run.
checkpoint_path = Path("models/lesson-05-pretrained/checkpoint.pt")
output_dir = Path("models/weird-ai-final")
output_dir.mkdir(parents=True, exist_ok=True)

# These MUST match the model architecture used in Lesson 5.
# Use the exact parameter names accepted by your WeirdAIModel.
model_config = {
    "vocab_size": None,  # Set below
    "emb_dim": 128,
    "context_length": 64,
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0.0,
    "qkv_bias": False,
}

# Recreate the original Lesson 5 character tokenizer.
corpus = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
tokenizer = SimpleCharacterTokenizer(corpus)
model_config["vocab_size"] = len(tokenizer.chars)

# Load the saved Lesson 5 training checkpoint.
# Only load checkpoints from trusted sources.
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)

# Extract the trained weights.
state_dict = checkpoint.get("model_state_dict", checkpoint)

# Verify that the saved weights fit the reconstructed model.
model = WeirdAIModel(**model_config)
model.load_state_dict(state_dict, strict=True)

# 1. Export model weights.
torch.save(state_dict, output_dir / "model_state.pt")

# 2. Export model configuration.
(output_dir / "model_config.json").write_text(
    json.dumps(model_config, indent=4),
    encoding="utf-8",
)

# 3. Export character tokenizer.
(output_dir / "character_tokenizer.json").write_text(
    json.dumps({"chars": tokenizer.chars}, indent=4),
    encoding="utf-8",
)

# 4. Export available training metadata.
metadata = {
    "model_name": "Weird AI",
    "training_stage": "Lesson 5 Pretraining",
    "epoch": checkpoint.get("epoch"),
    "train_losses": checkpoint.get("train_losses", []),
    "val_losses": checkpoint.get("val_losses", []),
    "track_tokens_seen": checkpoint.get("track_tokens_seen", []),
}

(output_dir / "training_metadata.json").write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8",
)

print("Deployment package created:")
for path in sorted(output_dir.iterdir()):
    print(" ", path)
