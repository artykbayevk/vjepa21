# V-JEPA 2.1

Standalone Python package for [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) — a self-supervised video encoder from FAIR (Meta). Built on [HuggingFace Transformers](https://github.com/huggingface/transformers).

V-JEPA 2.1 improves on V-JEPA 2 with dense predictive loss, deep self-supervision, multi-modal tokenizers (separate image/video), and distillation support.

## Available Checkpoints

| Variant | Params | Resolution | Download |
|---------|--------|------------|----------|
| ViT-B/16 | 80M | 384 | [vjepa2_1_vitb_dist_vitG_384.pt](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt) |
| ViT-L/16 | 300M | 384 | [vjepa2_1_vitl_dist_vitG_384.pt](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt) |
| ViT-g/16 | 1B | 384 | [vjepa2_1_vitg_384.pt](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt) |
| ViT-G/16 | 2B | 384 | [vjepa2_1_vitG_384.pt](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt) |

## Installation

```bash
pip install git+https://github.com/artykbayevk/vjepa21.git

# With video file loading support
pip install "vjepa21[video] @ git+https://github.com/artykbayevk/vjepa21.git"
```

**From source:**

```bash
git clone https://github.com/artykbayevk/vjepa21.git
cd vjepa21
pip install -e ".[video]"
```

**Requirements:** Python >= 3.10, PyTorch >= 2.0, Transformers >= 4.40

## Quick Start

### 1. Convert Meta checkpoint to HuggingFace format

Download a checkpoint, then convert:

```bash
wget https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt

vjepa21-convert --checkpoint vjepa2_1_vitl_dist_vitG_384.pt --variant vitl --output ./vjepa21-vitl/
```

Available variants: `vitb`, `vitl`, `vitg`, `vitG`

### 2. Feature extraction

```python
from vjepa21 import VJEPA21

model = VJEPA21.load("./vjepa21-vitl/", device="cuda")

# From video file
features = model.encode("video.mp4")                    # (1, num_tokens, 1024)
features = model.encode("video.mp4", pool=True)          # (1, 1024)

# From tensor (F, C, H, W)
import torch
video = torch.randn(64, 3, 384, 384)
features = model.encode(video)

# From numpy array (F, H, W, C) uint8
import numpy as np
video = np.random.randint(0, 255, (64, 384, 384, 3), dtype=np.uint8)
features = model.encode(video)
```

### 3. Video classification

```python
from vjepa21 import VJEPA21

# Load with classification head
model = VJEPA21.load(
    "./vjepa21-vitl/",
    device="cuda",
    task="classification",
    num_labels=2,
    labels=["nonfight", "fight"],
)

# Train on your data
history = model.train_classifier(
    train_data={
        "fight": "/path/to/fight/videos/",
        "nonfight": "/path/to/nonfight/videos/",
    },
    epochs=10,
    batch_size=8,
    num_frames=64,
    output_dir="./checkpoints/",
)

# Predict
result = model.predict("video.mp4")
# {"fight": 0.92, "nonfight": 0.08}
```

### 4. Save and reload trained models

```python
# Save
model.save("./my_trained_model/")

# Reload
model = VJEPA21.from_trained("./my_trained_model/", device="cuda")
result = model.predict("video.mp4")
```

## Low-level API

You can also use the HuggingFace-style classes directly:

```python
from vjepa21 import VJEPA21Config, VJEPA21Model, VJEPA21ForVideoClassification
import torch

# Load model
model = VJEPA21Model.from_pretrained("./vjepa21-vitl/")
model.eval().cuda()

# Forward pass (input: batch, frames, channels, height, width)
video = torch.randn(1, 64, 3, 384, 384, device="cuda", dtype=torch.bfloat16)

with torch.no_grad():
    output = model(video, skip_predictor=True)
    features = output.last_hidden_state  # (1, 18432, 1024)
```

## Architecture

V-JEPA 2.1 is a Vision Transformer encoder with:

- **3D patch embedding** (tubelet_size=2 for video, tubelet_size=1 for images)
- **3D RoPE** (rotary position embeddings split across depth/height/width)
- **Modality embeddings** (separate learned embeddings for image vs video input)
- **Deep self-supervision** via `norms_block` (intermediate LayerNorms at hierarchical layer positions)
- **Predictor** with hierarchical layer inputs and context projection

The attentive pooler (for classification) uses self-attention layers followed by cross-attention to aggregate token features into a single vector.

## Citation

```bibtex
@article{assran2025vjepa21,
    title={V-JEPA 2.1: Video Joint Embedding Predictive Architecture},
    author={Assran, Mahmoud and others},
    journal={arXiv preprint arXiv:2603.14482},
    year={2025}
}
```

## License

Apache-2.0
