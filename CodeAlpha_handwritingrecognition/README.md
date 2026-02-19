# Handwritten Character Recognition using PyTorch

A beginner-friendly project to train and evaluate a handwritten character recognition model using PyTorch. The project includes a Jupyter notebook for exploration and a simple CLI script to train models on datasets such as MNIST.

## Installation âœ…

1. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
```

2. Install required packages (CPU-only by default):

```bash
pip install -r requirements.txt
```

### GPU Support (Optional) âšï¸

- By default, `requirements.txt` installs a CPUâ€‘only version of PyTorch so the project works on any system.
- If you have an NVIDIA GPU and want GPU acceleration, install a CUDAâ€‘enabled PyTorch build from the official PyTorch site: https://pytorch.org/get-started/locally/
- Short example pip command for CUDA 11.8:

```bash
pip install torch==2.2.0+cu118 torchvision==0.17.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

*(Use the dropdowns on the PyTorch page to pick your OS, package manager, Python version, and CUDA version; the site will show a ready-to-run command.)*

## Run the Jupyter Notebook ðŸ“

To open the interactive notebook for exploration and visualizations:

```bash
jupyter notebook handwritten_recognition.ipynb
```

## Run the CLI training script â–ï¸

To run training from the command line (example uses MNIST):

```bash
python train.py --dataset MNIST
```

### Running training with a config file ðŸ¾

You can store common training settings in a YAML or JSON config file and pass it to the script with `--config`.
This makes experiments reproducible and easy to share.

Example `config.yaml` (included):

```yaml
# config.yaml
epochs: 5
batch_size: 32
learning_rate: 1e-3
checkpoint_dir: checkpoints
resume: false
```

Run training using the config file:

```bash
python train.py --config config.yaml
```

You can still override any config value from the CLI; for example, to override epochs:

```bash
python train.py --config config.yaml --epochs 10
```

## Experiment Presets ðŸš€

The `configs/` folder contains example presets you can use directly or adapt for experiments:

- `configs/config_mnist.yaml` â€” A small, fast MNIST preset (good for quick tests).
- `configs/config_emnist.yaml` â€” A larger EMNIST preset for longer runs.

Example (run MNIST preset):

```bash
python train.py --config configs/config_mnist.yaml
```

CLI arguments always override config values; for example, to change epochs on the fly:

```bash
python train.py --config configs/config_mnist.yaml --epochs 10
```

## Inference ðŸª

Use `predict.py` to run the trained model on a single image. Images should contain a
handwritten character and will be converted to grayscale and resized to 28x28.

Example:

```bash
python predict.py --image test.png --dataset MNIST --checkpoint checkpoints/
```

You can also load defaults from a config file (YAML/JSON) and still override with CLI args:

```bash
python predict.py --image ex.png --config configs/config_mnist.yaml
# or override e.g. device
python predict.py --image ex.png --config configs/config_mnist.yaml --device cpu
```

For EMNIST, the script maps predicted indices 0-25 to letters A-Z for a simple demo.
You can test with your own images (e.g., photos of handwritten digits) by pointing to the
image filename.

### Running the predict test

A small pytest validates the predict script using a synthetic image and a tiny model
checkpoint. Run:

```bash
python -m pytest tests/test_predict.py -q
```

This creates a temporary image and checkpoint and checks that the script prints a valid class.

**Tips:**
- Use `--dataset` to choose different datasets supported by the project (e.g., `MNIST`, `EMNIST`).
- If you have a GPU, set `--device cuda` (or ensure CUDA is available) to speed up training.
- If you run into package errors, try upgrading `pip` (`python -m pip install --upgrade pip`) and reinstalling.

---

If you'd like, I can also add a short CONTRIBUTING or USAGE section, or create a starter `train.py` and `handwritten_recognition.ipynb` for Stage 1.
