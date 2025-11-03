# Fake News Detection - GPU Setup and Quickstart (Windows)

This project trains a BiLSTM classifier to detect fake news. The steps below set up a GPU-enabled Python environment on Windows with an NVIDIA RTX 3060 and run a quick smoke test.

## Prerequisites
- Windows 10/11
- NVIDIA RTX 3060 with a recent Game Ready/Studio driver installed
- Internet access for Python package downloads
- PowerShell (default in VS Code terminal)

> Note: You do NOT need to install the CUDA Toolkit manually. The PyTorch wheels include the required CUDA runtime.

## 1) One-shot setup (recommended)
Run this in the VS Code terminal (PowerShell):

```powershell
# Allow local script execution for this session only
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

What the script does:
- Creates a virtual environment at `.venv` and activates it
- Installs a GPU build of PyTorch (tries CUDA 12.4 then 12.1; falls back to CPU if needed)
- Installs the rest of the requirements
- Generates `data/train.csv` and `data/validation.csv` from the raw datasets if missing
- Verifies CUDA availability and prints the detected GPU

To activate the environment later:
```powershell
. .\.venv\Scripts\Activate.ps1
```

## 2) Quick smoke test training
Use a small config for a quick check:

```powershell
# Ensure venv is active
. .\.venv\Scripts\Activate.ps1

# Run a fast 1-epoch training on the BiLSTM model
python train.py --model bilstm --config configs/bilstm_fast.yaml --device cuda
```

Outputs:
- Best checkpoint in `models/bilstm_best.pt` (or reuses if better already exists)

## 3) Full training
When ready to run a longer training:

```powershell
. .\.venv\Scripts\Activate.ps1
python train.py --model bilstm --config configs/bilstm.yaml --device cuda
```

## Troubleshooting
- If PowerShell blocks the script: run the command with `-ExecutionPolicy Bypass` as shown above.
- If `torch.cuda.is_available()` is False:
  - Update to the latest NVIDIA driver and retry
  - The script installs CUDA 12.4 or 12.1 wheels; older GPUs may require a CPU wheel as a fallback
- If dataset paths are missing: the setup script will create `data/train.csv` and `data/validation.csv` using `utils/split_data.py`.
- For a clean re-setup: delete the `.venv` folder and re-run the setup script.

## Repository layout
- `train.py` — training entry point
- `configs/` — model configs (use `bilstm_fast.yaml` for quick check)
- `model_definitions/` — model architectures (`BiLSTM`)
- `utils/` — data loading, vocab, augmentation, splitting
- `data/` — raw CSVs and generated `train.csv` + `validation.csv`
- `models/` — saved checkpoints
- `scripts/` — setup automation
