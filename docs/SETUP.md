# Developer Setup Guide

Detailed setup instructions for RadiographRAG development.

## Environment Setup

### Option 1: Standard Setup
```bash
# Clone the repository
git clone https://github.com/abhishek-mlops/Radiographrag.git
cd Radiographrag

# Create virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For GPU support (check CUDA compatibility first)
pip install -r requirements-gpu.txt
```

### Option 2: Conda Environment
```bash
# Create conda environment
conda create -n radiographrag python=3.10
conda activate radiographrag

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-gpu.txt  # optional, for GPU
```

## GPU Verification

Check if your GPU is accessible:
```bash
nvidia-smi
python3 -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

If CUDA is available, set the library path:
```bash
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
```

## Environment Variables

Create a `.env` file for development:
```bash
# Base URLs
export OPENAI_API_KEY=your_key
export LLM_BASE_URL=http://localhost:8000/v1

# Data directories
export MULTICARE_DIR=/path/to/multicare
export OUTPUT_DIR=./data/interim
```

## IDE Setup

### VS Code Recommendations
1. Install Python extension
2. Install Pylance for type hints
3. Set Python interpreter to your virtual environment
4. Add workspace settings:

```json
{
    "python.defaultInterpreterPath": "./.venv/bin/python",
    "python.analysis.extraPaths": ["."],
    "editor.formatOnSave": true,
    "python.linting.enabled": true
}
```

## Testing

Run tests:
```bash
pytest tests/ -v
```

Run specific test:
```bash
pytest tests/test_radiology_retrieval.py -v
```

## Code Style

This project follows PEP 8 with:
- Black for formatting
- Flake8 for linting
- Type hints encouraged

Format code:
```bash
black .
flake8 .
```

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure you're in the project root directory
2. **CUDA errors**: Check library paths (`libnccl.so`, `libtorch.so`)
3. **Out of memory**: Reduce batch sizes with `--batch-size` flag
4. **Missing parquet files**: Run the appropriate pipeline script

### Getting Help

- Check `docs/PROJECT_PROGRESS.md` for current status
- Review `README.md` for pipeline overview
- Open an issue on GitHub with error logs