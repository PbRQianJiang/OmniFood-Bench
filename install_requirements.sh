#!/bin/bash
# Installation script for Food Dataset Evaluation System
# Installs all required packages to the 'food' conda environment

echo "======================================"
echo "Food Dataset Evaluation System Setup"
echo "======================================"
echo ""

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "Error: conda is not installed or not in PATH"
    exit 1
fi

# Activate conda environment
echo "Activating conda environment 'food'..."
source ~/miniconda3/etc/profile.d/conda.sh || source ~/anaconda3/etc/profile.d/conda.sh

# Check if environment exists
if ! conda env list | grep -q "^food "; then
    echo "Warning: 'food' environment not found. Creating it now..."
    conda create -n food python=3.9 -y
fi

conda activate food

# Verify Python version
echo ""
echo "Python version:"
python --version

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing requirements from requirements.txt..."
pip install -r requirements.txt

# Verify installations
echo ""
echo "======================================"
echo "Verifying installations..."
echo "======================================"

python -c "
import sys
print(f'Python version: {sys.version}')
print('')

packages = [
    'openai',
    'PIL',
    'torch',
    'transformers',
    'modelscope',
    'numpy',
]

print('Checking installed packages:')
for pkg in packages:
    try:
        if pkg == 'PIL':
            import PIL
            print(f'  ✓ Pillow (PIL): {PIL.__version__}')
        else:
            module = __import__(pkg)
            version = getattr(module, '__version__', 'unknown')
            print(f'  ✓ {pkg}: {version}')
    except ImportError:
        print(f'  ✗ {pkg}: NOT INSTALLED')
"

echo ""
echo "======================================"
echo "Installation Complete!"
echo "======================================"
echo ""
echo "To use the environment:"
echo "  conda activate food"
echo ""
echo "To run evaluations:"
echo "  bash bash/run_all.sh"
echo ""

