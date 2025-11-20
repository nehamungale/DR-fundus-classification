## Download via Kaggle API

# Install kaggle CLI if not installed
pip install kaggle

# Authenticate (upload kaggle.json to ~/.kaggle/kaggle.json)
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download competition data
kaggle competitions download -c aptos2019-blindness-detection -p data/raw/

# Unzip
unzip data/raw/aptos2019-blindness-detection.zip -d data/raw/