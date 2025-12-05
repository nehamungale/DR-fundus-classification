import cv2
import numpy as np
import os
import torch
from torch.utils.data import Dataset

img_size = 224  # target size for all images

def resize_image(image, size=(224, 224)):
    """Resize image to target size."""
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

def normalize_image(image):
    """Normalize image to 0-255 uint8."""
    image = np.clip(image, 0, 255)
    return image.astype(np.uint8)

def quality_score(image):
    """Compute blur and brightness."""
    if image is None:
        raise ValueError("quality_score received None")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return {"blur": blur, "brightness": brightness}


def preprocess_sample(image_path):
    """
    Robust preprocessing for APTOS images:
    - Read with OpenCV
    - Convert BGR -> RGB
    - Resize to img_size
    - Compute blur/brightness
    Returns: image (H,W,C uint8) and quality dict
    """
    # Read image in color
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        print(f"Cannot read {image_path}")
        return None, None

    # Convert BGR -> RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize to img_size x img_size
    image_resized = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)

    # Normalize (0-255 uint8)
    image_resized = np.clip(image_resized, 0, 255).astype(np.uint8)

    # Compute quality
    gray = cv2.cvtColor(image_resized, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    quality = {"blur": blur, "brightness": brightness}

    return image_resized, quality

def apply_clahe(image):
    """Apply CLAHE to an RGB image and return RGB image."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab_merge = cv2.merge((cl, a, b))
    return cv2.cvtColor(lab_merge, cv2.COLOR_LAB2RGB)

def laplacian_edge(image):
    """Compute Laplacian edge map for an RGB image and return single channel."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_norm = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX)
    return lap_norm.astype(np.uint8)

def stack_channels(original, clahe_img, lap_img):
    """
    Stack original RGB + CLAHE + Laplacian into a multi-channel array
    Returns shape (H, W, 5)
    """
    lap_img = lap_img[:, :, np.newaxis]  # add channel dim
    clahe_gray = cv2.cvtColor(clahe_img, cv2.COLOR_RGB2GRAY)[:, :, np.newaxis]
    stacked = np.concatenate([original, clahe_gray, lap_img], axis=2)
    return stacked  # H x W x 5
class MultiChannelDataset(Dataset):
    """
    Dataset for multi-channel fundus images stored as .npy
    """
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["id_code"]
        label = torch.tensor(row["label"], dtype=torch.long)

        # Load multi-channel array: shape (H,W,5)
        img_path = os.path.join(self.img_dir, f"{img_id}.npy")
        img = np.load(img_path).astype(np.float32) / 255.0

        # Convert to CHW tensor
        img = torch.tensor(img).permute(2, 0, 1)  # 5×H×W

        if self.transform:
            img = self.transform(img)

        return img, label
    

    import cv2
import numpy as np
import os
import torch
from torch.utils.data import Dataset
from PIL import Image

img_size = 224  # target size for all images

# --- Robust Preprocessing Implementation (Internal) ---

def dynamic_circular_crop(img):
    """Dynamically detects the circular fundus region and applies a mask."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img.shape[:2]
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius * 0.95)
    else:
        center = (w // 2, h // 2)
        radius = min(w, h) // 2

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, (255), -1) 
    
    masked_img = cv2.bitwise_and(img, img, mask=mask)
    return masked_img


def illumination_correction(img):
    """Applies Ben Graham's illumination correction technique (BGR input/output)."""
    float_img = img.astype(np.float32)
    
    # Calculate the mean intensity of the visible (masked) region for normalization
    mean_val, _, _, _ = cv2.mean(img, mask=(img[:,:,0] != 0).astype(np.uint8))
    
    # Apply a large Gaussian blur (sigma=30) to capture global illumination
    blur = cv2.GaussianBlur(float_img, (0, 0), sigmaX=30, sigmaY=30)
    
    # Corrected = Original - Blurred (Illumination) + Global Mean
    corrected_img = float_img - blur + mean_val 
    corrected_img = np.clip(corrected_img, 0, 255)
    
    return corrected_img.astype(np.uint8)


# --- Backward Compatible Function (Original Name) ---

def preprocess_sample(image_path, size=224):
    """
    Robust preprocessing for fundus images, maintaining compatibility with 
    notebooks/data_preprocessing.ipynb.
    
    Returns: RGB image (H,W,C uint8) and quality dict.
    """
    try:
        pil_img = Image.open(image_path).convert('RGB')
        image = np.array(pil_img)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Convert to BGR for OpenCV
    except Exception:
        return None, None

    # 1. Dynamic Cropping and Masking
    masked_img = dynamic_circular_crop(image)
    
    # 2. Illumination Correction/Normalization
    corrected_img = illumination_correction(masked_img)

    # 3. Final Resize and Quality Check
    image_resized = cv2.resize(corrected_img, (size, size), interpolation=cv2.INTER_AREA)

    # Compute quality metrics on the normalized, resized image (in BGR format)
    gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    quality = {"blur": blur, "brightness": brightness}
    
    # Return in RGB format (required by PIL.Image.fromarray and plt.imshow in the notebook)
    return cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB), quality


def apply_clahe(image):
    """Apply CLAHE to an RGB image and return RGB image."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab_merge = cv2.merge((cl, a, b))
    return cv2.cvtColor(lab_merge, cv2.COLOR_LAB2RGB)

def laplacian_edge(image):
    """Compute Laplacian edge map for an RGB image and return single channel."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_norm = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX)
    return lap_norm.astype(np.uint8)

def stack_channels(original, clahe_img, lap_img):
    """
    Stack original RGB + CLAHE + Laplacian into a multi-channel array
    Returns shape (H, W, 5)
    """
    lap_img = lap_img[:, :, np.newaxis]
    clahe_gray = cv2.cvtColor(clahe_img, cv2.COLOR_RGB2GRAY)[:, :, np.newaxis]
    stacked = np.concatenate([original, clahe_gray, lap_img], axis=2)
    return stacked  # H x W x 5
    
class MultiChannelDataset(Dataset):
    """Dataset for multi-channel fundus images stored as .npy"""
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["id_code"]
        label = torch.tensor(row["label"], dtype=torch.long)

        # Load multi-channel array: shape (H,W,5)
        img_path = os.path.join(self.img_dir, f"{img_id}.npy")
        img = np.load(img_path).astype(np.float32) / 255.0

        # Convert to CHW tensor
        img = torch.tensor(img).permute(2, 0, 1)  # 5×H×W

        if self.transform:
            img = self.transform(img)

        return img, label