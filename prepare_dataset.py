import os
import zipfile
import requests
import shutil
import random
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from io import BytesIO

# ----------------------
# CONFIG
# ----------------------
TRASHNET_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
NOT_TRASH_URLS = [
    # Unsplash "clean scene" photos (can add more)
    "https://source.unsplash.com/800x600/?nature",
    "https://source.unsplash.com/800x600/?sky",
    "https://source.unsplash.com/800x600/?road",
    "https://source.unsplash.com/800x600/?kitchen",
    "https://source.unsplash.com/800x600/?grass",
    "https://source.unsplash.com/800x600/?street",
    "https://source.unsplash.com/800x600/?building",
]

DATA_DIR = Path("data")
TRAIN_RATIO = 0.8  # 80% train, 20% test
NOT_TRASH_COUNT = 500  # total "not trash" images to fetch

# ----------------------
# FUNCTIONS
# ----------------------
def download_file(url, dest):
    print(f"Downloading {url}...")
    r = requests.get(url, stream=True)
    with open(dest, "wb") as f:
        shutil.copyfileobj(r.raw, f)

def extract_zip(zip_path, extract_to):
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)

def collect_trashnet_images(src_folder, dst_trash_folder):
    classes = os.listdir(src_folder)
    for cls in classes:
        cls_path = os.path.join(src_folder, cls)
        if os.path.isdir(cls_path):
            for img_file in os.listdir(cls_path):
                src = os.path.join(cls_path, img_file)
                dst = os.path.join(dst_trash_folder, img_file)
                shutil.copy(src, dst)

def fetch_not_trash_images(dst_folder, count):
    for i in tqdm(range(count), desc="Downloading not trash images"):
        url = f"https://picsum.photos/800/600?random={i}"  # guaranteed random
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                img = Image.open(BytesIO(r.content)).convert("RGB")
                img.save(os.path.join(dst_folder, f"not_trash_{i}.jpg"))
        except Exception as e:
            print(f"⚠️ Failed to download image {i}: {e}") 

def split_train_test(src_folder, train_folder, test_folder):
    # List only files (skip directories)
    files = [f for f in os.listdir(src_folder) if os.path.isfile(os.path.join(src_folder, f))]

    random.shuffle(files)  # shuffle for randomness
    train_size = int(len(files) * 0.8)

    # Copy train files
    for file in files[:train_size]:
        src = os.path.join(src_folder, file)
        if os.path.isfile(src):  # double-check
            shutil.copy(src, os.path.join(train_folder, file))

    # Copy test files
    for file in files[train_size:]:
        src = os.path.join(src_folder, file)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(test_folder, file))

# ----------------------
# MAIN SCRIPT
# ----------------------
if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(exist_ok=True)

    # 1. Download TrashNet
    trashnet_zip = raw_dir / "trashnet.zip"
    if not trashnet_zip.exists():
        download_file(TRASHNET_URL, trashnet_zip)
    extract_zip(trashnet_zip, raw_dir)

    # 2. Prepare folder structure
    for split in ["train", "test"]:
        (DATA_DIR / split / "trash").mkdir(parents=True, exist_ok=True)
        (DATA_DIR / split / "not_trash").mkdir(parents=True, exist_ok=True)

    temp_trash = raw_dir / "dataset-resized"
    temp_not_trash = raw_dir / "not_trash"
    temp_not_trash.mkdir(exist_ok=True)

    # 3. Copy all trashnet images into "trash"
    collect_trashnet_images(temp_trash, temp_trash)

    # 4. Fetch "not trash" images
    fetch_not_trash_images(temp_not_trash, NOT_TRASH_COUNT)

    # 5. Split into train/test
    split_train_test(temp_trash, DATA_DIR / "train" / "trash", DATA_DIR / "test" / "trash")
    split_train_test(temp_not_trash, DATA_DIR / "train" / "not_trash", DATA_DIR / "test" / "not_trash")

    print("✅ Dataset prepared at:", DATA_DIR.resolve())
