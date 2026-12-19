import os
import re
import tarfile
import tempfile
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision.datasets.utils import download_file_from_google_drive
from torchvision import transforms

root = './dataset/cub'
base_folder = 'CUB_200_2011/images'
file_id = '1hbzc_P1FuxMkcabkgn9ZKinBwW683j45'
filename = 'CUB_200_2011.tgz'
tgz_md5 = '97eceeb196236b17998738112f37df78'

def name_to_class_names_cub_2011() -> tuple:
    class_names = []
    with open(os.path.join(root, 'CUB_200_2011', 'classes.txt'), "r") as file:
        for line in file:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                class_name = " ".join(parts[1].split(".", 1)[1].split("_"))
                class_names.append(class_name)
    return class_names

def normalize_label_name(label):
    # VLM outputs frequently differ only in separators (for example,
    # ``Yellow-billed_Cuckoo`` versus ``Yellow billed Cuckoo``).
    normalized = re.sub(r"[^a-z0-9]+", " ", str(label).strip().lower())
    return " ".join(normalized.split())

def map_predicted_labels(predicted_labels, label_to_idx):
    normalized_to_idx = {
        normalize_label_name(label): idx
        for label, idx in label_to_idx.items()
    }
    mapped = []
    for label in predicted_labels:
        raw_label = str(label).strip()
        class_id = label_to_idx.get(raw_label)
        if class_id is None:
            class_id = normalized_to_idx.get(normalize_label_name(raw_label), -1)
        mapped.append(class_id)
    return np.array(mapped, dtype=int)

def report_vlm_label_coverage(label_name, mapped_labels):
    available = int(np.sum(mapped_labels != -1))
    total = len(mapped_labels)
    print(
        f"{label_name} coverage: {available}/{total} "
        f"({100.0 * available / total:.2f}%), unavailable: {total - available}"
    )

def load_cub_2011_train_test_as_numpy(image_size: int=256, use_vlm_labels=True):
    download_cub_2011()

    base_folder = 'CUB_200_2011'
    images_file = os.path.join(root, base_folder, 'images.txt')
    labels_file = os.path.join(root, base_folder, 'image_class_labels.txt')
    split_file = os.path.join(root, base_folder, 'train_test_split.txt')
    images_folder = os.path.join(root, base_folder, 'images')

    images_df = pd.read_csv(images_file, sep=' ', names=['img_id', 'filepath'])
    labels_df = pd.read_csv(labels_file, sep=' ', names=['img_id', 'target'])
    split_df = pd.read_csv(split_file, sep=' ', names=['img_id', 'is_train'])

    images_df['class'] = images_df['filepath'].apply(lambda x: x.split('/')[0].split('.')[-1])
    images_df['suffix'] = images_df['class'].apply(lambda x: x.split('_')[-1])
    images_df['suffix_id'] = pd.factorize(images_df['suffix'])[0]

    data_df = images_df.merge(labels_df, on='img_id').merge(split_df, on='img_id')

    data_df['target'] = data_df['target'] - 1

    def load_images(filepaths):
        transform = transforms.Compose([
            transforms.Resize(image_size), 
            transforms.CenterCrop(image_size)
        ])
        image_list = []
        for filepath in tqdm(filepaths, desc="Loading Images", leave=False, ncols=50):
            img_path = os.path.join(images_folder, filepath)
            img = Image.open(img_path).convert("RGB") 
            # img = img.resize((image_size,image_size))
            img = transform(img)
            img_array = np.array(img)
            image_list.append(img_array)
        return np.array(image_list)

    train_df = data_df[data_df['is_train'] == 1]
    test_df = data_df[data_df['is_train'] == 0]

    train_images = load_images(train_df['filepath'])
    train_labels_full = train_df['target'].values
    train_labels_weak_true = train_df['suffix_id'].values 

    predicted_weak_labels_path = "result/cub_predicted_weak_labels.npy"
    predicted_full_labels_path = "result/cub_predicted_full_labels.npy"

    # Check file

    if use_vlm_labels and os.path.exists(predicted_weak_labels_path):
        predicted_labels_str = np.load(predicted_weak_labels_path, allow_pickle=True)

        # Mapping
        suffix_to_id = dict(zip(data_df['suffix'], data_df['suffix_id']))

        if len(predicted_labels_str) != len(train_df):
            raise ValueError(
                "Predicted weak-label length mismatch: "
                f"expected {len(train_df)}, got {len(predicted_labels_str)}."
            )
        train_labels_weak = map_predicted_labels(predicted_labels_str, suffix_to_id)
        print(f"Loaded {len(train_labels_weak)} weak labels")
        report_vlm_label_coverage("VLM-Weak", train_labels_weak)
    elif not use_vlm_labels:
        print("VLM weak labels disabled. Using ground-truth weak labels.")
        train_labels_weak = train_df['suffix_id'].values
    else:
        print("No file found")
        train_labels_weak = train_df['suffix_id'].values

    if use_vlm_labels and os.path.exists(predicted_full_labels_path):
        predicted_labels_str = np.load(predicted_full_labels_path, allow_pickle=True)
        class_names = name_to_class_names_cub_2011()
        full_to_id = {name: idx for idx, name in enumerate(class_names)}

        if len(predicted_labels_str) != len(train_df):
            raise ValueError(
                "Predicted full-label length mismatch: "
                f"expected {len(train_df)}, got {len(predicted_labels_str)}."
            )
        train_labels_full_pred = map_predicted_labels(predicted_labels_str, full_to_id)
        print(f"Loaded {len(train_labels_full_pred)} predicted full labels")
        report_vlm_label_coverage("VLM-Full", train_labels_full_pred)
    elif not use_vlm_labels:
        print("VLM full labels disabled. AI-Full labels unavailable.")
        train_labels_full_pred = np.full(len(train_df), -1, dtype=int)
    else:
        print("No predicted full-label file found. AI-Full labels unavailable.")
        train_labels_full_pred = np.full(len(train_df), -1, dtype=int)

    test_images = load_images(test_df['filepath'])
    test_labels_full = test_df['target'].values
    test_labels_weak = test_df['suffix_id'].values

    return train_images, train_labels_full, train_labels_weak_true, train_labels_weak, train_labels_full_pred, test_images, test_labels_full, test_labels_weak

def download_cub_2011():
    if check_cub_2011_integrity(root):
        print('Files already downloaded and verified')
        return

    download_file_from_google_drive(file_id, root, filename, tgz_md5)

    with tarfile.open(os.path.join(root, filename), "r:gz") as tar:
        tar.extractall(path=root)
        print(f"Extracted {filename} to {root}")
    
    print("Download and extraction completed.")

def check_cub_2011_integrity(root):
    dataset_folder = os.path.join(root, 'CUB_200_2011')
    return os.path.isdir(dataset_folder)

def initial_cub(labels_full, k=3, seed=42, save_dir="result", index_filename="round0_full_cub.npy"):
    """
    Select k initial full-label samples per class and save their indices.
    """
    os.makedirs(save_dir, exist_ok=True)
    index_file_path = os.path.join(save_dir, index_filename)
    
    if os.path.exists(index_file_path):
        print(f"Found index file: '{index_file_path}'")
        return np.load(index_file_path)

    print(f"Index file not found. Creating new indices ({k} images/class)...")
    # Use a local generator so selecting the shared round-0 seed set does not
    # overwrite the experiment RNG state used by later ISO queries.
    rng = np.random.default_rng(seed)
    
    subset_indices = []
    unique_classes = np.unique(labels_full)  # List all classes.
    
    for cls_idx in unique_classes:
        indices = np.where(labels_full == cls_idx)[0]
        
        if len(indices) >= k:
            selected = rng.choice(indices, k, replace=False)
        else:
            selected = indices 
            
        subset_indices.append(selected)
    
    final_indices = np.concatenate(subset_indices, axis=0)
    # Each compute job can have the same process ID, so a PID-only temporary
    # name is not unique on the shared filesystem. mkstemp creates the file
    # with O_EXCL; os.replace then publishes only a complete .npy file.
    temp_fd, temp_path = tempfile.mkstemp(
        prefix=f".{index_filename}.", suffix=".tmp", dir=save_dir
    )
    try:
        with os.fdopen(temp_fd, "wb") as handle:
            np.save(handle, final_indices)
        os.replace(temp_path, index_file_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    print(f"Saved indices to: {index_file_path}")
    
    return final_indices

if __name__ == '__main__':
    train_images, train_labels_full, train_labels_weak_true, train_labels_weak, train_labels_full_pred, test_images, test_labels_full, test_labels_weak = load_cub_2011_train_test_as_numpy()
