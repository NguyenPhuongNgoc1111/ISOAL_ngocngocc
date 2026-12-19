import os
import json
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import tarfile

ROOT_DIR = './dataset'
TRAIN_JSON = os.path.join(ROOT_DIR, '2021_train_mini', 'train_mini.json')
TEST_JSON  = os.path.join(ROOT_DIR, '2021_valid', 'val.json')
TRAIN_IMG_FOLDER = os.path.join(ROOT_DIR, '2021_train_mini')
TEST_IMG_FOLDER  = os.path.join(ROOT_DIR, '2021_valid')

TARGET_SUPERCATEGORY = 'Birds'

def load_inat21_bird_as_numpy(image_size: int = 256):

    print(f"Loading Metadata for {TARGET_SUPERCATEGORY} ......")

    def parse_json_to_df(json_path, img_root, is_train_flag):
        if not os.path.exists(json_path):
            print(f"Missing: {json_path}")
            return pd.DataFrame()

        with open(json_path, 'r') as f:
            data = json.load(f)
            
        cat_map = {}
        for cat in data['categories']:
            if cat.get('supercategory') == TARGET_SUPERCATEGORY:
                cat_map[cat['id']] = {
                    'target_name': cat.get('family', 'Unknown'),
                    'weak_name':   cat.get('order',  'Unknown')
                }
        
        valid_ids = set(cat_map.keys())
        if not valid_ids: return pd.DataFrame()

        df_imgs = pd.DataFrame(data['images'])[['id', 'file_name']].rename(columns={'id': 'image_id'})
        df_anns = pd.DataFrame(data['annotations'])[['image_id', 'category_id']]
        df_anns = df_anns[df_anns['category_id'].isin(valid_ids)]
        df = pd.merge(df_anns, df_imgs, on='image_id')
        df['filepath'] = df['file_name'].apply(lambda x: os.path.join(img_root, x))
        df['family_name'] = df['category_id'].apply(lambda x: cat_map[x]['target_name'])
        df['order_name']  = df['category_id'].apply(lambda x: cat_map[x]['weak_name'])

        df['is_train'] = 1 if is_train_flag else 0
        return df

    # -----------------------------------------------------------
    # Merge train & val
    # -----------------------------------------------------------
    df_train = parse_json_to_df(TRAIN_JSON, TRAIN_IMG_FOLDER, True)
    df_test  = parse_json_to_df(TEST_JSON, TEST_IMG_FOLDER, False)
    data_df = pd.concat([df_train, df_test], ignore_index=True)

    # -----------------------------------------------------------
    # FULL & WEAK
    # -----------------------------------------------------------
    data_df.sort_values(by=['order_name', 'family_name'], inplace=True)
    data_df['target'] = pd.factorize(data_df['family_name'], sort=True)[0]
    data_df['suffix_id'] = pd.factorize(data_df['order_name'], sort=True)[0]

    # print(f"   -> Founded: {data_df['target'].max() + 1} Families (Classes)")
    # print(f"   -> Founded: {data_df['suffix_id'].max() + 1} Orders (Weak Labels)")

    def load_images(filepaths):
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)), 
        ])
        image_list = []
        for filepath in tqdm(filepaths, desc="Loading Images", leave=False, ncols=80):
            try:
                img = Image.open(filepath).convert("RGB")
                img = transform(img)
                img_array = np.array(img)
                image_list.append(img_array)
            except Exception:
                image_list.append(np.zeros((image_size, image_size, 3), dtype=np.uint8))
        return np.array(image_list)

    train_df = data_df[data_df['is_train'] == 1]
    test_df  = data_df[data_df['is_train'] == 0]

    train_images = load_images(train_df['filepath'].values)
    train_labels_full = train_df['target'].values
    train_labels_weak = train_df['suffix_id'].values

    test_images = load_images(test_df['filepath'].values)
    test_labels_full = test_df['target'].values
    test_labels_weak = test_df['suffix_id'].values

    return train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df

if __name__ == '__main__':
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_inat21_bird_as_numpy(image_size=128)
    
    print("\nbirds")
    
    print("Train images:", train_images.shape)
    print("Train labels (Family):", train_labels_full.shape, "| Min/Max:", train_labels_full.min(), train_labels_full.max())
    print("Train labels (Order): ", train_labels_weak.shape, "| Min/Max:", train_labels_weak.min(), train_labels_weak.max())
    
    print("-" * 30)
    print("Test images:", test_images.shape)
    print("Test labels (Family):", test_labels_full.shape)
    print("Test labels (Order): ", test_labels_weak.shape)

    print("\nMapping:")
    print(data_df[['family_name', 'target', 'order_name', 'suffix_id']].drop_duplicates().head(5).to_string(index=False))