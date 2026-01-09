import os
import shutil
import random

dataset_dir = "PlantVillage"
train_dir = "dataset/train"
test_dir = "dataset/test"

split_ratio = 0.8  # 80% train, 20% test

for category in os.listdir(dataset_dir):
    category_path = os.path.join(dataset_dir, category)

    # ✅ Skip if not a directory
    if not os.path.isdir(category_path):
        continue

    images = os.listdir(category_path)
    random.shuffle(images)

    split_point = int(split_ratio * len(images))
    train_images = images[:split_point]
    test_images = images[split_point:]

    os.makedirs(os.path.join(train_dir, category), exist_ok=True)
    os.makedirs(os.path.join(test_dir, category), exist_ok=True)

    for img in train_images:
        src = os.path.join(category_path, img)
        dst = os.path.join(train_dir, category, img)
        # ✅ Only copy if it's a file
        if os.path.isfile(src):
            shutil.copy(src, dst)

    for img in test_images:
        src = os.path.join(category_path, img)
        dst = os.path.join(test_dir, category, img)
        if os.path.isfile(src):
            shutil.copy(src, dst)

print("✅ Dataset successfully split into Train and Test sets!")
