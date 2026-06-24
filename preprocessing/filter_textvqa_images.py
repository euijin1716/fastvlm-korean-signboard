# textVQA 전처리 script

import json
import os

base = os.path.expanduser("~/cv_project/dataset/TextVQA_validset")
img_dir = os.path.join(base, "train_images")

with open(os.path.join(base, "TextVQA_0.5.1_val.txt")) as f:
    data = json.load(f)

val_ids = set(item["image_id"] for item in data["data"])
all_files = os.listdir(img_dir)
to_delete = [f for f in all_files if os.path.splitext(f)[0] not in val_ids]

print(f"전체 이미지: {len(all_files)}")
print(f"유지할 이미지: {len(all_files) - len(to_delete)}")
print(f"삭제할 이미지: {len(to_delete)}")
print("삭제 진행 중...")

for fname in to_delete:
    os.remove(os.path.join(img_dir, fname))

print(f"완료! 남은 이미지: {len(os.listdir(img_dir))}장")
