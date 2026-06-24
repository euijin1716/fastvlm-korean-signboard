# AI Hub 야외 실제 촬영 한글 이미지 → LLaVA instruction format 변환 스크립트
#
# 변환 결과: llava_train.json, llava_val.json, llava_test.json
# 저장 위치: 데이터셋/전처리코드/ (이 스크립트와 같은 폴더)
#
# 실행 방법:
#   cd ~/cv_project/dataset/전처리코드
#   python convert_to_llava.py

import json
import glob
import os
import random

# ──────────────────────────────────────────────
# 경로 설정
# ──────────────────────────────────────────────
DATASET_ROOT = os.path.expanduser(
    "~/cv_project/dataset/"
    "030.야외 실제 촬영 한글 이미지/01.데이터"
)

TRAIN_LABEL_DIR = os.path.join(DATASET_ROOT, "1.Training/라벨링데이터_230216_add/TL1")
TRAIN_IMAGE_DIR = os.path.join(DATASET_ROOT, "1.Training/원천데이터_230216_add/TS1")

VALID_LABEL_DIR = os.path.join(DATASET_ROOT, "2.Validation/라벨링데이터_230216_add/VL1")
VALID_IMAGE_DIR = os.path.join(DATASET_ROOT, "2.Validation/원천데이터_230216_add/VS1")

OUTPUT_DIR = os.path.expanduser(
    "~/cv_project/dataset/AIHub_labels_llava"
)

# 재현성을 위한 시드 고정
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# 질문 템플릿 (2.8절 결정 사항: 영어·한국어 모두 학습)
# ──────────────────────────────────────────────
QUESTION_KO = "이미지에 있는 한글 텍스트만 읽어주세요."
QUESTION_EN = "Please read only the Korean text in this image."

# ──────────────────────────────────────────────
# Reading order 정렬 함수
# ──────────────────────────────────────────────
def sort_by_reading_order(annotations):
    """
    bbox [x, y, w, h] 기준으로 자연스러운 읽기 순서(위→아래, 왼→오른)로 정렬.

    같은 줄 판단 기준:
      새 bbox의 center_y가 기존 줄 안의 '어느 요소와든' center_y 차이가
      두 bbox 중 작은 높이의 50% 이내이면 같은 줄로 묶음.

      → 줄 내 첫 요소뿐 아니라 모든 요소와 비교하므로
        크기 차이가 큰 글자들(삼보헤어처럼)도 올바르게 한 줄로 묶힘.
    """
    def center(ann):
        x, y, w, h = ann["bbox"]
        return x + w / 2, y + h / 2

    def same_line(a, b):
        _, cy_a = center(a)
        _, cy_b = center(b)
        threshold = min(a["bbox"][3], b["bbox"][3]) * 0.5
        return abs(cy_a - cy_b) < threshold

    # 1단계: center_y 기준 1차 정렬
    sorted_anns = sorted(annotations, key=lambda a: center(a)[1])

    # 2단계: 같은 줄끼리 묶기
    #   새 bbox를 줄 내 '모든 요소'와 비교 → 하나라도 같은 줄이면 합류
    lines = []
    for ann in sorted_anns:
        placed = False
        for line in lines:
            if any(same_line(existing, ann) for existing in line):
                line.append(ann)
                placed = True
                break
        if not placed:
            lines.append([ann])

    # 3단계: 각 줄 안에서 center_x 오름차순 정렬
    result = []
    for line in lines:
        line.sort(key=lambda a: center(a)[0])
        result.extend(line)

    return result


# ──────────────────────────────────────────────
# JSON 1개 → LLaVA entry 2개 변환 함수 (영어 + 한국어 질문)
# ──────────────────────────────────────────────
def convert_one(json_path, label_root, image_root, image_prefix=""):
    """
    AI Hub JSON 1개를 LLaVA instruction format dict 2개로 변환.
    (영어 질문 버전 + 한국어 질문 버전)
    한국어 텍스트가 하나도 없으면 빈 리스트 반환 (스킵).

    image_prefix: 이미지 경로 앞에 붙일 프리픽스 (예: "train/" 또는 "val/")
      → --image_folder를 AIHub_images/ 로 통일하기 위해 사용
      → AIHub_images/train/ → TS1 심볼릭 링크
      → AIHub_images/val/   → VS1 심볼릭 링크

    반환 형태: list of 2 dicts
    [
      {
        "id": "간판_가로형간판_000001_en",
        "image": "train/1.간판/가로형간판/간판_가로형간판_000001.jpg",
        "conversations": [
            {"from": "human", "value": "<image>\nPlease read only the Korean text in this image."},
            {"from": "gpt",   "value": "스타벅스 커피"}
        ]
      },
      ...
    ]
    """
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    # ① reading order 정렬 후 xxx 필터링 → 한국어 텍스트만 추출
    annotations  = sort_by_reading_order(data.get("annotations", []))
    korean_texts = [a["text"] for a in annotations if a["text"] != "xxx"]

    # 한국어 텍스트가 전혀 없으면 스킵
    if not korean_texts:
        return []

    # ② 답변: 한국어 텍스트를 공백으로 연결
    answer = " ".join(korean_texts)

    # ③ 이미지 상대 경로
    #    예) TL1/1.간판/가로형간판/간판_xxx.json
    #      → train/1.간판/가로형간판/간판_xxx.jpg  (image_prefix="train/")
    rel_path  = os.path.relpath(json_path, label_root)
    image_rel = image_prefix + os.path.splitext(rel_path)[0] + ".jpg"
    sample_id = os.path.splitext(os.path.basename(json_path))[0]

    # ④ 영어 질문 entry + 한국어 질문 entry 2개 반환
    entries = []
    for lang, question in [("en", QUESTION_EN), ("ko", QUESTION_KO)]:
        entries.append({
            "id": f"{sample_id}_{lang}",
            "image": image_rel,
            "conversations": [
                {
                    "from": "human",
                    "value": f"<image>\n{question}"
                },
                {
                    "from": "gpt",
                    "value": answer
                }
            ]
        })
    return entries


# ──────────────────────────────────────────────
# 디렉토리 전체 변환 함수
# ──────────────────────────────────────────────
def convert_dir(label_dir, image_dir, split_name, image_prefix=""):
    json_paths = glob.glob(os.path.join(label_dir, "**", "*.json"), recursive=True)
    json_paths.sort()

    entries = []
    skipped = 0

    for jp in json_paths:
        result = convert_one(jp, label_dir, image_dir, image_prefix=image_prefix)
        if not result:
            skipped += 1
        else:
            entries.extend(result)  # 영어 + 한국어 entry 2개 추가

    img_count = len(json_paths) - skipped
    print(f"[{split_name}] 이미지 {len(json_paths)}개 → 유효 {img_count}개 × 2언어 = entry {len(entries)}개, 스킵 {skipped}개")
    return entries


# ──────────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────────
if __name__ == "__main__":
    random.seed(RANDOM_SEED)

    # ① Training 전체 변환 (image 경로: train/...)
    train_entries = convert_dir(TRAIN_LABEL_DIR, TRAIN_IMAGE_DIR, "Training", image_prefix="train/")

    # ② Validation 전체 변환 후 셔플 → val / test 5:5 분할 (image 경로: val/...)
    valid_entries = convert_dir(VALID_LABEL_DIR, VALID_IMAGE_DIR, "Validation", image_prefix="val/")
    random.shuffle(valid_entries)

    mid = len(valid_entries) // 2
    val_entries  = valid_entries[:mid]
    test_entries = valid_entries[mid:]

    print(f"\n최종 분할 결과:")
    print(f"  train : {len(train_entries):,}개  (이미지 {len(train_entries)//2:,}장 × 2언어)")
    print(f"  val   : {len(val_entries):,}개  (이미지 {len(val_entries)//2:,}장 × 2언어)")
    print(f"  test  : {len(test_entries):,}개  (이미지 {len(test_entries)//2:,}장 × 2언어)")

    # ③ 출력 폴더 생성 (없으면 자동 생성)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ④ JSON 저장
    for name, data in [("llava_train", train_entries),
                       ("llava_val",   val_entries),
                       ("llava_test",  test_entries)]:
        out_path = os.path.join(OUTPUT_DIR, f"{name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  저장 완료: {out_path}")

    # ⑤ 샘플 출력 (첫 이미지의 영어·한국어 entry 각각)
    print("\n=== 변환 샘플 (train 첫 번째 이미지) ===")
    print(json.dumps(train_entries[0], ensure_ascii=False, indent=2))   # 영어
    print(json.dumps(train_entries[1], ensure_ascii=False, indent=2))   # 한국어
