# 데이터 준비 현황

## 1. 프로젝트 데이터 개요

FastVLM 한국어 텍스트 인식 LoRA 적응을 위해 두 종류의 데이터셋을 사용한다.

- **파인튜닝용**: AI Hub 야외 실제 촬영 한글 이미지 (한국어 OCR 학습)
- **영어 망각 측정용**: TextVQA validation set (영어 OCR 성능 유지 확인)

---

## 2. AI Hub 야외 실제 촬영 한글 이미지

### 2.1 데이터셋 정보

| 항목 | 내용 |
|------|------|
| 출처 | AI Hub (데이터셋 번호 #105) |
| URL | https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=105 |
| 이미지 형식 | JPEG (1600×1200) |
| 라벨 형식 | JSON (COCO-style, 단어 단위 bbox + text) |
| 촬영 장비 | 스마트폰 |
| 촬영 조건 | 낮/밤/우천 등 다양한 환경 |

### 2.2 다운로드한 파일

AI Hub의 전체 데이터셋(500K장, ~420GB)에서 `230216_add` 추가분만 선택적으로 다운로드했다.

| 파일명 | 종류 | 크기 | key |
|--------|------|------|-----|
| TL1.zip | Training 라벨 | 16.58 MB | 68070 |
| TS1.zip | Training 이미지 | 18.67 GB | 68071 |
| VL1.zip | Validation 라벨 | 2.75 MB | 68072 |
| VS1.zip | Validation 이미지 | 3.19 GB | 68073 |

> **선택 이유**: 전체 데이터(500K장)는 420GB 이상으로 불필요하게 크고, 5주 프로젝트에는 약 30K장으로 충분하다고 판단했다. `230216_add` 파일은 가로형간판·실내간판 위주로 구성된 2023년 2월 추가 업데이트 데이터다.

### 2.3 압축 해제 시 발생한 문제 및 해결

**문제 1**: macOS 아카이브 유틸리티(더블클릭)로 압축 해제 시 오류 발생
- 원인: TS1.zip이 Zip64 포맷(18GB 이상)으로 macOS 기본 유틸리티가 지원 안 함
- 해결: 터미널에서 `7z x TS1.zip` 사용

**문제 2**: 7z로 압축 해제 후 한글 폴더명/파일명이 모두 깨짐
- 원인: zip 파일의 파일명이 EUC-KR(CP949) 인코딩으로 저장되어 있는데, 7z가 UTF-8로 잘못 해석
- 해결: `unar` 도구로 재압축 해제

```bash
brew install unar
unar -e EUC-KR TS1.zip
```

### 2.4 최종 데이터 현황

**로컬 저장 경로:**
```
~/cv_project/dataset/030.야외 실제 촬영 한글 이미지/01.데이터/
├── 1.Training/
│   ├── 라벨링데이터_230216_add/TL1/   ← JSON 라벨 25,837개
│   └── 원천데이터_230216_add/TS1/     ← JPEG 이미지 25,837장
└── 2.Validation/
    ├── 라벨링데이터_230216_add/VL1/   ← JSON 라벨 4,304개
    └── 원천데이터_230216_add/VS1/     ← JPEG 이미지 4,304장
```

**Training 카테고리별 분포 (25,837장):**

| 카테고리 | 이미지 수 | 비율 |
|---------|---------|------|
| 가로형간판 | 18,841 | 72.9% |
| 실내간판 | 6,574 | 25.4% |
| 세로형간판 | 363 | 1.4% |
| 돌출간판 | 48 | 0.2% |
| 기타 (책표지, 현수막 등) | 11 | ~0% |
| **합계** | **25,837** | **100%** |

**Validation 카테고리별 분포 (4,304장):**

| 카테고리 | 이미지 수 | 비율 |
|---------|---------|------|
| 가로형간판 | 3,140 | 73.0% |
| 실내간판 | 1,095 | 25.4% |
| 세로형간판 | 60 | 1.4% |
| 돌출간판 | 8 | 0.2% |
| 기타 | 1 | ~0% |
| **합계** | **4,304** | **100%** |

### 2.5 Train / Val / Test 분리 계획

AI Hub가 이미 Training / Validation으로 분리해서 제공하므로, 이를 활용한다. Validation 세트만 절반으로 나눠 Val과 Test로 사용한다.

| 세트 | 출처 | 장수 | 용도 |
|------|------|------|------|
| Train | TS1 전체 | 25,837 | LoRA 파인튜닝 학습 |
| Val | VS1 절반 | 2,152 | 학습 중 loss 모니터링 |
| Test | VS1 나머지 절반 | 2,152 | 최종 한국어 ANLS 측정 |

> Test 세트는 학습이 완전히 끝날 때까지 절대 사용하지 않는다.

### 2.6 라벨 JSON 구조

```json
{
  "annotations": [
    {
      "bbox": [512, 276, 1004, 418],
      "id": 1,
      "text": "스타벅스",
      "image_id": 1
    }
  ],
  "images": [
    {
      "file_name": "간판_가로형간판_000050.jpg",
      "width": 1600,
      "height": 1200,
      "id": 1
    }
  ],
  "metadata": [
    {
      "class": "간판",
      "wordfont": "활자체",
      "device": "스마트폰"
    }
  ]
}
```

전처리 시 `annotations[].text`를 모두 합쳐 답변으로, `images[].file_name`을 이미지 경로로 사용해 LLaVA instruction format으로 변환한다.

### 2.7 라벨의 xxx 마스킹 문제

#### 현황

AI Hub 라벨에서 **비한글 텍스트(영어, 숫자, 특수문자 등)는 모두 `"xxx"`로 마스킹**되어 있다.

```
실제 이미지: "스타벅스  STARBUCKS  2F"
라벨 텍스트: ["스타벅스", "xxx",       "xxx"]
```

전체 93,355개 annotation 중 50,634개(54%)가 xxx로 마스킹되어 있으며, 이미지별 분포는 아래와 같다.

| 유형 | 이미지 수 | 비율 |
|------|---------|------|
| 한국어 + xxx 혼재 | 20,005 | 77.4% |
| 순수 한국어 (xxx 없음) | 5,829 | 22.6% |
| 전부 xxx (한국어 없음) | 3 | ~0% |

#### 문제점

xxx를 그대로 두고 학습하거나 단순히 제거하면, 모델이 영어·숫자가 포함된 이미지에서도 한국어만 출력하도록 학습될 수 있다. 실제 간판에는 영어와 숫자가 함께 있는 경우가 많으므로, 이를 무시하도록 학습시키는 것은 바람직하지 않다.

#### 결정: 질문을 한국어 전용으로 한정 (옵션 A 채택)

질문 자체를 "한글 텍스트만 읽어달라"로 설정해, 라벨과 질문의 범위를 일치시킨다.

```json
{
  "from": "human",
  "value": "<image>\n이미지에 있는 한글 텍스트만 읽어주세요."
},
{
  "from": "gpt",
  "value": "스타벅스"    ← xxx 제거 후 한국어만
}
```

이렇게 하면 xxx 필터링이 자연스럽게 정당화되고, 모델도 "한국어 텍스트 읽기"라는 명확한 태스크를 학습하게 된다. 이 프로젝트의 목표가 한국어 OCR 성능 향상이므로, 처음부터 범위를 한국어로 한정하는 것이 일관성 있는 접근이다.

### 2.8 평가 시 질문 언어 전략

#### 문제 제기

FastVLM의 LLM(Qwen2 1.5B)은 한국어를 어느 정도 지원하지만 주력 언어가 아니다. 한국어로 질문할 경우 **지시 이해 실패**와 **OCR 실패**가 혼재하여 어떤 요인이 성능 저하의 원인인지 구분하기 어렵다.

#### 결정: Phase 0 · 1에서 한국어 · 영어 질문 각각 측정

각 Phase에서 두 언어로 모두 평가하여 지시 이해 능력과 OCR 능력을 분리해서 분석한다.

| Phase | 영어 질문 ANLS | 한국어 질문 ANLS | 분석 포인트 |
|-------|-------------|--------------|-----------|
| Phase 0 | 측정 | 측정 | 두 점수의 Gap = LLM의 한국어 지시 이해 능력 한계 |
| Phase 1 | 측정 | 측정 | Vision LoRA가 두 경우 모두 OCR을 개선했는지 확인 |
| Phase 2 | 측정 | 측정 | LLM LoRA 후 Gap이 줄었는지 = 한국어 지시 이해 개선 여부 |

**사용할 질문 템플릿:**
```
영어: "Please read only the Korean text in this image."
한국어: "이미지에 있는 한글 텍스트만 읽어주세요."
```

#### 기대 분석 결과

- Phase 0에서 Gap이 크면 → LLM이 한국어 지시를 제대로 못 이해함이 수치로 확인됨
- Phase 1 후에도 Gap 유지 → Vision LoRA는 OCR 능력만 개선, 지시 이해에는 영향 없음
- Phase 2 후 Gap 감소 → LLM LoRA가 OCR뿐 아니라 한국어 지시 이해도 함께 개선했음을 증명

### 2.9 LLaVA Instruction Format 변환

#### 변환 스크립트

`데이터셋/전처리코드/convert_to_llava.py`

#### 변환 결과 형식

AI Hub JSON 1개당 entry 2개 생성 (영어 질문 + 한국어 질문).

```json
{
  "id": "간판_가로형간판_000001_en",
  "image": "1.간판/가로형간판/간판_가로형간판_000001.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nPlease read only the Korean text in this image."},
    {"from": "gpt",   "value": "스타벅스 커피"}
  ]
}
```

이미지 경로는 TS1 / VS1 디렉터리 기준 상대 경로로 저장한다.

#### Reading Order 정렬

bbox `[x, y, w, h]` 기준으로 자연스러운 읽기 순서(위→아래, 왼→오른)로 정렬한다.

**알고리즘:**
1. `center_y` 기준 1차 정렬
2. 줄 묶기: 새 bbox의 `center_y`가 기존 줄 내 **모든** 요소와의 `center_y` 차이가 `min(h_a, h_b) × 0.5` 이내이면 같은 줄로 합류
3. 줄 내에서 `center_x` 오름차순 정렬

**개발 중 발견한 케이스 및 수정 이력:**

| 케이스 | 문제 | 원인 | 해결 |
|--------|------|------|------|
| 삼촌과조카 | "삼촌 조카 과" → "삼촌 과 조카" | 줄 판단 기준이 너무 엄격해 '과'가 별도 줄로 분리됨 | threshold를 `min(h_a, h_b) × 0.5`로 조정 |
| 삼보헤어 | "삼 헤어 보" → "삼 보 헤어" | 줄 첫 요소하고만 비교해서 '보'가 다른 줄로 분리됨 | 줄 내 **모든** 요소와 비교하도록 수정 (`any(same_line(...) for existing in line)`) |
| 생국수 | "국수 생" → "생국수" 이어야 함 | '생'(81×70px)이 공간적으로 '국수' 아래에 위치하나 의미상 앞에 와야 하는 경우 | **accepted noise** — 공간 기반 정렬로는 해결 불가, 극히 드문 케이스로 학습에 미치는 영향 미미 |

#### 최종 출력

```
~/cv_project/dataset/AIHub_labels_llava/
├── llava_train.json   ← Training 25,837장 × 2언어 = ~51,674 entries
├── llava_val.json     ← VS1 절반 2,152장 × 2언어 = ~4,304 entries
└── llava_test.json    ← VS1 나머지 절반 2,152장 × 2언어 = ~4,304 entries
```

> Val/Test는 VS1 4,304장을 셔플 후 5:5 분할. 시드: `random.seed(42)`

#### 이미지 경로 통일 (image_folder 단일화)

FastVLM 학습/추론 스크립트는 `--image_folder` 하나만 받는데, train(TS1)과 val/test(VS1)의 실제 이미지 위치가 달라 경로가 꼬이는 문제가 있었다.

**해결 방법:**

1. JSON의 image 경로에 `train/` / `val/` 프리픽스를 붙임
2. `AIHub_images/` 디렉터리를 만들고 심볼릭 링크로 연결

```bash
mkdir -p ~/cv_project/dataset/AIHub_images
ln -s .../TS1  AIHub_images/train
ln -s .../VS1  AIHub_images/val
```

**최종 image 경로 형태:**

| JSON 파일 | image 필드 예시 |
|-----------|----------------|
| llava_train.json | `train/1.간판/가로형간판/간판_xxx.jpg` |
| llava_val.json | `val/1.간판/가로형간판/간판_xxx.jpg` |
| llava_test.json | `val/1.간판/가로형간판/간판_xxx.jpg` |

**사용법:** 추론/학습 시 아래 하나만 지정하면 train·val·test 모두 커버된다.
```bash
--image_folder ~/cv_project/dataset/AIHub_images/
```

---

## 3. TextVQA Validation Set

### 3.1 데이터셋 정보

| 항목 | 내용 |
|------|------|
| 출처 | TextVQA 공식 사이트 (v0.5.1) |
| URL | https://textvqa.org/dataset |
| 용도 | 파인튜닝 후 영어 OCR 성능 망각 여부 측정 |
| 평가 지표 | ANLS (Average Normalized Levenshtein Similarity) |

### 3.2 다운로드 및 전처리

TextVQA는 validation 이미지가 training 이미지 zip에 포함되어 있어, training 이미지 zip을 받은 후 validation에 해당하는 이미지만 필터링해야 했다.

**다운로드한 파일:**
- `TextVQA_0.5.1_val.txt` (validation 질문/답변 JSON)
- `train_images.zip` (validation 이미지 포함)

**전처리 스크립트:** `filter_textvqa_images.py`
- `TextVQA_0.5.1_val.txt`에서 validation image_id 목록 추출
- `train_images/` 폴더에서 validation에 해당하지 않는 이미지 삭제
- 25,119장 → **3,166장** 보존 (21,953장 삭제)

**로컬 저장 경로:**
```
~/cv_project/dataset/TextVQA_validset/
├── TextVQA_0.5.1_val.txt   ← validation Q&A (5,734개 질문)
└── train_images/            ← validation 이미지 3,166장
```

### 3.3 사용 방법

Phase 0 (베이스라인)과 Phase 2 (LoRA 학습 완료 후) 각각 ANLS를 측정해 영어 OCR 성능 변화를 확인한다.

---

## 4. 데이터 준비 완료 현황

| 데이터셋 | 상태 | 장수 |
|---------|------|------|
| AI Hub 야외 한글 이미지 (Training) | ✅ 완료 | 25,837 |
| AI Hub 야외 한글 이미지 (Validation) | ✅ 완료 | 4,304 |
| TextVQA validation set | ✅ 완료 | 3,166 |
| **합계** | | **33,307** |

## 5. 다음 단계

- [x] AI Hub 라벨 JSON → LLaVA instruction format 변환 스크립트 작성
- [x] Train / Val / Test 분리
- [ ] Phase 0: FastVLM 한국어 ANLS 베이스라인 측정
- [ ] Phase 1: Vision LoRA 학습
- [ ] Phase 2: LLM LoRA 학습
