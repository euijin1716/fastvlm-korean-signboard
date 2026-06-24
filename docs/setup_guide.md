# FastVLM iOS 설치 가이드
**실제 설치 과정 기반 — FastVLM CVPR 2025 (Apple)**

> 이 가이드는 실제 설치하면서 겪은 오류와 해결법을 그대로 기록한 것입니다.
> 환경: M4 MacBook, Xcode 16, iPhone, mlx-swift-examples v2.25.7

---

## 사전 준비

- macOS Sequoia 이상
- Xcode 16+
- conda 또는 miniforge
- 여유 공간 최소 5GB (모델 ~1.5GB + 레포)
- iPhone (Apple Silicon 기기 권장)

## Xcode로 바로 열기
open /path/to/ml-fastvlm/app/FastVLM.xcodeproj

---

## PART 1 — 레포 클론 & Python 환경
### 1.5B 모델
### Step 1. 레포 클론

```bash
git clone https://github.com/apple/ml-fastvlm.git
cd ml-fastvlm
```

### Step 2. conda 환경 생성 및 의존성 설치

```bash
conda create -n CV_project python=3.10 -y
conda activate CV_project
pip install -e ".[train]"
```

---

## PART 2 — MLX 모델 다운로드 (iOS용)

iOS 앱은 Python 모델이 아닌 **MLX INT8 양자화 포맷**을 사용합니다.
반드시 레포 제공 스크립트로 다운로드해야 합니다.
수동으로 파일 복사하면 **가중치 키 불일치 오류** 발생.

### Step 3. 모델 다운로드 스크립트 실행

```bash
# ml-fastvlm 폴더 안에서 실행
cd app
bash get_pretrained_mlx_model.sh --model 1.5b --dest FastVLM/model
```

- 다운로드 용량: **~1.5GB** (INT8 양자화, BF16 원본의 절반)
- 완료 후 `app/FastVLM/model/` 안에 가중치 파일들과 `config.json` 생성됨

---

## PART 3 — Swift 코드 수정 (mlx-swift v0.25.6 호환)

> **배경**: 현재 Package.resolved는 mlx-swift-examples **v2.25.7**, mlx-swift **v0.25.6**을 사용합니다.
> FastVLM.swift는 구버전 API 기준으로 작성되어 있어 **4개의 컴파일 오류**가 발생합니다.
> 아래 수정을 적용하면 모두 해결됩니다. (apple/ml-fastvlm PR #59 반영)

파일 위치: `app/FastVLM/FastVLM.swift`

### Step 4. 아래 수정 사항 순서대로 적용

---

### 수정 1 — `Attention.callAsFunction` mask 타입 변경

**오류**: `Cannot convert value of type 'MLXFast.ScaledDotProductAttentionMaskMode' to expected argument type 'MLXArray?'`

`callAsFunction` 함수 시그니처에서 mask 파라미터 타입을 변경하고,
바로 아래 있는 mask 슬라이싱 줄을 삭제합니다.

```swift
// 변경 전
public func callAsFunction(
    _ x: MLXArray, mask: MLXArray? = nil, cache: KVCache?
) -> MLXArray {
    ...
    let mask = mask?[0..., 0 ..< keys.dim(-2)]  // ← 이 줄 삭제

// 변경 후
public func callAsFunction(
    _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none, cache: KVCache?
) -> MLXArray {
    // (슬라이싱 줄 없음)
```

---

### 수정 2 — `FastVLMDecoderLayer.callAsFunction` mask 타입 변경

위와 동일한 타입 변경 (슬라이싱 줄 제거 없이 시그니처만 변경):

```swift
// 변경 전
public func callAsFunction(
    _ x: MLXArray, mask: MLXArray? = nil, cache: KVCache?

// 변경 후
public func callAsFunction(
    _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none, cache: KVCache?
```

---

### 수정 3 — `prepare(prompt:imageTHW:)` 함수 내 `asMessages()` 제거

**오류**: `UserInput.Prompt has no member 'asMessages'`

`asMessages()` 메서드가 v2.25.7에서 제거됨. `UserInput.Prompt`가 enum으로 변경됨.

```swift
// 변경 전
var messages = prompt.asMessages()

// 변경 후
var messages: [[String: String]]
switch prompt {
case .text(let text):
    messages = [["role": "user", "content": text]]
default:
    messages = [["role": "user", "content": ""]]
}
```

---

### 수정 4 — `LMInput.ProcessedImage` 생성자에서 `imageGridThw` 제거

**오류**: `Extra argument 'imageGridThw' in call`

```swift
// 변경 전
let image = LMInput.ProcessedImage(pixels: pixels, imageGridThw: [thw])

// 변경 후
let image = LMInput.ProcessedImage(pixels: pixels)
```

---

### 수정 5 — `prepare(_:cache:windowSize:)` 내 `imageGridThw` 프로퍼티 제거

**오류**: `LMInput.ProcessedImage has no member 'imageGridThw'`

```swift
// 변경 전
let gridThw = input.image?.imageGridThw

// 변경 후
let gridThw: [THW]? = input.image != nil ? [] : nil
```

> 참고: `VisionModel.callAsFunction`은 `gridThw`를 내부적으로 사용하지 않기 때문에
> 빈 배열로 대체해도 동작에 영향 없습니다.

---

## PART 4 — Xcode 설정

### Step 5. 프로젝트 열기

```bash
open ~/cv_project/ml-fastvlm/app/FastVLM.xcodeproj
```

### Step 6. Signing 설정

`FastVLM` 타겟 선택 → **Signing & Capabilities** 탭:

- **Team**: 본인 Apple ID로 설정
- **Bundle Identifier**: 고유한 값으로 변경
  - ⚠️ `com.apple.`로 시작하면 설치 거부됨 → `com.{이름}.fastvlm` 형식 사용

### Step 7. Increased Memory Limit 추가 (필수)

**Signing & Capabilities** 탭 → **+ Capability** → `Increased Memory Limit` 추가

없으면 앱 실행 중 `Code 9: Terminated due to memory issue` 로 강제종료됩니다.

### Step 8. Info.plist 오류 해결

빌드 시 Info.plist 관련 오류가 나면:

**Build Settings** 탭 → 검색창에 `Info.plist` 입력:
- **Info.plist File** → 값 삭제 (빈칸으로)
- **Generate Info.plist File** → `YES`
- **Development Asset Paths** → 값 삭제 (빈칸으로)

---

## PART 5 — 빌드 & 실행

### Step 9. iPhone에 빌드

1. iPhone을 Mac에 USB 연결
2. Xcode 상단 디바이스를 연결된 iPhone으로 변경
3. **Cmd+Shift+K** → Clean Build Folder
4. **Cmd+R** → 빌드 & 설치

처음 실행 시 iPhone에서:
**설정 → 일반 → VPN 및 기기 관리 → 개발자 앱 → 신뢰**

---

## 실측 성능 (iPhone, FastVLM 1.5B)

| 상황 | TTFT |
|------|------|
| 앱 재시작 직후 첫 추론 (Metal shader cold compile) | ~3000ms |
| 이후 일반 추론 | **~1400ms** |

> 첫 실행이 느린 이유: Metal GPU shader를 처음 컴파일하기 때문.
> 한 번 실행하고 나면 캐시되어 이후부터는 1400ms 수준으로 안정됩니다.

---

## 오류 해결 모음

| 오류 | 원인 | 해결 |
|------|------|------|
| `Cannot convert value of type 'ScaledDotProductAttentionMaskMode'` | mlx-swift API 변경 | 수정 1, 2 적용 |
| `UserInput.Prompt has no member 'asMessages'` | mlx-swift-examples v2.25.7 API 변경 | 수정 3 적용 |
| `Extra argument 'imageGridThw' in call` | API 변경 | 수정 4 적용 |
| `LMInput.ProcessedImage has no member 'imageGridThw'` | API 변경 | 수정 5 적용 |
| Info.plist 빌드 오류 | 중복 Info.plist 충돌 | Step 8 참고 |
| `Code 9: Terminated due to memory issue` | 메모리 한도 초과 | Increased Memory Limit 추가 |
| 가중치 키 불일치 오류 | 수동 파일 복사 | 반드시 스크립트로 다운로드 |
| Bundle ID 거부 | `com.apple.` 접두사 사용 | 다른 접두사로 변경 |

---

## 현재 상태 (2026-05-20 기준)

- [x] FastVLM 1.5B iPhone 빌드 & 실행 완료
- [x] TTFT ~1400ms 확인
- [x] 영어 OCR 정상 동작 확인
- [x] FastVLM 0.5B 독립 앱으로 병렬 설치 완료
- [x] FastVLM 1.5B 독립 앱(FastVLM App-15B)으로 재설치 완료
- [x] Phase 0~3 학습 완료 (최종 Korean ANLS **0.6218**, P1 Vision FT → P2 LLM LoRA → P3 MM Projector)
- [x] 파인튜닝 모델 INT8 MLX 변환 + 독립 앱 **FastVLM KO** 빌드·설치 완료 (→ PART 7)
- [ ] 한글 간판 on-device 인식 + TTFT 데모 캡처 (발표 자료용)

---

## PART 6 — 새 모델 버전을 독립 앱으로 추가하기

> 이 파트는 1.5B 앱이 이미 설치된 상태에서, 새 모델(0.5B 또는 파인튜닝 모델)을
> **별도 앱**으로 아이폰에 추가 설치하는 방법입니다.
> 앱 두 개가 아이폰에 독립적으로 존재하게 됩니다.

### 전체 구조 이해

```
app/
├── FastVLM/                  ← Swift 소스 공유 폴더 + 앱으로 빌드하기 위해 여기다 모델 복사해서 넣어야함.
├── models_registry/          ← 모든 모델 버전 보관소
│   ├── fastvlm-1.5b/         ← 1.5B 모델 파일
│   ├── fastvlm-0.5b/         ← 0.5B 모델 파일
│   └── (향후 fastvlm-lora-v1/ 등)
└── FastVLM.xcodeproj         ← 모든 타겟 포함
```

> **주의**: `FastVLM-05B`, `FastVLM-15B` 등 프레임워크 타겟은 **Xcode 상의 타겟**이지, 파일 시스템에 별도 폴더가 생기지 않습니다. Swift 소스는 `FastVLM/` 폴더를 공유하고, 각 타겟의 Build Phases에서 어느 모델 파일을 쓸지만 다르게 지정합니다.

각 모델 버전마다 **프레임워크 타겟 1개 + 앱 타겟 1개** 쌍이 필요합니다.
Swift 소스 파일은 공유하므로 코드 중복 없이 유지보수됩니다.

---

### Step 1. 모델 파일 다운로드 및 보관

```bash
cd /path/to/ml-fastvlm/app

# models_registry 폴더 생성 (최초 1회)
mkdir -p models_registry

# 0.5B 모델 다운로드
bash get_pretrained_mlx_model.sh --model 0.5b --dest models_registry/fastvlm-0.5b
```

- 완료 후 `models_registry/fastvlm-0.5b/` 안에 모델 파일 생성됨
- 향후 파인튜닝 모델도 동일하게 `models_registry/fastvlm-lora-v1/` 등으로 저장

---

### Step 2. Xcode에서 새 Framework 타겟 생성

1. `FastVLM.xcodeproj` 열기
2. 왼쪽 **TARGETS** 목록에서 노란색 **`FastVLM`** 프레임워크 타겟 우클릭 → **Duplicate**
3. 새 타겟 이름 더블클릭 → **`FastVLM-05B`** 로 변경

---

### Step 3. FastVLM-05B 프레임워크 Build Phases 설정

`FastVLM-05B` 타겟 선택 → **Build Phases** 탭

**Compile Sources** — 기존 내용 전부 삭제 후 아래 3개 추가:

| 파일 | 경로 |
|------|------|
| `FastVLM.swift` | `FastVLM/` |
| `MediaProcessingExtensions.swift` | `FastVLM/` |
| `fastvithd.mlpackage` | `models_registry/fastvlm-0.5b/` |

**Copy Bundle Resources** — 기존 내용 전부 삭제 후 `models_registry/fastvlm-0.5b/` 안의 나머지 파일 전체 추가:

`added_tokens.json`, `config.json`, `merges.txt`, `model.safetensors`, `model.safetensors.index.json`, `preprocessor_config.json`, `processor_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`

> `fastvithd.mlpackage`는 Compile Sources에 넣고, 나머지 파일들만 Copy Bundle Resources에 넣습니다.

**파일 추가 방법**: `+` 버튼 클릭 시 `models_registry/fastvlm-0.5b/` 안의 파일이 안 보이면,
**File → Add Files to "FastVLM"** 으로 먼저 프로젝트에 등록한 뒤 추가합니다.
등록 시 팝업에서 `FastVLM-05B` 타겟만 체크.

---

### Step 4. FastVLM-05B Build Settings 설정

`FastVLM-05B` 타겟 → **Build Settings** 탭에서 아래 두 항목 수정:

| 항목 | 값 |
|------|----|
| `PRODUCT_MODULE_NAME` | `FastVLM` | => **FastVLM 고정값으로 직접 수정 해야함**

> ⚠️ `PRODUCT_MODULE_NAME = FastVLM` 설정이 핵심입니다.
> 앱의 Swift 파일이 `import FastVLM`으로 되어있어, 모듈명이 맞아야 올바른 프레임워크를 링크합니다.
> 이 설정 없이 빌드하면 런타임에 `SIGABRT` 크래시가 발생합니다.

---

### Step 5. 앱 타겟 복제 및 설정

**`FastVLM App`** 타겟 우클릭 → **Duplicate** → 이름을 **`FastVLM App-05B`** 로 변경

`FastVLM App-05B` 타겟 → **Build Phases** 탭:

**Compile Sources** — Swift 파일들이 없으면 아래 4개 추가:

| 파일 |
|------|
| `ContentView.swift` |
| `FastVLMApp.swift` |
| `FastVLMModel.swift` |
| `InfoView.swift` |

**Embed Frameworks**:
- `FastVLM.framework` → **`-`** 로 제거
- **`+`** → `FastVLM-05B.framework` 추가

**Link Binary With Libraries**:
- `FastVLM.framework` → **`-`** 로 제거
- **`+`** → `FastVLM-05B.framework` 추가

---

### Step 6. 앱 타겟 Signing 설정

`FastVLM App-05B` 타겟 → **Signing & Capabilities** 탭:

- **Team**: 본인 Apple ID
- **Bundle Identifier**: `com.{이름}.fastvlm05` (1.5B와 반드시 달라야 함)
  - ⚠️ `05b`로 끝나는 Bundle ID는 Apple 서버에서 등록 거부됨 → `05`로 끝낼 것
- **Increased Memory Limit**: `+ Capability`로 추가

**Build Settings** 탭:
- `INFOPLIST_KEY_CFBundleDisplayName` → `FastVLM 0.5B` (홈 화면 앱 이름)

---

### Step 7. 빌드 & 설치

1. Xcode 상단 스킴을 **`FastVLM App-05B`** 로 변경
2. **Cmd+Shift+K** → Clean Build Folder
3. **Cmd+R** → 빌드 & 설치

아이폰 홈 화면에 **FastVLM**과 **FastVLM 0.5B** 두 앱이 독립적으로 설치됩니다.

---

### 향후 파인튜닝 모델 추가 시

새 모델 버전(예: LoRA Phase 1)을 추가할 때는 아래만 반복하면 됩니다:

1. `models_registry/fastvlm-lora-v1/` 에 파인튜닝된 모델 파일 저장
2. `FastVLM-05B` 프레임워크 타겟을 한 번 더 **Duplicate** → `FastVLM-LoRA-v1`
3. Build Phases에서 모델 파일을 `models_registry/fastvlm-lora-v1/`의 파일로 교체
4. `FastVLM App-05B` 앱 타겟을 **Duplicate** → `FastVLM App-LoRA-v1`
5. Embed/Link Frameworks를 `FastVLM-LoRA-v1.framework`로 교체
6. Bundle ID, 앱 이름 변경 후 빌드

> Swift 소스는 공유이므로 코드 수정 없이 모델 파일만 교체하면 됩니다.

---

### 오류 해결 (멀티 앱 설정 시)

| 오류 | 원인 | 해결 |
|------|------|------|
| `Multiple commands produce conflicting outputs` | 같은 `fastvithd.mlpackage`가 동일 타겟에 두 개 | 모델 파일을 `FastVLM/` 밖 `models_registry/`에 보관 |
| `SIGABRT` 런타임 크래시 | `PRODUCT_MODULE_NAME` 미설정으로 잘못된 프레임워크 링크 | `FastVLM-05B` 타겟에 `PRODUCT_MODULE_NAME = FastVLM` 설정 |
| `Module name "" is not a valid identifier` | 원본 `FastVLM` 타겟의 `PRODUCT_MODULE_NAME`이 비워짐 | 원본 `FastVLM` 타겟의 `PRODUCT_MODULE_NAME`을 `$(PRODUCT_NAME:c99extidentifier)`로 복원 |
| Bundle ID `05b` 등록 실패 | Apple 서버 Bundle ID 검증 거부 | `05b` 대신 `05`로 끝나는 ID 사용 |
| 앱 바이너리 없음 (`CFBundleExecutable` 오류) | 복제된 앱 타겟에 Compile Sources가 비어있음 | Swift 파일 4개 수동 추가 |
| `fastvithd.mlpackage: No predominant language detected` | **프레임워크** 타깃 Compile Sources에 Swift 파일이 없음(mlpackage만) → CoreML codegen 언어 판단 불가 | `FastVLM.swift` + `MediaProcessingExtensions.swift` 추가 (= Swift 2 + mlpackage 1, 총 3개) |

---

## PART 7 — 파인튜닝 체크포인트(PyTorch) → iOS 앱 실제 적용 기록 (2026-06)

> Phase 3 최종 모델(`checkpoints/phase3/run3/e4`, Korean ANLS **0.6218**)을 INT8 MLX로 변환해
> baseline과 공존하는 독립 앱 **FastVLM KO**로 빌드한 전체 과정.
> PART 6은 "이미 MLX인 모델" 추가법이고, **이 파트는 그 앞단 — PyTorch 체크포인트를 MLX로 변환**하는 과정과 실제 함정 기록.

### A. 모델 변환 (PyTorch → MLX INT8)

**A-1. 비전 인코더 export (서버, GPU 불필요)**
```bash
# e4 원본 보존 위해 사본에 실행
cp -r checkpoints/phase3/run3/e4 checkpoints/phase3/run3/e4_ios
PYTHONPATH=/path/to/cv_project/ml-fastvlm \
  python ml-fastvlm/model_export/export_vision_encoder.py \
  --model-path checkpoints/phase3/run3/e4_ios
```
- ⚠️ 원본 `export_vision_encoder.py` **2곳 수정 필요**(로컬 편집 후 rsync):
  - `device="mps"` → `device="cpu"` (서버는 리눅스, MPS 없음)
  - `model_name = get_model_name_from_path(...)` → `model_name = "llava_fastvlm"` (안 그러면 `image_processor=None` → vision tower 미로드)
- `coremltools.libcoremlpython` 경고는 리눅스에선 정상(변환엔 무관). 결과: `e4_ios/fastvithd.mlpackage` 생성 + 메타 패치.

**A-2. patched mlx-vlm 설치 (맥, Apple Silicon / `CV_project` conda)**
```bash
cd ml-fastvlm
git clone https://github.com/Blaizzy/mlx-vlm.git && cd mlx-vlm
git checkout 1884b551bc741f26b2d54d68fa89d4e934b9a3de
git apply ../model_export/fastvlm_mlx-vlm.patch
pip install -e .
```

**A-3. config.json 수정 2건 (변환 전 필수)** — `e4_ios/config.json`:
- ① `auto_map`이 `llava_qwen.LlavaConfig`를 가리키는데 파일이 없음 → 같은 폴더에 최소 stub `llava_qwen.py` 생성:
  ```python
  from transformers import Qwen2Config
  from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
  class LlavaConfig(Qwen2Config): model_type = "llava_qwen2"
  class LlavaQwen2ForCausalLM(Qwen2ForCausalLM): config_class = LlavaConfig
  ```
- ② `"tie_word_embeddings": true → false` (safetensors에 `lm_head.weight`가 별도 존재. true면 "Received parameters not in model: lm_head.weight" 에러). baseline 1.5B도 false.

**A-4. MLX INT8 변환 (맥)**
```bash
python -m mlx_vlm.convert \
  --hf-path <e4_ios> --mlx-path <fastvlm-1.5b-ko> \
  --only-llm -q --q-bits 8     # baseline 1.5B와 동일 INT8
```
- 결과를 `app/models_registry/fastvlm-1.5b-ko/`에 보관 (stub `llava_qwen.py`는 앱엔 불필요 → 삭제).

### B. Xcode 통합 (= PART 6 방식 + 이번에 새로 겪은 함정)

PART 6 「향후 파인튜닝 모델 추가 시」 그대로 (1.5B 기준이라 **`FastVLM-15B` 쌍 복제**):
프레임워크 `FastVLM-15B-KO` / 앱 `FastVLM App-KO` / Bundle ID `com.example.fastvlmko` / 표시명 `FastVLM KO`.

**이번에 새로 배운 함정:**
- 🔴 **`No predominant language detected`** → 프레임워크 타깃 Compile Sources에 **`FastVLM.swift` + `MediaProcessingExtensions.swift`** 가 빠지면 발생. mlpackage만으론 codegen 언어 판단 불가 → Swift 2개 추가(총 3개)로 해결.
- 🟡 **Target Dependencies는 안 바꿔도 됨** — 모델 선택은 **Link Binary + Embed Frameworks** 가 결정(둘 다 `FastVLM-15B-KO.framework`). Target Dependencies는 빌드 순서용이라 baseline(0.5B/1.5B)처럼 그대로 둬도 작동.
- 🟡 **File → Add Files**: Action을 **"Reference files in place"** 로 (기본 "Copy files to destination"이면 모델 1.9GB가 `app/`에 중복 복사됨 — 무해하나 중복).

### C. 결과
- baseline **FastVLM 1.5B** + **FastVLM KO** 두 앱이 아이폰에 공존 → 같은 간판으로 before/after 데모.
- on-device **TTFT**는 앱 화면에 표시 → RQ2(추론 속도 보존) 보강 자료.
