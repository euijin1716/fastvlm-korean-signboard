# Phase 0: 베이스라인 ANLS 측정

> **목표**: 파인튜닝 전 FastVLM-1.5B의 한국어 텍스트 인식 성능과 영어 OCR 성능을 수치로 측정한다.  
> Phase 1/2 이후 개선폭(RQ1)과 forgetting(RQ2)을 비교하기 위한 기준값(baseline).

---

## 1. 전제 조건

- 실습실 서버 환경 세팅 완료 (`실습실_컴퓨터_세팅.md` 참고)
- 가상환경 활성화: `source /path/to/cv_project/fastvlm_env/bin/activate`
- 데이터 준비 완료 (`데이터_준비_현황.md` 참고)
- FastVLM-1.5B 모델 다운로드 완료

---

## 2. 모델 다운로드

```bash
mkdir -p /path/to/cv_project/models

hf download apple/FastVLM-1.5B \
  --local-dir /path/to/cv_project/models/fastvlm-1.5b
```

- 용량: 약 3.6GB (`model.safetensors`)
- 완료 확인:

```bash
ls -lh /path/to/cv_project/models/fastvlm-1.5b/model.safetensors
# → -rw-rw-r-- 1 user user 3.6G ...
```

> ⚠️ `huggingface-cli download` 는 deprecated. `hf download` 사용.  
> ⚠️ 다운로드 중 터미널 로그가 멈춘 것처럼 보여도 실제로는 진행 중일 수 있음. 새 터미널에서 아래 명령어로 확인:
> ```bash
> watch -n 2 "ls -lh /path/to/cv_project/models/fastvlm-1.5b/.cache/huggingface/download/ | grep incomplete"
> ```

---

## 3. 스크립트 설명

스크립트 위치: `/path/to/cv_project/scripts/phase0/`

### 3-1. eval_korean.py — 한국어 텍스트 인식 평가

**역할**: AI Hub 야외 한글 이미지 데이터셋으로 ANLS 측정. 한국어/영어 질문 각각 분리 측정.

**입력**:
- `--model_path`: FastVLM 모델 경로
- `--image_folder`: `AIHub_images/` (train/, val/ 심링크 포함)
- `--json_path`: `llava_test.json`
- `--output`: 결과 저장 경로
- `--max_samples`: 디버그용 샘플 수 제한 (생략 시 전체)
- `--phase`: 결과 파일에 기록할 phase 번호 (기본값 0)

**출력** (`results/phase0_korean.json`):
```json
{
  "phase": 0,
  "model": "...",
  "num_samples": 2152,
  "korean_question_anls": 0.0,
  "english_question_anls": 0.0,
  "ko_details": [...],
  "en_details": [...]
}
```

**핵심 구현 사항**:
- `model_name = "llava_fastvlm"` 으로 강제 지정 (모델명에 'llava' 없으면 vision tower 미로드)
- conv_mode: `"qwen_2"` (FastVLM-1.5B는 Qwen2 기반)
- 한국어 질문 분리: `conversations[0]['value']`에 '한글' 포함 여부로 구분
- stop token 정제: `<|im_end|>`, angle bracket 태그, trailing `<` 제거

---

### 3-2. eval_textvqa.py — 영어 OCR 성능 평가 (forgetting 측정용)

**역할**: TextVQA validation set으로 영어 OCR ANLS 측정. Phase 1/2 이후 영어 성능 저하(forgetting) 측정 기준.

**입력**:
- `--model_path`: FastVLM 모델 경로
- `--data_path`: `TextVQA_0.5.1_val.txt`
- `--image_dir`: `TextVQA_validset/train_images/`
- `--output`: 결과 저장 경로
- `--max_samples`: 디버그용 샘플 수 제한
- `--phase`: phase 번호

**출력** (`results/phase0_textvqa.json`):
```json
{
  "phase": 0,
  "model": "...",
  "num_samples": 3166,
  "textvqa_anls": 0.xx,
  "details": [...]
}
```

**핵심 구현 사항**:
- TextVQA는 질문당 10개 정답 → `max(ANLS(pred, gt_i))` 로 계산
- 모델 출력 중 **첫 줄만** ANLS 계산에 사용 (모델이 답 뒤에 불필요한 설명 추가하는 경우 처리)
- ANLS 비교 시 `lower()` 적용 (영어 대소문자 무시)

---

## 4. 실행 방법

### 4-1. 소규모 테스트 (오류 확인용)

```bash
cd /path/to/cv_project

# 한국어 평가 5개 테스트
python3 scripts/phase0/eval_korean.py --max_samples 5

# TextVQA 5개 테스트
python3 scripts/phase0/eval_textvqa.py --max_samples 5
```

### 4-2. 전체 실행 (백그라운드)

시간이 오래 걸리므로 `nohup`으로 백그라운드 실행 권장:

```bash
mkdir -p /path/to/cv_project/logs

# 한국어 평가 전체 (약 1~1.5시간, 4,304 entries)
nohup python3 scripts/phase0/eval_korean.py \
  > logs/phase0_korean.log 2>&1 &

# TextVQA 전체 (약 40분~1시간, 3,166 entries)
nohup python3 scripts/phase0/eval_textvqa.py \
  > logs/phase0_textvqa.log 2>&1 &
```

진행 상황 확인:
```bash
tail -f logs/phase0_korean.log
tail -f logs/phase0_textvqa.log
```

프로세스 확인:
```bash
ps aux | grep eval_
```

### 4-3. Phase 1/2 평가 시 (체크포인트 지정)

```bash
python3 scripts/phase0/eval_korean.py \
  --model_path /path/to/cv_project/checkpoints/phase1 \
  --output /path/to/cv_project/results/phase1_korean.json \
  --phase 1

python3 scripts/phase0/eval_textvqa.py \
  --model_path /path/to/cv_project/checkpoints/phase1 \
  --output /path/to/cv_project/results/phase1_textvqa.json \
  --phase 1
```

---

## 5. 결과 확인

```bash
python3 -c "
import json

# 한국어 결과
with open('results/phase0_korean.json') as f:
    k = json.load(f)
print('=== 한국어 평가 ===')
print(f'한국어 질문 ANLS: {k[\"korean_question_anls\"]}')
print(f'영어 질문 ANLS  : {k[\"english_question_anls\"]}')
print()

# TextVQA 결과
with open('results/phase0_textvqa.json') as f:
    t = json.load(f)
print('=== TextVQA 평가 ===')
print(f'TextVQA ANLS: {t[\"textvqa_anls\"]}')
"
```

샘플 예측 확인:
```bash
python3 -c "
import json
with open('results/phase0_korean.json') as f:
    d = json.load(f)
for r in d['ko_details'][:5]:
    print('GT  :', r['gt'])
    print('PRED:', r['pred'][:80])
    print('ANLS:', r['anls'])
    print()
"
```

---

## 6. 트러블슈팅

### image_processor가 None → AttributeError
```
AttributeError: 'NoneType' object has no attribute 'image_mean'
```
→ `model_name`에 `'llava'`가 없으면 vision tower를 로드하지 않음.  
→ **해결**: 스크립트에서 `model_name = "llava_fastvlm"` 으로 강제 지정.

### 모델 출력 뒤에 `<` 문자들이 붙음
→ Qwen2 종료 토큰 `<|im_end|>` 가 `skip_special_tokens=True` 로 완전히 제거되지 않는 경우.  
→ **해결**: `clean_pred()` 함수로 후처리.

### TextVQA ANLS가 비정상적으로 낮음
→ 모델이 답 뒤에 "unanswerable", "The image shows..." 등 불필요한 설명을 추가하는 경우.  
→ **해결**: 첫 줄(`pred.split('\n')[0]`)만 ANLS 계산에 사용.

---

## 7. Phase 0 결과 (베이스라인)

| 평가 | 모델 | 샘플 수 | ANLS |
|------|------|---------|------|
| 한국어 질문 (Korean Q) | FastVLM-1.5B baseline | 2,151 | **0.0000** |
| 영어 질문 (English Q) | FastVLM-1.5B baseline | 2,151 | **0.0000** |
| TextVQA | FastVLM-1.5B baseline | 5,000 | **0.8491** |

### 관찰된 실패 패턴 (5개 샘플 기준)

| 패턴 | 예시 | 비율 |
|------|------|------|
| 이미지 영어 설명 | GT: 제일사진관 → PRED: "The image depicts..." | ~40% |
| 틀린 한글 출력 | GT: 토끼정 → PRED: "전원고기" | ~40% |
| 영어 번역 출력 | GT: 쉬즈네일뷰티스쿨 → PRED: "SHE'S NAIL BEAUTY SCHOOL" | ~20% |

→ **결론**: FastVLM-1.5B는 파인튜닝 전 한국어 간판 텍스트를 사실상 인식하지 못함.  
→ Vision Encoder(FastViTHD)가 영어 중심 데이터로 사전학습되어 한글 자모가 OOD임을 수치로 확인.

---

## 8. 다음 단계

Phase 0 완료 후 → **Phase 1: Vision LoRA 학습** (`phase1.md` 참고)
