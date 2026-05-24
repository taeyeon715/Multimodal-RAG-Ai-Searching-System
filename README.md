# Cooking Shorts Multimodal Search

Colab + Qdrant Cloud + Gradio 기반의 한국 요리 쇼츠 멀티모달 검색 데모입니다.

이 프로젝트는 수집한 요리 쇼츠를 장면 단위로 나누고, 텍스트 검색과 이미지 검색을 함께 사용해 사용자가 원하는 영상 또는 특정 조리 장면을 찾는 것을 목표로 합니다.

![Pipeline overview](docs/assets/architecture.svg)

## 프로젝트 개요

요리 쇼츠에는 재료 손질, 양념 투입, 조리 과정, 완성 장면처럼 짧지만 중요한 정보가 작은 시간 구간에 들어 있습니다. 단순히 저장된 영상 목록만으로는 "대파 넣는 장면", "감자조림 영상에서 간장 넣는 부분" 같은 질문에 답하기 어렵습니다.

이 프로젝트는 다음 두 가지 검색을 함께 다룹니다.

- **영상 간 검색**: 전체 쇼츠 컬렉션에서 원하는 요리 영상 또는 관련 장면을 찾습니다.
- **영상 내 검색**: 특정 `video_id` 안에서 사용자가 찾는 조리 장면을 찾습니다.

1차 도메인은 한국 요리 쇼츠입니다. 요리 영상은 조리 순서와 재료 투입 장면이 비교적 명확해, 장면 단위 검색의 필요성을 보여주기 좋습니다.

## 데모 예시

데모는 단일 자연어 검색창 중심으로 동작합니다. 사용자가 직접 `text-only`, `image-only`, `hybrid` 같은 검색 방식을 고르지 않아도 Query Analyzer가 질의 의도를 분석해 검색 전략을 선택합니다.

| 사용자 질의 | 기대 동작 |
| --- | --- |
| `돌솥비빔밥 영상 찾아줘` | 관련 영상 후보를 `video_id` 단위로 보여줍니다. |
| `대파 넣는 장면` | 전체 영상에서 대파를 넣는 장면을 검색합니다. |
| `돌솥비빔밥 영상에서 고추장 넣는 장면` | 먼저 돌솥비빔밥 영상을 찾고, 그 안에서 고추장 투입 장면을 찾습니다. |
| `short_075` + `양념 넣는 장면` | 특정 영상 내부에서만 장면을 검색합니다. |
| `이 영상 재료 정리해줘` | 검색된 장면 context를 기반으로 요약/추천형 답변을 생성할 수 있습니다. |

## YouTube Playlist Pipeline

The project can now build its search dataset directly from this YouTube playlist:

```text
https://www.youtube.com/watch?v=cDzhaHCTlNU&list=PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd
```

The playlist pipeline is:

```text
YouTube playlist URL
  -> playlistItems.list metadata fetch
  -> temporary yt-dlp video download
  -> Whisper ASR timestamped transcript
  -> keyframe extraction per ASR segment
  -> canonical_segments.parquet
  -> Qdrant index
  -> Gradio search with YouTube timestamp iframe preview
```

Temporary mp4 files are deleted after ASR and keyframe extraction by default. The persisted dataset keeps playlist metadata, transcripts, keyframes, and canonical segment rows.

Required Colab Secret:

```text
YOUTUBE_API_KEY
```

Run `notebooks/01_prepare_metadata.ipynb` first. It writes:

```text
MyDrive/
  youtube_playlist_search_dataset/
    frames/
    metadata/playlist_videos.json
    transcripts/

  cooking_mvp_project/
    data/processed/canonical_segments.parquet
```

Then run `02_build_qdrant_index.ipynb` and `03_gradio_demo.ipynb` as before. The notebooks use the Qdrant collection name:

```text
youtube_playlist_segments
```

## 전체 파이프라인

```text
metadata JSON / URL CSV
  -> canonical scene segment metadata
  -> fine-tuned SigLIP2 image embeddings
  -> BGE-M3 text embeddings
  -> Qdrant Cloud index
  -> query analyzer
  -> Gradio search demo
```

Qdrant의 한 point는 하나의 scene segment 또는 대표 keyframe에 대응됩니다. Payload에는 `video_id`, `caption`, 시간 구간, frame path, video path, recipe name, YouTube URL 등이 저장됩니다.

## 검색 구조

### 텍스트 검색

- 모델: `BAAI/bge-m3`
- 기본 입력: `recipe_name + caption`
- 역할: 음성/자막/장면 caption에 드러난 재료, 조리 동작, 요리명을 기반으로 검색합니다.

### 이미지 검색

- base model: `google/siglip2-base-patch16-224`
- adapter: Recipe1M 기반 요리 도메인 LoRA fine-tuning adapter
- 역할: 대표 frame 이미지와 질의 텍스트를 같은 임베딩 공간에서 비교합니다.

### Unified Search

현재 데모의 기본 검색 방식은 unified search입니다.

- 자연어 질의 분석
- 영상 검색 / 장면 검색 / 영상 내 검색 / 복합 검색 구분
- text-image fusion weight 조절
- 특정 `video_id` filter 지원
- 결과 카드, Top-K 표, 대표 frame, clip preview 표시

Query Analyzer는 기본적으로 rule-based analyzer를 안정적인 검색 routing에 사용합니다. Gemini API key가 있으면 모호한 질의, 요약형 질의, 추천형 질의에 LLM을 사용할 수 있고, quota나 서버 오류가 발생하면 rule-based fallback으로 동작합니다.

## Metadata Ablation

현재 영상 간 검색 성능이 수동으로 작성한 `recipe_name`에 얼마나 의존하는지 확인하기 위해 metadata ablation 구조를 추가했습니다.

지원하는 text profile은 다음과 같습니다.

- `manual_recipe`: 수동 recipe metadata와 caption을 함께 사용합니다.
- `caption_only`: text embedding 입력에서 `recipe_name`을 제외하고 caption만 사용합니다.
- `title_caption`: title text와 caption을 함께 사용합니다.
- `auto_metadata`: 향후 자동 생성 metadata와 caption을 함께 사용합니다.

단, unified search는 payload의 `recipe_name`을 reranking에 사용할 수 있으므로, 다음 세 조건을 분리해서 평가합니다.

| 조건 | Text embedding | Recipe boost | 목적 |
| --- | --- | --- | --- |
| `manual_recipe` | `recipe_name` 포함 | on | 현재 성능 기준선 |
| `caption_only` | `recipe_name` 제외 | on | embedding에서는 제거했지만 payload 보정이 있는 조건 |
| `caption_only_no_recipe_boost` | `recipe_name` 제외 | off | 수동 recipe metadata를 ranking에서 제거한 조건 |

이 비교를 통해 자동 metadata 생성이 실제로 필요한지, 필요하다면 어떤 성능 하락을 회복해야 하는지 확인합니다.

자세한 계획은 [docs/metadata_ablation_plan.md](docs/metadata_ablation_plan.md)에 정리되어 있습니다.

## Repository Structure

```text
notebooks/
  01_prepare_metadata.ipynb
  02_build_qdrant_index.ipynb
  03_gradio_demo.ipynb
  04_run_eval.ipynb

src/
  data/        metadata preparation
  models/      BGE-M3 and SigLIP2 encoder wrappers
  index/       Qdrant Cloud indexing
  search/      text/image/hybrid search, query analyzer, unified search
  generation/  optional Gemini answer generation
  ui/          Gradio demo
  eval/        evaluation metrics, runners, metadata ablation

tests/
  lightweight unit tests for ranking and metric helpers

templates/
  evaluation query templates

docs/
  architecture diagram and evaluation notes
```

## Setup

Colab 실행을 기준으로 합니다.

```bash
pip install -r requirements-colab.txt
```

Colab Secrets에는 다음 값을 설정합니다.

```text
QDRANT_URL
QDRANT_API_KEY
GEMINI_API_KEY  # optional
```

선택 설정:

```text
GEMINI_ANALYZER_MODEL=gemini-2.5-flash-lite
QUERY_ANALYZER_MODE=rule
QUERY_ANALYZER_CACHE_PATH=/tmp/query_analyzer_cache.jsonl
```

예상 Google Drive 구조:

```text
MyDrive/
  korean_cooking_shorts_dataset/
    videos/
    frames/
    metadata/
      master_keyframe_dataset2.json
    urls/
      shorts_urls.csv
    siglip2_lora_qv_r16_best/

  cooking_mvp_project/
    data/
      processed/
        canonical_segments.parquet
```

## 실행 방법

처음 전체 파이프라인을 구축할 때는 다음 노트북을 순서대로 실행합니다.

```text
01_prepare_metadata.ipynb
02_build_qdrant_index.ipynb
03_gradio_demo.ipynb
```

이미 Qdrant collection이 만들어져 있다면 데모 실행은 `03_gradio_demo.ipynb`만 실행하면 됩니다.

Gradio 데모는 다음 기능을 포함합니다.

- 통합 자연어 검색
- optional `video_id` 기반 영상 내 검색
- Top-K 결과 표
- 대표 frame gallery
- Top-1 clip preview
- 전체 영상 timestamp preview
- summary 질의에 대한 Gemini 기반 답변 생성
- Analyzer Debug 표시

## Metadata Ablation 실행

수동 recipe metadata 의존도를 평가하려면 다음 명령을 사용합니다.

```bash
python -m src.eval.run_metadata_ablation \
  --segments /content/drive/MyDrive/cooking_mvp_project/data/processed/canonical_segments.parquet \
  --queries templates/retrieval_eval_queries.csv \
  --adapter-path /content/drive/MyDrive/korean_cooking_shorts_dataset/siglip2_lora_qv_r16_best \
  --profiles manual_recipe caption_only \
  --collection-prefix cooking_segments \
  --modes text-only hybrid unified \
  --recreate \
  --output-dir data/eval
```

생성되는 주요 결과 파일:

```text
data/eval/metadata_ablation_eval_summary.csv
data/eval/metadata_ablation_topk_details.csv
data/eval/metadata_ablation_pivot_recall@1.csv
data/eval/metadata_ablation_pivot_mrr.csv
```

가장 중요하게 볼 조건은 `caption_only_no_recipe_boost`입니다. 이 조건이 수동 recipe metadata 없이 검색할 때의 실제 난이도를 보여줍니다.

## 평가 설계

정량 평가는 안정적인 ground truth를 정의할 수 있는 검색 질의에 한정했습니다.

- `recipe`: 원하는 요리 영상을 찾는 질의
- `ingredient_action`: 특정 재료를 넣는 장면
- `cooking_process`: 끓이기, 볶기, 굽기 같은 조리 과정
- `compound`: 특정 요리 영상 안에서 특정 장면을 찾는 질의

`visual_state` 질의는 secondary 분석으로 분리했습니다. 완성 장면, 노릇하게 익은 장면처럼 시각 상태 중심의 질의는 의미는 있지만 정답 정의가 상대적으로 애매해 main score에는 섞지 않습니다.

사용하는 지표:

- Recall@K
- MRR
- scene-level temporal IoU
- video-level hit rate

대표 평가는 다음 네 방식을 비교합니다.

```text
text-only vs image-only vs hybrid vs unified
```

## 현재 평가 결과

현재 대표 평가셋은 main retrieval query 30개와 secondary visual-state query 10개로 구성되어 있습니다.

Main retrieval 결과:

| Mode | Queries | Recall@1 | Recall@5 | MRR | mean best IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| text-only | 30 | 0.467 | 0.700 | 0.578 | 0.600 |
| image-only | 30 | 0.100 | 0.267 | 0.176 | 0.382 |
| hybrid | 30 | 0.400 | 0.667 | 0.532 | 0.567 |
| unified | 30 | 0.567 | 0.767 | 0.650 | 0.508 |

Secondary visual-state 결과:

| Mode | Queries | Recall@1 | Recall@5 | MRR | mean best IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| text-only | 10 | 0.100 | 0.100 | 0.133 | 0.267 |
| image-only | 10 | 0.000 | 0.100 | 0.031 | 0.200 |
| hybrid | 10 | 0.100 | 0.100 | 0.123 | 0.317 |
| unified | 10 | 0.100 | 0.200 | 0.125 | 0.167 |

주요 해석:

- 요리 쇼츠에서는 caption/ASR/OCR 계열 텍스트 신호가 매우 중요합니다.
- 단순 hybrid보다 Query Analyzer 기반 unified search가 실사용 질의에서 더 안정적입니다.
- 특히 compound query에서 두 단계 검색이 효과적이었습니다.
- compound scene merge/reranking과 ingredient lexical bonus 적용 후 unified compound Recall@1은 `0.50`에서 `0.875`로, MRR은 `0.656`에서 `0.875`로 개선되었습니다.
- image-only는 단독 성능이 낮아, 현재 단계에서는 보조 신호로 활용하는 것이 적절합니다.

상세 개선 과정은 [docs/evaluation_iteration_notes.md](docs/evaluation_iteration_notes.md)에 정리되어 있습니다.

## 평가 실행

검색 평가:

```bash
python -m src.eval.run_eval \
  --queries templates/retrieval_eval_queries.csv \
  --adapter-path /path/to/siglip2_lora_qv_r16_best \
  --collection cooking_segments_manual_recipe \
  --output-csv data/eval/retrieval_eval_results.csv \
  --output-topk-csv data/eval/query_topk_details.csv
```

Query Analyzer 평가:

```bash
python -m src.eval.analyzer_eval \
  --queries templates/retrieval_eval_queries.csv \
  --output-csv data/eval/analyzer_eval_results.csv
```

Recipe boost를 끈 unified 평가:

```bash
python -m src.eval.run_eval \
  --queries templates/retrieval_eval_queries.csv \
  --adapter-path /path/to/siglip2_lora_qv_r16_best \
  --collection cooking_segments_caption_only \
  --modes unified \
  --no-recipe-boost \
  --output-csv data/eval/caption_only_no_recipe_boost.csv
```

## 현재 전략

현재 검색 전략은 다음처럼 정리할 수 있습니다.

- 정형 검색 질의는 rule-based Query Analyzer가 안정적으로 처리합니다.
- 복합 질의는 먼저 영상 후보를 찾고, 해당 영상 내부에서 장면을 다시 검색합니다.
- 재료 투입 질의는 텍스트 신호 비중을 높이고, 명시적 재료명이 caption에 있으면 reranking bonus를 줍니다.
- 모호한 질의, 요약형 질의, 추천형 질의는 Gemini 기반 분석/생성으로 확장할 수 있습니다.
- LLM 호출 실패 시에도 rule-based fallback으로 데모가 계속 동작합니다.

## 향후 개선 방향

- YouTube title, ASR, OCR 기반 자동 metadata 생성
- `auto_recipe_name`, `auto_summary`, `ingredient_tags`, `action_tags` 생성
- 수동 `recipe_name` 없이 영상 간 검색 성능 회복
- multi-keyframe embedding
- ASR/OCR time alignment
- visual-state query 전용 평가셋 정교화
- Gradio 데모 UI 안정화 및 발표용 화면 개선

## Notes

- Qdrant Cloud는 재생성 가능한 검색 인덱스로 사용합니다.
- 원본 metadata의 source of truth는 Google Drive의 JSON/CSV/Parquet 파일입니다.
- 영상, frame, adapter, embedding 같은 큰 파일은 GitHub에 올리지 않습니다.
- 인덱싱 노트북은 collection을 재생성할 수 있고, 데모 노트북은 기존 collection을 읽는 방식으로 사용합니다.
