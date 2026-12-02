# SSAFY AI 대회 15-2 · 이미지 4지선다 VQA

이미지를 보고 4지선다 질문에 답하는 SSAFY 내부 Kaggle 대회 기록입니다. Qwen3-VL을 LoRA로 파인튜닝해 Public 점수를 0.93180까지 올렸습니다.

| | |
|---|---|
| 대회 | SSAFY AI 과정 내부 Kaggle 대회 `2026-ssafy-ai-15-2` (비공개) |
| 기간 | 2026-04-03 ~ 04-05 (노트북 작성일 기준) |
| 참가 | 팀 참가. 이 저장소의 노트북 6개는 모두 제가 작성하고 실행했습니다. |
| 환경 | Google Colab, A100 40GB |
| 결과 | 최고 Public **0.93180**. 중간 기록은 18위(0.928)이고, 최종 순위는 남아 있지 않습니다. |

## 내가 한 일

SSAFY가 준 베이스라인에서 시작해 실험 6번으로 추론·학습·앙상블 방식을 바꿨습니다.

- 텍스트를 생성해 파싱하던 추론을 **a/b/c/d 토큰 logit 비교**로 바꿨습니다.
- 선택지 순서를 네 번 돌려 점수를 합치는 **회전 TTA**로 위치 편향을 줄였습니다.
- 정답 토큰에만 loss를 거는 **answer-only loss**로 학습했습니다.
- 에폭별 체크포인트를 저장하고 **가중 앙상블**(2에폭 ×1.5 + 3에폭 ×1.0)로 최고 점수를 냈습니다.
- 대회가 끝난 뒤 노트북을 다시 보며 **검증셋 누수 버그**를 찾았습니다. 아래 [회고](#회고-다시-보니-보인-버그-2026-12)에 정리했습니다.

## 문제

이미지 1장, 질문, 선택지 4개를 받아 정답 문자 하나(a~d)를 맞히는 문제입니다.

- 데이터: 학습 5,073개, 테스트 5,074개. 컬럼은 `id, path, question, a, b, c, d, answer`입니다.
- 정답 분포는 a~d가 거의 같습니다.
- 대회 데이터는 재배포할 수 없어서 저장소에 넣지 않았습니다.

## 실험 기록

점수는 노트북의 메모와 출력에 남은 값만 적었습니다. 칸이 비어 있으면 기록이 없다는 뜻입니다.

| # | 바꾼 것 | 검증 | Public |
|---|---|---|---|
| 01 | 베이스라인 → Qwen3-VL-8B, 4bit(NF4), LoRA r=32, 3에폭 | val loss 0.134 | |
| 02 | 5에폭, "먼저 묘사하고 고르라"는 프롬프트 | val loss가 2에폭부터 오름 (0.31 → 0.47) | 실패: 예측 5,074개가 전부 `d` |
| 03 | Unsloth + Qwen3-VL-4B, 전체 데이터, logit 추론, 회전 TTA ×4, answer-only loss | 0.988 | 0.928 |
| 04 | 검증 20%, LoRA r=16, 체크포인트 앙상블, 확신 낮은 25개만 CoT 재추론 | 0.981 | |
| 05 | 2·3에폭 가중 앙상블, Qwen3 thinking 모드 | | 2에폭 단독 0.92865 · 앙상블 **0.93180** · 앙상블+thinking 0.93023 |
| 06 | warmup 뒤 LR 고정 시도, 300스텝마다 검증해 최적 체크포인트 저장 | 0.890 | |

03~06의 검증 점수는 누수 때문에 부풀려져 있습니다([회고 1](#1-검증셋의-79925가-학습에도-들어가-있었습니다)).

## 핵심 기법

### 1. 텍스트 생성 대신 logit 비교

선택지 토큰 4개의 확률만 비교해서, 답이 항상 a~d 중 하나로 나오고 확률까지 함께 얻도록 했습니다.

01·02는 `generate()`로 만든 텍스트에서 정답 문자를 파싱했습니다. 03부터는 마지막 위치에서 a/b/c/d 토큰의 logit만 꺼내 softmax합니다. 이렇게 얻은 확률을 TTA, 앙상블, 확신도 계산에 그대로 썼습니다. 생성 단계가 없어 추론도 빨라졌습니다.

```python
logits = model(**inputs).logits[0, -1, :]
probs  = F.softmax(logits[[id_a, id_b, id_c, id_d]], dim=0)
```

### 2. 선택지 회전 TTA

선택지 순서를 네 번 돌려 추론하고, 각 확률을 원래 위치로 되돌려 더합니다. 모델이 특정 위치를 선호하는 편향을 줄이려는 방법입니다.

```python
for rot in range(4):
    rotated = choices[rot:] + choices[:rot]
    probs = logit_predict(build_prompt(question, *rotated))
    for k, p in enumerate(probs):
        score[(k + rot) % 4] += p
```

### 3. thinking 모드는 점수를 떨어뜨렸습니다

Qwen3의 thinking 모드를 켜자 0.93180이 0.93023으로 떨어졌습니다. 모델을 "글자 하나만 바로 출력"하도록 파인튜닝해서, 긴 추론 형식과 맞지 않았던 것으로 보입니다. 테스트 5개 중 4개에서 logit 예측과 달랐고, thinking 쪽 답은 5개 모두 `d`였습니다.

## 회고: 다시 보니 보인 버그 (2026-12)

대회 중에는 "검증 0.98, 테스트 0.93"의 차이를 LR 스케줄 탓으로 봤습니다. 다시 확인해 보니 검증 데이터가 학습 데이터에 섞여 있었습니다.

### 1. 검증셋의 79~92.5%가 학습에도 들어가 있었습니다

`reset_index`를 먼저 하면서 원래 행 번호가 사라졌습니다. 그 결과 `drop`은 검증 샘플이 아니라 맨 앞 n행을 지웠습니다.

```python
# 03·04·06 노트북
val_df       = train_df.sample(n=val_n, random_state=42).reset_index(drop=True)
train_df_fit = train_df.drop(val_df.index)   # 0..n-1행을 지움

# 고친 코드
val_df       = train_df.sample(n=val_n, random_state=42)
train_df_fit = train_df.drop(val_df.index)
```

같은 시드와 크기로 재현해서, 검증 샘플이 학습에도 들어간 비율을 쟀습니다.

| 노트북 | 검증 비율 | 학습에도 있던 검증 샘플 |
|---|---|---|
| 03 | 5% (253개) | 92.5% |
| 06 | 10% (507개) | 88.0% |
| 04 | 20% (1,014개) | 78.7% |

04에서 겹친 78.7%는 거의 다 맞히고(≈1.0) 나머지는 테스트 수준(0.93)이라고 가정해 보면, 0.787 × 1.0 + 0.213 × 0.93 ≈ 0.985입니다. 기록된 검증 점수 0.984와 거의 같습니다.

그래서 검증 점수로 "3에폭이 최고"라고 고른 판단은 근거가 약했습니다. 05에서 2에폭에 더 큰 가중치를 준 앙상블이 오히려 최고 점수를 냈습니다.

### 2. "LR 고정" 설정이 LR을 0으로 만들었습니다

06에서 `get_linear_schedule_with_warmup`의 전체 스텝 수를 warmup의 두 배로 줬습니다. warmup이 끝나면 LR이 고정될 것이라 생각했지만, 실제로는 34스텝부터 줄어들어 68스텝에서 0이 됐습니다. 그래서 1,142스텝 중 학습된 것은 약 68스텝뿐이고, 로그에도 `lr=0.00e+00`이 찍혀 있습니다. 원래 의도대로라면 `get_constant_schedule_with_warmup`을 썼어야 합니다.

### 3. label smoothing은 설정만 있었습니다

04에서 `label_smoothing=0.1`을 설정했지만 loss 계산에 전달되지 않아 실제로는 적용되지 않았습니다.

**배운 점**: 검증 점수를 믿기 전에 검증셋부터 확인합니다. `assert not val_ids & train_ids` 한 줄이면 1번을 대회 중에 잡을 수 있었습니다.

## 저장소 구조

노트북은 실행했을 때의 코드, 메모, 출력을 그대로 두었습니다.

| 파일 | 원래 이름 |
|---|---|
| `notebooks/01_baseline_qwen3vl8b_lora.ipynb` | 업그레이드버전_주연.ipynb |
| `notebooks/02_baseline_5ep_prompt.ipynb` | 테무산AI_에폭5,프롬프트 변경.ipynb |
| `notebooks/03_unsloth_logit_tta.ipynb` | competition_final_1.ipynb |
| `notebooks/04_val20_ckpt_ensemble_cot.ipynb` | competition_final_2.ipynb |
| `notebooks/05_ep2_ep3_ensemble_thinking.ipynb` | competition_v3.ipynb |
| `notebooks/06_constant_lr_retrain.ipynb` | competition_v4.ipynb |

01·02는 SSAFY가 준 베이스라인(baseline v3)을 고친 것이고, 03~06은 Unsloth로 새로 짠 파이프라인입니다.
