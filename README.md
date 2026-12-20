# 저비트 Vision Transformer의 양자화 성능 개선

**이성현 · 산업공학종합설계**　[최종보고서](최종보고서_이성현.pdf)

DeiT-Tiny에 2비트 가중치와 3비트 활성화를 적용할 때 어떤 표본을 고르고 어떤 오차를 줄여야 하는지 비교했다. 중간 출력의 오차가 작아진 경우에도 분류 정확도가 낮아지는 사례가 있었다. 같은 모델과 비트 폭에서 한 조건씩 바꾼 비교를 중심으로 정리했다.

| 비교 | 결과 | 확인할 표 |
| --- | --- | --- |
| AdaLog에서 Top-Split으로 변경 | 어텐션 NMSE −4.88%, Top-1 −0.094%p | [출력 오차](results/attention/nmse.csv) · [정확도](results/attention/top_split.csv) |
| W2A3에서 α=0.2로 고정하고 PCFO 적용 | 45.634% → 46.314%, 아홉 후보의 개선 폭 중앙값 +0.270%p | [단계별 변화](results/pcfo/combined.csv) · [후보 전체](results/pcfo/search.csv) |
| LayerNorm 출력 한 곳만 A3로 바꾸고 채널별 스케일 적용 | 첫 블록 +4.350%p, 마지막 블록 +0.378%p | [시드별 정확도](results/layernorm/accuracy.csv) · [정오 집계](results/layernorm/paired.csv) |

## 결과 확인

압축을 풀고 이 문서가 있는 폴더에서 Python 3.11로 실행한다. 두 명령은 외부 패키지나 GPU가 필요 없다.

```bash
python main.py check
python main.py list
```

첫 명령은 결과표에서 차이를 계산하고, 같은 검증 이미지에서 스케일 방식만 바꾼 열을 짝지어 정확도와 정오 전환 수를 대조한다. 두 번째 명령은 실행 가능한 설정 이름을 출력한다. 설정 개수는 실험 횟수를 뜻하지 않는다.

| 보고서 | 실험과 데이터 | 비교 단위 |
| --- | --- | --- |
| 6.1 | [표본 선택](results/sampling/) | fixed는 보정 표본을 고정한 64건이다. nested는 방법별로 1,000장 안에서 128장을 고른 실험의 두 시드 평균과 표본 표준편차다. 시드별 원점수는 남아 있지 않다. |
| 6.2 | [보정](results/calibration/) | size는 DeiT-Tiny W4A4의 예비 비교다. exact_kl은 모델·정밀도 조합별로 무작위 선택을 기준으로 한다. |
| 6.3 | [활성화](results/activation/) | quantizers, transfers, high_bits는 각각 독립된 비교표다. DeiT-S W4A4의 AdaLog는 앞의 두 표에 각각 77.764%, 77.714%로 기재돼 있다. 차이의 원인은 확인되지 않았다. |
| 2.2, 6.3.1–2 | [어텐션](results/attention/) | oracle은 학습 분할 5,000장의 진단이다. 나머지 Top-1은 검증 50,000장이다. delta_counts는 δ=0, 0.25, 0.50, 0.75 순의 층 수다. |
| 6.4 | [블록 재구성](results/reconstruction/) | ratio와 structure는 같은 정밀도의 α=0.5가 기준이다. fitting은 모듈별 지표의 중앙값이다. FAMO는 표 안의 고정 가중치와 비교한다. |
| 6.5–6.6 | [PCFO](results/pcfo/) | control과 cost는 W3A3·W4A4 통제 실험이다. search의 alpha 단계는 45.176%, pcfo 단계는 45.634%가 기준이다. |
| 6.7 | [LayerNorm](results/layernorm/) | seed 3407·3408·3409, 블록 번호 0·11, 텐서·채널 방식을 동일한 검증 이미지에서 비교했다. |

Top-1과 Top-5는 % 단위이고, pp는 퍼센트포인트다. DeiT-T와 DeiT-S는 각각 Tiny와 Small이다. oracle의 ci_excludes_zero는 대응 부트스트랩 95% 구간에서 0이 제외되면 1이다. 빈칸은 해당 정보가 없는 경우다.

## 데이터와 실행 환경

Linux와 Python 3.11에서 확인했다. [ImageNet-1K](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)는 [Kaggle 배포본](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data) 등 접근 권한이 있는 경로에서 준비한다. train과 val 아래에 클래스별 WNID 폴더를 둔다. 학습 1,281,167장과 검증 50,000장으로 구성되며 클래스 매핑은 WNID 이름순이다. 원본 이미지와 가중치는 별도 입력이다.

```text
data/imagenet/train/<WNID>/<image>.JPEG
data/imagenet/val/<WNID>/<image>.JPEG
weights/deit_tiny_patch16_224-a1311bcf.pth
```

가중치는 실험하는 모델만 준비한다. [DeiT-Tiny](https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth), [DeiT-Small](https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth), [Swin-Tiny](https://github.com/microsoft/Swin-Transformer)의 파일명은 [dataset.py](src/dataset.py)에서 확인할 수 있다. 다른 폴더를 쓰면 VIT_WEIGHTS 환경 변수로 가중치 폴더를 지정한다.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py smoke final-alpha-0p2 final-pcfo-best
```

smoke는 합성 이미지와 무작위 초기화 모델로 두 모듈의 실행 흐름만 검사한다. 실제 모델 평가는 다음 명령을 사용한다.

### LayerNorm 실측과 대조

```bash
python main.py layernorm --data-root data/imagenet --device cuda:0 --output runs/layernorm
python main.py check --rerun runs/layernorm
```

[측정 설정](results/layernorm/setting.json)은 A100, PyTorch 2.6.0+cu124, timm 1.0.14, 배치 128이다. 가중치와 나머지 연산은 FP32로 고정하고 norm1 출력 한 곳에만 3비트 양자화를 모의 적용한다. [보정 목록](results/layernorm/calibration.csv)의 상대 경로와 파일명 정렬 순서가 달라지면 선택되는 이미지도 달라질 수 있다.

[정오표](results/layernorm/correctness.csv)는 이미지마다 FP와 12개 조건을 한 행에 묶고 행 순서를 섞었다. 1은 정답, 0은 오답이다. 원시 예측 파일은 실행 폴더에만 저장한다. [반복 평가](results/layernorm/repeat.json)의 해시는 해당 파일을 대조하는 용도다. 같은 환경에서 두 실행의 650,000개 예측이 일치했다. 다른 환경에서는 파일명, 부동소수점 연산이나 전처리 차이로 엄격한 일치 검사를 통과하지 못할 수 있다.

### 저비트 양자화 실험

```bash
python main.py run final-alpha-0p2 final-pcfo-best --device cuda:0
python main.py run coreset-deit-tiny-w2a3-n1000-classwise --seed 3408
python main.py run exact-kl-deit-tiny-w2a3-global exact-kl-deit-tiny-w2a3-kl-mixed
python main.py run adalog-plus-deit-tiny-w2a3-adalog adalog-plus-deit-tiny-w2a3-adalog-plus
```

[설정](configs/experiments.json)에는 [공통 기본값](src/profiles.py)에서 바꾸는 항목을 적었다. 개별 측정값과 설정, 표본 목록, 체크포인트는 runs 아래에 저장한다. 동일 설정의 완료 결과는 재사용하므로 독립 실행에는 새 --output 경로를 지정한다. --steps로 반복 수를 변경하면 보고서와 조건이 달라진다. Gate는 별도로 고른 256장의 순위 상관을 진단한다. 지정한 PCFO 조건은 Gate 판정과 함께 평가하므로 실패한 조건도 검토할 수 있다.

## 자료 출처와 재현 범위

- 6.1–6.6절은 이성현 (2026), 「저비트 ViT PTQ 성능 향상을 위한 통합적 탐색」의 실험표와 측정 자료를 재분석했다. PCFO 후보별 정확도는 발표 표에 보고된 값이다. 연구보고서에서도 최고값 46.314%와 +0.680%p를 확인했다. 단일 시드이고 검증 세트에서 최고 후보를 골랐다. 6.7절은 종합설계에서 직접 측정하고 통합 코드로 재검증했다.
- 표본 목록과 체크포인트가 모두 남아 있지 않은 저비트 실험에는 방법을 재구현했다. 이 코드로 W2A3 전체 탐색을 다시 실행해 같은 정확도를 얻었는지는 확인하지 못했다. 결과표는 학습이나 모델 추론의 입력으로 사용하지 않는다.
- 재구현에서는 클래스별 후보를 최대 32장으로 제한하고 기하학적 선택은 정규화된 분류 직전 특징을 쓴다. 국소 오차 선택은 모듈별 오차의 백분위 순위를 평균한다. Exact-KL은 독립 보정 표본으로 점수를 구하고 1,024장 내부에서 128장을 고른다. 혼합 비율은 낮은 구간부터 43·42·43장이다.
- AdaLog+는 전체 코드 수를 고정하고 가장 작은 양의 코드를 최상단 간격에 재배치하는 규칙을 가정했다. Large 구간의 정확한 경계가 없어 restore-l-region은 --large-threshold를 직접 지정한 민감도 실험으로만 실행한다. 이 구간은 상위 1%와 다르다. 세부 구간별 복원 등 표에만 있는 진단은 원표 인용이다.
- 공개 방법의 출처는 [LS-ViT](https://github.com/hhh7748/LS-ViT), [AdaLog](https://github.com/GoatWu/AdaLog), [FIMA-Q](https://github.com/ShiheWang/FIMA-Q)와 보고서 9절에 정리했다. LS-ViT의 [Apache License 2.0](LICENSE-LS-ViT)을 함께 제공한다.
