# 스마트 창고 출고 지연 예측

창고 레이아웃과 로봇 상태, 주문 유입으로 출고 지연을 예측했습니다.

## 1. 팀 소개

DACON 4월 대회

| [노진산](https://github.com/jinsan02) |
|---|
| 레이아웃·로봇 상태 특성과 제출 모델 실험 |

## 2. 프로젝트 개요

같은 주문량이어도 면적이나 가동 로봇 수가 다르면 상황이 달라집니다.  
혼잡과 배터리 관련 변수를 함께 살폈습니다.  
변수 수를 늘린 뒤 중요도 기준으로 다시 줄이는 과정도 비교했습니다.

**목표** 학습에 쓸 특성을 고르고 여러 시드의 예측을 제출 파일로 합칩니다.

## 3. 기술 스택

<img src="https://raw.githubusercontent.com/tandpfun/skill-icons/main/icons/Python-Dark.svg" height="28" alt=""> **Python** <img src="https://raw.githubusercontent.com/microsoft/LightGBM/master/docs/logo/LightGBM_logo_black_text.svg" height="28" alt=""> **LightGBM** <img src="https://raw.githubusercontent.com/catboost/catboost/master/logo/catboost.png" height="28" alt=""> **CatBoost**

## 4. WBS

| 작업 | 산출물 |
|---|---|
| 탐색 분석 | [src/eda_visualize.py](https://github.com/jinsan02/26_04_monthly_dacon/blob/e0fd5e316bf41b7021f21776e4bf4d0fbc6c687a/src/eda_visualize.py) |
| 중요도 비교 | [src/report_importance.py](https://github.com/jinsan02/26_04_monthly_dacon/blob/e0fd5e316bf41b7021f21776e4bf4d0fbc6c687a/src/report_importance.py) |
| 최종 제출 모델 | [src/baseline_lightgbm_v10.py](https://github.com/jinsan02/26_04_monthly_dacon/blob/e0fd5e316bf41b7021f21776e4bf4d0fbc6c687a/src/baseline_lightgbm_v10.py) |

## 5. 요구사항 명세

최종 제출에 사용한 버전과 입력 형식을 특정할 수 있어야 합니다.

[저장소 이슈 목록](https://github.com/jinsan02/26_04_monthly_dacon/issues) · [구현 근거](https://github.com/jinsan02/26_04_monthly_dacon/blob/e0fd5e316bf41b7021f21776e4bf4d0fbc6c687a/src/baseline_lightgbm_v10.py)

## 6. 데이터 구조

```mermaid
flowchart LR
    N0["창고와 로봇 기록"] --> N1["레이아웃·주문 특성"] --> N2["예측"] --> N3["제출 행"]
```

[Wiki · 데이터 구조](https://github.com/jinsan02/26_04_monthly_dacon/wiki/Portfolio-Guide#데이터-구조)

## 7. 주요 프로시저

```mermaid
flowchart LR
    N0["창고·로봇 기록"] --> N1["파생 변수"] --> N2["LightGBM"] --> N3["제출 파일"]
```

[Wiki · 기능 하나의 데이터 흐름](https://github.com/jinsan02/26_04_monthly_dacon/wiki/Portfolio-Guide#데이터-흐름)

## 8. 수행 결과

마지막 제출은 v10 LightGBM 3시드 앙상블이며 최종 424위/607팀입니다. 창고 운영 효과를 측정한 결과는 없습니다.

[기존 상세 문서](https://github.com/jinsan02/26_04_monthly_dacon/blob/e0fd5e316bf41b7021f21776e4bf4d0fbc6c687a/README.md)

## 9. 회고

주문량이 같아도 창고 면적과 가동 중인 로봇 수에 따라 혼잡한 정도는 달라질 수 있습니다.  
레이아웃과 로봇 상태를 함께 나타내는 변수를 만들고, 중요도가 높은 특성을 골라 다시 학습했습니다.  
이 결과가 보여 주는 것은 지연 예측에 쓰인 신호까지이며, 어떤 현장 조치가 지연을 줄일지는 별도로 검증해야 합니다.
