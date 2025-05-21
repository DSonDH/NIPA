from 24/09/24
written by Doo-Hwan Son
source codes by Hee-Jun Kim, Min-ki Chun and Doo-Hwan Son

# 전남어장 (work of UST21)

1. 2024년 (1차년도) : 클로로필-a 예측 모델 구축
2. 2025년 (2차년도) : 클로로필-a 예측 모델 성능 달성, 1차생산량 예측 모델 구축
3. 2026년 (3차년도) : 클로로필-a 1차생산량 모델 성능 달성, 용존산소 예측 모델 구축

# project structure
1. conf 
configure for all works

2. data
raw or processed data locate here

3. outputs
output log, model, meta files are here

4. results
statistical analysis results, visualization images, 
and performance csv files are here

5. src
all python source codes are here

# Steps
step 0. Environment setting
```
conda create -n nipa python==3.9
conda activate nipa
pip install -r requirements.txt
```

## 용어 정리
  *

## What I've done:
  - 

## TODO:
  chla예측에는 NPP포함 안함!
  chla, KD490, PAR, POC, SST 불러와서 (메모리 부족하겠지만)
  데이터셋 X 구성하고, (결측이면?)
  y도 구성하고 (결측이면?)
  class weight policy도 설정하고
  학습 수행
  validation, test 로직 수정하기

  chla예측에는 NPP포함 안됬지만, 과거 NPP도 포함하도록
  1차생산량(NPP) 이미지 전처리 하고
  1차생산량 입력자료세팅하고
  학습 모델 구현 및 로직 수정

