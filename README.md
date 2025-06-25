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
  1. chla 학습 상태 확인: GT-infer간 공간적인 RMSE분포 그리는 step3코드 작성
  2. 실제랑 GT로 기록된거랑 다름… 어디서 잘못된건지 디버깅 해야함
  3. pp 학습 호환되도록 설정


  chla예측에는 NPP포함 안함!

  chla예측에는 NPP포함 안됬지만, 과거 NPP도 포함하도록
  1차생산량(NPP) 이미지 전처리 하고
  1차생산량 입력자료세팅하고
  
  * Nan 처리 시 발생하는 이슈들 
  !!! 현업화에서는 미래 chla에 대한 정답이 없으니깐 nan처리를 할수가 없음
  그렇다면, 현재(lag00)을 기준으로 nan처리를 해 ?
  그렇다면 현재가 구름 잔뜩 껴서 nan이 많으면 예측도 쓰레기가 되버림
  아예 nan처리 안하는게 오히려 적절해보임
  

