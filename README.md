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
  - chla 학습 (1, 3, 5일 예측) using MogaNet 완료
  - NPP 예측모델 설계 완료
    - NPP입력자료 간격이 이상함. 연초에 시작해서 8일 간격임 --> 연말~연초 경계에서 sampling로직이 이상하게 적용됨. 그러나 일단 샘플링 로직을 바꾸지 않고 그냥가기로 함. 즉, 연초 샘플들은 시간간격이 더 조밀하고 even하지 않음. (바꾸려면 데이터 lagging처리하는 특화해양예보사업 코드 방식의 매우 장황한 프로그래밍 필요함)

## TODO:
  * Nan 처리 시 발생하는 이슈들 
  !!! 현업화에서는 미래 chla에 대한 정답이 없으니깐 nan처리를 할수가 없음
  그렇다면, 현재(lag00)을 기준으로 nan처리를 해 ?
  그렇다면 현재가 구름 잔뜩 껴서 nan이 많으면 예측도 쓰레기가 되버림
  아예 nan처리 안하는게 오히려 적절해보임
  

