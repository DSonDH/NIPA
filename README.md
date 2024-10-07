from 24/09/24
written by Doo-Hwan Son
source codes by Hee-Jun Kim, Min-ki Chun and Doo-Hwan Son

# 전남어장 (work of UST21)

1. 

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
  - step0_0_check_data_chl.py를 실행할때는 import에서 utils_khj.을 떼야지 돌아가고,  
  interpolate_chl.py를 실행할때는 import에서 utils.khj.을 붙여야지 돌아감. 아직도 python프로젝트 인식 원리를 모르겠음. 정말 한심하다...

  - 학습에 쓸려면 다른 자료들도 재격자화 해야함.
    - 다른 자료들은 대부분 4km spatial resolution이라고 함. GOCI2가 250m니깐 다른 자료들을 쪼개서 linear? 혹은 희준씨가 한 방법을 적용해서 사용하면 됨.

  - temporal resolution은 이미 daily로 통일함

