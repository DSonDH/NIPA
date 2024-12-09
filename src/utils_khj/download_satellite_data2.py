# -*- coding: utf-8 -*-
"""
Created on Mon Dec  9 14:46:13 2024

@author: heejun
"""

import os
import requests
import pandas as pd

sensor = "MODIS"  # VIIRS,MODIS
prod = "Kd_490"  # par, Kd_490, poc

start_dt = "20190101"
end_dt = "20231231"

user = "gmlwns131"
password = "UST21@heejun@"

prod_dict = {"Kd_490": "KD", "par": "PAR", "poc": "POC"}

dt_list = pd.date_range(start_dt, end_dt, freq="1d")

for cnt_dt in dt_list:

    if sensor == "MODIS":
        url = f'https://oceandata.sci.gsfc.nasa.gov/getfile/AQUA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.{prod_dict[prod]}.{prod}.4km.nc'
    elif sensor == "VIIRS":
        url = f'https://oceandata.sci.gsfc.nasa.gov/getfile/SNPP_VIIRS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.{prod_dict[prod]}.{prod}.4km.nc'

    # 저장할 디렉토리와 파일 이름 설정

    output_directory = f"data/test/{prod}/{cnt_dt.year}"
    os.makedirs(output_directory, exist_ok=True)

    output_file = url.split("/")[-1]
    output_path = f"{output_directory}/{output_file}"

    # HTTP 요청으로 파일 다운로드
    response = requests.get(url, auth=(user, password))
    if response.status_code == 200:
        with open(output_path, "wb") as file:
            file.write(response.content)
        print(f"파일이 저장되었습니다: {output_path}")
    else:
        print(f"다운로드 실패: {response.status_code}")
