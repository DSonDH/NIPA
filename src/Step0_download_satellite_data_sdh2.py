import os
import pandas as pd

sensor = "MODIS"  # VIIRS,MODIS
prod = "KD490"  # PAR, KD490, POC

start_dt = "20190101"
end_dt = "20231231"

user = "gmlwns131"

password = "UST21@heejun@"

prod_dict = {"KD490": "KD", "PAR": "PAR", "POC": "POC"}

dt_list = pd.date_range(start_dt, end_dt, freq="1d")

if prod == "KD490":
    prod_alias = "Kd_490"
elif prod == "PAR":
    prod_alias = "par"
elif prod == "POC":
    prod_alias = "poc"

for cnt_dt in dt_list:

    if os.path.exists(
        f"./data//test/{prod}/{cnt_dt.year}/AQUA_MODIS.{cnt_dt.strftime('%Y%m%d')}.L3m.DAY.{prod_dict[prod]}.{prod_alias}.4km.nc"
    ):
        continue

    if sensor == "MODIS":
        url = f'https://oceandata.sci.gsfc.nasa.gov/getfile/AQUA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.{prod_dict[prod]}.{prod_alias}.4km.nc'
    elif sensor == "VIIRS":
        url = f'https://oceandata.sci.gsfc.nasa.gov/getfile/SNPP_VIIRS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.{prod_dict[prod]}.{prod_alias}.4km.nc'

    # 저장할 디렉토리와 파일 이름 설정
    output_directory = f"./data//test/{prod}/{cnt_dt.year}"
    os.makedirs(output_directory, exist_ok=True)

    output_file = url.split("/")[-1]
    output_path = f"{output_directory}/{output_file}"

    # HTTP 요청으로 파일 다운로드
    os.system(
        f"wget --user={user} --password={password} --auth-no-challenge=on -O {output_path} {url}"
    )
