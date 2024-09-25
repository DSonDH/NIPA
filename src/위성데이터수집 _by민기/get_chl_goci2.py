import os
import requests
from datetime import datetime, timedelta


# 파일을 다운로드하고 저장하는 함수
def download_file(url, save_path):
    response = requests.get(url)
    if response.status_code == 200:
        with open(save_path, "wb") as f:
            f.write(response.content)
        print(f"Downloaded and saved: {save_path}")
    else:
        print(f"Failed to download: {url}, Status Code: {response.status_code}")


# UTC 시간을 KST 시간으로 변환하는 함수
def convert_utc_to_kst(date, time_str):
    utc_time = datetime.strptime(time_str, "%H%M%S")
    kst_time = utc_time + timedelta(hours=9)

    # 시간이 다음날로 넘어가는 경우를 고려하여 날짜 반환
    if kst_time.day > utc_time.day:
        date += timedelta(days=1)

    return date, kst_time.strftime("%H%M%S")


# 지정된 날짜와 시간을 기반으로 파일 다운로드 및 저장
def download_nc_files_for_date(date):
    times = [
        "001530",
        "011530",
        "021530",
        "031530",
        "041530",
        "051530",
        "061530",
        "071530",
        "081530",
        "231530",
    ]

    year = date.strftime("%Y")
    month = date.strftime("%m")
    day = date.strftime("%d")

    # 저장할 디렉토리 경로 만들기
    save_directory = os.path.join(base_directory, year, month, day)
    os.makedirs(save_directory, exist_ok=True)

    # 지정된 시간에 맞춰 파일 다운로드 (KST로 변환하여 저장)
    base_url = "https://nosc.go.kr/opendap/GOCI-II/{year}/{month}/{day}/L2/GK2_GC2_L2_{year}{month}{day}_{time}/GK2B_GOCI2_L2_{year}{month}{day}_{time}_LA_S007_Chl.nc"

    for time in times:
        kst_date, kst_time = convert_utc_to_kst(date, time)
        kst_year = kst_date.strftime("%Y")
        kst_month = kst_date.strftime("%m")
        kst_day = kst_date.strftime("%d")

        url = base_url.format(year=year, month=month, day=day, time=time)
        save_directory_kst = os.path.join(
            base_directory, kst_year, kst_month
        )  # kst_day
        os.makedirs(save_directory_kst, exist_ok=True)

        save_path = os.path.join(
            save_directory_kst,
            f"UST21_L3_Merged-Chla-1D_{kst_year}{kst_month}{kst_day}_{kst_time}.nc",
            # f"GK2B_GOCI2_L2_{kst_year}{kst_month}{kst_day}_{kst_time}_LA_S007_Chl.nc",
        )

        download_file(url, save_path)


# 지정된 날짜 범위 동안 파일을 다운로드
def download_nc_files_for_range(start_date, end_date):
    current_date = start_date
    while current_date <= end_date:
        print(f"Downloading files for {current_date.strftime('%Y-%m-%d')}")
        download_nc_files_for_date(current_date)
        current_date += timedelta(days=1)


# 저장할 디렉토리 경로 설정
base_directory = "E:/chlp"

# 2024년 1월 1일부터 2024년 9월 8일까지 파일 다운로드
start_date = datetime(2021, 11, 1)
end_date = datetime(2021, 11, 30)

download_nc_files_for_range(start_date, end_date)
