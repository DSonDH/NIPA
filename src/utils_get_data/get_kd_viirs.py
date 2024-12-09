import os
import requests
from datetime import datetime, timedelta


# overriding requests.Session.rebuild_auth to maintain headers when redirected
class SessionWithHeaderRedirection(requests.Session):
    AUTH_HOST = "urs.earthdata.nasa.gov"

    def __init__(self, username, password):
        super().__init__()
        self.auth = (username, password)

    # Overrides from the library to keep headers when redirected to or from
    # the NASA auth host.
    def rebuild_auth(self, prepared_request, response):
        headers = prepared_request.headers
        url = prepared_request.url

        if "Authorization" in headers:
            original_parsed = requests.utils.urlparse(response.request.url)
            redirect_parsed = requests.utils.urlparse(url)

            if (
                (original_parsed.hostname != redirect_parsed.hostname)
                and redirect_parsed.hostname != self.AUTH_HOST
                and original_parsed.hostname != self.AUTH_HOST
            ):
                del headers["Authorization"]
        return


# Earthdata 계정 정보
username = "cna81136"
password = "Cmk456852!!!"

# 기본 저장 경로 설정
nc_base_directory = "/home/cmk/share/jcia/kd490/viirs/nc"
png_base_directory = "/home/cmk/share/jcia/kd490/viirs/png"


# 파일을 다운로드하고 저장하는 함수
def download_file(session, url, save_path):
    try:
        # 요청 생성 및 파일 다운로드
        response = session.get(url, stream=True)
        response.raise_for_status()  # HTTP 오류 발생 시 예외 발생

        # 파일 쓰기
        with open(save_path, "wb") as file:
            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):  # 1MB씩 다운로드
                file.write(chunk)
        print(f"Downloaded and saved: {save_path}")

    except requests.exceptions.HTTPError as e:
        print(f"Failed to download: {url}, HTTPError: {e}")
    except requests.exceptions.RequestException as e:
        print(f"Failed to download: {url}, Error: {e}")


# 날짜 기반으로 Kd_490 nc 파일과 이미지를 다운로드하는 함수
def download_kd490_files_for_date(session, date):
    year = date.strftime("%Y")
    month_day = date.strftime("%m%d")

    # nc 파일 URL과 저장 경로 설정
    nc_url = f"https://oceandata.sci.gsfc.nasa.gov/cgi/getfile/SNPP_VIIRS.{year}{month_day}.L3m.DAY.KD.Kd_490.4km.NRT.nc"
    nc_url_backup = f"https://oceandata.sci.gsfc.nasa.gov/cgi/getfile/SNPP_VIIRS.{year}{month_day}.L3m.DAY.KD.Kd_490.4km.nc"  # 대체 URL
    nc_save_directory = os.path.join(nc_base_directory, year)
    os.makedirs(nc_save_directory, exist_ok=True)
    nc_save_path = os.path.join(
        nc_save_directory, f"SNPP_VIIRS.{year}{month_day}.L3m.DAY.KD.Kd_490.4km.nc"
    )

    # 이미지 파일 URL과 저장 경로 설정
    png_url = f"https://oceancolor.gsfc.nasa.gov/showimages/VIIRS/IMAGES/KD/L3/{year}/{month_day}/SNPP_VIIRS.{year}{month_day}.L3m.DAY.KD.Kd_490.4km.NRT.nc.png"
    png_url_backup = f"https://oceancolor.gsfc.nasa.gov/showimages/VIIRS/IMAGES/KD/L3/{year}/{month_day}/SNPP_VIIRS.{year}{month_day}.L3m.DAY.KD.Kd_490.4km.nc.png"  # 대체 URL
    png_save_directory = os.path.join(png_base_directory, year)
    os.makedirs(png_save_directory, exist_ok=True)
    png_save_path = os.path.join(
        png_save_directory, f"SNPP_VIIRS.{year}{month_day}.L3m.DAY.KD.Kd_490.4km.nc.png"
    )

    # nc 파일 다운로드 시도
    if not download_file(session, nc_url, nc_save_path):
        print("Primary nc URL failed, trying backup URL...")
        if not download_file(session, nc_url_backup, nc_save_path):
            print(f"Both nc URL attempts failed for {date.strftime('%Y-%m-%d')}")

    # png 파일 다운로드 시도
    if not download_file(session, png_url, png_save_path):
        print("Primary png URL failed, trying backup URL...")
        if not download_file(session, png_url_backup, png_save_path):
            print(f"Both png URL attempts failed for {date.strftime('%Y-%m-%d')}")


# 지정된 날짜 범위 동안 파일을 다운로드
def download_kd490_files_for_range(session, start_date, end_date):
    current_date = start_date
    while current_date <= end_date:
        print(f"Downloading files for {current_date.strftime('%Y-%m-%d')}")
        download_kd490_files_for_date(session, current_date)
        current_date += timedelta(days=1)


# 메인 실행 코드
if __name__ == "__main__":
    # Earthdata 로그인 세션 설정
    session = SessionWithHeaderRedirection(username, password)

    # 2024년 1월 1일부터 2024년 9월 7일까지 파일 다운로드
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 9, 7)

    download_kd490_files_for_range(session, start_date, end_date)
