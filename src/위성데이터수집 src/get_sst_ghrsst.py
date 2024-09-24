import os
from datetime import datetime, timedelta
import requests

# overriding requests.Session.rebuild_auth to maintain headers when redirected
class SessionWithHeaderRedirection(requests.Session):
    AUTH_HOST = 'urs.earthdata.nasa.gov'

    def __init__(self, username, password):
        super().__init__()
        self.auth = (username, password)

    # Overrides to keep headers when redirected to or from the NASA auth host.
    def rebuild_auth(self, prepared_request, response):
        headers = prepared_request.headers
        url = prepared_request.url

        if 'Authorization' in headers:
            original_parsed = requests.utils.urlparse(response.request.url)
            redirect_parsed = requests.utils.urlparse(url)

            if (original_parsed.hostname != redirect_parsed.hostname) and \
               redirect_parsed.hostname != self.AUTH_HOST and \
               original_parsed.hostname != self.AUTH_HOST:
                del headers['Authorization']
        return

# 사용자 정보 및 경로 설정
username = "cna81136"
password = "Cmk456852!!!"
base_url = "https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-protected/MUR-JPL-L4-GLOB-v4.1/"
output_dir = "/home/cmk/share/jcia/sst/2024/"

# 날짜 범위 설정
start_date = datetime(2024, 1, 1)
end_date = datetime(2024, 9, 9)

# 디렉토리 생성 (없으면 생성)
os.makedirs(output_dir, exist_ok=True)

# 세션 생성
session = SessionWithHeaderRedirection(username, password)

# 날짜 범위 내의 데이터를 다운로드
current_date = start_date
while current_date <= end_date:
    # 날짜 형식을 맞춰서 파일명 생성 (시간은 항상 09시 고정)
    date_str = current_date.strftime('%Y%m%d') + '090000'
    file_name = f"{date_str}-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1.nc"
    url = base_url + file_name

    # 저장할 파일 경로
    output_file = os.path.join(output_dir, file_name)

    # 파일이 이미 존재하는지 확인
    if os.path.isfile(output_file):
        print(f"이미 존재하는 파일입니다: {file_name}")
    else:
        print(f"파일 다운로드 중: {file_name}")
        try:
            # 세션을 사용하여 파일 다운로드
            response = session.get(url, stream=True)

            # 상태 코드 확인
            response.raise_for_status()

            # 파일 저장
            with open(output_file, 'wb') as fd:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    fd.write(chunk)

            print(f"다운로드 완료: {file_name}")
        except requests.exceptions.HTTPError as e:
            print(f"다운로드 실패: {file_name}, 에러: {e}")

    # 다음 날짜로 이동 (하루 증가)
    current_date += timedelta(days=1)

print("모든 파일 다운로드 완료.")
