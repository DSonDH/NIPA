import os
import requests
import tarfile

# 저장할 경로 및 파일 이름 설정
download_url = "http://orca.science.oregonstate.edu/data/1x2/8day/vgpm.r2022.v.chl.v.sst/hdf/vgpm.v.2024.tar"
save_directory = "/home/cmk/share/jcia/npp/vgpm/nc"
tar_file_path = os.path.join(save_directory, "vgpm.v.2024.tar")

# 디렉토리 존재 확인 및 생성
os.makedirs(save_directory, exist_ok=True)

# 파일 다운로드 함수
def download_tar_file(url, save_path):
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()  # HTTP 오류 발생 시 예외 처리

        with open(save_path, 'wb') as file:
            for chunk in response.iter_content(chunk_size=1024*1024):  # 1MB씩 다운로드
                file.write(chunk)
        print(f"Downloaded tar file and saved to: {save_path}")
    except requests.exceptions.HTTPError as err:
        print(f"HTTP error occurred: {err}")
    except Exception as err:
        print(f"Error occurred: {err}")

# 압축 해제 함수
def extract_tar_file(tar_path, extract_path):
    try:
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(path=extract_path)
        print(f"Extracted tar file to: {extract_path}")
    except Exception as err:
        print(f"Error extracting tar file: {err}")

# tar 파일 삭제 함수
def delete_tar_file(tar_path):
    try:
        os.remove(tar_path)
        print(f"Deleted tar file: {tar_path}")
    except OSError as err:
        print(f"Error deleting tar file: {err}")

# 메인 실행 코드
if __name__ == "__main__":
    # 1. tar 파일 다운로드
    download_tar_file(download_url, tar_file_path)

    # 2. 압축 해제
    extract_tar_file(tar_file_path, save_directory)

    # 3. 원본 tar 파일 삭제
    delete_tar_file(tar_file_path)
