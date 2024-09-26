import numpy as np


def speckle_removal(chla):
    """
    스펙클 필터링 함수
    아래의 논문을 참조하여 스펙클 제거 함수 생성
    https://www.tandfonline.com/doi/full/10.1080/01431161.2018.1552818
    함수식: (std9/mean9)-(std8-mean8) > 0.1 => speckle이므로 제거
    """

    org_image = chla
    # 앞뒤 패딩추가
    chla = np.pad(chla, (1, 1), "constant", constant_values=-9999)
    chla = np.where(chla == -9999, np.nan, chla)
    # window 벡터 생성
    window = np.lib.stride_tricks.sliding_window_view(chla, (3, 3))
    # mean9,std9,mean8,std8 생성
    mean9 = np.nanmean(window, axis=(2, 3))
    std9 = np.nanstd(window, axis=(2, 3))
    mean8 = (np.nansum(window, axis=(2, 3)) - org_image) / (
        np.sum(~np.isnan(window), axis=(2, 3)) - 1
    )
    std8 = np.sqrt(
        (
            (np.nansum(window**2, axis=(2, 3)) - org_image**2)
            / (np.sum(~np.isnan(window), axis=(2, 3)) - 1)
        )
        - mean8**2
    )
    # std9/mean9 - std8/mean8 > 0.1
    filtered_image = np.where((std9 / mean9) - (std8 / mean8) > 0.1, np.nan, org_image)

    return filtered_image


"""
아래의 논문을 참조하여 공간보간 함수 생성
https://www.sciencedirect.com/science/article/abs/pii/S0034425714002041
# 3X3에서 주변 8개의 평균값을 사용.
# 8개 중에서 2개이상 결측인 경우 보간하지 않음.
"""


# 공간보간 함수
def interpolate_2d(image):
    org_image = image
    # 앞뒤 패딩추가
    image = np.pad(image, (1, 1), "constant", constant_values=-9999)
    image = np.where(image == -9999, np.nan, image)
    # window 벡터 생성
    window = np.lib.stride_tricks.sliding_window_view(image, (3, 3))
    # mask 생성
    mask = np.ones(window.shape) * False
    mask[:, :, 1, 1] = True
    window = np.ma.masked_array(window, mask=mask)
    # 결측 개수
    nan_count = np.nansum(np.isnan(window), axis=(2, 3))
    # mean9 생성
    mean9 = np.nanmean(window, axis=(2, 3))
    # 결측일 때만 채우기
    # 3x3에서 결측이 1개일때만 채우기
    result = np.where((nan_count <= 1) & (np.isnan(org_image)), mean9, org_image)
    return result


def remove_outlier(data, rev_range=3):
    q1, q3 = np.nanpercentile(data, [25, 75], axis=0)
    iqr = q3 - q1
    lower_bound = q1 - (iqr * rev_range)  # Q1 - (iqr * 1.5)
    upper_bound = q3 + (iqr * rev_range)  # Q3 + (iqr * 1.5)
    outlier = np.where(
        (data > upper_bound) | (data < lower_bound)
    )  # 최대값보다 크고, 최소값보다 작은 데이터의 인덱스 추출
    qc_data = np.where(
        (data > upper_bound) | (data < lower_bound), np.nan, data
    )  # 최대값보다 크고, 최소값보다 작은 데이터의 인덱스 추출
    return qc_data


# 위경도 거리구하기
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    total_km = R * c
    return total_km


# 가까운 격자 구하기
def find_nearest_corr_vector(lats, lons, cnt_lat, cnt_lon):
    cnt_point = [cnt_lon, cnt_lat]
    points = np.stack((lons.flatten(), lats.flatten())).T  # 수치모델의 위경도 좌표들.
    # idxs=np.where(np.all(points<=cnt_point,axis=1))
    p_idx = np.sqrt(np.sum((points - cnt_point) ** 2, axis=1)).argmin()
    point_std = points[p_idx]
    s_idx = np.where(np.all(points == point_std, axis=1))[0][0]
    std_idx = [s_idx // lons.shape[1], s_idx % lons.shape[1]]
    return std_idx, np.array([point_std[1], point_std[0]])
