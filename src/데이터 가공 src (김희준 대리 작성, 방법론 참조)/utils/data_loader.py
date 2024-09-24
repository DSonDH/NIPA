# import h5py
import numpy as np
import pandas as pd

# from haversine import haversine
from os.path import join
from omegaconf import OmegaConf
from os import listdir
from netCDF4 import Dataset as NetCDFFile
from datetime import datetime, timedelta
from legacy.data_preprocessing import speckle_removal

# cfg = OmegaConf.load('/home/heejun/project/2023/RND_chlorophyll/conf/config.yaml')

# nc파일 읽기
# chl_dir=cfg.org_data_dir

chl_dir = "/home/heejun/share/data/goci_chl"


def read_chl(cnt_dt, data_dir=chl_dir, check_vars=False):
    year = cnt_dt.year
    month = cnt_dt.month
    data_fn = f'UST21_L3_Merged-Chla-1D_{cnt_dt.strftime("%Y%m%d")}.nc'
    print(data_fn)
    fn_path = f"{data_dir}/{year}/{str(month).zfill(2)}/{data_fn}"
    enc = NetCDFFile(fn_path, encoding="CP949")
    if check_vars:
        # 변수 목록 확인
        for ei in enc.variables:
            print(enc.variables[ei])
    # 변수 읽기
    chl_a = enc.variables["merged_daily_Chl"][:].data
    lon = enc.variables["lon"][:].data
    lat = enc.variables["lat"][:].data

    # 범위 자르기
    lon = lon[3740:4120, 4020:4720]
    lat = lat[3740:4120, 4020:4720]
    chl_a = chl_a[3740:4120, 4020:4720]

    # coord_ref=enc.variables['coord_ref'][:].data
    # time=enc.variables['time'][:].data

    # # 사간 datetime으로 변경
    # start_date=datetime(1970,1,1)
    # dt = np.array([start_date+timedelta(seconds=int(h))+timedelta(hours=9) for h in time])

    return lon, lat, chl_a


def isin_data(cnt_dt, data_dir=chl_dir):
    year = cnt_dt.year
    month = cnt_dt.month
    # data_dir=r'G:/GOCI-2_merged_Chl_a'
    data_fn = f'UST21_L3_Merged-Chla-1D_{cnt_dt.strftime("%Y%m%d")}.nc'
    fn_dir = f"{data_dir}/{year}/{str(month).zfill(2)}"
    if data_fn in listdir(fn_dir):
        return True
    else:
        return False


def convert_to_dataframe(cnt_dt):
    # nc파일 로드
    lon, lat, cnt_chl_a = read_chl(cnt_dt)
    # 전처리1. 이상치 제거
    cnt_chl_a = np.where(cnt_chl_a > 20, np.nan, cnt_chl_a)
    # 전처리2. 스펙클 제거
    chla_cnt = (np.isnan(cnt_chl_a)).sum()
    cnt_chl_a = speckle_removal(cnt_chl_a)
    print("speckle:", (np.isnan(cnt_chl_a)).sum() - chla_cnt)
    # df 생성
    cnt_df = pd.DataFrame(
        data={"lat": lat.flatten(), "lon": lon.flatten(), "chl_a": cnt_chl_a.flatten()}
    )
    cnt_df["dt"] = cnt_dt
    return cnt_df


def create_dt_range(year):
    dt_range = pd.date_range(datetime(year, 1, 1), datetime(year, 12, 31), freq="D")
    return dt_range


def create_shifted_dataset(data):
    x = data[:, 0 : data.shape[1] - 1, :, :]
    y = data[:, 1 : data.shape[1], :, :]
    return x, y


# 기타 다른 자료들


# G1SST SST(해수면 온도)
def read_sst(cnt_dt):
    # SST 자료 불러오기
    data_dir = "/home/parksh/share/chl/data/SST"
    year = cnt_dt.year
    month = cnt_dt.month

    data_fn = f'{cnt_dt.strftime("%Y%m%d")}090000-JPL-L4_GHRSST-SST.nc4'
    print(data_fn)
    enc = NetCDFFile(f"{data_dir}/{data_fn}", encoding="CP949")

    # 변수 읽기
    sst = enc.variables["analysed_sst"][:]
    lon = enc.variables["lon"][:].data
    lat = enc.variables["lat"][:].data
    time = enc.variables["time"][:].data

    # 마스크된 부분 날리기
    sst = np.where(sst.mask, np.nan, sst)
    sst = np.where(sst == -32768, np.nan, sst)
    sst = sst - 273.15  # 절대온도 -> 상대온도로 변환
    sst = sst[0]
    enc.close()
    return lat, lon, sst


# mohid PAR(광합성 유효복사)
# var: Kd_490, par, poc
def read_modis(cnt_dt, var, check_vars=False):
    var = "Kd_490" if var in ["kd490"] else var
    if var == "Kd_490":
        data_dir = "/home/parksh/share/chl/data/MODIS/Kd_490"
        data_fn = f'AQUA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.KD.Kd_490.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"
    elif var == "par":
        data_dir = "/home/parksh/share/chl/data/MODIS/par"
        data_fn = f'AQUA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.PAR.par.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"
    elif var == "poc":
        data_dir = "/home/parksh/share/chl/data/MODIS/poc"
        data_fn = f'AQUA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.POC.poc.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"

    print(data_fn)
    enc = NetCDFFile(fn_path, encoding="CP949")

    # 변수 목록 확인
    if check_vars:
        for ei in enc.variables:
            print(enc.variables[ei])

    # 변수 읽기
    lon = enc.variables["lon"][:].data
    lat = enc.variables["lat"][:].data
    data = enc.variables[var][:]
    enc.close()

    # 마스크된 부분 날리기
    data = np.where(data.mask, np.nan, data)
    data = np.where(data == -32767, np.nan, data)
    return lat, lon, data


# VIIRS 데이터
def read_viirs(cnt_dt, var, check_vars=False):
    var = "Kd_490" if var in ["kd490"] else var
    if var == "Kd_490":
        data_dir = f"/home/heejun/share/data/VIIRS/Kd_490"
        data_fn = f'SNPP_VIIRS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.KD.Kd_490.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"
    elif var == "par":
        data_dir = f"/home/heejun/share/data/VIIRS/par"
        data_fn = f'SNPP_VIIRS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.PAR.par.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"
    elif var == "poc":
        data_dir = f"/home/heejun/share/data/VIIRS/poc"
        data_fn = f'SNPP_VIIRS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.POC.poc.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"

    print(data_fn)
    enc = NetCDFFile(fn_path, encoding="CP949")

    # 변수 목록 확인
    if check_vars:
        for ei in enc.variables:
            print(enc.variables[ei])

    # 변수 읽기
    par = enc.variables[var][:]
    lon = enc.variables["lon"][:].data
    lat = enc.variables["lat"][:].data
    enc.close()

    # 마스크된 부분 날리기
    par = np.where(par.mask, np.nan, par)
    par = np.where(par == -32767, np.nan, par)
    return lat, lon, par


# VIIRS 데이터
def read_terra(cnt_dt, var, check_vars=False):
    var = "Kd_490" if var in ["kd490"] else var
    if var == "Kd_490":
        data_dir = f"/home/parksh/share/chl/data/MODIS_Terra/Kd_490"
        data_fn = f'TERRA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.KD.Kd_490.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"
    elif var == "par":
        data_dir = f"/home/parksh/share/chl/data/MODIS_Terra/par"
        data_fn = f'TERRA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.PAR.par.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"
    elif var == "poc":
        data_dir = f"/home/parksh/share/chl/data/MODIS_Terra/poc"
        data_fn = f'TERRA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.POC.poc.4km.nc'
        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"

    print(data_fn)
    enc = NetCDFFile(fn_path, encoding="CP949")

    # 변수 목록 확인
    if check_vars:
        for ei in enc.variables:
            print(enc.variables[ei])

    # 변수 읽기
    par = enc.variables[var][:]
    lon = enc.variables["lon"][:].data
    lat = enc.variables["lat"][:].data
    enc.close()

    # 마스크된 부분 날리기
    par = np.where(par.mask, np.nan, par)
    par = np.where(par == -32767, np.nan, par)
    return lat, lon, par
