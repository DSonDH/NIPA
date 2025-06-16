import os
import sys
import numpy as np
import pandas as pd
import joblib



# TODO:FIXME: 1, 3, 5시간 예측 맞는지 확인하고, 적당한 index꺼 뽑아서 
# nc파일로 저장
# Save the chla channel at index 1000 as a NetCDF file
import netCDF4 as nc
import datetime
data = joblib.load(f"./data/chla_interp_finished.pkl")
chla_img = data[1000, :, :]  # shape: (, )
df.iloc[1000]

pred1d = data[1001, :, :]
pred3d = data[1003, :, :]
pred5d = data[1005, :, :]
latlon = np.load("/home/sdh/NIPA/data/chla_grid.npy")

# NetCDF 파일 생성: 관례적으로 dimension은 이름과 크기(정수)로 정의
nc_path = f"./data/Jeonnam_AI_chla_pred_sample.nc"
with nc.Dataset(nc_path, "w", format="NETCDF4") as ds:
    ds.createDimension("time", None)  # 예시: 1개 시간축
    ds.createDimension("height", chla_img.shape[0])
    ds.createDimension("width", chla_img.shape[1])
    ds.createDimension("pred1d", chla_img.shape[1])
    ds.createDimension("pred3d", chla_img.shape[1])
    ds.createDimension("pred5d", chla_img.shape[1])
    ds.createDimension("lat", latlon[0].shape[0])
    ds.createDimension("lon", latlon[1].shape[1])

    # 변수 생성 예시 (실제 데이터 저장 필요시)
    # 시간 변수 생성 및 저장
    time_var = ds.createVariable("time", "f8", ("time",))
    time_var.units = "days since 1970-01-01 00:00:00"
    time_var.calendar = "standard"
    pred1d_var = ds.createVariable("pred1d", "f4", ("height", "width"))
    pred3d_var = ds.createVariable("pred3d", "f4", ("height", "width"))
    pred5d_var = ds.createVariable("pred5d", "f4", ("height", "width"))
    lat_var = ds.createVariable("lat", "f4", ("height", "width"))
    lon_var = ds.createVariable("lon", "f4", ("height", "width"))

    # 데이터 저장 예시
    # 시간 정보 저장 (예: 2021-09-27 00:00:00을 POSIX timestamp로 변환하여 저장)
    dt = datetime.datetime(2021, 9, 27, 0, 0, 0)
    time_var[0] = nc.date2num(dt, units="days since 1970-01-01 00:00:00", calendar="standard")
    pred1d_var[:, :] = pred1d
    pred3d_var[:, :] = pred3d
    pred5d_var[:, :] = pred5d
    lat_var[:, :] = latlon[0]
    lon_var[:, :] = latlon[1]

# 저장한거 읽는 방법
# Read the NetCDF file into nc_sample variable
nc_sample = nc.Dataset("/home/sdh/NIPA/data/Jeonnam_AI_chla_pred_sample.nc")       
nc_sample.dimensions["height"]
nc_sample.dimensions["width"]
nc_sample.variables["time"][:]
nc_sample.variables["pred1d"][:]
nc_sample.variables["lat"][:]
