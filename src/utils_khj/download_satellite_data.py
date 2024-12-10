from datetime import datetime, timedelta, timezone
import os, glob
import shutil
import numpy as np
from netCDF4 import Dataset
import subprocess as sp

path_fd = os.path.dirname(os.path.realpath(__file__)) + "/"

sensor = "VIIRS"  # VIIRS,MODIS,OLCI
prod = "Kd_490"  # par, Kd_490, poc


def date_range(start, end):
    start = datetime.strptime(start, "%Y%m%d")
    end = datetime.strptime(end, "%Y%m%d")
    dates = [
        (start + timedelta(days=ai)).strftime("%Y%m%d")
        for ai in range((end - start).days + 1)
    ]
    return dates


day_list = date_range("20120326", "20151231")  # product day (start, end)

for date in day_list:
    date = datetime.strptime(date, "%Y%m%d").strftime("%Y-%m-%d")
    # path_out='//192.168.10.11/samba/'+sensor+'/'+date[0:4]+'/'+date[5:7]+'/'+date[8:10]+'/'
    path_out = f"/home/heejun/share/data/{sensor}/{prod}/{date[0:4]}/"

    os.makedirs(path_out, exist_ok=True)
    if sensor == "VIIRS":
        os.system(
            'wget -q --post-data="results_as_file=1&sensor_id=14&dtid=1007&sdate={sdate}&edate={edate}&subType=1&prod_id={product}&resolution_id=4km&period=DAY&addurl=1&results_as_file=1&search=*.4km.nc" -O - https://oceandata.sci.gsfc.nasa.gov/api/file_search --output-document=down_list.txt'.format(
                sdate=date, edate=date, product=prod
            )
        )
    elif sensor == "MODIS":
        os.system(
            'wget -q --post-data="results_as_file=1&sensor_id=7&dtid=1043&sdate={sdate}&edate={edate}&subType=1&prod_id={product}&resolution_id=4km&period=DAY&addurl=1&results_as_file=1&search=*.4km.nc" -O - https://oceandata.sci.gsfc.nasa.gov/api/file_search --output-document=down_list.txt'.format(
                sdate=date, edate=date, product=prod
            )
        )
        os.system
    elif sensor == "OLCI":
        os.system(
            'wget -q --post-data="results_as_file=1&sensor_id=29&dtid=1271&sdate={sdate}&edate={edate}&subType=1&prod_id={product}&resolution_id=4km&period=DAY&addurl=1&results_as_file=1&search=*.4km.nc" -O - https://oceandata.sci.gsfc.nasa.gov/api/file_search --output-document=down_list1.txt'.format(
                sdate=date, edate=date, product=prod
            )
        )
        os.system(
            'wget -q --post-data="results_as_file=1&sensor_id=36&dtid=1471&sdate={sdate}&edate={edate}&subType=1&prod_id={product}&resolution_id=4km&period=DAY&addurl=1&results_as_file=1&search=*.4km.nc" -O - https://oceandata.sci.gsfc.nasa.gov/api/file_search --output-document=down_list2.txt'.format(
                sdate=date, edate=date, product=prod
            )
        )

    # down_list
    text_list = glob.glob("down_list*.txt")
    domain = []
    for tfnm in text_list:
        f = open(tfnm, "r+")
        lines = f.readlines()
        for line in lines:
            split = line.split("/")[-1]
            split_2 = split.split(".")[1]
            domain.append(line)
        f.close()
        os.remove(tfnm)

    # download file
    for url in domain:
        if os.path.isfile(path_out + url.split("/")[-1]):
            print("Exist file - " + sensor + " : " + date)
        else:
            if sensor == "MODIS" and "ipar" in url:
                pass
            else:
                os.system(
                    "wget --user=MinGyeong --password=Min230205 --auth-no-challenge=on {}".format(
                        url
                    )
                )

    file_list = glob.glob("*" + date[0:4] + date[5:7] + date[8:10] + "*.nc")
    for fnm in file_list:
        shutil.move(path_fd + fnm, path_out + fnm)
