import numpy as np

from utils.data_loader import read_chl, isin_data, create_dt_range


if __name__ == "__main__":
    cfg = OmegaConf.load("/home/heejun/project/2023/RND_chlorophyll/conf/config.yaml")

    # 경로설정
    variable = "SST"
    regrid_data_dir = f"../output/regrid_data/{variable}"
    merged_data_dir = f"../output/regrid_data/{variable}"

    years = np.arange(2012, 2022)
    for year in years:
        print(year)
        dt_range = create_dt_range(year)

        all_data = []
        for cnt_dt in dt_range:
            # 파일 읽기
            try:
                cnt_data = np.load(
                    f'{regrid_data_dir}/{variable.lower()}_{cnt_dt.strftime("%Y%m%d")}.npy'
                )
            except:
                print(f"{cnt_dt} no exist!!!!")
                cnt_data = np.ones((380, 700)) * np.nan

            assert cnt_data.shape == (380, 700)
            all_data.append(cnt_data)
            del cnt_data
        # merged chl 저장
        all_data = np.array(all_data)
        print(all_data.shape)
        np.save(f"{merged_data_dir}/{variable.lower()}_{year}.npy", all_data)
        del all_data
