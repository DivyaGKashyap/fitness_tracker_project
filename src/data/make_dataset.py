import pandas as pd
import glob

# --------------------------------------------------------------
# Read single CSV file
# --------------------------------------------------------------

single_acc_file = pd.read_csv(
    r"D:\Divya\Portfolio Projects\Fitness Tracker Project\data\raw\MetaMotion\MetaMotion\A-bench-heavy_MetaWear_2019-01-14T14.22.49.165_C42732BE255C_Accelerometer_12.500Hz_1.4.4.csv"
)

single_gyr_file = pd.read_csv(
    r"D:\Divya\Portfolio Projects\Fitness Tracker Project\data\raw\MetaMotion\MetaMotion\A-bench-heavy_MetaWear_2019-01-14T14.22.49.165_C42732BE255C_Gyroscope_25.000Hz_1.4.4.csv"
)


# --------------------------------------------------------------
# List all data in data/raw/MetaMotion
# --------------------------------------------------------------

files = glob.glob(
    r"D:\Divya\Portfolio Projects\Fitness Tracker Project\data\raw\MetaMotion\MetaMotion\*.csv"
)


# --------------------------------------------------------------
# Extract features from a filename
# --------------------------------------------------------------

f = files[0]

participant = f.split("-")[0].split("\\")[-1]
label = f.split("-")[1]
category = f.split("-")[2].rstrip("123").split("-")[0]

df = pd.read_csv(f)
df["participant"] = participant
df["label"] = label
df["category"] = category


# --------------------------------------------------------------
# Read all files
# --------------------------------------------------------------


acc_df = pd.DataFrame()
gyr_df = pd.DataFrame()
acc_set = 1
gyr_set = 1

for f in files:
    df = pd.read_csv(f)
    df["participant"] = f.split("-")[0].split("\\")[-1]
    df["label"] = f.split("-")[1]
    df["category"] = f.split("-")[2].rstrip("123").split("_")[0]

    if "Accelerometer" in f:
        df["set"] = acc_set
        acc_set += 1
        acc_df = pd.concat([acc_df, df])

    if "Gyroscope" in f:
        df["set"] = gyr_set
        gyr_set += 1
        gyr_df = pd.concat([gyr_df, df])


acc_df
gyr_df


# --------------------------------------------------------------
# Working with datetimes
# --------------------------------------------------------------


acc_df.info()
gyr_df.info()

acc_df["epoch (ms)"] = pd.to_datetime(acc_df["epoch (ms)"], unit="ms")
gyr_df["epoch (ms)"] = pd.to_datetime(gyr_df["epoch (ms)"], unit="ms")

acc_df.set_index("epoch (ms)", inplace=True)
gyr_df.set_index("epoch (ms)", inplace=True)

acc_df.drop(columns=["time (01:00)", "elapsed (s)"], inplace=True)
gyr_df.drop(columns=["time (01:00)", "elapsed (s)"], inplace=True)

acc_df
gyr_df


# --------------------------------------------------------------
# Turn into function
# --------------------------------------------------------------


files = glob.glob(
    r"D:\Divya\Portfolio Projects\Fitness Tracker Project\data\raw\MetaMotion\MetaMotion\*.csv"
)


def make_dataset(files):
    acc_df = pd.DataFrame()
    gyr_df = pd.DataFrame()
    acc_set = 1
    gyr_set = 1

    for f in files:
        df = pd.read_csv(f)
        df["participant"] = f.split("-")[0].split("\\")[-1]
        df["label"] = f.split("-")[1]
        df["category"] = f.split("-")[2].rstrip("123").split("_")[0]

        if "Accelerometer" in f:
            df["set"] = acc_set
            acc_set += 1
            acc_df = pd.concat([acc_df, df])

        if "Gyroscope" in f:
            df["set"] = gyr_set
            gyr_set += 1
            gyr_df = pd.concat([gyr_df, df])

    acc_df["epoch (ms)"] = pd.to_datetime(acc_df["epoch (ms)"], unit="ms")
    gyr_df["epoch (ms)"] = pd.to_datetime(gyr_df["epoch (ms)"], unit="ms")

    acc_df.set_index("epoch (ms)", inplace=True)
    gyr_df.set_index("epoch (ms)", inplace=True)

    acc_df.drop(columns=["time (01:00)", "elapsed (s)"], inplace=True)
    gyr_df.drop(columns=["time (01:00)", "elapsed (s)"], inplace=True)

    return acc_df, gyr_df


acc_df, gyr_df = make_dataset(files)

# --------------------------------------------------------------
# Merging datasets
# --------------------------------------------------------------

df_merged = pd.concat([acc_df.iloc[:, :3], gyr_df], axis=1)
df_merged.columns = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyr_x",
    "gyr_y",
    "gyr_z",
    "participant",
    "label",
    "category",
    "set",
]

df_merged.info()

# --------------------------------------------------------------
# Resample data (frequency conversion)
# --------------------------------------------------------------

# Accelerometer:    12.500HZ
# Gyroscope:        25.000Hz

df_merged.columns

sampling = {
    "acc_x": "mean",
    "acc_y": "mean",
    "acc_z": "mean",
    "gyr_x": "mean",
    "gyr_y": "mean",
    "gyr_z": "mean",
    "participant": "last",
    "label": "last",
    "category": "last",
    "set": "last",
}


# df_merged.resample(rule='200ms').apply(sampling)

days = [g for n, g in df_merged.groupby(pd.Grouper(freq="D"))]

data_resampled = pd.concat(
    [df.resample(rule="200ms").apply(sampling).dropna() for df in days]
)
data_resampled.info()

data_resampled["set"] = data_resampled["set"].astype("int")


# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------

data_resampled.to_pickle(
    r"D:\Divya\Portfolio Projects\Fitness Tracker Project\data\interim\01_data_processed.pkl"
)


# %%
