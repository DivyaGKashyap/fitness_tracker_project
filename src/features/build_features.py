import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction
from FrequencyAbstraction import FourierTransformation
from sklearn.cluster import KMeans


# %%
# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------
df = pd.read_pickle("../../data/interim/02_outliers_removed_chauvenet.pkl")
df.head()

predictor_columns = list(df.columns[:6])

# plot settings
plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2

# --------------------------------------------------------------
# Dealing with missing values (imputation by interpolation)
# --------------------------------------------------------------

for col in predictor_columns:
    df[col] = df[col].interpolate()


# --------------------------------------------------------------
# Calculating set duration
# --------------------------------------------------------------

subset = df[df["set"] == 1]
duration = subset.index[-1] - subset.index[0]
duration.seconds

df.category = df["category"].replace({"heavy1": "heavy", "heavy2": "heavy"})
## there was some descripency in the labellin of categories


for s in df["set"].unique():
    start = df[df["set"] == s].index[0]
    stop = df[df["set"] == s].index[-1]
    duration = stop - start
    df.loc[(df["set"] == s), "duration"] = duration.seconds

duration_df = df.groupby(["category"])["duration"].mean()

duration_of_heavyreps = duration_df[duration_df.index == "heavy"] / 5
duration_of_medium_reps = duration_df[duration_df.index == "heavy"] / 10

# --------------------------------------------------------------
# Butterworth lowpass filter
# --------------------------------------------------------------
""" we did the whole exercise of finding the duration of each set for 
calculating the butterworth lowpass filter"""

df_lowpass = df.copy()
df_lowpass.head(2)

LowPass = LowPassFilter()

df_lowpass = LowPass.low_pass_filter(
    data_table=df_lowpass,
    col="acc_y",
    sampling_frequency=5,
    cutoff_frequency=1.3,
)

df_lowpass

subset = df_lowpass[df_lowpass["set"] == 45]


fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))
ax[0].plot(subset["acc_y"].reset_index(drop=True), label="raw data")
ax[1].plot(subset["acc_y_lowpass"].reset_index(drop=True), label="low pass filter")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), fancybox=True, shadow=True)
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), fancybox=True, shadow=True)


for col in predictor_columns:
    df_lowpass = LowPass.low_pass_filter(
        data_table=df_lowpass,
        col=col,
        sampling_frequency=5,
        cutoff_frequency=1.3,
    )
    df_lowpass[col] = df_lowpass[col + "_lowpass"]
    del df_lowpass[col + "_lowpass"]


# --------------------------------------------------------------
# Principal component analysis PCA
# --------------------------------------------------------------

df_pca = df_lowpass.copy()
pca = PrincipalComponentAnalysis()


pca_values = pca.determine_pc_explained_variance(df_pca, predictor_columns)

plt.figure(figsize=(10, 10))
plt.plot(range(1, len(predictor_columns) + 1), pca_values)
plt.xlabel("Principle Component Number")
plt.ylabel("Explained variance")
plt.show()


# pc number = 3 from the elbow graph. Now aplly pca.

df_pca = pca.apply_pca(df_pca, predictor_columns, 3)

subset = df_pca[df_pca["set"] == 35]
subset[["pca_1", "pca_2", "pca_3"]].plot()

# --------------------------------------------------------------
# Sum of squares attributes
# --------------------------------------------------------------

df_squared = df_pca.copy()

acc_r = df_squared["acc_x"] ** 2 + df_squared["acc_y"] ** 2 + df_squared["acc_z"] ** 2
gyr_r = df_squared["gyr_x"] ** 2 + df_squared["gyr_y"] ** 2 + df_squared["gyr_z"] ** 2


df_squared["acc_r"] = np.sqrt(acc_r)
df_squared["gyr_r"] = np.sqrt(gyr_r)


subset = df_squared[df_squared["set"] == 14]
subset[["acc_r", "gyr_r"]].plot(subplots=True)


# --------------------------------------------------------------
# Temporal abstraction
# --------------------------------------------------------------

df_temporal = df_squared.copy()

numabs = NumericalAbstraction()
window_size = int(1000 / 200)
predictor_columns = predictor_columns + ["acc_r", "gyr_r"]


df_temporal_list = []

for s in df_temporal["set"].unique():
    subset = df_temporal[df_temporal["set"] == s].copy()
    for col in predictor_columns:
        subset = numabs.abstract_numerical(
            subset, [col], window_size=window_size, aggregation_function="mean"
        )
        subset = numabs.abstract_numerical(
            subset, [col], window_size=window_size, aggregation_function="std"
        )
    df_temporal_list.append(subset)

df_temporal = pd.concat(df_temporal_list)


subset[["gyr_x_temp_mean_ws_5", "gyr_x_temp_std_ws_5", "gyr_y_temp_mean_ws_5"]].plot()
# --------------------------------------------------------------
# Frequency features
# --------------------------------------------------------------
# Applying Fourier transformation to one column
df_freq = df_temporal.copy().reset_index()
FreqAbs = FourierTransformation()
fs = int(1000 / 200)
ws = int(2800 / 200)

df_freq = FreqAbs.abstract_frequency(df_freq, ["acc_y"], ws, fs)

subset = df_freq[df_freq["set"] == 15]
subset["acc_y"].plot()
subset[
    [
        "acc_y_max_freq",
        "acc_y_freq_weighted",
        "acc_y_pse",
        "acc_y_freq_0.0_Hz_ws_14",
        "acc_y_freq_0.357_Hz_ws_14",
        "acc_y_freq_1.429_Hz_ws_14",
        "acc_y_freq_2.143_Hz_ws_14",
        "acc_y_freq_2.5_Hz_ws_14",
    ]
].plot()


# Applying Fourier Transformation th all columns

df_freq_list = []

for s in df_freq["set"].unique():
    print(f"Applying Fourier Transformation to set {s}")
    subset = df_freq[df_freq["set"] == s].reset_index(drop=True).copy()
    subset = FreqAbs.abstract_frequency(subset, predictor_columns, ws, fs)
    df_freq_list.append(subset)

df_freq = pd.concat(df_freq_list).set_index("epoch (ms)", drop=True)


df_freq.shape
# --------------------------------------------------------------
# Dealing with overlapping windows
# --------------------------------------------------------------

df_freq = df_freq.dropna()
df_freq = df_freq[::2]
df_freq.shape

# --------------------------------------------------------------
# Clustering
# --------------------------------------------------------------
df_freq.columns
df_cluster = df_freq.copy()
cluster_columns = ["acc_x", "acc_y", "acc_z"]
k_values = range(2, 10)
inertias = []


for k in k_values:
    subset = df_cluster[cluster_columns]
    kmeans = KMeans(n_clusters=k, n_init=20, random_state=0)
    cluster_labels = kmeans.fit_predict(subset)
    inertias.append(kmeans.inertia_)


plt.figure(figsize=(20, 10))
plt.plot(k_values, inertias)
plt.xlabel("no_of_clusters")
plt.ylabel("som of suquared distances(inertia)")
plt.show()


subset = df_cluster[cluster_columns]
kmeans = KMeans(n_clusters=5, n_init=20, random_state=0)
df_cluster["cluster_label"] = kmeans.fit_predict(subset)

# plot clusters

fig = plt.figure(figsize=(20, 10))
ax = fig.add_subplot(projection="3d")
for c in df_cluster["cluster_label"].unique():
    subset = df_cluster[df_cluster["cluster_label"] == c]
    ax.scatter(subset["acc_x"], subset["acc_y"], subset["acc_z"], label=c)
ax.set_xlabel("x_axis")
ax.set_ylabel("y_axis")
ax.set_ylabel("z_axis")
plt.legend()
plt.show()


fig = plt.figure(figsize=(20, 10))
ax = fig.add_subplot(projection="3d")
for l in df_cluster["label"].unique():
    subset = df_cluster[df_cluster["label"] == l]
    ax.scatter(subset["acc_x"], subset["acc_y"], subset["acc_z"], label=l)
ax.set_xlabel("x_axis")
ax.set_ylabel("y_axis")
ax.set_ylabel("z_axis")
plt.legend()
plt.show()


# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------
df_cluster.to_pickle("../../data/interim/03_data_features.pkl")

# %%
