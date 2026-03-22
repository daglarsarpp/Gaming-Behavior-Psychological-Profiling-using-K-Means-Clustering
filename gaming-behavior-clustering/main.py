import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# -----------------------------
# 📥 Load Data
# -----------------------------
def load_data(path):
    df = pd.read_csv(path, encoding="latin1", low_memory=False)
    print("Veri seti boyutu:", df.shape)
    print("Kolon sayısı:", len(df.columns))
    return df


# -----------------------------
# 🧹 Data Cleaning
# -----------------------------
def clean_data(df):
    num_var = [col for col in df.columns if df[col].dtype != 'O']
    print("Sayısal değişken sayısı:", len(num_var))

    # tamamen boş kolonları sil
    empty_cols = [col for col in num_var if df[col].isnull().all()]
    df = df.drop(columns=empty_cols)
    print("Silinen boş kolonlar:", empty_cols)

    # eksik değerleri ortalama ile doldur
    num_var = [col for col in num_var if col not in empty_cols]
    df[num_var] = df[num_var].fillna(df[num_var].mean())

    print("Eksik veri kaldı mı?:", df[num_var].isnull().values.any())

    return df, num_var


# -----------------------------
# 📊 Visualization
# -----------------------------
def visualize_data(df):
    if 'GAD_T' in df.columns:
        plt.figure()
        df['GAD_T'].hist(bins=30)
        plt.title("GAD_T Distribution")
        plt.xlabel("Anxiety Score")
        plt.ylabel("Frequency")
        plt.show()

    if 'Hours' in df.columns:
        hours_clipped = df['Hours'].clip(
            lower=df['Hours'].quantile(0.01),
            upper=df['Hours'].quantile(0.99)
        )

        plt.figure()
        sns.boxplot(x=hours_clipped)
        plt.title("Gaming Hours Distribution")
        plt.xlabel("Hours")
        plt.show()


# -----------------------------
# 📊 Analysis
# -----------------------------
def analyze_data(df):
    if 'Age' in df.columns and 'GAD_T' in df.columns:
        print("\nAge vs Anxiety:\n", df.groupby('Age')['GAD_T'].mean())

    if 'Gender' in df.columns and 'GAD_T' in df.columns:
        print("\nGender vs Anxiety:\n", df.groupby('Gender')['GAD_T'].mean())

    cols = ['GAD_T', 'SPIN_T', 'SWL_T', 'Hours', 'Age']
    existing_cols = [c for c in cols if c in df.columns]

    if len(existing_cols) > 1:
        corr_matrix = df[existing_cols].corr()

        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='RdBu')
        plt.title("Correlation Heatmap")
        plt.show()


# -----------------------------
# 🤖 Clustering
# -----------------------------
def perform_clustering(df, num_var):
    # korelasyon bazlı feature eleme
    full_corr = df[num_var].corr().abs()
    upper = full_corr.where(np.triu(np.ones(full_corr.shape), k=1).astype(bool))

    drop_list = [col for col in upper.columns if any(upper[col] > 0.95)]
    print("High correlation removed:", drop_list)

    X = df[num_var].drop(columns=drop_list, errors='ignore')

    # scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # KMeans
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    df['cluster'] = clusters

    return df


# -----------------------------
# 📊 Cluster Analysis
# -----------------------------
def cluster_analysis(df):
    cols = ['GAD_T', 'SPIN_T', 'SWL_T']
    existing_cols = [c for c in cols if c in df.columns]

    if existing_cols:
        print("\nCluster Means:\n", df.groupby('cluster')[existing_cols].mean())

    if 'GAD_T' in df.columns:
        plt.figure()
        df.groupby('cluster')['GAD_T'].mean().plot(kind='bar')
        plt.title("Average Anxiety by Cluster")
        plt.xlabel("Cluster")
        plt.ylabel("GAD_T")
        plt.show()


# -----------------------------
# 🚀 Main
# -----------------------------
def main():
    df = load_data("GamingStudy_data.csv")
    df, num_var = clean_data(df)

    print(df[num_var].describe().T)

    visualize_data(df)
    analyze_data(df)

    df = perform_clustering(df, num_var)
    cluster_analysis(df)


if __name__ == "__main__":
    main()