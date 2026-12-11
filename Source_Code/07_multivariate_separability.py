"""Phase 1 (cont.) - Multivariate analysis and class separability (descriptive only).

Assignment §5.1: PCA / t-SNE, highly correlated variables (> 0.9), class separability
(overlap, Fisher discriminant ratio, silhouette per class). These are global descriptive checks:
nothing here is used to fit a model or select features.

Outputs (Results/Tables): pca_explained_variance.csv, class_separability_features.csv,
                          class_separability_classes.csv, high_correlation_pairs.csv
Outputs (Results/Figures): pca_scatter.png, tsne.png, fisher_ratio.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from config import *

df = pd.read_csv(DATA / "data_clean.csv")
y = df[TARGET].to_numpy(dtype=object)
CLASSES = sorted(df[TARGET].unique())
COL = {"Adverse": "#6b7b8c", "Dry_Stress": "#d9962b", "Heat_Stress": "#b5443a",
       "High_Humidity": "#3a7ca5", "Optimal": "#2c5f2d"}
Z = StandardScaler().fit_transform(df[NUMERIC])
rng = np.random.RandomState(SEED)

# ------------------------------------------------ highly correlated pairs (|r| > 0.9)
corr = df[NUMERIC].corr(method="pearson")
spear = df[NUMERIC].corr(method="spearman")
pairs = []
for i, a in enumerate(NUMERIC):
    for b in NUMERIC[i + 1:]:
        pairs.append({"var_a": a, "var_b": b, "pearson": corr.loc[a, b], "spearman": spear.loc[a, b],
                      "above_0.9": abs(corr.loc[a, b]) > 0.9 or abs(spear.loc[a, b]) > 0.9})
pairs = pd.DataFrame(pairs).sort_values("pearson", key=abs, ascending=False)
pairs.to_csv(TAB / "high_correlation_pairs.csv", index=False)
print(pairs.head(6).round(3).to_string())

# ------------------------------------------------ PCA
pca = PCA(random_state=SEED).fit(Z)
ev = pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(NUMERIC))],
                   "explained_variance_ratio": pca.explained_variance_ratio_,
                   "cumulative": np.cumsum(pca.explained_variance_ratio_)})
load = pd.DataFrame(pca.components_[:3].T, index=NUMERIC, columns=["PC1", "PC2", "PC3"])
ev.to_csv(TAB / "pca_explained_variance.csv", index=False)
load.to_csv(TAB / "pca_loadings.csv")
P = pca.transform(Z)[:, :2]
idx = rng.choice(len(df), 5000, replace=False)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for c in CLASSES:
    m = y[idx] == c
    axes[0].scatter(P[idx][m, 0], P[idx][m, 1], s=5, alpha=.5, c=COL[c], label=c)
axes[0].set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
axes[0].set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
axes[0].set_title("PCA of the 18 standardized sensors (5,000 random rows)")
axes[0].legend(markerscale=3, fontsize=8)
axes[1].bar(range(1, len(NUMERIC) + 1), 100 * pca.explained_variance_ratio_, color="#2c5f2d")
axes[1].plot(range(1, len(NUMERIC) + 1), 100 * ev.cumulative, marker="o", color="#d9962b")
axes[1].set_xlabel("component"); axes[1].set_ylabel("% variance (bars) / cumulative (line)")
axes[1].set_title("Explained variance")
fig.tight_layout(); fig.savefig(FIG / "pca_scatter.png", dpi=120); plt.close(fig)

# ------------------------------------------------ t-SNE (stratified subsample of 3,000 rows)
sub = df.groupby(TARGET, group_keys=False).apply(
    lambda g: g.sample(frac=3000 / len(df), random_state=SEED)).index.values
T = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(Z[sub])
key3 = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct"]
T3 = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(
    StandardScaler().fit_transform(df.loc[sub, key3]))
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, emb, title in ((axes[0], T, "all 18 sensors"), (axes[1], T3, "only air temp., humidity, soil moisture")):
    for c in CLASSES:
        m = y[sub] == c
        ax.scatter(emb[m, 0], emb[m, 1], s=5, alpha=.6, c=COL[c], label=c)
    ax.set_title(f"t-SNE, {title} (3,000 rows)"); ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(markerscale=3, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "tsne.png", dpi=120); plt.close(fig)

# ------------------------------------------------ Fisher discriminant ratio per feature
rows = []
for j, v in enumerate(NUMERIC):
    x = df[v].values
    mu = x.mean()
    between = sum((y == c).sum() * (x[y == c].mean() - mu) ** 2 for c in CLASSES)
    within = sum(((x[y == c] - x[y == c].mean()) ** 2).sum() for c in CLASSES)
    F, p = stats.f_oneway(*[x[y == c] for c in CLASSES])
    rows.append({"feature": v, "fisher_ratio": between / within, "anova_F": F, "anova_p": p})
fr = pd.DataFrame(rows).sort_values("fisher_ratio", ascending=False)
fr.to_csv(TAB / "class_separability_features.csv", index=False)
print(fr.round(4).head(8).to_string())
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(fr.feature[::-1], fr.fisher_ratio[::-1], color="#2c5f2d")
ax.set_xlabel("Fisher discriminant ratio (between-class / within-class variance)")
ax.set_title("Which single sensor separates the classes?")
fig.tight_layout(); fig.savefig(FIG / "fisher_ratio.png", dpi=120); plt.close(fig)

# ------------------------------------------------ silhouette and neighbour overlap per class
sidx = rng.choice(len(df), 6000, replace=False)
Z3 = StandardScaler().fit_transform(df[key3])
crow = []
for space, M in (("18 sensors", Z), ("3 key sensors", Z3)):
    sil = silhouette_samples(M[sidx], y[sidx])
    nn = NearestNeighbors(n_neighbors=11).fit(M)
    _, nb = nn.kneighbors(M[sidx])
    other = (y[nb[:, 1:]] != y[sidx][:, None]).mean(1)     # share of the 10 neighbours from another class
    for c in CLASSES:
        m = y[sidx] == c
        crow.append({"space": space, "class": c, "n": int(m.sum()),
                     "silhouette_mean": sil[m].mean(),
                     "knn10_share_other_class": other[m].mean(),
                     "pct_points_with_mixed_neighbourhood": 100 * (other[m] > 0).mean()})
cs = pd.DataFrame(crow)
cs.to_csv(TAB / "class_separability_classes.csv", index=False)
print(cs.round(3).to_string())
print("multivariate analysis done")
