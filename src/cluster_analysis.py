# Embedding & Semantic Mapping

import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import networkx as nx
import json
import time

import umap.umap_ as umap
import hdbscan
import re
import ast
#%%
df = pd.read_csv(r"data\cleaned.csv")

# convert skill list to actual list after reading data
def to_skill_list(x):
    if isinstance(x, list):
        return [s.strip().lower() for s in x if s and s.strip()]
    if pd.isna(x):
        return []
    parts = re.split(r"[;,/|\n]+", str(x))
    parts = [p.strip() for p in parts if p and p.strip()]
    return parts

df["job_skills_list"] = df["job_skills_clean"].apply(to_skill_list)

#%%
# define sentence transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")
#%%
# generate embeddings
sample_df = df.sample(n=min(600000, len(df)), random_state=42) # change subset size
job_embeddings = model.encode(sample_df["job_summary_clean"].tolist(), batch_size=64,
                              normalize_embeddings=True, show_progress_bar=True)
# skill_embeddings = model.encode(representative_skills, batch_size=64, show_progress_bar=True)
#%%
# umap with cosine distance
print('Using UMAP for dimensionality reduction')
umap_embeddings = umap.UMAP(n_neighbors=60, n_components=25, metric='cosine', random_state=42).fit_transform(job_embeddings)
print(f'UMAP embedings shape: {umap_embeddings.shape}')

# hdbscan with euclidean distance
print('Clustering')
clusterer = hdbscan.HDBSCAN(min_cluster_size=40, min_samples=40, metric='euclidean')
labels = clusterer.fit_predict(umap_embeddings)
sample_df["cluster"] = labels

#%%
# calculate metrics
mask = labels != -1  # outliers
score_sil = silhouette_score(umap_embeddings[mask], labels[mask])
score_db = davies_bouldin_score(umap_embeddings[mask], labels[mask])
score_ch = calinski_harabasz_score(umap_embeddings[mask], labels[mask])

print("Silhouette score:", score_sil)
print("Davies-Bouldin index:", score_db)
print("Calinski-Harabasz Index:", score_ch)


#%%
# frequency analysis: taking top-20 skills per cluster
cluster_summary = (
    sample_df.groupby("cluster")["job_skills_list"]
    .apply(lambda x: pd.Series([s for skills in x for s in skills]).value_counts().head(20).index.tolist())
    .reset_index(name="top_skills")
)

print("Top skills per cluster:")
print(cluster_summary)
#%%
cluster_summary.to_csv(r'data\top_skills_per_cluster_600k.csv', index=False)
sample_df.to_csv(r'data\tmp_res_600k.csv', index=False)
