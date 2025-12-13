import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances
import umap
import re

#%%
# read data
df = pd.read_csv(r"data\top_skills_per_cluster_600k.csv")
def to_skill_list(x):
    if isinstance(x, list):
        return [s.strip().lower() for s in x if s and s.strip()]
    if pd.isna(x):
        return []
    parts = re.split(r"[;,/|\n]+", str(x))
    parts = [p.strip() for p in parts if p and p.strip()]
    return parts

df["skills_list"] = df["top_skills"].apply(to_skill_list)

#%%
# generate embeddings from skill list per cluster
model = SentenceTransformer('all-MiniLM-L6-v2')

def embed_skills(skill_list):
    if isinstance(skill_list, str):
        skill_list = [skill.strip() for skill in skill_list.split(',')]
        print(skill_list)
    return np.mean(model.encode(skill_list, normalize_embeddings=True), axis=0)

df['cluster_embedding'] = df['skills_list'].apply(embed_skills)
#%%
# umap with cosine distance
reducer = umap.UMAP(n_neighbors=60, n_components=200, metric='cosine', random_state=42)
all_embeddings = np.vstack(df['cluster_embedding'])
df['umap_embedding'] = list(reducer.fit_transform(all_embeddings))
#%%
# enter user's skills: experiments
user_skills = ['aws', 'asure', 'git', 'java', 'cloud computing']
# ['data analytics'] !!
# ['full-stack development']
# ['medical', 'clinic', 'nurse', 'doctor', 'patient care', 'magister degree', '5 years of experience', 'caution']
# ['spring', 'java', 'jenkins', 'oop', 'unit testing', 'backend development']
# ['python']
# ['python', 'machine learning', 'deep learning', 'pytorch', 'ai', 'sklearn', 'matplotlib', 'data science']
# ['python', 'hadoop', 'aws', 'spark', 'data warehousing', 'emr', 'snowflake']

# gerenate embedding
user_embedding = model.encode(user_skills, normalize_embeddings=True)
# apply umap
user_umap_embedding = reducer.transform([np.mean(user_embedding, axis=0)])[0]
#%%
# recommend skills
cluster_embeddings = np.vstack(df['umap_embedding'])
distances = cosine_distances([user_umap_embedding], cluster_embeddings)[0] # distance matrix
top_idx = np.argsort(distances)[:1] # maybe top 2 clusters

skill_set = set()
for rank, idx in enumerate(top_idx, start=1):
    cluster = df.iloc[idx]
    raw_skills = cluster['top_skills']
    if isinstance(raw_skills, str):
        cleaned = re.sub(r'[\]\[\{\}\"\'\(\)]', '', raw_skills)
        skills = [s.strip() for s in cleaned.split(",") if s.strip()]
    else:
        skills = [re.sub(r'[\]\[\{\}\"\'\(\)]', '', s).strip() for s in raw_skills if s.strip()]
    # taking top-10 skills for prediction
    skills = skills[:10]
    # remove duplicates
    skill_set = skill_set.union(skills)
    print(f"Top {rank}:")
    print("  Cluster number:", cluster['cluster'])
    print("  Skills in cluster:", skills)
    print("  Cosine dictanse:", distances[idx])

# remove user's skills from recommendation
skill_gaps = skill_set - set(user_skills)
print(f'Skill set without duplicates: {skill_set}')
print(f'Skills to be useful: {skill_gaps}')


# Skills to be useful: {'terraform', 'sql', 'docker', 'collaboration', 'communication', 'scala',
# 'kubernetes', 'java', 'hive', 'kafka'}
