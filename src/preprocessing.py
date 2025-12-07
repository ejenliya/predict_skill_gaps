import pandas as pd
import re
from tqdm import tqdm

import torch
from transformers import pipeline

#%%

df1 = pd.read_csv(r'data\job_skills.csv')
df2 = pd.read_csv(r'data\job_summary.csv')

result = (
    df1
    .merge(df2, on="job_link", how="inner")
)
#%%
print(result.iloc[0])

result = result[:600000] # taking 600k for processing
result.to_csv(r'data\jobs_half.csv', index=False)
#%%
# seed: 42
df = pd.read_csv(r"data\jobs_half.csv")

#%%

# data prepatation
df = df.drop_duplicates(keep="first")
df = df.dropna()

def clean_text(text):
    text = re.sub(r"<.*?>", " ", str(text))
    text = re.sub(r"[^A-Za-zА-Яа-я0-9\s+]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def clean_skills(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

tqdm.pandas(desc="Cleaning text")
df["job_skills_clean"] = df["job_skills"].progress_apply(clean_skills)
df["job_summary_clean"] = df["job_summary"].progress_apply(clean_text)

#%%
df = df.drop(columns=["job_skills", 'job_summary'])
df.to_csv(r"data\cleaned.csv", index=False)
