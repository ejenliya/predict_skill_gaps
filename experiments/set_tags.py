# experiments with job titles generation (set tags) per each job in dataset
#%%
import pandas as pd
from keybert import KeyBERT

df = pd.read_csv(r"data\cleaned.csv")
#%%
#
kw_model = KeyBERT(model='bert-base-multilingual-cased')
#%%
df_sample = df.sample(10, random_state=42)
def extract_tags(text, model, top_n=5):
    keywords = model.extract_keywords(text, keyphrase_ngram_range=(1, 1), stop_words=None, top_n=top_n)
    tags = [kw[0] for kw in keywords]
    return tags

df_sample['tags'] = df_sample.apply(lambda row: extract_tags(str(row['job_summary_clean']) + ' ' + str(row['job_skills_clean']), kw_model), axis=1)

#%%
print(df_sample[['job_skills_clean', 'tags']].head())
print(df_sample['tags'].iloc[4])
