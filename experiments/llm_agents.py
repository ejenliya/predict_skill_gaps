# experiments with job titles generation per cluster
#%%
import pandas as pd
from transformers import pipeline

from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from transformers import BitsAndBytesConfig
#%%
model_name = "HuggingFaceTB/SmolLM-135M"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    dtype=torch.float16
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=128,
    temperature=0.7,
    top_p=0.9
)

llm = HuggingFacePipeline(pipeline=pipe)
#%%
response = llm.invoke("Suggest a short and concise job title based on: Python, Spark, AWS, ETL. Only the job title in English, without explanations.")
print(response)

#%%
cluster_summary = pd.read_csv("data/top_skills_per_cluster_600k.csv")

# generate job titles
generator = pipeline(
    "text-generation",
    model="HuggingFaceTB/SmolLM-135M"
)

def generate_cluster_name(top_skills):
    prompt = (
        "Come up with a short and descriptive name for the skill cluster: "
        + ", ".join(top_skills) + ". Give answer in one-two words after 'Name: '"
    )
    result = generator(prompt, max_new_tokens=10, do_sample=True)[0]["generated_text"]
    if "Name:" in result:
        return result.split("Name:")[1].strip().split("\n")[0]
    return result.strip()


cluster_summary["cluster_name"] = cluster_summary["top_skills"].apply(generate_cluster_name)
print(cluster_summary["cluster_name"].to_list())
