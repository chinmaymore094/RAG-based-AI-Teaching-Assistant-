# we convert the data into the vector format
# vector means convert the text into number without changing it's meaning
# when the text of two vector is same means vector is parallel means it's cosine similarity is 1 then text of vector is same
# the high cosine similarity the text is same and vicevarsa
# when the vector is perpendicular then cosine similarity is 0 and text is different

# embeddings is a way of representing the text into high-dimension vector
# Ollama is a free, open-source tool that allows you to download and run Large Language Models (LLMs) directly on your own computer
# bge-m3 is a model help to making embeddings
# we convert the text to vector because we compare them using cosine similarity

import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib


# ollama local instance port is http://localhost:11434
def create_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list  # the text we want to convert into embedding
        }
    )

    print(r.status_code)

    if r.status_code != 200:
        raise Exception(f"HTTP Error {r.status_code}: {r.text}")

    return r.json()["embeddings"]

    # embedding = r.json()["embeddings"] 
    # return embedding

# in this project we read the chunks and convert it into pandas dataframe
# genarally if we have lots od number of video or audio then we stored the embedding in vector database but in this project we save in pandas dataframe

jsons = os.listdir("newjsons")  # List all the jsons 
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"newjsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating Embeddings for {json_file}")
    embeddings = create_embedding([c['text'] for c in content['chunks']]) # give the list of all the text of the chunks
    
    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk) 



df = pd.DataFrame.from_records(my_dicts)  #from_record have the list of dictonary convert it into datframe

# save this dataframe
joblib.dump(df,'embeddings.joblib')

