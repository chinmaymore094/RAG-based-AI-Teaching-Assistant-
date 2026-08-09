import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests

def create_embedding(text_list):
    # ollama local instance port is http://localhost:11434
    r = requests.post("http://localhost:11434/api/embed", 
        json={
        "model": "bge-m3",
        "input": text_list   # the text we want to convert into embedding
    })
    
    # check if error occurs or not
    if r.status_code != 200:
        raise Exception(f"HTTP Error {r.status_code}: {r.text}")
    response = r.json()

    # Check if embeddings exist in response

    if "embeddings" not in response:
        raise Exception(f"Unexpected response from Ollama:\n{response}")

    return response["embeddings"]

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", 
        json={
        # "model": "deepseek-r1",
        "model": "llama3.2",
        "prompt": prompt,
        "stream":False
    })

    response=r.json()
    print(response)
    return response


df=joblib.load('embeddings.joblib')

incoming_query=input("ask a question:")  # user ask the question they want related to video
question_embedding=create_embedding([incoming_query])[0]  # create embedding of input query


# find cosine similarity of question_embedding with other embeddings
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)

similarity=cosine_similarity(np.vstack(df['embedding']),[question_embedding]).flatten()  # np.vstack vertically convert and convert it into two dimension vector
# .flatten() give the flat array
# print(similarity)
top_result=5
max_indices=similarity.argsort()[::-1][0:top_result] # gives indices that sort in list give top 3 indices
print(max_indices)
new_df=df.loc[max_indices]
# print(new_df[["title","number","text"]])

prompt=f'''I am teaching java basic Here are video sutitle chunks containing video title,video number,start time in seconds,end time in seconds,
the text at that time :

{new_df[["title","number","start","end","text"]].to_json(orient="records")}
-----------------------------------
"{incoming_query}"
User asked this question related to the video chunks,you have to answer in a human way(don't mention the above format,it's just for you) where and how
content is taught in which video at what timestamp and guide the user to
go to that particular video. if user ask unrelated question tell them only answer question related to the course only
'''

with open("prompt.txt",'w') as f:
    f.write(prompt)

response=inference(prompt)["response"]
print(response)

with open("response.txt",'w') as f:
    f.write(response)
# for index,item in new_df.iterrows():
#     print(index,item['title'],item['number'],item['text'],item['start'],item['end'])
    
