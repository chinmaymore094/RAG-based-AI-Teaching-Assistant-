# How to use this RAG AI Teaching assistant on your own data

## Step 1: Collect your videos
Move all ypur video files to the videos folder

## Step 2:Covert to mp3
Convert all the video files to mp3 by running convert_video_to_mp3.py

## Step 3:Convert mp3 to json 
Convert all the mp3 files to json by running create_json_MP3_to_json.py

## Step 4:Convert json file to vector
use the file json_to_vector_using_embeddings.py to convert the json file to a dataframe with embeddings and save it as a joblib pickle

## Step 5:Prompt Generation and fedding to LLM
Read the joblib file and load it into the memory.then create a relevant prompt as per the user query and feed it to the LLM



# To improve the Rag Pipeline

## Step 1:Replace the local LLM model to best model like GPT-5

## Step 2:Reducing no of chunks to preserve context and meaning,for this use merge_chunks.py 

