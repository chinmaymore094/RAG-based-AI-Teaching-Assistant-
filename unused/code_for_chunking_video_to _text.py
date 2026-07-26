
# this same code we use in create_chunks.py

import whisper
import json
# we use large-v2 model to convert non-english speech into english
model = whisper.load_model("large-v2")

result=model.transcribe(audio="audios_mp3/1_Creating A Java File.mp3",
                        language="hi", # hi=hindi
                        task="translate",
                        word_timestamps=False)

# add the reuired data in chunks in output.json file
chunks=[]
for segment in result["segments"]:
    chunks.append({"start":segment["start"],"end":segment["end"],"text":segment["text"]})

print(chunks)

with open("output.json","w") as f:
    json.dump(chunks,f)