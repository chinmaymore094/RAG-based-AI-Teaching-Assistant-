import whisper
import json
import os

# we use large-v2 model to convert non-english speech into english
model = whisper.load_model("large-v2")

audios_mp3=os.listdir("audios_mp3")

for audio in audios_mp3:
    if("_" in audio):
        number=audio.split("_")[0]
        title=audio.split("_")[1][:-4]
        print(number,title)
        result=model.transcribe(audio=f"audios_mp3/{audio}",
                            language="hi", # hi=hindi
                            task="translate",
                            word_timestamps=False)

        # add the reuired data in chunks in audio.json file
        chunks=[]
        for segment in result["segments"]:
            chunks.append({"number":number,"title":title,"start":segment["start"],"end":segment["end"],"text":segment["text"]})

        chunks_with_metadata={"chunks":chunks,"text":result["text"]}

        with open(f"jsons/{audio}.json","w") as f:
            json.dump(chunks_with_metadata,f)