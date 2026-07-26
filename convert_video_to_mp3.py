#convert the video to mp3 because whisper take mp3 video as input
import os
import subprocess

files=os.listdir("Videos")

for file in files:
    tutorial_number = int(file.split()[0])
    filename_without_ext = os.path.splitext(file)[0] # Remove .mp4
    file_name=filename_without_ext.split(" ", 1)[1]
    print(tutorial_number,file_name)
    # add the audio into the audios_mp3 folder
    subprocess.run(["ffmpeg","-i",f"Videos/{file}",f"audios_mp3/{tutorial_number}_{file_name}.mp3"])

    