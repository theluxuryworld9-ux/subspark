"""SubSpark caption backend: upload a video, get it back with burned-in captions.
Run locally:  uvicorn main:app --reload
Needs: ffmpeg installed, and `pip install -r requirements.txt`
"""
import os, subprocess, tempfile, uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel

app = FastAPI()
# Replace "*" with your site URL once it is live, e.g. https://subspark.netlify.app
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model = WhisperModel(os.getenv("WHISPER_MODEL", "base"), compute_type="int8")  # runs on CPU
MAX_MB = 100
WORDS_PER_LINE = 4


def ts(t):
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def build_ass(words):
    head = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
        "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,"
        "MarginL,MarginR,MarginV,Encoding\n"
        # Primary = highlight (yellow), Secondary = not-yet-spoken (white). Colours are BGR.
        "Style: Default,Arial,84,&H004DD8FF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,5,0,2,60,60,300,1\n\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )
    lines = []
    for i in range(0, len(words), WORDS_PER_LINE):
        chunk = words[i:i + WORDS_PER_LINE]
        start, end = chunk[0].start, chunk[-1].end
        text = ""
        for w in chunk:
            cs = max(1, round((w.end - w.start) * 100))
            text += f"{{\\kf{cs}}}{w.word.strip().upper()} "
        lines.append(f"Dialogue: 0,{ts(start)},{ts(end)},Default,,0,0,0,,{text.strip()}")
    return head + "\n".join(lines) + "\n"


@app.get("/")
def health():
    return {"ok": True}


@app.post("/caption")
async def caption(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_MB} MB)")
    work = tempfile.mkdtemp()
    src, wav = os.path.join(work, "in.mp4"), os.path.join(work, "a.wav")
    ass, out = os.path.join(work, "c.ass"), os.path.join(work, f"{uuid.uuid4().hex}.mp4")
    open(src, "wb").write(data)

    subprocess.run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", wav],
                   check=True, capture_output=True)
    segments, _ = model.transcribe(wav, word_timestamps=True)
    words = [w for s in segments for w in s.words]
    if not words:
        raise HTTPException(422, "No speech found in this video")
    open(ass, "w", encoding="utf-8").write(build_ass(words))

    subprocess.run(["ffmpeg", "-y", "-i", src, "-vf", f"ass={ass}", "-c:a", "copy",
                    "-preset", "veryfast", out], check=True, capture_output=True, cwd=work)
    return FileResponse(out, media_type="video/mp4", filename="captioned.mp4")
