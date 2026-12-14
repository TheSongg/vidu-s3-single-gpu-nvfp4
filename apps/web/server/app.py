"""Text-driven live avatar API: WebSocket events + MJPEG frames + TTS audio."""
import asyncio, json, os, shutil, subprocess, sys, uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
import httpx

ROOT=Path(__file__).resolve().parents[3]
WORK=Path(os.getenv("VIDU_WORKSPACE",ROOT/"vidu-s3-workspace")).resolve()
VIDU=Path(os.getenv("VIDU_S3_ROOT",WORK/"Vidu-S3")).resolve()
MODELS=Path(os.getenv("VIDU_MODEL_ROOT",WORK/"models")).resolve()
CACHE=Path(os.getenv("VIDU_QUANT_CACHE",WORK/"quant_cache")).resolve()
IMAGE=Path(os.getenv("AVATAR_IMAGE",ROOT/"assets/avatar_example_image.png")).resolve()
RUNNER=ROOT/"apps/web/server/stream_avatar.py"
OUTPUT=Path(os.getenv("AVATAR_LIVE_OUTPUT",WORK/"live_sessions")).resolve()
app=FastAPI(title="Vidu S3 Live Avatar",version="0.1.0")
active=None; lock=asyncio.Lock(); sockets={}
class Message(BaseModel):
    text:str=Field(min_length=1,max_length=2000)

async def emit(sid,event):
    for ws in list(sockets.get(sid,set())):
        try: await ws.send_json(event)
        except Exception: sockets.get(sid,set()).discard(ws)

async def llm(history,text):
    base=os.getenv("LLM_BASE_URL","http://127.0.0.1:8000/v1").rstrip("/")
    model=os.getenv("LLM_MODEL")
    if not model: raise RuntimeError("LLM_MODEL is not configured")
    headers={"Authorization":"Bearer "+os.environ["LLM_API_KEY"]} if os.getenv("LLM_API_KEY") else {}
    msgs=[{"role":"system","content":os.getenv("LLM_SYSTEM_PROMPT","You are a concise, friendly conversational avatar.")},*history,{"role":"user","content":text}]
    async with httpx.AsyncClient(timeout=120) as c:
        r=await c.post(base+"/chat/completions",headers=headers,json={"model":model,"messages":msgs,"temperature":0.7})
        r.raise_for_status(); return r.json()["choices"][0]["message"]["content"].strip()

async def tts(text,path):
    url=os.getenv("TTS_URL")
    if not url: raise RuntimeError("TTS_URL is not configured")
    headers={"Authorization":"Bearer "+os.environ["TTS_API_KEY"]} if os.getenv("TTS_API_KEY") else {}
    payload={"text":text,"voice":os.getenv("TTS_VOICE","default"),"format":"wav","sample_rate":48000}
    async with httpx.AsyncClient(timeout=180) as c:
        r=await c.post(url,json=payload,headers=headers); r.raise_for_status()
        if "json" in r.headers.get("content-type",""):
            data=r.json()
            if data.get("audio_base64"):
                import base64; audio=base64.b64decode(data["audio_base64"])
            elif data.get("audio_url"):
                a=await c.get(data["audio_url"]); a.raise_for_status(); audio=a.content
            else: raise RuntimeError("TTS JSON must return audio_url or audio_base64")
        else: audio=r.content
    if not audio: raise RuntimeError("TTS returned empty audio")
    path.write_bytes(audio)

def duration(path):
    import soundfile as sf
    info=sf.info(str(path)); return max(1.0,round((info.frames/info.samplerate)*2)/2)

async def process_turn(s,text):
    sid=s["id"]
    try:
        await emit(sid,{"type":"status","status":"thinking"})
        answer=await llm(s["history"],text)
        s["history"] += [{"role":"user","content":text},{"role":"assistant","content":answer}]
        await emit(sid,{"type":"assistant_text","text":answer})
        turn=s["turn"]+1; s["turn"]=turn; td=Path(s["dir"])/f"turn-{turn:04d}"; td.mkdir(parents=True,exist_ok=True)
        audio=td/"speech.wav"
        await emit(sid,{"type":"status","status":"synthesizing"}); await tts(answer,audio)
        s["audio"]=str(audio); s["frames"]=str(td/"frames"); Path(s["frames"]).mkdir()
        await emit(sid,{"type":"audio_ready","url":f"/api/session/{sid}/audio"})
        await emit(sid,{"type":"status","status":"generating_video"})
        cmd=[sys.executable,str(RUNNER),"--image",str(IMAGE),"--audio",str(audio),"--frames-dir",s["frames"],
          "--vidu-root",str(VIDU),"--model-root",str(MODELS),"--quant-cache-dir",str(CACHE),
          "--duration",str(duration(audio)),"--resolution",os.getenv("AVATAR_RESOLUTION","384"),
          "--quant-backend",os.getenv("AVATAR_QUANT_BACKEND","nvfp4"),
          "--prompt",os.getenv("AVATAR_PROMPT","A natural, friendly person speaking to the camera.")]
        proc=await asyncio.create_subprocess_exec(*cmd,cwd=str(ROOT),stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
        s["proc"]=proc
        while line:=await proc.stdout.readline():
            try: item=json.loads(line.decode(errors="replace"))
            except ValueError: await emit(sid,{"type":"log","message":line.decode(errors="replace").rstrip()}); continue
            if item.get("event")=="chunk_ready": await emit(sid,{"type":"video_progress",**item})
        code=await proc.wait(); s["proc"]=None
        if code: raise RuntimeError(f"Vidu worker exited with code {code}")
        await emit(sid,{"type":"turn_complete","turn":turn})
    except Exception as e: await emit(sid,{"type":"error","message":str(e)})
    finally: s["busy"]=False

@app.get("/api/health")
async def health(): return {"ok":True,"active_session":active["id"] if active else None}

@app.post("/api/session")
async def create():
    global active
    async with lock:
        if active: raise HTTPException(409,"Only one live session is allowed")
        if not IMAGE.is_file(): raise HTTPException(500,f"Avatar image missing: {IMAGE}")
        sid=uuid.uuid4().hex; d=OUTPUT/sid; d.mkdir(parents=True,exist_ok=True)
        active={"id":sid,"dir":str(d),"history":[],"turn":0,"busy":False,"proc":None,"frames":None,"audio":None}
        sockets[sid]=set(); return {"session_id":sid,"websocket":f"/api/session/{sid}/ws"}

@app.post("/api/session/{sid}/message")
async def message(sid:str,body:Message):
    s=active
    if not s or s["id"]!=sid: raise HTTPException(404,"Session not found")
    if s["busy"]: raise HTTPException(409,"Previous turn is still processing")
    s["busy"]=True; asyncio.create_task(process_turn(s,body.text.strip()))
    return {"accepted":True,"turn":s["turn"]+1}

@app.websocket("/api/session/{sid}/ws")
async def ws(websocket:WebSocket,sid:str):
    if not active or active["id"]!=sid: await websocket.close(code=4404); return
    await websocket.accept(); sockets.setdefault(sid,set()).add(websocket)
    await websocket.send_json({"type":"connected","session_id":sid})
    try:
        while True: await websocket.receive_text()
    except WebSocketDisconnect: sockets.get(sid,set()).discard(websocket)

@app.get("/api/session/{sid}/audio")
async def get_audio(sid:str):
    if not active or active["id"]!=sid or not active.get("audio"): raise HTTPException(404,"Audio not ready")
    return FileResponse(active["audio"],media_type="audio/wav")

@app.get("/api/session/{sid}/stream.mjpg")
async def stream(sid:str):
    s=active
    if not s or s["id"]!=sid: raise HTTPException(404,"Session not found")
    async def body():
        sent=set()
        while active and active["id"]==sid:
            folder=s.get("frames")
            if folder:
                for p in sorted(Path(folder).glob("*.jpg")):
                    if p.name in sent: continue
                    sent.add(p.name); b=p.read_bytes()
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "+str(len(b)).encode()+b"\r\n\r\n"+b+b"\r\n"
            if not s["busy"]: break
            await asyncio.sleep(.04)
    return StreamingResponse(body(),media_type="multipart/x-mixed-replace; boundary=frame")

@app.delete("/api/session/{sid}")
async def close(sid:str):
    global active
    async with lock:
        s=active
        if not s or s["id"]!=sid: raise HTTPException(404,"Session not found")
        proc=s.get("proc")
        if proc and proc.returncode is None:
            proc.terminate()
            try: await asyncio.wait_for(proc.wait(),5)
            except asyncio.TimeoutError: proc.kill(); await proc.wait()
        shutil.rmtree(s["dir"],ignore_errors=True); sockets.pop(sid,None); active=None
        return {"closed":True}
