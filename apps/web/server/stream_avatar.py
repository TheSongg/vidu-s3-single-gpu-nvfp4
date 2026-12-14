#!/usr/bin/env python3
"""Incrementally decode Avatar Mini chunks without changing model or quantization code."""
import argparse, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import run_avatar_mini as p

def main():
    ap=argparse.ArgumentParser()
    for name in ("image","audio","frames-dir","vidu-root","model-root","quant-cache-dir"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--resolution",type=int,default=384)
    ap.add_argument("--duration",type=float,required=True)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--prompt",default="A natural, friendly person speaking directly to the camera.")
    ap.add_argument("--quant-backend",choices=("int8","fp8","nvfp4"),default="nvfp4")
    n=ap.parse_args(); n.frames_dir.mkdir(parents=True,exist_ok=True)
    args=p.arguments(["--image",str(n.image),"--audio",str(n.audio),"--vidu-root",str(n.vidu_root),
      "--model-root",str(n.model_root),"--quant-cache-dir",str(n.quant_cache_dir),
      "--resolution",str(n.resolution),"--duration",str(n.duration),"--seed",str(n.seed),
      "--prompt",n.prompt,"--quant-backend",n.quant_backend,"--skip-refiner"])
    data=p.preflight(args)
    import torch
    from engine.apps.media import frames_from_video
    from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone
    from PIL import Image
    if not torch.cuda.is_available(): raise RuntimeError("Avatar inference requires CUDA")
    torch.cuda.set_device(0); report={}; frame_index=0
    with torch.inference_mode():
        p.prepare_cpu(args,data,{})
        p.encode_references(args,data)
        vae=p.make_vae(args.model_root,light=True)
        try:
            model,info=load_or_convert_backbone(args.model_root/p.BACKBONE,backend=args.quant_backend,
                device=p.DEVICE,**p.cache_options(args))
            try:
                for ci,(segment,request) in enumerate(p.avatar_requests(args,data,report)):
                    started=time.perf_counter()
                    latent=model.infer(request).video_latent
                    host,_=p.decode_chunk(vae,latent,data["low_hw"],ci==0,{"index":ci})
                    rgb=frames_from_video(host.permute(1,0,2,3))
                    for frame in rgb:
                        Image.fromarray(frame.numpy()).save(n.frames_dir/f"{frame_index:08d}.jpg",quality=88)
                        frame_index+=1
                    print(json.dumps({"event":"chunk_ready","chunk":ci,"frames":frame_index,
                      "chunk_ms":round((time.perf_counter()-started)*1000,2),
                      "quant_cache_hit":info.get("cache_hit",False)}),flush=True)
                    del latent,host,rgb
            finally: model.release()
        finally: vae.streaming_decode_finish(); vae.release()
    print(json.dumps({"event":"complete","frames":frame_index}),flush=True)
if __name__=="__main__": main()
