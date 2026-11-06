import argparse,json,math
from pathlib import Path
import av,numpy as np
from export_final_exact import gray
from media_stt import RUN,read,write
ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);a=ap.parse_args()
asset=read(RUN/'assets'/'l8kl_k2YpoY'/'asset.json');file=next(a.folder.glob('12_*.partial.mp4'));t=1020.0
with av.open(str(file)) as c:
    c.seek(int(34*av.time_base),backward=True)
    last=None
    for frame in c.decode(video=0):last=frame
    image=gray(last);outpts=float(last.pts*last.time_base)
rows=[]
with av.open(asset['source_path']) as c:
    c.seek(int((t-2)*av.time_base),backward=True)
    for frame in c.decode(video=0):
        ft=float(frame.pts*frame.time_base)-asset['video_origin_sec']
        if ft<t-.15:continue
        if ft>t+.15:break
        mse=float(np.mean((image-gray(frame))**2));rows.append({'source_sec':ft,'psnr_db':10*math.log10(255**2/(mse+1e-9))})
result={'file':str(file),'requested_end':t,'output_last_pts':outpts,'source_candidates':rows}
write(a.folder/'boundary_12_diagnostic.json',result);print(json.dumps(result,ensure_ascii=False))
