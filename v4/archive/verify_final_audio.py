"""Check finished exact-cut audio against original source at both requested boundaries."""
import argparse,json,subprocess,datetime
from pathlib import Path
import numpy as np
from media_stt import FFMPEG,read,write

def pcm(file,start,length):
    cmd=[str(FFMPEG),'-hide_banner','-loglevel','error','-nostdin','-threads','2','-ss',f'{start:.6f}',
         '-i',str(file),'-t',f'{length:.6f}','-map','0:a:0','-vn','-ac','1','-ar','16000','-f','f32le','pipe:1']
    p=subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return np.frombuffer(p.stdout,dtype='<f4').astype(np.float64)

def compare(ref,out):
    n=min(len(ref),len(out));assert n>=6400
    x=ref[:n]-np.mean(ref[:n]);y=out[:n]-np.mean(out[:n])
    rmsx=float(np.sqrt(np.mean(x*x)));rmsy=float(np.sqrt(np.mean(y*y)))
    if rmsx<0.0001:
        assert rmsy<0.001
        return {'status':'quiet_reference_energy_consistent','reference_rms':rmsx,'output_rms':rmsy}
    best=(-1,None)
    for lag in range(-160,161):
        a=x[max(0,lag):min(n,n+lag)];b=y[max(0,-lag):min(n,n-lag)]
        score=float(np.dot(a,b)/(np.sqrt(np.dot(a,a)*np.dot(b,b))+1e-20))
        if score>best[0]:best=score,lag
    result={'status':'matched' if best[0]>=0.95 else 'needs_inspection','correlation':round(best[0],6),'best_lag_ms':best[1]/16,
            'reference_rms':round(rmsx,6),'output_rms':round(rmsy,6),'samples_compared':n}
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);a=ap.parse_args();m=read(a.folder/'manifest.json')
    assert m['status']=='complete';rows=[]
    for clip in m['clips']:
        duration=clip['requested_duration_sec'];file=Path(clip['file']);tests={}
        subprocess.run([str(FFMPEG),'-hide_banner','-loglevel','error','-nostdin','-threads','2','-i',str(file),'-map','0:a:0','-vn','-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        for label,relative in [('start',0),('end',duration-3.0)]:
            tests[label]=compare(pcm(m['source_path'],clip['export_start_sec']+relative,3.0),pcm(file,relative,3.0))
        row={'number':clip['number'],'all_audio_decoded':True,**tests};rows.append(row);print(json.dumps(row),flush=True)
    result={'checked_at':datetime.datetime.now().astimezone().isoformat(),'article_count':len(rows),'comparison_window_sec':3.0,
        'maximum_alignment_search_ms':10,'minimum_required_correlation':0.95,'checks':rows,
        'status':'passed' if all(r[k]['status'] in ('matched','quiet_reference_energy_consistent') for r in rows for k in ('start','end')) else 'needs_inspection'}
    write(a.folder/'audio_verification.json',result)
    assert result['status']=='passed','Audio comparison requires inspection'
    print(json.dumps({'audio_verification':result['status'],'article_count':len(rows)}),flush=True)
if __name__=='__main__':main()
