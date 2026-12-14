param(
  [Parameter(Mandatory=$true)]
  [ValidateSet('prepare','stt','infer','export','evaluate','catalog','all')]
  [string]$Stage,
  [string]$Asset='all'
)
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$STT=Join-Path $Root '.venv-stt\Scripts\python.exe'
$Qwen='C:\Users\tech\.aside\runtime\python\runtime\python.exe'
$Run=Join-Path $Root 'runs\baseline_20261103'
$env:PYTHONUTF8='1'
$mutex=[System.Threading.Mutex]::new($false,'Local\KBCBroadcastBaselineV4')
$acquired=$false
function Invoke-Checked([string]$Exe,[string[]]$Arguments){
  & $Exe @Arguments
  if($LASTEXITCODE -ne 0){throw "Process failed: $Exe $Arguments (exit $LASTEXITCODE)"}
}
try{
  $acquired=$mutex.WaitOne(0)
  if(-not $acquired){throw 'A v4 runner is already active. No parallel duplicate execution.'}
  if($Stage -in @('prepare','all')){Invoke-Checked $STT @('-u',"$Root\media_stt.py",'prepare','--asset',$Asset)}
  if($Stage -in @('stt','all')){
    Invoke-Checked $STT @('-u',"$Root\media_stt.py",'stt','--asset',$Asset)
    Invoke-Checked $STT @('-u',"$Root\media_stt.py",'compare','--asset',$Asset)
    Invoke-Checked $STT @('-u',"$Root\media_stt.py",'inputs','--asset',$Asset)
  }
  if($Stage -in @('infer','all')){Invoke-Checked $Qwen @('-u',"$Root\infer_qwen.py",'--asset',$Asset)}
  if($Stage -in @('export','all')){
    Invoke-Checked $STT @("$Root\postprocess_seams.py",'--asset',$Asset)
    Invoke-Checked $STT @('-u',"$Root\export_review.py",'--asset',$Asset)
  }
  if($Stage -in @('evaluate','all')){
    $ids=if($Asset -eq 'all'){@('l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY')}else{@($Asset)}
    foreach($id in $ids){Invoke-Checked $STT @("$Root\evaluate_baseline.py",'--run-dir',$Run,'--asset-id',$id)}
  }
  if($Stage -in @('catalog','all')){Invoke-Checked $STT @("$Root\build_catalog.py",'--run-dir',$Run)}
}finally{
  if($acquired){$mutex.ReleaseMutex()}
  $mutex.Dispose()
}
# No training, model-weight writes, background scheduling, or automatic retry is implemented here.
