#requires -Version 5.1
[CmdletBinding()]
param([string]$DataDir = $env:DATA_DIR, [string]$PyannotePython = "3.11", [string]$NemoPython = "3.13")
$ErrorActionPreference = 'Stop'
if (!$DataDir) { $DataDir = 'Train&Dev_v4-small' }
$root = $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $dataPath = (Resolve-Path -LiteralPath $DataDir).Path
    if (!(Test-Path -LiteralPath $dataPath -PathType Container)) { throw "Not a dataset directory: $dataPath" }
    $null = Get-Command py -ErrorAction Stop
    function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $Arguments" }
    }
    function New-Environment([string]$Name, [string]$Version, [string]$Requirements, [string[]]$TorchPackages) {
        $exe = Join-Path $root "$Name/Scripts/python.exe"
        if (!(Test-Path -LiteralPath $exe)) { Invoke-Checked 'py' @("-$Version",'-m','venv',$Name) }
        $actual = & $exe -c 'import sys; print(str(sys.version_info.major)+chr(46)+str(sys.version_info.minor))'
        if ($LASTEXITCODE -ne 0 -or $actual -ne $Version) { throw "Wrong Python in $Name (expected $Version, found $actual). Rename the environment and rerun." }
        Invoke-Checked $exe (@('-m','pip','install','--index-url','https://download.pytorch.org/whl/cpu') + $TorchPackages)
        Invoke-Checked $exe @('-m','pip','install','-r',$Requirements)
        Invoke-Checked $exe @('-m','pip','check')
    }
    New-Environment '.venv-pyannote' $PyannotePython 'requirements-pyannote-windows.txt' @('torch==2.8.0+cpu','torchaudio==2.8.0+cpu')
    New-Environment '.venv-titanet-nmesc' $NemoPython 'requirements-titanet-nmesc-windows.txt' @('torch==2.14.1+cpu')
    $p = Join-Path $root '.venv-pyannote/Scripts/python.exe'
    $n = Join-Path $root '.venv-titanet-nmesc/Scripts/python.exe'
    Invoke-Checked $p @('-c','import numpy, torch, torchaudio, pyannote.audio; assert torch.__version__.endswith(chr(43)+chr(99)+chr(112)+chr(117)); assert torchaudio.__version__ == torch.__version__')
    Invoke-Checked $n @('-c','import numpy, torch; from nemo.collections.asr.models import EncDecSpeakerLabelModel; from nemo.collections.asr.parts.utils.offline_clustering import SpeakerClustering; assert torch.__version__.endswith(chr(43)+chr(99)+chr(112)+chr(117))')
    Invoke-Checked $p @('-m','compileall','-q','scripts')
    foreach ($s in @('0.setup/prepare_diarization_data.py','0.setup/prepare_oracle_vad.py','2.pyannote/ear1_e7c_batch_state_export.py','3.hybrid_windows/prepare_hybrid_windows.py','8.evaluation/evaluate_diarization_official_uem.py')) { Invoke-Checked $p @("scripts/$s",'--help') | Out-Null }
    foreach ($s in @('4.titanet_embedding/extract_window_embeddings.py','5.clustering/run_nmesc_cached.py','6.short_speech_assignment/assign_short_speech_windows.py','7.overlap_speaker_attribution/attribute_overlap_speakers.py')) { Invoke-Checked $n @("scripts/$s",'--help') | Out-Null }
    $old = $env:PYTHONPATH
    try {
        $env:PYTHONPATH = (@("$root/scripts/3.hybrid_windows","$root/scripts/4.titanet_embedding",$old) | Where-Object { $_ }) -join ';'
        Invoke-Checked $n @('-m','unittest','discover','-s','tests','-p','test_prepare_*.py')
        $env:PYTHONPATH = (@("$root/scripts/4.titanet_embedding",$old) | Where-Object { $_ }) -join ';'
        Invoke-Checked $n @('-m','unittest','discover','-s','tests','-p','test_extract_window_embeddings.py')
        $env:PYTHONPATH = (@("$root/scripts/6.short_speech_assignment","$root/scripts/7.overlap_speaker_attribution",$old) | Where-Object { $_ }) -join ';'
        Invoke-Checked $n @('-m','unittest','discover','-s','tests','-p','test_assign_*.py')
    } finally { $env:PYTHONPATH = $old }
    Invoke-Checked $p @('scripts/0.setup/prepare_oracle_vad.py','--self-test')
    foreach ($ch in @('R1','D1')) { Invoke-Checked $p @('scripts/0.setup/prepare_diarization_data.py',$dataPath,'--source',$ch) }
    Invoke-Checked $p @('scripts/0.setup/prepare_oracle_vad.py','--input-dir','outputs/0.setup/rttm_correct','--output-dir','outputs/0.setup/vad','--source','both')
    Write-Host 'Setup and basic checks completed successfully.'
} finally { Pop-Location }
