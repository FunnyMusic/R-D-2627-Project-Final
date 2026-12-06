#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Session, [switch]$All,
    [ValidateSet('D1','R1','both')][string]$Channel = 'D1',
    [string]$SplitFile, [switch]$Prepare, [switch]$Freeze, [switch]$Compare,
    [switch]$Force, [ValidateRange(1,1024)][int]$Jobs = 1,
    [string]$Algo = 'nmesc', [string]$ClusterScript, [string[]]$ClusterArgs,
    [string]$RunName, [string]$DataDir = $env:DATA_DIR,
    [ValidateSet('auto','cpu','cuda')][string]$Device = $(if ($env:DEVICE) {$env:DEVICE} else {'auto'})
)
$ErrorActionPreference = 'Stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
function Get-DefaultValue($value,$fallback) { if ($value) { $value } else { $fallback } }
function Ensure-Directory($path) { [void][IO.Directory]::CreateDirectory($path) }
function Exists($path) { Test-Path -LiteralPath $path -PathType Leaf }
function PathAt($base,$path) { if ([IO.Path]::IsPathRooted($path)) { $path } else { Join-Path $base $path } }
$root = (Resolve-Path -LiteralPath (Get-DefaultValue $env:ROOT $PSScriptRoot)).Path
Push-Location -LiteralPath $root
$workers = @()
$oldThreads = @{}
try {
    if ($Prepare -and $Freeze) { throw '-Prepare and -Freeze cannot be combined.' }
    if ($All -and $Session) { throw 'Choose either -All or -Session.' }
    $p = PathAt $root (Get-DefaultValue $env:PY_OVERLAP '.venv-pyannote/Scripts/python.exe')
    $n = PathAt $root (Get-DefaultValue $env:PY_NEMO '.venv-titanet-nmesc/Scripts/python.exe')
    $out = Join-Path $root 'outputs'
    if (!(Exists $n)) { throw "Python interpreter not found: $n" }
    if ($Compare) {
        & $n 'scripts/compare_diarization_runs.py' "$out/8.evaluation/runs"
        if ($LASTEXITCODE -ne 0) { throw 'Comparison failed.' }
        return
    }
    if (!(Exists $p)) { throw "Python interpreter not found: $p" }
    $data = (Resolve-Path -LiteralPath (PathAt $root (Get-DefaultValue $DataDir 'Train&Dev_v4-small'))).Path
    $RunName = Get-DefaultValue $RunName $Algo
    foreach ($v in @($RunName,$Algo)) { if ($v -notmatch '^[A-Za-z0-9_.-]+$' -or $v -in @('.','..')) { throw "Invalid run/algorithm name: $v" } }
    $ClusterScript = PathAt $root (Get-DefaultValue $ClusterScript "scripts/5.clustering/run_${Algo}_cached.py")
    if (!$Prepare -and !(Exists $ClusterScript)) { throw "Missing clustering script: $ClusterScript" }
    if (!$PSBoundParameters.ContainsKey('ClusterArgs') -and $Algo -eq 'nmesc') { $ClusterArgs = @('--max-speakers',(Get-DefaultValue $env:MAX_SPEAKERS '12'),'--seed',(Get-DefaultValue $env:SEED '42')) }
    $gpu = $false
    if ($Device -ne 'cpu') {
        foreach ($exe in @($p,$n)) {
            & $exe -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' 2>$null
            if ($LASTEXITCODE -eq 0) { $gpu = $true }
        }
        if ($Device -eq 'cuda' -and !$gpu) { throw 'CUDA requested but unavailable.' }
        if ($gpu -and $Jobs -gt 1) { Write-Host 'CUDA detected; limiting jobs to one.'; $Jobs = 1 }
    }
    $threads = $env:THREADS
    if (!$threads -and $Jobs -gt 1) { $threads = [string][Math]::Max(1,[Math]::Floor([Environment]::ProcessorCount/$Jobs)) }
    if ($threads) { foreach ($key in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')) { $oldThreads[$key] = [Environment]::GetEnvironmentVariable($key,'Process'); [Environment]::SetEnvironmentVariable($key,$threads,'Process') } }
    if (!$All -and !$Session) {
        $choice = Read-Host 'Run one session (1) or all sessions (2)'
        if ($choice -eq '2') { $All = $true } else { Get-ChildItem -LiteralPath $data -Directory | Select-Object -ExpandProperty Name | Out-Host; $Session = Read-Host 'Session' }
        if (!$PSBoundParameters.ContainsKey('Channel')) { $answer = Read-Host 'Channel D1/R1/both (default D1)'; if ($answer) { $Channel = $answer } }
    }
    if ($Channel -notin @('D1','R1','both')) { throw 'Invalid channel.' }
    $channels = if ($Channel -eq 'both') { @('D1','R1') } else { @($Channel.ToUpperInvariant()) }
    $protocol = Join-Path $root 'split_tr55_dev7.lst'
    $active = @(Get-Content -LiteralPath $protocol | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^\d{8}-\d+$' })
    if (!$active.Count -or $active -contains '20260916-5' -or @($active | Select-Object -Unique).Count -ne $active.Count) { throw "Invalid active session list: $protocol" }
    $sessions = if ($All) { $active } else { @($Session) }
    if ($All -and $SplitFile) {
        $selected = @(Get-Content -LiteralPath (PathAt $root $SplitFile) | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^\d{8}-\d+$' })
        foreach ($id in $selected) { if ($id -notin $active) { throw "Session outside active protocol: $id" } }
        $sessions = @($sessions | Where-Object { $_ -in $selected })
    }
    foreach ($id in $sessions) { if ($id -notin $active) { throw "Session outside active protocol: $id" } }
    if (!$sessions) { throw 'No sessions selected.' }
    $prepLog = "$out/2.pyannote/logs/prepare"
    $stateDir = "$out/2.pyannote/speech_states/E7C"
    $evalDir = "$out/8.evaluation/runs/$RunName"
    $cfg = @{
        Root=$root; Data=$data; Out=$out; P=$p; N=$n; Device=$Device; Prepare=[bool]$Prepare; Freeze=[bool]$Freeze; Force=[bool]$Force
        Model=(Get-DefaultValue $env:MODEL 'models/pyannote-segmentation-3.0/pytorch_model.bin'); MaxSeconds=(Get-DefaultValue $env:MAX_SECONDS '2.0'); MinSeconds=(Get-DefaultValue $env:MIN_EMBED_SECONDS '0.5'); MaxGap=$env:MAX_GAP
        Algo=$Algo; ClusterScript=$ClusterScript; ClusterArgs=@($ClusterArgs | Where-Object { $null -ne $_ }); PrepLog=$prepLog; StateDir=$stateDir; EvalDir=$evalDir
        ClusterDir="$out/5.clustering/runs/$RunName"; ShortDir="$out/6.short_speech_assignment/runs/$RunName"; OverlapDir="$out/7.overlap_speaker_attribution/runs/$RunName"; BatchDone=$false
    }
    Ensure-Directory $prepLog
    if (!$Freeze) { Ensure-Directory $stateDir; Ensure-Directory "$out/3.hybrid_windows"; 'recording,step,seconds' | Set-Content -LiteralPath "$prepLog/timings.csv" -Encoding ascii }
    if (!$Prepare) {
        foreach ($d in @($cfg.ClusterDir,$cfg.ShortDir,$cfg.OverlapDir,"$evalDir/logs")) { Ensure-Directory $d }
        'recording,DER' | Set-Content -LiteralPath "$evalDir/der_results.csv" -Encoding ascii
        'recording,step,seconds' | Set-Content -LiteralPath "$evalDir/timings.csv" -Encoding ascii
        @("date: $(Get-Date -Format o)","run_name: $RunName","algo: $Algo","cluster_script: $ClusterScript","cluster_args: $ClusterArgs","max_gap: $($cfg.MaxGap)","frozen: $Freeze","channel: $Channel","jobs: $Jobs","device: $Device") | Set-Content -LiteralPath "$evalDir/run_config.txt" -Encoding utf8
    }
    $tasks = @(); $need = @()
    foreach ($s in $sessions) {
        if (!(Test-Path -LiteralPath "$data/$s" -PathType Container)) { throw "Session not found: $s" }
        foreach ($ch in $channels) {
            $name = "${s}_${ch}"; $audio = "$data/$s/$ch.WAV"; if (!(Exists $audio)) { $audio = "$data/$s/$ch.wav" }; $ref = "$out/0.setup/rttm_correct/$name.rttm"
            $tasks += @{Session=$s; Channel=$ch; Name=$name; Audio=$audio; Ref=$ref}
            if ((Exists $audio) -and ($Prepare -or (Exists $ref)) -and ($Force -or !(Exists "$stateDir/recordings/${name}_regions.csv"))) { $need += $s }
        }
    }
    # Native stderr is captured in logs, not treated as a PowerShell terminating error.
    if (!$Freeze -and $need.Count) {
        $need = @($need | Select-Object -Unique)
        $a = @('scripts/2.pyannote/ear1_e7c_batch_state_export.py','--root',$root,'--data-dir',$data,'--sessions') + $need + @('--channels') + $channels + @('--model',$cfg.Model,'--device',$Device,'--output-dir',$stateDir)
        if ($Force) { $a += '--overwrite' }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $ErrorActionPreference = 'Continue'
        & $p @a *> "$prepLog/e7c_batch.log"
        $rc = $LASTEXITCODE; $ErrorActionPreference = 'Stop'
        $cfg.BatchDone = ($rc -eq 0)
        "ALL,1 E7C batch (all sessions),$([int]$sw.Elapsed.TotalSeconds)" | Add-Content -LiteralPath "$prepLog/timings.csv" -Encoding ascii
        if (!$cfg.BatchDone) { Write-Warning 'Batch E7C failed; retrying missing recordings individually.' }
    }
    # Each worker returns its own timings and DER. Only the parent writes shared CSVs.
    $worker = {
        param($c,$t)
        $ErrorActionPreference = 'Stop'
        Set-Location -LiteralPath $c.Root
        $name = $t.Name; $times = [Collections.Generic.List[object]]::new()
        $result = [ordered]@{Name=$name; Status='Failed'; DER=$null; Times=$times; Message=''}
        function Has($x) { Test-Path -LiteralPath $x -PathType Leaf }
        function Step($label,$exe,[string[]]$argv,$expected,$stage,$log,[bool]$always=$false) {
            if (!$always -and !$c.Force -and $expected -and (Has $expected)) { return }
            $sw = [Diagnostics.Stopwatch]::StartNew()
            $ErrorActionPreference = 'Continue'
            & $exe @argv 2>&1 | Out-File -LiteralPath $log -Encoding utf8 -Append
            $rc = $LASTEXITCODE
            $ErrorActionPreference = 'Stop'
            $times.Add([pscustomobject]@{stage=$stage; recording=$name; step=$label; seconds=[int]$sw.Elapsed.TotalSeconds})
            if ($rc -ne 0) { throw "$label failed ($rc); see $log" }
            if ($expected -and !(Has $expected)) { throw "$label missing output: $expected" }
        }
        try {
            if (!(Has $t.Audio) -or (!$c.Prepare -and !(Has $t.Ref))) { $result.Status='Skipped'; $result.Message='Missing audio or reference RTTM'; return [pscustomobject]$result }
            $regions = "$($c.StateDir)/recordings/${name}_regions.csv"
            $windows = "$($c.Out)/3.hybrid_windows/${name}_hybrid_windows.csv"
            $emb = "$($c.Out)/4.titanet_embedding/embeddings/${name}_hybrid"
            if ($c.Freeze) {
                if (!(Has $regions) -or !(Has $windows) -or !(Has "$emb/embeddings.npy")) { $result.Status='Skipped'; $result.Message='Frozen cache incomplete'; return [pscustomobject]$result }
            } else {
                $log = "$($c.PrepLog)/$name.log"; '' | Set-Content -LiteralPath $log -Encoding utf8
                if (!($c.BatchDone -and (Has $regions))) {
                    $a = @('scripts/2.pyannote/ear1_e7c_batch_state_export.py','--root',$c.Root,'--data-dir',$c.Data,'--sessions',$t.Session,'--channels',$t.Channel,'--model',$c.Model,'--device',$c.Device,'--output-dir',$c.StateDir)
                    if ($c.Force) { $a += '--overwrite' }
                    Step '2 E7C state export' $c.P $a $regions 'prepare' $log
                }
                Step '3 hybrid windows' $c.P @('scripts/3.hybrid_windows/prepare_hybrid_windows.py',$regions,'--output',$windows,'--max-seconds',$c.MaxSeconds,'--min-embed-seconds',$c.MinSeconds) $windows 'prepare' $log
                Step '4 TitaNet embeddings' $c.N @('scripts/4.titanet_embedding/extract_window_embeddings.py','--windows',$windows,'--root',$c.Root,'--data-dir',$c.Data,'--output-dir',$emb,'--min-seconds',$c.MinSeconds,'--device',$c.Device) "$emb/embeddings.npy" 'prepare' $log
            }
            if ($c.Prepare) { $result.Status='OK'; return [pscustomobject]$result }
            $log = "$($c.EvalDir)/logs/$name.log"; '' | Set-Content -LiteralPath $log -Encoding utf8
            $labels = "$($c.ClusterDir)/${name}_$($c.Algo)_labels.csv"; $npy = "$labels.npy"
            $short = "$($c.ShortDir)/${name}_short_speech_assigned.rttm"
            $diag = "$($c.ShortDir)/${name}_short_speech_assignment.csv"
            $final = "$($c.OverlapDir)/${name}_overlap_attributed.rttm"
            if ($c.Force -or !(Has $npy)) {
                $alt = "$emb/outputs/clustering/$([IO.Path]::GetFileName($labels)).npy"
                foreach ($f in @($npy,$alt)) { if (Has $f) { Remove-Item -LiteralPath $f -Force } }
                $a = @($c.ClusterScript,'--embedding-dir',$emb,'--output-labels',$labels,'--device',$c.Device) + @($c.ClusterArgs)
                Step "5 clustering ($($c.Algo))" $c.N $a $null 'run' $log $true
                if (!(Has $npy) -and (Has $alt)) { Copy-Item -LiteralPath $alt -Destination $npy }
                if (!(Has $npy)) { throw "Missing cluster labels: $npy" }
            }
            Step '6 short speech-window assignment' $c.N @('scripts/6.short_speech_assignment/assign_short_speech_windows.py','--hybrid-windows',$windows,'--embedding-dir',$emb,'--labels',$npy,'--output',$short,'--diagnostics',$diag) $short 'run' $log
            $a = @('scripts/7.overlap_speaker_attribution/attribute_overlap_speakers.py','--base-rttm',$short,'--regions',$regions,'--output',$final)
            if ($c.MaxGap) { $a += @('--max-gap',$c.MaxGap) }
            Step '7 overlap speaker attribution' $c.N $a $final 'run' $log
            $ev = "$($c.EvalDir)/logs/${name}_eval.log"; '' | Set-Content -LiteralPath $ev -Encoding utf8
            Step '8 evaluate' $c.P @('scripts/8.evaluation/evaluate_diarization_official_uem.py','--reference',$t.Ref,'--hypothesis',$final,'--audio',$t.Audio) $null 'run' $ev $true
            $lines = Get-Content -LiteralPath $ev; $lines | Add-Content -LiteralPath $log -Encoding utf8
            $der = $null
            foreach ($line in $lines) { if ($line -match '(?i)DER[^0-9-]*(-?[0-9]+(?:\.[0-9]+)?)') { $der = [double]::Parse($Matches[1],[Globalization.CultureInfo]::InvariantCulture) } }
            if ($null -eq $der) { throw "Could not parse DER: $ev" }
            $result.DER=$der; $result.Status='OK'
        } catch { $result.Message=$_.Exception.Message }
        [pscustomobject]$result
    }
    $results = [Collections.Generic.List[object]]::new()
    function Save-Result($r) {
        $results.Add($r)
        Write-Host "$($r.Name): $($r.Status) $($r.Message) $(if ($null -ne $r.DER) { 'DER=' + $r.DER })"
        foreach ($t in $r.Times) {
            $file = if ($t.stage -eq 'prepare') { "$prepLog/timings.csv" } else { "$evalDir/timings.csv" }
            "$($t.recording),$($t.step),$($t.seconds)" | Add-Content -LiteralPath $file -Encoding ascii
        }
        if (!$Prepare -and $r.Status -eq 'OK') { "$($r.Name),$($r.DER.ToString([Globalization.CultureInfo]::InvariantCulture))" | Add-Content -LiteralPath "$evalDir/der_results.csv" -Encoding ascii }
    }
    if ($Jobs -eq 1) { foreach ($t in $tasks) { Save-Result (& $worker $cfg $t) } }
    else {
        foreach ($t in $tasks) {
            while ($workers.Count -ge $Jobs) {
                $done = Wait-Job -Job $workers -Any
                $r = Receive-Job -Job $done
                if (!$r) { throw "Worker $($done.Id) returned no result." }
                Save-Result $r; Remove-Job -Job $done; $workers = @($workers | Where-Object Id -ne $done.Id)
            }
            $workers += Start-Job -ScriptBlock $worker -ArgumentList $cfg,$t
        }
        while ($workers.Count) {
            $done = Wait-Job -Job $workers -Any; $r = Receive-Job -Job $done
            if (!$r) { throw "Worker $($done.Id) returned no result." }
            Save-Result $r; Remove-Job -Job $done; $workers = @($workers | Where-Object Id -ne $done.Id)
        }
    }
    $ok = @($results | Where-Object Status -eq 'OK'); $failed = @($results | Where-Object Status -eq 'Failed'); $skipped = @($results | Where-Object Status -eq 'Skipped')
    Write-Host "OK: $($ok.Count) | Failed: $($failed.Count) | Skipped: $($skipped.Count) | Wall-clock: $([int]$clock.Elapsed.TotalSeconds)s"
    if (!$Prepare -and $ok.Count) {
        $ok | Select-Object Name,DER | Format-Table -AutoSize | Out-Host
        foreach ($g in ($ok | Group-Object { ($_.Name -split '_')[-1] })) { Write-Host ('Average DER {0}: {1:F4}% ({2} recordings)' -f $g.Name,($g.Group | Measure-Object DER -Average).Average,$g.Count) }
        Write-Host ('Average DER all: {0:F4}%' -f ($ok | Measure-Object DER -Average).Average)
    }
    foreach ($f in @($(if (!$Freeze) { "$prepLog/timings.csv" }),$(if (!$Prepare) { "$evalDir/timings.csv" }))) {
        if ($f -and (Exists $f)) { Import-Csv -LiteralPath $f | Group-Object step | ForEach-Object { $m = $_.Group | Measure-Object -Property seconds -Sum -Average -Maximum; [pscustomobject]@{Step=$_.Name; N=$_.Count; Total=$m.Sum; Mean=[Math]::Round($m.Average,2); Max=$m.Maximum} } | Format-Table -AutoSize | Out-Host }
    }
    if ($failed.Count -or $skipped.Count -or !$ok.Count) { throw 'Pipeline failed or no recordings completed. Check logs and summary.' }
} finally {
    foreach ($j in $workers) { Stop-Job -Job $j -ErrorAction SilentlyContinue; Remove-Job -Job $j -Force -ErrorAction SilentlyContinue }
    foreach ($key in $oldThreads.Keys) { [Environment]::SetEnvironmentVariable($key,$oldThreads[$key],'Process') }
    Pop-Location
}
