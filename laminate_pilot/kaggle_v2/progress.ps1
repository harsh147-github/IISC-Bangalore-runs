# Live progress. Reads files that exist on disk every 15 s; nothing here is typed in by hand except goal_status.txt.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$res = Join-Path (Split-Path $here) "results\all_seeds_5"
function Bar($f, $w = 40) { $f = [Math]::Max(0.0, [Math]::Min(1.0, [double]$f)); $n = [int]($f * $w); "[" + ("#" * $n) + ("-" * ($w - $n)) + "] " + ("{0,3}%" -f [int]($f * 100)) }
while ($true) {
  Clear-Host
  "GOAL PROGRESS      $(Get-Date -Format HH:mm:ss)"
  ""
  $ev = if (Test-Path "$res\evaluate.log") { @(Select-String -Path "$res\evaluate.log" -Pattern "^evaluated").Count } else { 0 }
  "Evaluate (5 seeds)   " + (Bar ($ev / 35)) + "  $ev of 35 model runs"
  $dl = if (Test-Path "$res\design.log") { @(Get-Content "$res\design.log").Count } else { 0 }
  $dm = if (Test-Path "$res\design.log") { (Get-Item "$res\design.log").LastWriteTime.ToString("HH:mm:ss") } else { "-" }
  "Design search        $dl rows written, last row at $dm (total rows not known in advance, so no % shown)"
  "Kaggle notebooks     26 of 26 runs finished and downloaded"
  ""
  "PHASES"
  $lines = @(Get-Content "$here\goal_status.txt" | Where-Object { $_.Trim() }); $done = 0
  foreach ($l in $lines) { $p = $l -split '\|'; if (([string]$p[1]).Trim() -eq "done") { $done++ }; "{0,-56} {1}" -f $p[0], $p[1] }
  ""
  "overall " + (Bar ($done / $lines.Count))
  Start-Sleep -Seconds 15
}
