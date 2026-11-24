# Shared tmrl-train reward recording

These are the reference trajectory and matching receipt used by the NEAT runs.
Use the same tmrl-train map, shared environment adapter, and reward settings for PPO/DQN.
The trajectory supplies progress rewards, not demonstrations of control actions.

After pulling the repository, run this from its root in PowerShell. Stop all
Trackmania training/check scripts first. Existing reward files are backed up.

```powershell
$rewardDir = Join-Path $env:USERPROFILE 'TmrlData\reward'
New-Item -ItemType Directory -Path $rewardDir -Force | Out-Null
$backupStamp = Get-Date -Format 'yyyyMMdd-HHmmss-ffff'
foreach ($name in @('reward.pkl', 'project_recording.json')) {
    $target = Join-Path $rewardDir $name
    if (Test-Path -LiteralPath $target) {
        Copy-Item -LiteralPath $target -Destination "$target.backup-$backupStamp"
    }
    Copy-Item -LiteralPath (Join-Path 'assets\trackmania\tmrl-train' $name) -Destination $target
}
```

Verify the installed recording:

```powershell
$receipt = Get-Content (Join-Path $rewardDir 'project_recording.json') -Raw | ConvertFrom-Json
$actualHash = (Get-FileHash (Join-Path $rewardDir 'reward.pkl') -Algorithm SHA256).Hash
if ($actualHash -ne $receipt.sha256) { throw 'Reward recording hash mismatch' }
```

Expected SHA-256: `2b60b9b75c8fb238f6b82a8a076c8bca4575621be139b1717a45c4502f1ff1e0`.

The map file is not included here. Load tmrl-train before checking or training.
Do not re-record the trajectory for comparisons without agreeing on a new protocol.
Pickle files should only be loaded from trusted sources. This file is the local
project recording, copied unchanged; no personal TMRL configuration is included.
