# Offline argument recorder for the PowerShell compatibility wrapper.
if ($args[0] -ne 'optimize') { throw 'Expected native optimizer' }
if ($args[[array]::IndexOf($args, '--environment') + 1] -eq 'fail') { exit 9 }
if ($args -contains '--serve') { ConvertTo-Json -InputObject $args -Compress }
else { @{settings=@{gpu_experts=1200};median_decode_tps=90;args=$args} | ConvertTo-Json -Depth 4 -Compress }
exit 0
