param([string]$in, [string]$out)
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($in, $true, $false, $false)
$pres.SaveAs($out, 32)
$pres.Close()
$pp.Quit()
