param(
    [string]$DocxPath = (Join-Path $PSScriptRoot "EduPredict_AI_Major_Project_Report.docx"),
    [string]$PdfPath = (Join-Path $PSScriptRoot "EduPredict_AI_Major_Project_Report.pdf")
)

$ErrorActionPreference = "Stop"
$resolvedDocx = (Resolve-Path $DocxPath).Path

$word = $null
$doc = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($resolvedDocx, $false, $true)
    $doc.Fields.Update() | Out-Null
    # 17 = wdFormatPDF
    $doc.SaveAs([ref]$PdfPath, [ref]17)
    Write-Output "Exported PDF: $PdfPath ($((Get-Item $PdfPath).Length) bytes)"
}
finally {
    if ($doc -ne $null) {
        $doc.Close([ref]0)
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($doc)
    }
    if ($word -ne $null) {
        $word.Quit([ref]0)
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
