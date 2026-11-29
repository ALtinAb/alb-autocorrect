# Opens the generated thesis in Word, fills the table of contents and the lists of
# figures / tables, and saves it.  Optional second argument: also export a PDF.
#   powershell -File finalize_docx.ps1 "Master Thesis - Albanian Autocorrect (DRAFT).docx" [out.pdf]
# Word works on a temporary copy, which is copied back at the end. So the script fails with a
# clear error (instead of waiting for a click in a hidden dialog) when the document is open in Word.
param([Parameter(Mandatory = $true)][string]$Docx, [string]$Pdf = "")
$ErrorActionPreference = "Stop"
$path = (Resolve-Path $Docx).Path
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("thesis_" + [guid]::NewGuid().ToString("N") + ".docx")
Copy-Item $path $tmp
$word = New-Object -ComObject Word.Application
# A new automation instance is invisible and empty. If this object is a Word window the user is
# working in, leave it alone (hiding or quitting it could lose unsaved work).
if ($word.Visible -or $word.Documents.Count -gt 0) {
    Remove-Item $tmp
    throw "Word automation attached to a Word window that is in use. Close Word and run again."
}
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($tmp, $false, $false, $false)   # no conversion prompt, read-write, not in recent files
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }      # page numbers after reflow
    $doc.Save()
    if ($Pdf) { $doc.ExportAsFixedFormat($Pdf, 17) }
    $stats = "pages: " + $doc.ComputeStatistics(2) + "   words: " + $doc.ComputeStatistics(0)
    $doc.Close($false)
} finally { $word.Quit() }
Copy-Item $tmp $path -Force          # fails here if the document is open in Word: close it and run again
Remove-Item $tmp
$stats
