[CmdletBinding()]
param(
    [string]$OutDir = "",
    [string]$DriveRoot = "",
    [string]$ImagesDir = "",
    [string]$DatasetName = "",
    [switch]$SkipCode
)

$ErrorActionPreference = "Stop"

$PkgDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $PkgDir "_colab_staging"
}
$CodeOutDir = Join-Path $OutDir "code"
$DatasetOutDir = Join-Path $OutDir "datasets"
New-Item -ItemType Directory -Force -Path $OutDir, $CodeOutDir, $DatasetOutDir | Out-Null

$TarExe = (Get-Command "tar.exe" -ErrorAction SilentlyContinue).Source
if (-not $TarExe) {
    $TarExe = (Get-Command "tar" -ErrorAction Stop).Source
}

function Test-ExcludedRelPath {
    param([string]$RelPath)
    $Norm = $RelPath.Replace("\", "/")
    $Segments = $Norm.Split("/")
    $ExcludedDirs = @(
        "runs", "__pycache__", "_colab_staging", ".git", ".venv",
        ".pytest_cache", ".mypy_cache", "build", "dist"
    )
    foreach ($seg in $Segments[0..([Math]::Max(0, $Segments.Length - 2))]) {
        if ($ExcludedDirs -contains $seg -or $seg -like "*.egg-info") {
            return $true
        }
    }
    $FileName = $Segments[-1].ToLowerInvariant()
    if ($FileName -like ".env*" -or $FileName -match "(secret|token|credential|private_key|api_key|service_account)") {
        return $true
    }
    $Ext = [System.IO.Path]::GetExtension($FileName)
    $ExcludedExts = @(
        ".pyc", ".pyo", ".pyd", ".so", ".dll", ".ply", ".pt", ".pth", ".ckpt",
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tar", ".gz", ".zip", ".pem", ".p12"
    )
    if ($ExcludedExts -contains $Ext) {
        return $true
    }
    return $false
}

$StagedCodeTar = $null
if (-not $SkipCode) {
    $TempStage = Join-Path ([System.IO.Path]::GetTempPath()) ("jstp_code_stage_" + [Guid]::NewGuid().ToString("N"))
    $TempPkg = Join-Path $TempStage "jstp_3dgs"
    New-Item -ItemType Directory -Force -Path $TempPkg | Out-Null

    try {
        $PrefixLen = $PkgDir.TrimEnd("\").Length + 1
        $AllFiles = Get-ChildItem -LiteralPath $PkgDir -Recurse -File
        $Count = 0
        foreach ($f in $AllFiles) {
            $Rel = $f.FullName.Substring($PrefixLen)
            if (Test-ExcludedRelPath -RelPath $Rel) {
                continue
            }
            $Dst = Join-Path $TempPkg $Rel
            $DstParent = Split-Path -Parent $Dst
            if (-not (Test-Path -LiteralPath $DstParent)) {
                New-Item -ItemType Directory -Force -Path $DstParent | Out-Null
            }
            Copy-Item -LiteralPath $f.FullName -Destination $Dst -Force
            $Count++
        }

        $StagedCodeTar = Join-Path $CodeOutDir "jstp_3dgs_code.tar.gz"
        if (Test-Path -LiteralPath $StagedCodeTar) {
            Remove-Item -LiteralPath $StagedCodeTar -Force
        }
        & $TarExe -czf $StagedCodeTar -C $TempStage "jstp_3dgs"
        if ($LASTEXITCODE -ne 0) {
            throw "tar failed while packaging jstp_3dgs source ($LASTEXITCODE)"
        }

        $NbSrc = Join-Path $PkgDir "colab_runner.ipynb"
        if (Test-Path -LiteralPath $NbSrc) {
            Copy-Item -LiteralPath $NbSrc -Destination (Join-Path $OutDir "colab_runner.ipynb") -Force
        }
        $SizeKB = [Math]::Round((Get-Item -LiteralPath $StagedCodeTar).Length / 1024.0, 1)
        Write-Host "[pack_for_colab] Packed $Count source files -> $StagedCodeTar (${SizeKB} KB)"
    }
    finally {
        if (Test-Path -LiteralPath $TempStage) {
            Remove-Item -LiteralPath $TempStage -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

$StagedDataTar = $null
if (-not [string]::IsNullOrWhiteSpace($ImagesDir)) {
    $ResolvedImgDir = (Resolve-Path -LiteralPath $ImagesDir).Path
    if ([string]::IsNullOrWhiteSpace($DatasetName)) {
        $Leaf = Split-Path -Leaf $ResolvedImgDir
        if ($Leaf -in @("Pictures", "pictures", "Images", "images", "Photos", "photos")) {
            $ParentLeaf = Split-Path -Leaf (Split-Path -Parent $ResolvedImgDir)
            $DatasetName = ($ParentLeaf -replace '[^A-Za-z0-9_-]', '_')
        }
        else {
            $DatasetName = ($Leaf -replace '[^A-Za-z0-9_-]', '_')
        }
        if ([string]::IsNullOrWhiteSpace($DatasetName)) {
            $DatasetName = "dataset"
        }
    }

    $ImageExts = @(".jpg", ".jpeg", ".png", ".webp", ".bmp")
    $ImgFiles = Get-ChildItem -LiteralPath $ResolvedImgDir -File |
        Where-Object { $ImageExts -contains $_.Extension.ToLowerInvariant() } |
        Sort-Object Name

    if ($ImgFiles.Count -eq 0) {
        throw "No image files (.jpg/.jpeg/.png/.webp/.bmp) found in $ResolvedImgDir"
    }

    $TempList = Join-Path ([System.IO.Path]::GetTempPath()) ("jstp_img_list_" + [Guid]::NewGuid().ToString("N") + ".txt")
    try {
        # UTF-8 without BOM so tar -T parses every filename cleanly
        $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllLines($TempList, ($ImgFiles | ForEach-Object { $_.Name }), $Utf8NoBom)

        $StagedDataTar = Join-Path $DatasetOutDir ($DatasetName + ".tar")
        if (Test-Path -LiteralPath $StagedDataTar) {
            Remove-Item -LiteralPath $StagedDataTar -Force
        }
        & $TarExe -cf $StagedDataTar -C $ResolvedImgDir -T $TempList
        if ($LASTEXITCODE -ne 0) {
            throw "tar failed while packaging image set ($LASTEXITCODE)"
        }
        $SizeMB = [Math]::Round((Get-Item -LiteralPath $StagedDataTar).Length / (1024.0 * 1024.0), 2)
        Write-Host "[pack_for_colab] Packed $($ImgFiles.Count) strict image files (excluding non-image/parent metadata) -> $StagedDataTar (${SizeMB} MB)"
    }
    finally {
        if (Test-Path -LiteralPath $TempList) {
            Remove-Item -LiteralPath $TempList -Force -ErrorAction SilentlyContinue
        }
    }
}

if (-not [string]::IsNullOrWhiteSpace($DriveRoot)) {
    New-Item -ItemType Directory -Force -Path `
        (Join-Path $DriveRoot "code"), `
        (Join-Path $DriveRoot "datasets"), `
        (Join-Path $DriveRoot "runs"), `
        (Join-Path $DriveRoot "wheelhouse") | Out-Null

    $StagedNb = Join-Path $OutDir "colab_runner.ipynb"
    if (Test-Path -LiteralPath $StagedNb) {
        Copy-Item -LiteralPath $StagedNb -Destination (Join-Path $DriveRoot "colab_runner.ipynb") -Force
    }
    if ($StagedCodeTar -and (Test-Path -LiteralPath $StagedCodeTar)) {
        Copy-Item -LiteralPath $StagedCodeTar -Destination (Join-Path $DriveRoot "code\jstp_3dgs_code.tar.gz") -Force
    }
    if ($StagedDataTar -and (Test-Path -LiteralPath $StagedDataTar)) {
        $DataName = Split-Path -Leaf $StagedDataTar
        Copy-Item -LiteralPath $StagedDataTar -Destination (Join-Path $DriveRoot ("datasets\" + $DataName)) -Force
    }
    Write-Host "[pack_for_colab] Synced artifacts directly to DriveRoot: $DriveRoot"
}
else {
    Write-Host ""
    Write-Host "[pack_for_colab] Staging complete at: $OutDir"
    Write-Host "Upload to Google Drive matching this structure:"
    Write-Host "  MyDrive/jstp_3dgs/colab_runner.ipynb"
    Write-Host "  MyDrive/jstp_3dgs/code/jstp_3dgs_code.tar.gz"
    if ($StagedDataTar) {
        Write-Host "  MyDrive/jstp_3dgs/datasets/$(Split-Path -Leaf $StagedDataTar)"
    }
    Write-Host "  MyDrive/jstp_3dgs/runs/        (auto-created on Colab)"
    Write-Host "  MyDrive/jstp_3dgs/wheelhouse/  (auto-created on Colab)"
}
