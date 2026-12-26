<#
Windows task runner (replaces the Makefile).   Usage:  .\tasks.ps1 <task> [options]

  models                          list models already on this PC with parameter counts
  doctor                          check Python, GPU, embedding model, LLM endpoint, data
  setup                           install dependencies with uv (incl. sentence-transformers)
  download [-Zip C:\path\CUAD_v1.zip]   get CUAD annotations + PDFs (the zip works offline)
  ingest                          PDFs -> canonical text -> chunks -> indexes
  sample-check                    gold-span check on examples\sample_questions.yaml
  ask -DocId <id[,id2]> -Question "..." [-Verified] [-Cache]   cited answer (-Verified = Stage 3 pipeline)
  cache-check                     would different questions ever share a cached answer? (no LLM)
  cache-clear                     delete all cached answers
  golden-validate                 check the frozen golden question set
  eval-retrieval                  fast, no LLM: retrieval metrics for dense / bm25 / hybrid (dev split)
  eval-baseline [-JudgeModel m]   hybrid end to end (+ faithfulness / relevancy if a judge model is given)
  fetch-models                    one-time download of the Stage 3 reranker + NLI verifier (~0.7 GB)
  eval-verified [-JudgeModel m]   Stage 3 end to end: rerank + structured answers + NLI check
  eval-stage3 [-JudgeModel m]     hybrid vs hybrid_rerank vs verified, each end to end (slow)
  eval-ablation [-JudgeModel m]   dense vs bm25 vs hybrid, each end to end (slow)
  experiment -V2 -Group clause    compare settings on dev; groups: clause, relevance, second, rewrite, rank, checks, checker, label, chunks
      -Only <trial> runs one trial; stop with Ctrl+C at any time, a re-run continues
      -Everyday instead of -V2: the same comparison on 40 questions in everyday words
  gate -V2 -Group clause -Only <trial>      run a dev winner ONCE on the gate split
  gate-setup -Zip C:\path\CUAD_v1.zip      once: fetch and index the 60 contracts of the second gate set
  checker-data -Zip C:\path\CUAD_v1.zip    training data for the clause checker (training\README.md)
  promote -V2 -Group clause -Only <trial>   make a trial that passed the gate the default
  rollback                        undo the newest promotion
  monitor -V2                     ask 24 dev questions again: has the quality dropped?
  heal -V2                        monitor; after a drop, run the trials and the gate (add --promote to switch)
  serve -V2                       start Redletter and open it in the browser; Ctrl+C stops it
  serve -Label                    the same with doubtful answers marked "Not sure" (not gated yet)
  opening -V2                     save the example answer that the app opens with again
  reviews -V2                     questions that were passed on to a person
      add -Limit 5 to try 5 questions first; -Final -Split test only for the one final test run
      add -V2 to download, ingest, golden-validate, ask, cache-* or eval-* for the 100-contract set
  test | lint | check             pytest | ruff | ruff + mypy + pytest
#>
param(
    [Parameter(Position = 0)][string]$Task = "help",
    [string]$Zip = "",
    [string]$DocId = "",
    [string]$Question = "",
    [string]$JudgeModel = "",
    [string]$Split = "dev",
    [string]$Group = "",
    [string]$Only = "",
    [int]$Limit = 0,
    [switch]$Final,
    [switch]$Verified,
    [switch]$Cache,
    [switch]$V2,
    [switch]$Everyday,
    [switch]$Label,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
if ($env:LEGALRAG_CONFIG -like "config\settings.*.yaml") { $env:LEGALRAG_CONFIG = "" }  # set by an earlier run
Set-Location $PSScriptRoot
if ($Everyday) {
    $env:LEGALRAG_CONFIG = "config\settings.everyday.yaml"
} elseif ($Label) {
    $env:LEGALRAG_CONFIG = "config\settings.label.yaml"
} elseif ($V2) {
    $env:LEGALRAG_CONFIG = "config\settings.v2.yaml"
} elseif (-not $env:LEGALRAG_CONFIG -and (Test-Path "config\settings.local.yaml")) {
    $env:LEGALRAG_CONFIG = "config\settings.local.yaml"
}

# OneDrive locks synced folders (os error 5) and rejects files hardlinked from uv's cache (os error
# 396), so keep the environment outside it and copy files instead of linking them.
if ($PSScriptRoot -like "*OneDrive*") {
    if (-not $env:UV_LINK_MODE) { $env:UV_LINK_MODE = "copy" }
    if (-not $env:UV_PROJECT_ENVIRONMENT) { $env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\legal-rag\venv" }
}

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

switch ($Task) {
    "models"       { Invoke-Native "python" (@("src\legalrag\local_models.py") + $Rest) }
    "setup"        { Invoke-Native "uv" @("sync", "--extra", "dev", "--extra", "dense", "--extra", "api") }
    "fetch-models" { Invoke-Native "uv" (@("run", "legalrag", "fetch-models") + $Rest) }
    "doctor"       { Invoke-Native "uv" (@("run", "legalrag", "doctor") + $Rest) }
    "download"     {
        $a = @("run", "legalrag", "download")
        if ($Zip) { $a += @("--zip", $Zip) }
        if ($V2) { $a += "--keep-manifest" }
        Invoke-Native "uv" ($a + $Rest)
    }
    "gate-setup"   {
        if (-not $Zip) { Write-Error "usage: .\tasks.ps1 gate-setup -Zip C:\path\to\CUAD_v1.zip" }
        $env:LEGALRAG_CONFIG = "config\settings.gate2.yaml"
        Invoke-Native "uv" @("run", "legalrag", "download", "--keep-manifest", "--zip", $Zip)
        Invoke-Native "uv" @("run", "legalrag", "ingest")
    }
    "checker-data" {
        if (-not $Zip) { Write-Error "usage: .\tasks.ps1 checker-data -Zip C:\path\to\CUAD_v1.zip" }
        Invoke-Native "uv" (@("run", "legalrag", "checker-data", "--zip", $Zip) + $Rest)
    }
    "ingest"       { Invoke-Native "uv" (@("run", "legalrag", "ingest") + $Rest) }
    "sample-check" { Invoke-Native "uv" (@("run", "legalrag", "check-retrieval") + $Rest) }
    "ask"          {
        if (-not $DocId -or -not $Question) { Write-Error "usage: .\tasks.ps1 ask -DocId <doc_id> -Question `"...`"" }
        $a = @("run", "legalrag", "ask")
        foreach ($d in ($DocId -split "[,\s]+" | Where-Object { $_ })) { $a += @("--doc-id", $d) }  # a,b arrives as "a b"
        if ($Verified) { $a += @("--pipeline", "verified") }
        if ($Cache) { $a += "--cache" }
        Invoke-Native "uv" ($a + @($Question) + $Rest)
    }
    "cache-check"  { Invoke-Native "uv" (@("run", "legalrag", "cache-check") + $Rest) }
    "cache-clear"  { Invoke-Native "uv" @("run", "legalrag", "cache-clear") }
    "golden-validate" { Invoke-Native "uv" @("run", "legalrag", "golden", "validate") }
    { $_ -in "eval-retrieval", "eval-baseline", "eval-ablation", "eval-verified", "eval-stage3" } {
        $a = @("run", "legalrag", "eval", "--split", $Split)
        $Suffix = if ($V2) { "$Split-v2" } else { $Split }
        switch ($Task) {
            "eval-retrieval" { $a += @("--name", "retrieval-$Suffix", "--generate", "none") }
            "eval-baseline"  { $a += @("--name", "baseline-$Suffix", "--arms", "hybrid", "--generate", "hybrid") }
            "eval-ablation"  { $a += @("--name", "ablation-$Suffix", "--arms", "dense,bm25,hybrid", "--generate", "dense,bm25,hybrid") }
        }
        switch ($Task) {
            "eval-verified"  { $a += @("--name", "verified-$Suffix", "--arms", "verified", "--generate", "verified") }
            "eval-stage3"    { $a += @("--name", "stage3-$Suffix", "--arms", "hybrid,hybrid_rerank,verified", "--generate", "hybrid,hybrid_rerank,verified") }
        }
        if ($JudgeModel) { $a += @("--judge", "--judge-model", $JudgeModel) }
        if ($Limit -gt 0) { $a += @("--limit", $Limit) }
        if ($Final) { $a += "--final" }
        Invoke-Native "uv" ($a + $Rest)
    }
    "experiment"   {
        if (-not $Group) { Write-Error "usage: .\tasks.ps1 experiment -V2 -Group clause|relevance|second|rewrite|rank|checks|checker|label|chunks" }
        $a = @("run", "legalrag", "experiment", $Group)
        if ($Only) { $a += @("--only", $Only) }
        if ($Limit -gt 0) { $a += @("--limit", $Limit) }
        Invoke-Native "uv" ($a + $Rest)
    }
    { $_ -in "gate", "promote" } {
        if (-not $Group -or -not $Only) { Write-Error "usage: .\tasks.ps1 $Task -V2 -Group clause -Only <trial>" }
        Invoke-Native "uv" @("run", "legalrag", $Task, $Group, $Only)
    }
    "rollback"     { Invoke-Native "uv" @("run", "legalrag", "rollback") }
    { $_ -in "monitor", "heal" } {
        $a = @("run", "legalrag", $Task)
        if ($Limit -gt 0) { $a += @("--limit", $Limit) }
        Invoke-Native "uv" ($a + $Rest)
    }
    "serve"        { Invoke-Native "uv" (@("run", "legalrag", "serve", "--open") + $Rest) }
    { $_ -in "opening", "reviews" } { Invoke-Native "uv" (@("run", "legalrag", $Task) + $Rest) }
    "test"         { Invoke-Native "uv" @("run", "pytest") }
    "lint"         { Invoke-Native "uv" @("run", "ruff", "check", "."); Invoke-Native "uv" @("run", "ruff", "format", "--check", ".") }
    "check"        {
        Invoke-Native "uv" @("run", "ruff", "check", ".")
        Invoke-Native "uv" @("run", "mypy")
        Invoke-Native "uv" @("run", "legalrag", "verify-promotions")
        Invoke-Native "uv" @("run", "pytest")
    }
    default        { Get-Help $PSCommandPath | Out-String | Write-Host }
}
