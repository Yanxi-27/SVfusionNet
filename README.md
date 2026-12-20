# SVFusionNet

SVFusionNet detects structural variants from indexed long-read BAM alignments and a matching reference genome. The caller combines evidence-based candidate generation, neural representations, relation evidence, candidate verification and VCF export.

## Installation

Use Linux and Python 3.10. The recorded inference environment uses PyTorch 2.12.0, NumPy 1.26.4, pysam 0.22.1 and PyYAML 6.0.2. Install the appropriate PyTorch build for your system before installing the remaining dependencies.

```bash
python -m pip install torch==2.12.0
python -m pip install -r requirements.txt
python -B verify_release.py
```

## Inference

```bash
python -B cli/infer.py \
  --bam /data/sample.bam \
  --reference /data/GRCh38.fa \
  --sample SAMPLE \
  --output /results/SAMPLE \
  --workers 1
```

The input BAM must be coordinate sorted and indexed. The matching FASTA must have an FAI index. Use a new output directory for each run. Add `--preflight-only` to check indexed inputs and model assets without prediction. This entry point runs on CPU.

The prediction is written to `SVFusionNet.vcf.gz` with its tabix index and a prediction receipt. Runtime logs are written beneath the output directory.

## Evaluation

Install Truvari in a separate environment:

```bash
python -m pip install -r requirements-evaluation.txt
python -B cli/evaluate.py \
  --truth /data/truth.vcf.gz \
  --prediction /results/SAMPLE/SVFusionNet.vcf.gz \
  --reference /data/GRCh38.fa \
  --output /results/benchmark
```

The evaluation entry point invokes `truvari bench` with native Truvari 5.4.0 matching and filtering defaults. It does not override sequence similarity, size thresholds or PASS filtering. To specify a benchmark region or select samples from multi-sample VCFs, add `--bed`, `--base-sample` or `--call-sample`. Add `--dry-run` to print the command without evaluating.

The equivalent direct command is:

```bash
truvari bench -b truth.vcf.gz -c calls.vcf.gz -f GRCh38.fa -o benchmark
```

Use the same truth set, callable regions, sample selection and input preparation when comparing methods. Benchmark coverage is limited by the variant types and regions represented in the truth set.

## Source layout

| Path | Purpose |
| --- | --- |
| `cli/infer.py` | BAM-to-VCF entry point |
| `cli/evaluate.py` | Native-default Truvari entry point |
| `svfusionnet/` | Feature construction, neural model and core library |
| `runtime/backend/` | Model decoding and required compatibility modules |
| `runtime/frozen/coldcaller/` | Candidate verification, acceptance and VCF export |
| `runtime/checkpoints/` | Model parameters, relation readout and acceptance heads |
| `runtime/launcher/` | Runtime setup and resource protection |
| `scripts/build_v12_inference_cache.py` | Feature-builder dependency |

Compatibility module names are retained because the caller loads their functions directly. Model parameters and runtime assets are verified against `RELEASE_MANIFEST.json`.
