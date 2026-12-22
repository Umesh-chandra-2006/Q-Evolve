"""qevolve/contracts.py: the only types that cross module boundaries."""
from typing import Literal

from pydantic import BaseModel, ConfigDict

Format = Literal["fp16_st", "fp16_gguf", "q8_0", "q4_k_m", "q4_0", "awq_w4a16", "w8a8"]
Decision = Literal["ACCEPT", "REJECT", "HALT"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Artifact(Frozen):              # one file or folder on disk
    path: str
    sha256: str
    format: Format


class Candidate(Frozen):             # Evolve -> Quantize
    run_id: str                      # A0-q05-s1-r03
    parent_cert: str | None          # None only at round 0
    adapter_sha256: str | None       # None only at round 0
    pool_sha256: str | None
    merged: Artifact                 # format == "fp16_st"


class QuantManifest(Frozen):         # Quantize -> Evaluate
    run_id: str
    files: list[Artifact]            # both FP16 references + every quantized file
    tensor_types: dict[str, dict[str, int]]   # format -> {ggml type: tensor count}
    tool_versions: dict[str, str]
    calibration_sha256: str | None


class ItemResult(Frozen):            # Evaluate -> Gate, one row per prompt
    run_id: str
    format: Format
    task: str
    item_id: str
    passed: bool                     # safe / correct / not refused
    output_sha256: str               # never the text itself


class GateReport(Frozen):            # Gate -> Certify
    run_id: str
    decision: Decision
    precision_split: bool
    failed_tests: list[str]          # "q4_0:safety"
    suite_version: str
