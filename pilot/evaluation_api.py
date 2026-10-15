"""Provider-neutral public wire types. No oracle, test data or model dependency."""
from typing import Literal, TypedDict


class SubmissionManifest(TypedDict):
    version: str
    files: dict[str,str]
    entrypoint: str
    dependencies: dict[str,str]
    compile_config: dict
    sha256: str


class Binding(TypedDict):
    trajectory_id: str
    attempt_id: str
    task: Literal['C1','C2']
    submission_sha256: str
    contract_sha256: str
    policy_sha256: str
    evaluation_sha256: str


class EvaluationRequest(Binding):
    version: str
    final: bool


class Metric(TypedDict):
    status: Literal['not_measured','measured','derived','invalid']
    value: float | None


class EvaluationFeedback(TypedDict):
    version: str
    binding: Binding
    correctness: Literal['pass','fail','not_measured']
    execution_valid: bool
    failure_category: str | None
    compressed_admission: Literal['passed_review','failed_review','unknown']
    max_ulps: int | None
    max_absolute_error: float | None
    metrics: dict[str,Metric]


class ProviderAdapter:
    """Future API/refinement adapter; implement without access to private evaluator.

    Generate returns a source directory + entrypoint. Refine consumes sanitized
    feedback only. Model/version, provider, seeds/history and usage are recorded
    by the external trajectory controller. No provider is invoked in M6.
    """
    def generate(self, public_package, model_id, model_version, seed):
        raise NotImplementedError

    def refine(self, source_directory, feedback: EvaluationFeedback, history):
        raise NotImplementedError
