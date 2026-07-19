"""
Gibraltar-Teacher - ML Regression Prevention via Safe Fine-Tuning Cycles

Part of Gibraltar Ecosystem
"""

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional
from enum import Enum
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class TrainingStatus(Enum):
    SUCCESS = "success"
    FAILED = "failed"
    IN_PROGRESS = "in_progress"


@dataclass
class TestCase:
    """Represents a test case (baseline or edge case)."""
    id: str
    input_data: Any
    expected_output: Any
    metadata: dict = field(default_factory=dict)


@dataclass
class TrainingResult:
    """Result of a training iteration."""
    iteration: int
    baseline_pass_rate: float
    new_case_pass_rate: float
    model_checkpoint: Optional[str] = None


@dataclass
class AuditEntry:
    """Audit log entry for deployments."""
    timestamp: datetime
    model_version: str
    batch_ids: List[str]
    baseline_count: int
    new_case_count: int
    iterations_required: int


class GibraltarTeacher:
    """
    Prevents ML regression by automating safe fine-tuning cycles.

    - Collects edge cases into batches
    - Runs iterative training until 100% pass on baseline + new cases
    - Auto-deploys only when both sets fully pass
    """

    def __init__(
        self,
        baseline_tests: List[TestCase],
        model: Any,
        fine_tune_fn: Callable[[Any, List[TestCase]], Any],
        validate_fn: Callable[[Any, List[TestCase]], float],
        deploy_fn: Optional[Callable[[Any], None]] = None,
        alert_fn: Optional[Callable[[str], None]] = None,
        batch_size: int = 15,
        max_iterations: int = 10,
        pass_threshold: float = 100.0,
    ):
        """
        Initialize Gibraltar-Teacher.

        Args:
            baseline_tests: Contract tests that must always pass
            model: Current production model
            fine_tune_fn: Function to fine-tune model on test cases
            validate_fn: Function to validate model against test cases (returns pass %)
            deploy_fn: Optional function to deploy model
            alert_fn: Optional function to send alerts
            batch_size: Number of edge cases to batch before training
            max_iterations: Maximum training iterations before failure
            pass_threshold: Required pass rate (default 100%)
        """
        self.baseline = baseline_tests
        self.model = model
        self.fine_tune = fine_tune_fn
        self.validate = validate_fn
        self.deploy_fn = deploy_fn
        self.alert_fn = alert_fn

        self.batch_size = batch_size
        self.max_iterations = max_iterations
        self.pass_threshold = pass_threshold

        self.backlog: List[TestCase] = []
        self.audit_log: List[AuditEntry] = []
        self._training_status = TrainingStatus.SUCCESS

    @property
    def backlog_count(self) -> int:
        """Number of pending edge cases."""
        return len(self.backlog)

    @property
    def is_batch_ready(self) -> bool:
        """Whether backlog has enough cases for a batch."""
        return len(self.backlog) >= self.batch_size

    def register_edge_case(self, test_case: TestCase, auto_train: bool = True) -> bool:
        """
        Queue a new edge case.

        Args:
            test_case: The edge case to register
            auto_train: Whether to auto-trigger training when batch is full

        Returns:
            True if training was triggered, False otherwise
        """
        self.backlog.append(test_case)
        logger.info(f"Registered edge case {test_case.id}. Backlog: {self.backlog_count}/{self.batch_size}")

        if auto_train and self.is_batch_ready:
            return self.train()
        return False

    def train(self) -> bool:
        """
        Run iterative training loop.

        Returns:
            True if training succeeded and model was deployed, False otherwise
        """
        if not self.backlog:
            logger.warning("No edge cases in backlog")
            return False

        batch = self.backlog[:self.batch_size]
        batch_ids = [tc.id for tc in batch]
        combined_tests = self.baseline + batch

        self._training_status = TrainingStatus.IN_PROGRESS
        logger.info(f"Starting training with {len(batch)} new cases")

        for iteration in range(self.max_iterations):
            # Train on baseline + new cases
            candidate = self.fine_tune(self.model, combined_tests)

            # Validate both sets
            base_pass = self.validate(candidate, self.baseline)
            new_pass = self.validate(candidate, batch)

            result = TrainingResult(
                iteration=iteration + 1,
                baseline_pass_rate=base_pass,
                new_case_pass_rate=new_pass,
            )

            logger.info(
                f"Iteration {result.iteration}: "
                f"baseline={base_pass:.1f}%, new={new_pass:.1f}%"
            )

            # Success: threshold met on both
            if base_pass >= self.pass_threshold and new_pass >= self.pass_threshold:
                self._deploy(candidate, batch_ids, iteration + 1)
                self._training_status = TrainingStatus.SUCCESS
                return True

        # Failure: max iterations reached
        self._training_status = TrainingStatus.FAILED
        self._alert(f"Training failed after {self.max_iterations} iterations - no deployment")
        return False

    def _deploy(self, model: Any, batch_ids: List[str], iterations: int) -> None:
        """Safe deployment with audit logging."""
        # Create audit entry
        entry = AuditEntry(
            timestamp=datetime.utcnow(),
            model_version=f"v{len(self.audit_log) + 1}",
            batch_ids=batch_ids,
            baseline_count=len(self.baseline),
            new_case_count=len(batch_ids),
            iterations_required=iterations,
        )
        self.audit_log.append(entry)

        # Update model
        self.model = model

        # Clear processed cases from backlog
        self.backlog = self.backlog[self.batch_size:]

        # Execute deployment callback
        if self.deploy_fn:
            self.deploy_fn(model)

        logger.info(f"Deployed {entry.model_version} with {len(batch_ids)} new cases")
        self._alert(f"Successfully deployed {entry.model_version}")

    def _alert(self, message: str) -> None:
        """Send alert via configured callback."""
        if self.alert_fn:
            self.alert_fn(message)
        logger.info(f"Alert: {message}")

    def get_status(self) -> dict:
        """Get current Gibraltar-Teacher status."""
        return {
            "backlog_count": self.backlog_count,
            "batch_size": self.batch_size,
            "is_batch_ready": self.is_batch_ready,
            "training_status": self._training_status.value,
            "deployments": len(self.audit_log),
            "baseline_tests": len(self.baseline),
        }


# Convenience factory for common use cases
def create_gibraltar_teacher(
    baseline_tests: List[TestCase],
    model: Any,
    fine_tune_fn: Callable,
    validate_fn: Callable,
    **kwargs,
) -> GibraltarTeacher:
    """Factory function to create Gibraltar-Teacher with sensible defaults."""
    return GibraltarTeacher(
        baseline_tests=baseline_tests,
        model=model,
        fine_tune_fn=fine_tune_fn,
        validate_fn=validate_fn,
        **kwargs,
    )
