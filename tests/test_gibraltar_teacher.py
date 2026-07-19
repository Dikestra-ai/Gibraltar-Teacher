"""Unit tests for Gibraltar-Teacher."""

import pytest
from gibraltar_teacher import (
    GibraltarTeacher,
    TestCase,
    TrainingResult,
    AuditEntry,
    TrainingStatus,
)


class TestTestCase:
    """Tests for TestCase dataclass."""

    def test_create_test_case(self):
        tc = TestCase(id="test-1", input_data="hello", expected_output="world")
        assert tc.id == "test-1"
        assert tc.input_data == "hello"
        assert tc.expected_output == "world"
        assert tc.metadata == {}

    def test_test_case_with_metadata(self):
        tc = TestCase(
            id="test-2",
            input_data={"key": "value"},
            expected_output=[1, 2, 3],
            metadata={"source": "production"},
        )
        assert tc.metadata == {"source": "production"}


class TestGibraltarTeacher:
    """Tests for Gibraltar-Teacher class."""

    @pytest.fixture
    def baseline_tests(self):
        return [
            TestCase(id="base-1", input_data="a", expected_output="A"),
            TestCase(id="base-2", input_data="b", expected_output="B"),
        ]

    @pytest.fixture
    def mock_model(self):
        return {"version": "1.0"}

    @pytest.fixture
    def mock_fine_tune(self):
        def fine_tune(model, tests):
            return {"version": "1.1", "trained_on": len(tests)}
        return fine_tune

    @pytest.fixture
    def mock_validate_success(self):
        def validate(model, tests):
            return 100.0
        return validate

    @pytest.fixture
    def mock_validate_failure(self):
        def validate(model, tests):
            return 50.0
        return validate

    def test_init(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
        )
        assert guard.batch_size == 15
        assert guard.max_iterations == 10
        assert guard.pass_threshold == 100.0
        assert guard.backlog_count == 0

    def test_register_edge_case(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
            batch_size=3,
        )

        tc = TestCase(id="edge-1", input_data="c", expected_output="C")
        guard.register_edge_case(tc, auto_train=False)

        assert guard.backlog_count == 1
        assert guard.is_batch_ready is False

    def test_batch_ready(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
            batch_size=2,
        )

        guard.register_edge_case(TestCase(id="e1", input_data="x", expected_output="X"), auto_train=False)
        assert guard.is_batch_ready is False

        guard.register_edge_case(TestCase(id="e2", input_data="y", expected_output="Y"), auto_train=False)
        assert guard.is_batch_ready is True

    def test_train_success(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
            batch_size=2,
        )

        guard.register_edge_case(TestCase(id="e1", input_data="x", expected_output="X"), auto_train=False)
        guard.register_edge_case(TestCase(id="e2", input_data="y", expected_output="Y"), auto_train=False)

        result = guard.train()

        assert result is True
        assert len(guard.audit_log) == 1
        assert guard.backlog_count == 0

    def test_train_failure(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_failure):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_failure,
            batch_size=2,
            max_iterations=3,
        )

        guard.register_edge_case(TestCase(id="e1", input_data="x", expected_output="X"), auto_train=False)
        guard.register_edge_case(TestCase(id="e2", input_data="y", expected_output="Y"), auto_train=False)

        result = guard.train()

        assert result is False
        assert len(guard.audit_log) == 0
        assert guard.backlog_count == 2  # Not cleared on failure

    def test_auto_train_trigger(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
            batch_size=2,
        )

        guard.register_edge_case(TestCase(id="e1", input_data="x", expected_output="X"), auto_train=True)
        result = guard.register_edge_case(TestCase(id="e2", input_data="y", expected_output="Y"), auto_train=True)

        assert result is True  # Training triggered and succeeded
        assert guard.backlog_count == 0

    def test_get_status(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
            batch_size=5,
        )

        guard.register_edge_case(TestCase(id="e1", input_data="x", expected_output="X"), auto_train=False)

        status = guard.get_status()

        assert status["backlog_count"] == 1
        assert status["batch_size"] == 5
        assert status["is_batch_ready"] is False
        assert status["training_status"] == "success"
        assert status["deployments"] == 0
        assert status["baseline_tests"] == 2

    def test_audit_entry_created(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
            batch_size=1,
        )

        guard.register_edge_case(TestCase(id="e1", input_data="x", expected_output="X"), auto_train=True)

        assert len(guard.audit_log) == 1
        entry = guard.audit_log[0]
        assert entry.model_version == "v1"
        assert entry.batch_ids == ["e1"]
        assert entry.baseline_count == 2
        assert entry.new_case_count == 1

    def test_callbacks_called(self, baseline_tests, mock_model, mock_fine_tune, mock_validate_success):
        deploy_called = []
        alert_called = []

        def deploy_fn(model):
            deploy_called.append(model)

        def alert_fn(msg):
            alert_called.append(msg)

        guard = GibraltarTeacher(
            baseline_tests=baseline_tests,
            model=mock_model,
            fine_tune_fn=mock_fine_tune,
            validate_fn=mock_validate_success,
            deploy_fn=deploy_fn,
            alert_fn=alert_fn,
            batch_size=1,
        )

        guard.register_edge_case(TestCase(id="e1", input_data="x", expected_output="X"), auto_train=True)

        assert len(deploy_called) == 1
        assert len(alert_called) == 1
        assert "Successfully deployed" in alert_called[0]


class TestTrainingStatus:
    """Tests for TrainingStatus enum."""

    def test_status_values(self):
        assert TrainingStatus.SUCCESS.value == "success"
        assert TrainingStatus.FAILED.value == "failed"
        assert TrainingStatus.IN_PROGRESS.value == "in_progress"
