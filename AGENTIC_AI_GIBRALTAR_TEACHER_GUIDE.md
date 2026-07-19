# Gibraltar-Teacher Quick Guide

## Core Concept

```
Edge Cases → Batch (15) → Train → Validate → Deploy (if 100% pass)
```

## API

```python
# Initialize
guard = Gibraltar-Teacher(baseline_tests, model, fine_tune_fn, validate_fn)

# Register edge case (auto-trains when batch full)
guard.register_edge_case(TestCase(id="x", input_data=..., expected_output=...))

# Manual training
guard.train()

# Check status
guard.get_status()  # → {backlog_count, is_batch_ready, training_status, ...}
```

## Data Classes

```python
TestCase(id: str, input_data: Any, expected_output: Any, metadata: dict)
TrainingResult(iteration: int, baseline_pass_rate: float, new_case_pass_rate: float)
AuditEntry(timestamp, model_version, batch_ids, baseline_count, new_case_count, iterations_required)
```

## Training Loop

1. Collect edge cases until `batch_size` reached
2. Combine baseline + batch tests
3. Fine-tune candidate model
4. Validate against both sets
5. If 100% on both → deploy + clear batch
6. If not → retry (up to `max_iterations`)
7. If max reached → alert, no deploy

## Callbacks

| Callback | Purpose |
|----------|---------|
| `fine_tune_fn(model, tests)` | Returns trained model |
| `validate_fn(model, tests)` | Returns pass rate (0-100) |
| `deploy_fn(model)` | Deploy to production |
| `alert_fn(message)` | Send notifications |

## Defaults

- `batch_size`: 15
- `max_iterations`: 10
- `pass_threshold`: 100.0%
