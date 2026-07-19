#!/usr/bin/env python3
"""
Gibraltar-Teacher Basic Usage Example

Demonstrates how to use Gibraltar-Teacher to prevent ML regression
during fine-tuning cycles.
"""

import sys
import random
sys.path.insert(0, '..')

from gibraltar_teacher import GibraltarTeacher, TestCase


# --- Mock ML Functions ---
# In production, replace these with your actual ML pipeline

def mock_fine_tune(model, tests):
    """
    Simulate fine-tuning a model on test cases.
    In production: your actual fine-tuning logic.
    """
    print(f"  Fine-tuning model on {len(tests)} test cases...")
    return {
        "version": model.get("version", 0) + 1,
        "trained_cases": len(tests),
    }


def mock_validate(model, tests):
    """
    Simulate validating a model against test cases.
    In production: your actual validation logic.
    Returns pass rate (0-100).
    """
    # Simulate improving accuracy over iterations
    base_accuracy = 85 + random.randint(0, 15)
    return min(100.0, base_accuracy)


def mock_deploy(model):
    """
    Simulate deploying a model to production.
    In production: your actual deployment logic.
    """
    print(f"  🚀 Deployed model v{model['version']} to production!")


def mock_alert(message):
    """
    Send alerts via Slack/email/etc.
    In production: your actual alerting logic.
    """
    print(f"  📢 Alert: {message}")


# --- Main Example ---

def main():
    print("=" * 60)
    print("Gibraltar-Teacher Basic Usage Example")
    print("=" * 60)
    print()

    # 1. Define baseline tests (your contract that must always pass)
    print("1. Creating baseline tests...")
    baseline = [
        TestCase(id="base-1", input_data="hello", expected_output="greeting"),
        TestCase(id="base-2", input_data="goodbye", expected_output="farewell"),
        TestCase(id="base-3", input_data="help", expected_output="assistance"),
    ]
    print(f"   Created {len(baseline)} baseline tests")
    print()

    # 2. Initialize Gibraltar-Teacher
    print("2. Initializing Gibraltar-Teacher...")
    guard = GibraltarTeacher(
        baseline_tests=baseline,
        model={"version": 1},
        fine_tune_fn=mock_fine_tune,
        validate_fn=mock_validate,
        deploy_fn=mock_deploy,
        alert_fn=mock_alert,
        batch_size=3,       # Small batch for demo
        max_iterations=5,   # Limit iterations for demo
    )
    print(f"   Batch size: {guard.batch_size}")
    print(f"   Max iterations: {guard.max_iterations}")
    print()

    # 3. Register edge cases as they're discovered
    print("3. Registering edge cases...")
    edge_cases = [
        TestCase(id="edge-1", input_data="hola", expected_output="greeting"),
        TestCase(id="edge-2", input_data="ciao", expected_output="farewell"),
        TestCase(id="edge-3", input_data="aide", expected_output="assistance"),
    ]

    for i, tc in enumerate(edge_cases):
        print(f"   Registering {tc.id}: '{tc.input_data}' -> '{tc.expected_output}'")
        triggered = guard.register_edge_case(tc)

        if triggered:
            print()
            print("   ✅ Batch full! Training triggered automatically.")
    print()

    # 4. Check status
    print("4. Final Status:")
    status = guard.get_status()
    for key, value in status.items():
        print(f"   {key}: {value}")
    print()

    # 5. Show audit log
    print("5. Audit Log:")
    if guard.audit_log:
        for entry in guard.audit_log:
            print(f"   - {entry.model_version}: {len(entry.batch_ids)} cases, "
                  f"{entry.iterations_required} iterations")
    else:
        print("   No deployments yet")
    print()

    print("=" * 60)
    print("Example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
