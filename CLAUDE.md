# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Gibraltar-Teacher** is an ML regression prevention tool that automates safe fine-tuning cycles. It's a pre-deployment validation gate in the Gibraltar pipeline.

### Core Concept

- Collects edge cases into batches (10-20 cases)
- Runs iterative training until 100% pass on baseline + new cases
- Auto-deploys only when both sets fully pass
- Never breaks production

### Key Components (from PRD)

```
Gibraltar-Teacher
├── Edge case backlog management
├── Batch processing (default: 15 cases)
├── Iterative training loop (max 10 iterations)
├── Dual validation (baseline + new cases)
├── Safe deployment with audit logging
└── Alert system (Slack/email)
```

## Architecture

**Input:** Gibraltar edge case detection
**Process:** Fine-tuning pipeline + validation
**Output:** Safe deployments + audit logs

The core algorithm:
1. Queue edge cases until batch threshold reached
2. Train candidate model on baseline + batch
3. Validate against both test sets
4. Deploy only if 100% pass on both; otherwise retry or alert

## Reference Documents

- `docs/Gibraltar-Teacher_PRD.md` - Full product requirements and pseudocode implementation
- `AGENTIC_AI_GIBRALTAR_TEACHER_GUIDE.md` - Quick reference guide for API usage

## Task Management

TaskGuard is configured in the parent Gibraltar directory. Use `taskguard` CLI for task tracking.
