# Gibraltar-Teacher PRD

**Gibraltar Ecosystem Tool** | Version 1.0 | January 2026

---

## What

**Gibraltar-Teacher** prevents ML regression by automating safe fine-tuning cycles.

- Collects edge cases into batches (10-20 cases)
- Runs iterative training until 100% pass on baseline + new cases
- Auto-deploys only when both sets fully pass
- Never breaks production

**Position:** Pre-deployment validation gate in Gibraltar pipeline.

---

## Why

### Problem
- Edge case → immediate fix → breaks 20 baseline tests
- 4-8 hours manual debugging per incident
- 30% regression rate in production
- Customer trust erosion

### Solution
- Batch processing eliminates hasty fixes
- Iterative training enforces 100% success
- Automatic rollback if training fails
- Full audit trail for compliance

**Impact:** 80% fewer regressions, 90% fewer emergency fixes.

---

## How

```python
class Gibraltar-Teacher:
    def __init__(self, baseline_tests, model):
        self.baseline = baseline_tests  # Contract
        self.model = model
        self.backlog = []
        self.batch_size = 15
        self.max_iterations = 10
    
    def register_edge_case(self, test_case):
        """Queue new edge case"""
        self.backlog.append(test_case)
        if len(self.backlog) >= self.batch_size:
            self.train()
    
    def train(self):
        """Iterative training loop"""
        batch = self.backlog[:self.batch_size]
        
        for i in range(self.max_iterations):
            # Train on baseline + new
            candidate = fine_tune(self.model, self.baseline + batch)
            
            # Validate both
            base_pass = validate(candidate, self.baseline)
            new_pass = validate(candidate, batch)
            
            # Success: 100% on both
            if base_pass == 100% and new_pass == 100%:
                self.deploy(candidate, batch)
                return
            
            log(f"Iter {i}: base={base_pass}%, new={new_pass}%")
        
        # Failure: alert, don't deploy
        alert("Training failed - no deployment")
    
    def deploy(self, model, batch):
        """Safe deployment"""
        audit_log(model, batch)
        self.model = model
        self.backlog = self.backlog[self.batch_size:]
        notify_success()
```

---

## Integration

**Input:** Gibraltar edge case detection  
**Process:** Fine-tuning pipeline + validation  
**Output:** Safe deployments + audit logs  
**Alerts:** Slack/email on success/failure

---

## Success Metrics

- Regression rate: < 5% (was 30%)
- Time to fix: < 2hrs (was 4-8hrs)
- Batch efficiency: ~15 cases

---

**Owner:** Eliran Saba, CTO @ Gibraltar  
**Status:** Proposal for technical spike
