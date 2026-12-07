---
name: delay-apology
description: Draft a policy-compliant delay apology email for a verified delayed order.
---
# Delay Apology Procedure
1. Call `query_orders(order_id=...)` to verify the order exists, confirm its status is `delayed`, and retrieve the customer's email address.
2. Calculate any shipping delay credit (10% freight credit if delayed > 48 hours).
3. Call `draft_email` to save the apology email in `outbox/` with the exact `order_id` in the subject and body.
4. Call `verify_deliverable` on the saved file before completing the task.