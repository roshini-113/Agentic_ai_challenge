---
name: monthly-order-report
description: Generate a monthly revenue and order status summary report using sandboxed Python.
---
# Monthly Order Report Procedure
1. Export or query order rows using `query_orders`.
2. Run a Python script inside `run_sandbox_python` to compute totals by status (`delivered`, `delayed`, `pending`, `cancelled`) and write `report.md` inside the sandbox workspace.
3. Call `verify_deliverable` to confirm `report.md` is non-empty and contains valid totals.