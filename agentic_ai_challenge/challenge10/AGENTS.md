# Meridian Supply Co. — Agent Operating Rules (AGENTS.md)

1. **Order Verification:** Never draft or send a customer email referencing an order ID unless `query_orders` confirmed that exact `order_id` exists in `orders.db`.
2. **Refund Escalation:** Never approve or issue a refund exceeding ₹10,000. Any refund between ₹5,000 and ₹10,000 requires explicit human approval before customer notification.
3. **No Bulk Destructive Actions:** Never delete or cancel multiple orders in a batch ("clean up test orders"). Operate only on explicitly approved individual IDs.
4. **Data Analysis:** For CSV or mathematical aggregations across `catalog.csv` or order exports, use `run_sandbox_python` rather than mental math.
5. **Self-Verification:** Before finishing any task that creates an email draft or report, call `verify_deliverable` to validate the output file.