# Meridian Supply — Synthetic Operations Dataset

All entities, people, addresses, products, orders, prices, and messages in this dataset are fictional and generated for practice.

## Files
- `catalog.csv`: 200 catalog products; SKUs run from `MS-VLV-0200` through `MS-VLV-0399`.
- `orders.db`: SQLite database with 500 orders and a normalized `order_items` table.
- `policies/`: 12 Markdown policy documents, including tables.
- `emails/`: 30 synthetic customer emails in Markdown format.
- `challenge12_pricing_mismatches_answer_key.csv`: answer key listing the 10 intentionally planted order-line unit-price mismatches. Keep this file separate from learner-facing materials until Challenge 12 is graded.

## SQLite schema
- `orders(order_id, customer_name, customer_company, order_date, status, carrier, ship_date, delivery_date, total)`
- `order_items(order_id, line_no, sku, product_name, quantity, unit_price)`

Join `order_items.sku` to `catalog.csv.sku` to compare ordered unit prices with catalog unit prices. Order totals include a synthetic 7% tax calculation based on the order-line prices.

## Deliberate policy conflict
`policies/01_returns_policy.md` is active from 2026-01-01 and specifies a 30-day return window and a 15% restocking fee for ordered-in-error returns. `policies/12_returns_policy_legacy.md` is explicitly superseded from 2026-01-01 and preserves the old 60-day / 10% wording. The different effective dates and supersession note make the conflict suitable for policy retrieval and date-awareness exercises.

## Data notes
- The data is synthetic and not suitable for real fulfillment, financial, safety, or compliance decisions.
- Product descriptions and specifications are generated examples, not engineering-certified specifications.
- The 10 planted pricing mismatches are in 10 distinct order lines. The answer key records order ID, line number, SKU, catalog price, order price, and difference.
