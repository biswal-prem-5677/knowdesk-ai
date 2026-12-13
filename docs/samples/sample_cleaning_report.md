# Data cleaning report

- Original rows uploaded: **43,379**
- Rows in working data now: **43,231**
- Columns mapped: date ← Invoice Date, revenue ← Amount, quantity ← Qty, unit_price ← Rate, order_id ← Invoice No, customer_id ← Party Name, product ← Item Name, category ← Item Group, region ← Zone, channel ← Sales Channel, cost ← Total Cost (COGS), discount ← Disc
- The original file was not modified. Every step below was approved before it was applied.

| Step | What was done | Rows before | Rows after | Rows affected | Detail |
|---|---|---:|---:|---:|---|
| auto | Cleaned text-formatted numbers in 'revenue' (currency symbols, commas) | 43,379 | 43,379 | 13,017 | All values read cleanly. |
| auto | Cleaned text-formatted numbers in 'unit_price' (currency symbols, commas) | 43,379 | 43,379 | 8,494 | All values read cleanly. |
| auto | Converted dates to a single format | 43,379 | 43,379 | 43,376 | Formats found: yyyy-mm-dd: 23,930, dd/mm/yyyy: 13,081, text dates: 6,365. |
| 1 | Merge names that differ only by case, spacing or punctuation | 43,379 | 43,379 | 2,903 |  |
| 2 | Merge likely typos into the spelling they most resemble | 43,379 | 43,379 | 193 |  |
| 3 | Label blank names as 'Unknown' | 43,379 | 43,379 | 562 |  |
| 4 | Exclude rows with no date or no amount | 43,379 | 43,376 | 3 |  |
| 5 | Remove exact duplicate rows | 43,376 | 43,236 | 140 |  |
| 6 | Flag suspicious amounts (likely decimal slips) | 43,236 | 43,236 | 5 |  |
| 7 | Mark negative lines as returns/refunds | 43,236 | 43,236 | 195 |  |
| 8 | Exclude the flagged suspicious rows from analysis | 43,236 | 43,231 | 5 |  |
