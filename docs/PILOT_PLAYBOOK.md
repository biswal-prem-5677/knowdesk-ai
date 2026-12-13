# Running a paid pilot with InsightFlow

The product is not a dashboard. It is a **monthly brief that answers three questions**: what happened, why, what next. Sell the brief, not the app.

## 1. Pick one niche and test the pain before you build more
Hypothesis to test (not a fact): small online sellers and retailers who live in Excel, Tally exports or marketplace seller reports and cannot say which products really earn money after discounts, returns and fees. Talk to five owners before changing code. Ask:
1. "Which numbers do you look at monthly, and where do they come from?"
2. "Last time sales dropped, how long did it take to find out why?"
3. "Have you ever run out of a best-seller? What did it cost?"
4. "Who prepares your monthly report and how long does it take?"
5. "What would you pay to get that every month without effort?"

## 2. Data request (send before the call)
Last 12+ months of order lines with: date, order/invoice number, product, quantity, amount, and if possible customer, region/channel, cost and discount. Optional: a stock sheet (product, stock on hand, lead time in days). Anonymised is fine.

## 3. Two-week pilot
| Day | You do | Client sees |
|---|---|---|
| 0 | Agree data handling in writing (what is stored, where, for how long). | One-page data note. |
| 1-2 | Load the file, confirm columns, review the health score and proposed fixes **with the client** (they approve each one). | What was wrong with their own export. |
| 3 | Generate the PDF brief and workbook for the latest month. | The brief. |
| 5 | 30-minute walkthrough: why it changed, what to check, what the forecast range means. | Decisions, not charts. |
| 10 | Repeat for the next month on fresh data; compare the forecast with what happened. | Whether to trust it. |

## 4. What to promise, and what not to
Promise: every number traces to their data and a written definition; nothing is changed without approval; their file is not modified; you will say when data is too thin to forecast.
Do not promise: forecast accuracy on any dataset; that a sales gap *was* a stock-out; revenue uplift. Findings are associations to check.

## 5. Pricing (hypotheses to test, not market data)
Start with a low fixed-price pilot in exchange for a written case study, then a monthly retainer for the recurring brief. Raise prices only after two clients say the brief changed a decision. Track: time to produce a brief, decisions made, forecast error versus actuals.

## 6. Before using real client data in production
Add authentication and per-client isolation, decide retention (delete uploads after the pilot), and keep keys out of the repo. Built-in mode keeps data on the machine running the app.
