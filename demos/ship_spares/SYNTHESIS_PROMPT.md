# How the ship-spares demo documents were made

All documents in `docs/` are synthetic. They were written by an LLM (Claude) from the prompt below. The policy and supplier terms were saved as Markdown in `source_text/` and rendered to PDF by `scripts/make_demo_pdfs.py`; the catalogue is the CSV as written. Bluewake Shipping and all three suppliers are fictional; maker names are used only as realistic equipment labels.

## Synthesis prompt

```
Create a document set for a fictional ship-management company, "Bluewake Shipping",
for an assistant that helps superintendents and purchasers buy technical spare parts.
1. spares_catalogue.csv with about 35 rows and columns:
   part_no, description, equipment, maker, unit, unit_price_usd, stock_qty, warehouse,
   lead_time_days, supplier_id, min_order_qty
   Cover main engine, auxiliary engine, purifier, pumps, compressor, electrical, deck,
   navigation and safety equipment. Use part number prefixes per system (MEP-, AUX-, PUR-,
   PMP-, CMP-, ELE-, DCK-, NAV-, SAF-). Three suppliers SUP-01 (Singapore), SUP-02 (Mumbai),
   SUP-03 (Hamburg). Include a few items with zero stock and long lead times.
2. Technical Spares Procurement Policy (requisitions, approval limits by USD order value,
   quotation rules, approved suppliers, genuine vs equivalent parts, critical spares,
   delivery and receipt, payment), 500-700 words, numbered sections.
3. One supply-terms document per supplier (scope, prices and discounts, delivery,
   payment terms, warranty, returns), 250-400 words each, with deliberately different
   numbers so the agent must use the right supplier's terms.
Requirements: fact-dense, internally consistent, plausible. Do NOT include any market or
competitor prices (this gap is deliberate, to test a groundability check). No em dashes.
```

The brief deliberately asks for "comparison against current market prices from other vendors", which the documents cannot support, to demonstrate the groundability guard. It also justifies three tools (CSV lookup, calculator, current date) but not the weather tool, to test tool selection.
