# How the HR demo documents were made

The three policy PDFs in `docs/` are synthetic. They were written by an LLM (Claude) from the prompt below, saved as Markdown in `source_text/`, and rendered to PDF by `scripts/make_demo_pdfs.py`. Bluewake Shipping is a fictional company.

## Synthesis prompt

```
Write three internal HR policy documents for a fictional Indian ship-management company,
"Bluewake Shipping", for its shore-based staff in Mumbai, Chennai and Kochi:
1. Shore Staff Leave Policy (annual, sick, casual, maternity/paternity, bereavement,
   public holidays, leave without pay)
2. Domestic Travel and Expense Policy (approvals, air/rail class by grade, hotel limits,
   daily allowance, local conveyance, claim deadlines, advances, non-reimbursable items)
3. Working Hours, Remote Work and Conduct Policy (hours, remote work, overtime, attendance,
   code of conduct, reporting concerns, notice period)
Requirements:
- Numbered sections with short headings, 500-800 words per document.
- Make them fact-dense: concrete numbers of days, INR amounts, deadlines, grades and
  conditions, with a few exceptions and cross-conditions, so they can be tested precisely.
- Keep the figures internally consistent and plausible for India.
- Do NOT include anything about medical or health insurance, salaries or pay scales,
  or sea-going crew contracts (these gaps are deliberate, to test a groundability check).
- Plain, formal policy language. No em dashes.
```

The brief deliberately asks for "medical insurance claim limits", which the documents do not cover, to demonstrate the groundability guard.
