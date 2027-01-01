# Document collection

Fixed collection, one topic: NEPRA (Pakistan electricity regulator) consumer
complaints. No web browsing at run time - every PDF is downloaded once by hand
and stored in `data/pdfs/`.

## Target: 1 manual + 10-15 decisions (start with manual + 3 decisions)

| # | File name in data/pdfs/ | What it is | Source URL | Downloaded |
|---|---|---|---|---|
| 1 | `nepra_consumer_service_manual.pdf` | NEPRA Consumer Service Manual - **confirm the current version before citing** | https://nepra.org.pk/ | |
| 2 | | complaint decision | | |
| 3 | | complaint decision | | |
| 4 | | complaint decision | | |

## Naming rule
Lowercase, underscores, no spaces - the file name becomes the `doc` field in
every chunk and every citation in the report, so keep it short and readable.
Example: `decision_2023_lesco_overbilling.pdf`

## Checklist per file
- [ ] Downloaded from an official NEPRA page (record the URL above)
- [ ] `python src/ingest.py` does not flag it as a scan
- [ ] Page numbers in the PDF reader match the cited pages
