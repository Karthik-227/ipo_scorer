# Changelog

## 0.1.0: 2026-12-16

First public version.

- Quick check: name search or link → automatic data collection → two scored views with confidence → plain-words final verdict
- Clean favourable / unfavourable factor lists with a one-sentence explanation per factor
- IPO Radar with separate Mainboard and SME tabs and live subscription
- Name search over Chittorgarh's IPO index; Groww-style links read as text only
- Offer-document (RHP/DRHP) reading: self-checking rule-based reader (no key), plus an optional AI reader whose output is
  verified against the PDF text
- Confidence-aware scoring (thin data is pulled toward neutral; verdicts marked provisional)
- Market buzz (broker reviews, headline stance, pasted posts)
- My IPOs ledger (mainboard only) with predicted-vs-actual and net profit; Track record (score vs GMP)
- Offline test suite; CI workflow for Windows and Linux
