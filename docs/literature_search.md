# Literature search log: prior art for the monitoring layer

Status: informal searches with a web search tool, NOT a systematic review. Not covered: IEEE Xplore, ACM Digital Library, Scopus, Web of Science, Google Scholar, patents, product documentation beyond what a search returned. Nothing here proves that no similar work exists. Wording to use until a systematic search is done: "in the literature we reviewed, we did not find ...". References [n] are those of `design.md` section 10.

## Queries run

| # | Date | Query (shortened) | Main hits |
|---|---|---|---|
| 1 | 2026-11-12 | federated learning faulty client detection, localization, debugging after aggregation | FedDebug [3] (fault localization, removal and replay, interactive debugging; Flower baseline [4]); FL-GUARD [21]; a slide deck of the FedDebug group mentions TraceFL (not read) |
| 2 | 2026-11-12 | federated learning human-in-the-loop operator approval, client exclusion, audit log, decision record | FL-LR audit-log report [22]; human approval gates for AI agents (practitioner pages, not FL) |
| 3 | 2026-11-12 | federated predictive maintenance, sensor fault, drift, faulty client, robust aggregation, industrial time series | arXiv:2501.16666 [23]; trust-aware aggregation and drift papers for IoT predictive maintenance |
| 4 | 2026-11-12 | federated learning observability, monitoring, client drift alerting, FLARE, Flower | NVFlare README [26]; NVFlare issue #5398 [27] |
| 5 | 2026-11-12 | client contribution evaluation, leave-one-out, Shapley, harmful client | arXiv:2602.21721 [24]; arXiv:2608.27715 [25] |
| 6 | 2026-11-12 | detect negative learning, rollback to last good global model, automated monitoring | FL-GUARD [21] |
| 7 | 2026-11-12 | federated learning vehicle fleet predictive maintenance, governance, faulty vehicle exclusion, human approval | fleet-FL architecture papers; uncertainty-based client clustering for fleet fault diagnosis (arXiv:2304.13275); nothing combining detectors, human approval and a decision record |
| 8 | 2026-11-16 | FL-GUARD run-time detection and recovery of negative federated learning | bibliographic details confirmed (Data Science and Engineering 9(2), 204-219, 2024) |
| 9 | 2026-11-16 | FL-LR auditability, append-only log, replay, defence decisions, client exclusion | verifiable-FL SoK (PoPETS 2026, append-only transcript of submissions, admissions, aggregation, finalization); TrustFed (arXiv:2312.04597, audit rounds recorded in the server log); client-level disagreement taxonomy (arXiv:2604.23386); FAVD, CVPR 2025 (auditable data valuation); DIST-FL (arXiv:2606.04899) |

## Reading of the results

- Every building block has prior work: detection, localization, removal and replay, run-time detection of negative FL, audit logs and verifiable transcripts, contribution measures (leave-one-out), robust aggregation, human approval gates in other fields.
- Audit and verifiability work in FL is crowded, but mostly cryptographic or trust-oriented (tamper evidence, proofs, trusted hardware). A decision record that holds measured operational evidence, a proposed action, a human approval and the outcome, for industrial fleet time series, was not found. This is an absence in nine queries.
- Our own result links to FL-GUARD [21]: it calls a federation "negative" when clients do not gain from taking part compared with their local-only model; in our testbed FedAvg is worse than local-only (design.md section 11).

## To do before submission (systematic search)

1. Fix the databases (arXiv, IEEE Xplore, ACM DL, Scopus, Google Scholar), the date range and the exact query strings; log counts per query.
2. Inclusion rules: federated learning AND (monitoring OR fault OR anomaly OR drift OR audit OR governance OR human approval) AND (time series OR predictive maintenance OR industrial OR vehicle).
3. Snowballing: papers citing FedDebug [3], FL-GUARD [21], FL-LR [22], and the Flower and FLARE documentation.
4. Keep a table of the nearest papers and the difference to ours; read the full texts of the nearest five before any claim.
5. Re-run the search shortly before submission (the field moves monthly).
