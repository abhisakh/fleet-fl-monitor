# Human-approved monitoring for federated fleet predictive maintenance

## The business problem

Predictive maintenance for vehicle fleets works best with data from many fleets, but manufacturers tend to keep operational data to themselves, and open real fleet data is scarce. Federated learning lets each fleet train locally and share only model updates. In operation, however, the shared model can get worse when one fleet's data drifts, a sensor fails, or an update is corrupted or arrives late. Finding the responsible round and fleet is often trial and error. A vendor of fleet federated learning states that most transportation efforts stay at pilot stage because of operational barriers [3] (vendor claim, not independent evidence).

We have no evidence yet that anyone would pay for a solution. Five interviews with platform engineers, fleet ML teams, and model-risk analysts are planned to test this.

## What others have achieved

* **Data:** SCANIA published a real-world multivariate dataset from trucks for predictive maintenance.
* **Uneven data and dropouts:** DAAFL is an aggregation method that tolerates vehicles with unequal data and temporary absence.
* **Finding faulty clients:** FedDebug locates and removes faulty clients, and a baseline exists in Flower, demonstrated on image models, [5].
* **Monitoring and orchestration:** Basic federated-learning dashboards and alarms exist, and agentic orchestration is an active 2026 research area, [7].

## Where we can contribute

In the literature we reviewed, we did not find a layer that, for industrial fleet data, stores the measured evidence, the proposed action, the human approval, and the outcome as one auditable decision record, or that is tested on non-image data. This rests on a limited search; a systematic search will be done before submission.

We propose a **monitoring and decision layer** on top of a standard federated network, which serves only as the testbed:

* Deterministic detectors use update norms, validation metrics, participation history, and drift statistics to flag faulty or drifting fleets. Any language-model text is explanation only and never changes a decision.
* Every decision becomes a record: evidence, proposed action, approver, outcome. A human approves, and the system can roll back to the last good global model.
* The layer is scored against injected faults with known causes, compared with no layer and with FedDebug (and a DAAFL-style aggregator).

**Success measures:** Cause identified correctly in X of Y injected faults (multiple seeds); faster recovery of the global model than without the layer; false-flag rate on clean runs; a complete decision record for every decision.

## Limits

* The fleets are simulated aircraft engines, not cars, and there is no real multi-company data.
* FedDebug may not carry over to time-series models, so it is treated as an adapted baseline.
* No encryption is claimed, and we make no compliance claims (for example EU AI Act); we say only that the design is motivated by that direction.
* Faults are reported as harmful only if our own damage step measures it. If faults do not hurt the global model, the layer has no job and we stop and rethink.

## Sources

1. Kharazian et al., SCANIA Component X dataset, *Scientific Data*, 2025.
2. Gill, Anwar, and Gulzar, FedDebug, *ICSE*, 2023.
3. Rhino Federated Computing, DRIVN conference session abstract (vendor source).
4. von Wahl et al., Data disparity and temporal unavailability aware asynchronous federated learning, *AAAI*, 2024.
5. Flower Baselines documentation, FedDebug.
6. Jarczewski et al., Agentic federated learning, arXiv:2604.04895, 2026 (preprint).
7. Wu et al., FL-MAESTRO, arXiv:2608.20518, 2026 (preprint).
