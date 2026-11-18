# References (design.md section 10)

Moved out of `design.md` on 2026-11-18; the entries and their numbering [1]-[28] are
verbatim, so `docs/claims_register.md` ("Reference numbers refer to design.md, section 10")
still resolves. Verify details marked UNVERIFIED.

[1] Z. Kharazian, T. Lindgren, S. Magnusson, O. Steinert, and O. Andersson Reyna, "SCANIA Component X dataset: A real-world multivariate time series dataset for predictive maintenance," Scientific Data, vol. 12, no. 1, p. 493, 2025. https://doi.org/10.1038/s41597-025-04802-6

[2] L. von Wahl, N. Heidenreich, P. Mitra, M. Nolting, and N. Tempelmeier, "Data disparity and temporal unavailability aware asynchronous federated learning for predictive maintenance on transportation fleets," Proc. AAAI Conf. Artif. Intell., vol. 38, no. 14, pp. 15420-15428, 2024. https://doi.org/10.1609/aaai.v38i14.29467

[3] W. Gill, A. Anwar, and M. A. Gulzar, "FedDebug: Systematic debugging for federated learning applications," in Proc. IEEE/ACM 45th Int. Conf. Software Engineering (ICSE), 2023, pp. 512-523. arXiv:2301.03553. (UNVERIFIED: DOI)

[4] Flower, "FedDebug: Systematic debugging for federated learning applications," Flower Baselines documentation. https://flower.ai/docs/baselines/feddebug.html

[5] A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," in Proc. Int. Conf. Prognostics and Health Management (PHM08), 2008, pp. 1-9. (UNVERIFIED: DOI)

[6] T. Lindgren, O. Steinert, O. Andersson Reyna, Z. Kharazian, and S. Magnusson, "SCANIA Component X dataset" (Version 3) [Data set], Scania CV AB; Swedish National Data Service, 2025. https://doi.org/10.5878/bnh5-ka77 (CC BY 4.0)

[7] NASA Prognostics Center of Excellence, "CMAPSS jet engine simulated data" [Data set], NASA Open Data Portal. https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data (record lists public access and no licence information, checked 2026-11-08; file `CMAPSSData.zip`)

[8] R. O. Jarczewski, G. U. Talasso, L. Villas, and A. M. de Souza, "Agentic federated learning: The future of distributed training orchestration," arXiv:2604.04895, 2026 (preprint).

[9] J. Wu, Z. Wang, J. Zhou, Q. Ye, and S. Drew, "FL-MAESTRO: Multi-agent LLM orchestration for resource-constrained federated learning," arXiv:2608.20518, 2026 (preprint).

[10] V. Shejwalkar, A. Houmansadr, P. Kairouz, and D. Ramage, "Back to the drawing board: A critical evaluation of poisoning attacks on production federated learning," IEEE Symp. Security and Privacy, 2022. arXiv:2108.10241. (Reason to focus on operational faults, not attackers.)

[11] Rhino Federated Computing, session abstract on production federated learning for automotive fleets, DRIVN conference session gallery. (UNVERIFIED: full citation; vendor source.)

[12] E. Altman et al., "Realistic synthetic financial transactions for anti-money laundering models," NeurIPS Datasets and Benchmarks, 2023. arXiv:2306.16424. (Alternative domain; CDLA-Sharing-1.0 per IBM repository; terms UNVERIFIED.)

[13] Swift, "Swift-led experiments reveal blueprint for collaborative fraud defence using AI." https://www.swift.com/news-events/news/swift-led-experiments-reveal-blueprint-collaborative-fraud-defence-using-ai (trials used artificial data.)

[14] Regulation (EU) 2024/1689 (AI Act), Articles 12 and 14; Regulation (EU) 2023/2854 (Data Act). (UNVERIFIED on EUR-Lex.)

[15] X. Li, Q. Ding, and J.-Q. Sun, "Remaining useful life estimation in prognostics using deep convolution neural networks," Reliability Engineering & System Safety, vol. 172, pp. 1-11, 2018. https://doi.org/10.1016/j.ress.2017.11.021 (later papers cite it for a maximum RUL of 125; bibliographic details confirmed from catalogue records 2026-11-11, the value 125 inside the paper not checked: paywalled)

[16] F. O. Heimes, "Recurrent neural networks for remaining useful life estimation," Proc. Int. Conf. Prognostics and Health Management (PHM08), 2008. (UNVERIFIED: title and pages from memory; cited by later papers as the origin of the piece-wise linear RUL target.)

[17] "A Survey on Graph Neural Networks for Remaining Useful Life Prediction: Methodologies, Evaluation and Future Trends," arXiv:2409.19629 (authors not recorded; uses 125 and cites [15]); and arXiv:2610.04278, "Do RUL explanations hold up? Faithfulness and stability of attributions on C-MAPSS" (authors not recorded; calls 125 the convention since [15]; their claim, not checked). Secondary sources found 2026-11-10.

[18] Papers that chose 130: arXiv:2008.03961, "Automatic Remaining Useful Life Estimation Framework with Embedded Convolutional LSTM as the Backbone"; arXiv:2604.27234, "Remaining Useful Life Estimation for Turbofan Engines: A Comparative Study of Classical, CNN, and LSTM Approaches"; arXiv:2604.13459, "Asymmetric-Loss-Guided Hybrid CNN-BiLSTM-Attention Model for Industrial RUL Prediction with Interpretable Failure Heatmaps" (130 on FD001; also names "zero-leakage preprocessing" as a design principle). Authors not recorded; complete before submission.

[19] NASA score formula, used with RMSE (checked 2026-11-11; authors not recorded): arXiv:2104.05049, "Learning representations with end-to-end models for improved remaining useful life prognostics"; arXiv:1905.05918, "A Neural Network-Evolutionary Computational Framework for Remaining Useful Life Estimation of Mechanical Systems".

[20] Weaknesses of the score (one outlier dominates; favours underestimating; use with RMSE): PHM Society conference paper, https://papers.phmsociety.org/index.php/phmconf/article/download/2348/1323 (title and authors not recorded; checked 2026-11-11).

[21] H. Lin, L. Shou, K. Chen, G. Chen, and S. Wu, "FL-GUARD: A holistic framework for run-time detection and recovery of negative federated learning," Data Science and Engineering, vol. 9, no. 2, pp. 204-219, 2024. https://doi.org/10.1007/s41019-024-00243-0 (arXiv:2403.04146; CIFAR-10 and Shakespeare.)

[22] M. Fernandes, "Auditability for Federated Learning" (FL-LR), INESC-ID midterm report. https://www.dpss.inesc-id.pt/~ler/reports/mafaldafernandes-midterm.pdf (author and title taken from file name and text, not verified; not peer reviewed as far as seen.)

[23] "Federated Learning for Efficient Condition Monitoring and Anomaly Detection in Industrial Cyber-Physical Systems," arXiv:2501.16666 (authors not recorded; reliability-weighted aggregation, node selection, Weibull-based checkpointing.)

[24] "Private and Robust Contribution Evaluation in Federated Learning," arXiv:2602.21721 (authors not recorded; leave-one-out and Shapley-based evaluation.)

[25] "Beyond Non-IID: Learner-Client Distribution Mismatch in Federated Learning," arXiv:2608.27715 (authors not recorded; per-round leave-one-out on a proxy set.)

[26] NVIDIA, NVFlare repository README (audit logging, monitoring, experiment tracking). https://github.com/NVIDIA/NVFlare (checked 2026-11-12.)

[27] NVFlare GitHub issue #5398, "Feature request: detect gradual client drift across federated rounds" (an issue, not a publication.) https://github.com/NVIDIA/NVFlare/issues/5398

[28] From the owner's notes 2026-11-13; none opened or checked. Classic papers (read before citing): McMahan et al., FedAvg, AISTATS 2017; Blanchard et al., Krum, NeurIPS 2017; Yin et al., median and trimmed mean, ICML 2018; Li et al., FedProx, MLSys 2020; Karimireddy et al. (SCAFFOLD) and Wang et al. (FedNova), 2020; Fallah et al., personalized FL, NeurIPS 2020; Yu et al., salvaging FL by local adaptation, 2020. UNVERIFIED: arXiv:2207.08486 (anomaly detection against poisoning, claimed weak under non-IID data); arXiv:2608.04045, "Heterogeneity and Failure in Federated RUL" (content not checked; cited by the owner as showing the gap is open); "SecureFed-AI" (IIETA, 2026) and a "Two-Stage Byzantine Defense" (ResearchSquare, 2026). Possible further baselines: FLTrust, FoolsGold, FLAME.

[29] Y. Liu, C. Chen, L. Lyu, F. Wu, S. Wu, C. Chen, "Byzantine-Robust Learning on Heterogeneous Data via Gradient Splitting," Proc. 41st Int. Conf. Machine Learning (ICML 2024), PMLR 202. https://proceedings.mlr.press/v202/liu23d/liu23d.pdf (checked 2026-11-18.) Cited for the blind-exclusion argument: robust aggregation rules "exclude a proportion of honest gradients from the aggregation" and, because honest gradients are heterogeneous, "such exclusion causes the aggregated gradient to deviate far from the optimal gradient, i.e. the average of honest gradients."

[30] Y. Allouah, S. Farhadkhani, T. Guerraoui, N. Gupta, R. Pinot, "Byzantine-Robust Federated Learning: Impact of Client Subsampling and Local Updates," arXiv:2402.12780. https://arxiv.org/html/2402.12780v2 (checked 2026-11-18.) Cited for the inclusivity-versus-robustness trade-off, from its impact statement: "while its primary function is to achieve robustness against Byzantine clients, the iterative process of filtering out outliers may inadvertently discard minority perspectives that deviate significantly from the norm. Consequently, there exists a fundamental trade-off between inclusivity and robustness."
