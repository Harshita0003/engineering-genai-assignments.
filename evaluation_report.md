# Assignment 1: Detecting Scientific Conflicts with Prompting — Evaluation Report

## 1. Paper Pairs Selection & Rationale
The following three paper pairs (harshita-pair1, harshita-pair2, harshita-pair3) address identical research questions across Machine Learning and Quantum Chemistry while reaching conflicting conclusions across distinct disagreement categories:

* *Pair 1 (harshita-pair1): Tabular Benchmarking & Meta-Feature Predictability*
  * *Domain:* Computer Science / Machine Learning
  * *Paper A:* Nick Erickson, Lennart Purucker, Andrej Tschalzev, et al. (2025). TabArena: A Living Benchmark for Machine Learning on Tabular Data. URL: https://arxiv.org/abs/2506.16791
  * *Paper B:* Authors of arXiv:2605.28418 (2026). Explaining Tabular Foundation Model Differences Through Meta-Features. URL: https://arxiv.org/abs/2605.28418
  * *Conflict Type:* methodological_disagreement
  * *Conflicting Claim:* Whether model-family benchmarking patterns and dataset meta-features reliably explain or predict performance gaps across tabular datasets.
  * *Evidence & Rationale:*
    * Paper A Evidence: Shows broad benchmarking patterns across tabular models, including strong performance from ensembling and neural networks under larger time budgets, strong efficiency of gradient-boosted trees, and advantages for foundation models on smaller datasets.
    * Paper B Evidence: Evaluates dataset meta-features on the TabArena benchmark and finds that after false discovery control and leave-one-dataset-out testing, global meta-feature approaches do not robustly explain or meaningfully improve held-out prediction over a constant baseline.
    * Explanation: Paper A highlights broad model-family trends and ensembling gains on TabArena, whereas Paper B tests whether dataset meta-features explain or predict those performance gaps out-of-sample and finds high dataset heterogeneity with limited generalization.

* *Pair 2 (harshita-pair2): Vision-Centric Multimodal Benchmarks vs. Non-Visual Shortcuts*
  * *Domain:* Computer Science
  * *Paper A:* Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Ziteng Wang, Rob Fergus, Yann LeCun, Saining Xie (2024). Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs. URL: https://arxiv.org/abs/2406.16860
  * *Paper B:* Ellis Brown, Jihan Yang, Shusheng Yang, Rob Fergus, Saining Xie (2025). Benchmark Designers Should "Train on the Test Set" to Expose Exploitable Non-Visual Shortcuts. URL: https://arxiv.org/abs/2511.04655
  * *Conflict Type:* definition_scope_mismatch (formatted as "definition / scope mismatch" in JSON)
  * *Conflicting Claim:* Whether vision-centric multimodal benchmark scores reliably measure genuine visual grounding rather than exploitable non-visual or test-set shortcuts.
  * *Evidence & Rationale:*
    * Paper A Evidence: Introduces CV-Bench as a new vision-centric benchmark designed to consolidate and evaluate genuine visual grounding and multimodal capabilities.
    * Paper B Evidence: Shows that text-only Test-set Stress-Test (TST) auditing on CV-Bench achieves 13.1 points above the model's zero-shot blind score by exploiting non-visual shortcuts.
    * Explanation: Paper A introduces CV-Bench to measure true vision-centric reasoning in multimodal LLMs. Paper B demonstrates a measurement and scope mismatch, showing that models can inflate scores on CV-Bench via non-visual text-only shortcuts rather than genuine visual grounding.

* *Pair 3 (harshita-pair3): Implementation of Gaussian-Fitted Superposition-of-Atomic-Potentials (SAP)*
  * *Domain:* Physics / Quantum Chemistry
  * *Paper A:* Kshitijkumar A. Surjuse, Zhihao Deng, Andrey Asadchev, Edward F. Valeev (2026). Comment on "Efficient implementation of the superposition of atomic potentials initial guess for electronic structure calculations in Gaussian basis sets". URL: https://arxiv.org/abs/2603.16989
  * *Paper B:* Susi Lehtola, Lucas Visscher, Eberhard Engel (2026). Reply to Comment on "Efficient implementation of the superposition of atomic potentials initial guess for electronic structure calculations in Gaussian basis sets". URL: https://arxiv.org/abs/2609.25160
  * *Conflict Type:* methodological_disagreement
  * *Conflicting Claim:* Whether the Gaussian-fitted Superposition-of-Atomic-Potentials (SAP) matrix should be implemented as a one-electron integral approximation rather than through two-electron integral routines.
  * *Evidence & Rationale:*
    * Paper A Evidence: Opening section and Eq. (11) (pp. 2–6): Argues that the SAP matrix can be evaluated as a trivial one-electron integral expression over Gaussian-fitted atomic potentials instead of evaluating three-center two-electron integrals.
    * Paper B Evidence: Abstract and Main text (pp. 1–2): Replies that the original two-electron integral suggestion was motivated by rapid integration into standard quantum chemistry packages without needing custom one-electron integral engines.
    * Explanation: Paper A critiques implementing the Gaussian-fitted SAP matrix through two-electron integral routines as unnecessarily complex and proposes a direct one-electron evaluation, while Paper B defends the original approach based on practical software-engineering reusability.

## 2. Comparison Summary Table

| Pair ID | Domain | Paper A (Year) | Paper B (Year) | Conflict Type | Core Point of Divergence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| harshita-pair1 | CS / Machine Learning | Erickson et al. (2025) — TabArena | arXiv:2605.28418 (2026) — Meta-Features | methodological_disagreement | Broad model-family benchmarking trends vs. out-of-sample meta-feature predictability under strict statistical controls. |
| harshita-pair2 | Computer Science | Tong et al. (2024) — Cambrian-1 / CV-Bench | Brown et al. (2025) — Test-Set Shortcuts | definition_scope_mismatch | Intended evaluation of genuine visual grounding vs. inflated benchmark scores via non-visual text-only shortcuts. |
| harshita-pair3 | Physics / Quantum Chemistry | Surjuse et al. (2026) — Comment on SAP | Lehtola et al. (2026) — Reply on SAP | methodological_disagreement | Mathematical/computational simplicity of 1-electron integrals vs. software-engineering reusability of 2-electron routines. |

## 3. Prompting Strategies Tested (conflicts.py)
Both strategies were evaluated using consistent input texts cached in data/abstracts/:

1. *zero_shot (Direct Classification):*
   * Provides direct instructions listing the six valid taxonomy categories (contradictory_results, methodological_disagreement, replication_failure, definition_scope_mismatch, effect_size_disagreement, outdated_information) and requires a single JSON object containing conflicting_claim, conflict_type, and explanation.
2. *structured_one_shot (Step-by-Step + Example):*
   * Instructs the LLM to systematically execute four analytical steps: (1) extract Paper A's main claim and evidence, (2) extract Paper B's main claim and evidence, (3) identify the exact point of divergence, and (4) classify the conflict into the closest taxonomy category, anchored by a worked one-shot example distinguishing weak-baseline methodological disagreements.

## 4. Observations & Taxonomy Mapping Note
* *Schema Validation (test_conflicts.py):* Note that test_gold_files_follow_the_assignment_schema() asserts g["conflict_type"] in CONFLICT_TYPES. Ensure that harshita-pair2.json uses the exact snake_case string "definition_scope_mismatch" (rather than "definition / scope mismatch") so all three gold files pass automated schema checks alongside harshita-pair1.json and harshita-pair3.json ("methodological_disagreement).
