# Initial review | 2026-12-29

Scope covers papers, abstracts and repository documentation. No external benchmark was reproduced. License labels below refer to repository code only. Treat everything else, including every dataset, checkpoint and paper, as uncleared for redistribution. Check licenses at pinned revisions before reuse.

## Closest comparisons

* [UNMASK, sections 3–4 and limitations](https://arxiv.org/html/2608.09209v1) generates executable predicates from unlabeled text, repairs and consolidates candidates by coverage, screens feature/class tables with Fisher tests and Benjamini–Hochberg adjustment, replicates associations independently and checks edits through a generator and evaluator. It measures probability changes and uses groups for deep feature reweighting. MNLI with BERT and RoBERTa and HANS transfer are especially relevant. Its discussion of co-firing predicates motivates retaining separate A, B and AB edits on identical rows. The authors describe a joint change as an upper bound. That interpretation needs additional assumptions since opposite effects can cancel. Distinct predicates with identical coverage may still be separately manipulable. [Implementation](https://github.com/chidaksh/spurious_mitigator) could not be verified via the web reader. Code license unresolved.
* [ShortcutGrammar](https://aclanthology.org/2022.emnlp-main.293/) and its [implementation](https://github.com/princeton-nlp/ShortcutGrammar) induce probabilistic grammars for single sentences and synchronous grammars for pairs. Discriminative structures reveal failure slices on tasks including IMDb, subjectivity, SNLI and QQP. Consider structured candidates once lexical screening works. Slice accuracy alone cannot isolate reliance.
* [Shortcut Maze](https://aclanthology.org/2024.findings-emnlp.146/) compares model susceptibility to occurrence, style and concept cues. The [repository](https://github.com/yuqing-zhou/shortcut-learning-in-text-classification) includes injected data, Yelp resources, preprocessing and BERT training. Use its cue taxonomy for transfer tests. Injection supplies candidate truth, while actual model use requires a separate measurement.
* [Wang et al.](https://aclanthology.org/2022.findings-naacl.130/) and [code](https://github.com/tianlu-wang/Identifying-and-Mitigating-Spurious-Correlations-for-Improving-Robustness-in-NLP-Models) use attribution, cross-corpus predictions and knowledge-aware perturbations to identify tokens and evaluate mitigation. Compare against cross-corpus screening where compatible corpora exist. Token-first filtering risks missing weak individual signals. Specific corpus rights pending.
* [ShortKit-ML](https://github.com/criticaldata/ShortKit-ML) (MIT) scores detection and mitigation on planted cues in images and embeddings with shared scoring code. Its paper embeddings require gated MIMIC-CXR access. Adopt separate evaluation tracks and known-strength controls. Image results cannot validate text edits.

## Methods to compare

These are methodological references. No external code or datasets selected for import.

| Source | What to compare and where it falls short |
| --- | --- |
| [Geirhos et al.](https://www.nature.com/articles/s42256-020-00257-z) | Transfer failures motivate explicit shifted splits. A drop alone cannot identify its cause. |
| [Au et al.](https://arxiv.org/abs/2104.11688) | Grouped importance already exists. Compare loss after permuting a block together, preserving dependencies inside the block while potentially breaking outside associations. |
| [Strobl et al.](https://link.springer.com/article/10.1186/1471-2105-9-307) | Conditional permutation for correlated predictors in forests targets unique information. Perfect copies leave no conditional variation. |
| [Fisher et al.](https://www.jmlr.org/beta/papers/v20/18-760.html) | Compare switched-input loss across similarly performing models. One fitted tree's choice between copies need not generalize to other fits. |
| [Archipelago](https://github.com/mtsang/archipelago) | Existing model-agnostic interaction detection and attribution. Compare finite differences under identical reference values. Sensitivity depends on baseline and output scale. |
| [Tree SHAP](https://arxiv.org/abs/1802.03888) | Compare Shapley interaction values over coalitions for tree ensembles. A single four-input contrast has a different context weighting. |
| [Group testing for feature selection](https://cse.buffalo.edu/~hungngo/papers/nips14.pdf) | Random subset tests evaluated on relation extraction suggest a budget baseline. Cancellation and thresholds complicate decoding pooled effects. |
| [Benjamini and Hochberg](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) | Define the family before screening. Original independence guarantees cannot simply be assumed for overlapping text features. Assess null simulations and conservative alternatives. |

## Developer tools and engineering references

| Repository and code label | Evaluation pattern, potential use and limit |
| --- | --- |
| [CheckList](https://github.com/marcotcr/checklist) MIT | Template and transformation tests on NLP examples give explicit expectations. Humans still supply task semantics. |
| [Robustness Gym](https://github.com/robustness-gym/robustness-gym) Apache-2.0 | Organize evaluation on slices and transformed datasets. Slices may have several confounds. |
| [AdaTest](https://github.com/microsoft/adaptive-testing) MIT | Interactive test trees of generated examples help surface failures. Freeze reviewed cases before evaluation to avoid selection bias. |
| [Alteron](https://github.com/shazzad5709/alteron) MIT | Already compares behavior across classifier versions on transformed inputs in CI. Regression testing alone offers little differentiation. Consider reviewed group-specific failures as inputs. |
| [CounterGen](https://github.com/FabienRoger/Countergen) MIT | Generates paired bias evaluation data and supports editing. Validate whether each substitution preserves labels for our task. |
| [AutoFit2](https://github.com/neospe/autofit2) unresolved | Configuration-driven SetFit and SBERT pipeline for multilingual few-shot corpora. Potential later classifier baseline. Accuracy claims were not independently checked. |
| [AdaptiveRAG](https://github.com/Om072005/AdaptiveRAG) MIT | Dense and graph retrieval routing on HotpotQA with pinned reports, cost and failure analysis. Link claims to artifacts. Retrieval scores do not address reliance. |
| [Orthix](https://github.com/Dhruvvv13/orthix) MIT | Handoff examples illustrate instruction loss. Threshold comparisons expose missed swaps and paraphrase false alarms. Document similar failure cases for edits. |

## Paired text evaluation

[TextFlint](https://arxiv.org/abs/2103.11441) already supports combining transformations and subpopulation testing. [Concurrent robustness evaluation](https://aclanthology.org/2024.emnlp-main.1237/) studies multiple challenge sets and transfer. [Perturbation learnability](https://aclanthology.org/2022.findings-acl.315/) motivates checking whether transformations create detectable patterns of their own. QuietBias focuses here on four aligned decisions, eligible denominators and distinct input cost. The [IMDb whitespace finding](../results/text-scan.md) illustrates why source effects need inspection. No third-party implementation or challenge data was incorporated.

## Open question

Can prioritization recover reviewed groups missed by single-label flips at equal row and call budgets? Compare random, individual, grouped permutation and exhaustive references on small problems. Include interaction-only signals that evade marginal screening. Require valid edits and independent verification. No novelty or superiority claim.
