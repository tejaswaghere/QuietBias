# 008 · Separate transfer, duplicate handling and local adaptation

Freeze the existing [SMS study](../results/confounding.md) model definitions and compare them on the Indian Telecom SMS collection before fitting on any of its labels. The [provider description](https://www.kaggle.com/datasets/junioralive/india-spam-sms-classification) reports real, manually labeled messages from India. Without sender identifiers, timestamps, a documented sampling frame or full lineage, treat this as a separate collection with uncertain independence. Do not claim national representativeness.

## Overlap policy

Use normalized text, masked templates and token triples. Following [Broder's document resemblance formulation](https://www.cs.princeton.edu/courses/archive/spring13/cos598C/broder97resemblance.pdf), compute intersection size divided by union size for sets of triples. An inverted index retrieves documents sharing at least one triple. A positive threshold makes that candidate filter lossless for this measure. Keep one posting per distinct template per side. Connect similar evaluation rows transitively and propagate reference links. This can overgroup chains of boilerplate. Common triples can still cause quadratic work. Verify against an exhaustive small reference, including threshold ties and repeated templates.

Screen against UCI SMS, UCI YouTube and the full generated corpus. Exclude linked groups and mixed-label groups. Keep the first remaining row per group for the primary estimate. Include repeats in a sensitivity check. No thresholds or policies were selected by performance on these messages.

## Evaluation plan and limitations

For the two previously selected leads, use the earlier fitted-model recipes, the same zero-logit decision boundary, length bands and minimum five per cell. Compare deletion of either word and both words. Direct coefficient subtraction holds other features fixed. Test the same three mitigation policies against the YouTube baseline. Report class-specific losses alongside paired net change. A gate on change by true class can catch regressions that aggregate gains hide.

Once external outcomes have been seen, use this collection only for exploratory work. Compare nested local labeling budgets at matched splits. Keep threshold selection and model fitting inside training folds. Compare against surface features because collection conventions can predict labels. A future confirmatory evaluation needs another sampling process, deployment-specific costs and a fixed model and threshold. [Results](../results/india.md).
