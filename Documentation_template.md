# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** MixtureOfExperts
**Team Members:** Sumit Kumar, Raj Priyadarshi, Animesh Parashar, Sudhanshu Kumar
**Submission Date:** 28 September 2026

---

## 1. Executive Summary

We treat entity resolution as candidate generation followed by ranking. Multi-view TF-IDF retrieval, exact blocking
keys and a reverse search produce candidates, which two learned filters reduce to 4.6 per Source 1 entity. A
two-stage LightGBM model scores each pair with string-similarity and number-set features, fine-tuned multilingual
cross-encoder scores and context from competing candidates. An exact dynamic program then selects, for each entity,
the match set with the highest expected F0.5. France, which does not appear in the training data, is handled with a
normalization derived from the unlabeled test data and with same-address rules based on truth rates measured in the
two training countries. The out-of-fold macro F0.5 on the training data is 0.9901.

---

## 2. Methodology

### 2.1 Problem Analysis

The training set contains 2.21M Source 1 (S1) records and 10.3M Source 2/3 records; the test set contains 1.73M and
9.97M. We refer to S2/S3 records as copies. The exploratory analysis established the following properties.

Partition structure:

- Every S2/S3 record belongs to at most one S1 entity, and no match crosses countries.
- When several S1 entities compete for the same copy, the competition itself is informative.

Match counts:

- 5.6% of S1 entities have no match.
- The average is 3.46 matches per entity, often with two or more from the same source.

Distractor density:

- The test set has 5.76 S2/S3 records per S1 entity, against 4.68 in training.
- Copy types that are almost always true matches keep their rate: copies with an empty address occur 0.156 times per
  S1 entity in test and 0.153 times in training.
- The test set therefore has the same number of true matches per entity but about 1.94 times as many distractors.
- Training, calibration and the decision rule all account for this shift. A model tuned on the training
  distribution would otherwise over-merge on test.

Hard negatives:

- Chains: 38% of S1 names are shared with another S1 record.
- Multi-tenant addresses: up to 167 S1 records share one French address.
- Near-duplicate distractors: they keep the street, shift the house number by a few units, and add a filler word or
  change the legal form.
- True copies alter numbers in other ways (zero padding, ranges, letter suffixes, typos). All number features are
  therefore computed on number sets.

Noise:

- Indic-script transliterations and injected accents in 11–19% of copy names.
- Legal suffixes that are moved, repeated or bracketed.
- Websites used as names, trade (DBA) names, `null` and `N/A` values, abbreviations and reordered address
  components.
- Empty addresses in 3.4% of records.

France accounts for 15% of the test S1 entities and does not appear in training. Token and address-component
frequencies of French S1 records and their copies differ in three systematic ways:

- Every French S1 address includes the region ("…, Bordeaux, Nouvelle-Aquitaine"), but only 33% of copies keep it.
  Département names appear almost exclusively in copies ("…, BORDEAUX, Gironde"). A model trained on India and the US
  reads this as an address mismatch.
- Copies add French filler words far more often than S1 names contain them: participations, holding, distribution,
  associés, développement, groupe, "& Fils".
- French addresses contain fewer rare tokens: their TF-IDF vectors are 30–40% sparser than those of the US. A single
  typo in the street name therefore removes most of the overlap.

### 2.2 Solution Strategy

**Approach Type:** Hybrid. The pipeline chains multi-view blocking, a learned candidate filter, a gradient-boosted
pair classifier with cross-encoder features, a stacked second-stage classifier with context features, and an
expected-F0.5 decision rule.

**Core Innovation:**

1. We use the one-owner structure of copies in two ways:
   - A reverse search retrieves, for every S2/S3 record, its closest S1 records over all S1 records. This adds
     recall at low cost and yields the rank and score gap of each S1 entity among all entities that retrieve the
     same copy.
   - The second stage adds rival claims: the probability of the same copy under each competing S1 entity.
2. Cross-fitted cross-encoder scores serve as features:
   - Two multilingual cross-encoders are fine-tuned on a held-out subset of the training entities.
   - They score every candidate pair in both splits.
   - No training pair is scored by a model that saw it during fine-tuning.
3. The decision is made for the metric:
   - Probabilities are calibrated for the test distractor density.
   - An exact dynamic program selects the prediction set that maximizes expected F0.5 per entity, including the
     empty set for singletons.
4. The unseen country is handled without labels:
   - France receives its own normalization, derived from the unlabeled test data.
   - Rules for copies at the S1's exact address are based on the truth rates of the two training countries.
5. The candidate set is compact. Blocking produces 51.8 candidates per S1 entity on the test set, and the learned
   filters reduce this to 4.6 with negligible loss of recall.

---

## 3. Candidate Generation (Blocking)

All three sources are normalized identically:

- `anyascii` romanization is applied before accent stripping.
- A 529-entry Indic-to-Latin token map is mined from a separate 30% pool of training entities (the artifact pool),
  which is never used to train the matcher.
- Text is lower-cased, junk prefixes are removed, `&` becomes `and`, and legal forms are canonicalized with seed
  lists for the US, India and France.
- Each name also gets a core form (without legal forms and filler words), a form without spaces, and a consonant
  skeleton.
- Address abbreviations are canonicalized, including French street types identified from S1-to-copy frequency
  ratios.
- Numbers are kept as sets with leading zeros removed, and record-level flags are added.
- For France only, the region and département components are removed.

**Blocking keys used:** TF-IDF representations per split and country, searched with `sparse_dot_topn`, plus exact keys.

| view | representation | top-k |
| --- | --- | --- |
| N: name | core-name words and character 4-grams of the name without spaces | 15 |
| A: address | address words, numbers and `number_word` bigrams | 15 |
| C: combined | [√0.6·N, √0.4·A] | 25 |
| R: reverse | for every S2/S3 record, its top S1 records by C over all S1 records | 5 |
| K: keys | exact (core name, number), (skeleton, number), empty-address and chain-locality keys | – |

- Document-frequency pruning keeps retrieval at about 0.4 ms per query. Exact IDF information is used in the pair
  features instead.
- The union of all views is capped at 120 candidates per S1 entity by view rank. On the test set it yields 51.8
  candidates per entity: India 55.6, US 47.9 and France 49.7.

Two learned filters then reduce the set:

- The stage-0 filter is a LightGBM model on 14 blocking-only inputs: cosine scores, view ranks, the reverse rank and
  gap, and per-entity context. It keeps pairs with a probability of at least 3·10⁻⁴, which leaves 16.3 candidates per
  entity.
- In the stage-1 cascade, the stage-1 matcher scores these pairs, and pairs with a stage-1 probability below 3·10⁻⁴
  are removed.

The remaining pairs are exactly those on which the final matcher (stage 2) and the decision rule run. They form
`output/candidate_pairs.tsv`.

**Candidate pairs generated:** 8,011,715 pairs on the test set, or 4.62 per S1 entity. 2.8% of S1 entities have no
candidate.

| country | candidates per S1 entity |
| --- | --- |
| India | 4.15 |
| US | 4.44 |
| France | 6.56 |

France retains more candidates because its cascade uses a stage-1 model without cross-encoder features, which is less
selective.

**How you ensured true matches were not lost:**

Blocking recall was measured on the training entities against the complete S2/S3 universe, per view and per stratum.

| stratum | India | US |
| --- | --- | --- |
| all true pairs | 98.5% | 99.0% |
| chains of five or more branches | 97.6% | 97.9% |
| copies with an empty address | 89.1% | 87.8% |

- The stage-0 filter reduces pair recall by 0.07 points in India and 0.03 points in the US.
- On out-of-fold data, the stage-1 cascade removes 91 of 5.3M true pairs (0.0017%). The final model would have
  predicted only one of them.
- With the filtered candidates, the highest achievable F0.5 is 0.9962, against 0.9963 without the filter.
- A third of the pairs missed by blocking are copies of chain businesses with an empty address. No matcher can assign
  these to the correct branch.

---

## 4. Matching Model

**Features used** (about 80 hand-crafted features, `src/features.py`):

- Name features:
  - rapidfuzz ratio, token-set, token-sort, partial and Jaro-Winkler similarity on the normalized name, the core
    name, the name without spaces and the skeleton;
  - IDF-weighted token coverage in both directions;
  - the maximum IDF of tokens present on one side only;
  - the injection score `log(df_copies / df_S1)` of one-sided tokens, which identifies filler words without labels;
  - legal-form agreement, and similarities restricted to informative tokens (document frequency of at most 1%).
- Address features: token-set and partial similarity, similarity of the street without numbers, and IDF-weighted
  coverage.
- Other:
  - number sets: counts, the intersection, whether the first S1 number appears in the copy, the smallest absolute
    and relative difference between unmatched numbers (the near-duplicate signature), and ordered-sequence
    similarity;
  - blocking scores: cosine scores, view ranks, key matches, and the reverse rank and gap;
  - ambiguity and record flags: chain size, number of tenants at the address, empty address, website used as name,
    filler suffix, Indic script and PO box;
  - the legal-form spelling class of the S1 record and of the copy (L models only);
  - cross-encoder scores, described next.

The cross-encoders are `intfloat/multilingual-e5-small` (118M parameters, MIT) and `BAAI/bge-reranker-v2-m3` (568M
parameters, Apache-2.0).

- Each reads the text pair "name | address" of the S1 record and of the copy.
- Each is fine-tuned for one epoch with binary cross-entropy on 1M candidate pairs. A second e5-small variant is
  fine-tuned on 3M pairs per model.
- Model A is trained on one half of the artifact pool and model B on the other half. Every artifact-pool pair is
  scored by the model that did not see it. All other training and test pairs are scored by model A, or by the mean of
  A and B for the 3M variant.
- Features derived from each score:
  - the logit;
  - its gap to the best candidate of the same S1 entity;
  - the rank and gap of the entity among all S1 entities that have the copy as a candidate.

**Model type:** LightGBM binary gradient-boosted trees (MIT license).

- Models are trained with 5-fold cross-validation grouped by S1 entity, with folds assigned from the entity
  identifier. The training rows are all candidates of the 1.55M training entities outside the artifact pool, 20.8M
  pairs in total.
- Stage 1 uses the pair features and the cross-encoder features.
- Stage 2 adds context computed from out-of-fold stage-1 probabilities:
  - rank, best and second-best competing probability, sum and counts over the S1 entity's candidates;
  - rival claims (the probability of the same copy under every competing S1 entity);
  - competitors from the same source;
  - agreement among the entity's likely copies.

  Test predictions average the five stage-2 fold models.
- Negative pairs whose copy is an unmatched distractor receive weight 1.94 in training, early stopping and
  calibration, which matches the test distractor density.
- For India and the US, the final prediction averages the calibrated probabilities of four models: hand features with
  and without the legal-form spelling class, each combined with e5-small (1M or 3M) and bge-reranker scores.
- For France, the test data are processed with the France-specific normalization, and the calibrated probabilities of
  three models are averaged:
  - P: hand features only;
  - P'': hand features and cross-encoder scores computed on texts without the region and département;
  - P+K: the hand-feature model retrained with name-edit structure features (`src/kinds.py`).

  The name-edit features describe how the copy's name differs from the S1 name: dropped words, added filler, added
  words, a replaced common word, typos, changed rare words, and the similarity of the replaced tokens. Averaging the
  three models reduces the dependence of the French predictions on any single model's behaviour on French text.

Two rules then adjust the averaged French probabilities of copies located at the S1's exact address. "Exact address"
means the same set of house numbers, a street token-set similarity of at least 0.9 and a name token-set similarity of
at least 0.5. Copies are grouped by the type of name edit, using token statistics of the test data.

- Word drops, fillers and additions are raised.
  - The rule covers copies that only drop words, only add tokens over-represented in copies (log frequency ratio of
    at least 0.15, e.g. Groupe, Développement, Et Fils, Services), or only add words ("Cie" read as "Compagnie").
  - These copies are 97–99.99% true in both training countries, but the model predicted only 80–83% of them as
    matches in France.
  - Their probability is raised to 0.98, unless another S1 entity claims the copy with a probability above 0.5. At
    multi-tenant addresses, the rule applies only when the copy qualifies for exactly one S1 entity.
- Replaced common words are capped.
  - The rule covers copies in which a common word is replaced by a word that is not a spelling variant of it (token
    similarity below 0.8, e.g. école and club).
  - In training, such copies are true in 2.9% (India) and 24.5% (US) of cases below similarity 0.5, and in 22% and 64%
    of cases between 0.5 and 0.8. Spelling variants (similarity of 0.8 or more) are 94% and 91% true and are not
    capped.
  - Common French organisation words carry little IDF weight, so the model scores these copies as close matches.
    Given the precision weighting of F0.5, their probability is capped at 0.27.
- All other edits are left to the model.

After these rules, 5.85% of French S1 entities receive an empty prediction, close to the 5.6% singleton rate of both
training countries.

**Threshold selection method:**

- Out-of-fold stage-2 probabilities are calibrated with weighted isotonic regression.
- For each S1 entity, a Poisson-binomial dynamic program selects the top-k set with the highest expected F0.5.
  - The empty prediction (k = 0) is scored with the probability that the entity has no match, which handles
    singletons.
  - `src/model.py` verifies the program against exhaustive search.
- Design choices for India and the US were compared on F_w, the F0.5 with false positives on distractor copies
  weighted to the test density:

  F_w = 1.25·TP / (0.25·|T| + TP + FP_other + 1.94·FP_distractor)

---

## 5. Results & Error Analysis

**F_0.5 Score (macro):**

- Validation: 0.9901, out-of-fold on 1.55M training entities. F_w is 0.9900 (India 0.9900, US 0.9900).
- Final public leaderboard score: 0.989169.

| model (out-of-fold F_w, dynamic-program decision) | stage 1 | stage 2 | India | US |
| --- | --- | --- | --- | --- |
| P: hand features on filtered candidates | 0.9854 | 0.9882 | 0.9878 | 0.9886 |
| L: P with legal-form spelling | 0.9862 | 0.9886 | 0.9882 | 0.9889 |
| P with e5-small | 0.9880 | 0.9894 | 0.9893 | 0.9895 |
| L with e5-small | 0.9883 | 0.9895 | 0.9895 | 0.9895 |
| P'': P with e5-small and bge-reranker | 0.9886 | 0.9897 | 0.9898 | 0.9897 |
| L'': L with e5-small and bge-reranker | 0.9888 | 0.9898 | 0.9898 | 0.9898 |
| P''': P with e5-small (3M pairs) and bge-reranker | 0.9889 | 0.9899 | 0.9900 | 0.9899 |
| L''': L with e5-small (3M pairs) and bge-reranker | 0.9890 | 0.9900 | 0.9900 | 0.9899 |
| **Final: mean of P''', L''', P'', L''** | – | **0.9900** | 0.9900 | 0.9900 |

The submitted test predictions contain 3.36 matches per S1 entity (India 3.36, US 3.38, France 3.29). About 5.8% of
the entities in each country receive an empty prediction.

**Common false positives (wrong merges):**

- near-duplicate distractors that change the legal form or add a filler word, and also shift a house or flat number;
- trade-style names at multi-tenant addresses;
- copies of chain names with an empty address.

**Common false negatives (missed matches):**

- copies of chain businesses with an empty address, where no attribute identifies the branch;
- a typo in the only rare token of the street, mostly in France;
- typos in house numbers;
- generated trade names that share no token with the registered name.

The remaining out-of-fold loss (F_w 0.9900) decomposes as follows:

| source of loss | F_w points |
| --- | --- |
| pairs missed by blocking (64.8K; one third are chain copies with an empty address) | 0.0038 |
| chain copies with an empty address (the true branch has the highest probability in 44% of cases) | 0.0041 |
| all other error types combined | about 0.002 |

---

## 6. Conclusion

The largest gains came from structural decisions: measuring recall per failure type, exploiting the one-owner property
of copies through reverse retrieval and rival claims, correcting for the higher distractor density of the test set,
and optimizing expected F0.5 directly. Fine-tuned cross-encoders, used as features rather than as the final
classifier, provided the last substantial improvement. For France, statistics computed on the unlabeled test data
allowed models trained on India and the US to be transferred without labels.

---

## Appendix

### A. Code Artefacts

The package is `code/business_entity_resolution/`. Its `README.md` gives the exact commands.

| path | purpose |
| --- | --- |
| `src/main.py` | entry point; command-line steps `prep`, `block`, `filter`, `feats`, `ce`, `train`, `predict` and `loco` (leave-one-country-out) |
| `src/candidates.py` | file reading, normalization, the token map and blocking |
| `src/features.py` | pair features |
| `src/model.py` | metric, expected-F0.5 dynamic program, LightGBM helpers; self-checks for the 0.714 example of the problem statement, the singleton rules and the dynamic program |
| `src/ce.py`, `src/ce_full.ipynb` | cross-encoder fine-tuning and scoring on GPU |
| `src/kinds.py` | name-edit features for the French P+K model |
| `src/compose.py` | final files: India/US rows from the four-model average, French rows from the France run |
| `src/reproduce.sh` | rebuilds both output files from the raw test data with the trained models, the cross-encoder scores of the test pairs and the candidate pins, and compares them with the submitted files |
| `models/` | LightGBM models of every model family, the token map, the cross-encoder scores of the test pairs, and the candidate pins of the submitted run |
| `requirements.txt`, `uv.lock` | pinned CPU environment |
| `requirements-gpu.txt` | pinned GPU environment of the cross-encoder step |

### B. Additional Results

Leave-one-country-out experiments served as a proxy for France:

- A model trained on one training country was evaluated on the other.
- Refitting the calibration on the held-out country's own labels recovered only part of the loss. India improved
  from 0.9261 to 0.9395 against 0.9806 in-distribution, and the US from 0.9673 to 0.9677 against 0.9831. The loss
  across countries therefore lies mainly in the ranking rather than in the calibration.
- Under the refitted calibration, the cross-encoder lowered the transfer score from 0.9390 to 0.9306. For this
  reason, France is not scored by the cross-encoder model alone.

Selection of the French rules:

- For each structural segment, we compared the model's acceptance rate on French pairs with the truth rate of the
  same segment in India and in the US. A segment is defined by the house-number relation, street similarity, type of
  name edit and tenancy.
- Only segments whose features have the same meaning in France were used.
  - Segments based on street similarity were excluded: the French street field often contains the city, so
    different streets of the same city appear similar.
  - For the word-drop, filler and addition rule, the two training countries agree closely (97–99.99% true).

Stage-1 feature importance with cross-encoder features (share of total gain):

| feature | share of gain |
| --- | --- |
| cross-encoder logit | 74% |
| gap to the best candidate of the S1 entity | 17% |
| rival rank of the S1 entity | 4% |
