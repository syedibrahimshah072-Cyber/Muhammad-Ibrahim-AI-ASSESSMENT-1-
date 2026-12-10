# Muhammad-Ibrahim-AI-ASSESSMENT-1-
# Rule-Based AI Experiments: Car Evaluation

Code for Assessment 1 (Rule-Based AI Scientific Research Paper, CPU5006-20).

**Research question:** How does a hand-crafted forward-chaining expert system compare with an automatically induced decision list at classifying car acceptability, in terms of performance, per-class behaviour, rule-set complexity and data efficiency?

## Dataset
UCI Car Evaluation dataset (Bohanec, 1988), https://doi.org/10.24432/C5JP48.
The supplied copy (`car evaluation_with.csv`) has 1,727 cars, six categorical attributes and four classes (unacc, acc, good, vgood). It has no header row. In this copy "more" (persons) and "5more" (doors) are coded as 5, and one of the original 1,728 cars is missing.

## Rule-based systems
- **A: Expert system.** Six hand-written IF-THEN rules; a forward-chaining engine fires the highest-salience matching rule.
- **B: Sequential covering.** An ordered decision list learned from data (CN2-style, Laplace rule quality, max 4 conditions).
- **Baselines:** majority class and OneR (Holte, 1993).

## Files
| File | Purpose |
|---|---|
| `car_evaluation.py` | Full code: both algorithms, baselines, evaluation and all five figures |
| `Car_Evaluation_Rule_Based_AI.ipynb` | The same code as a notebook, with output and figures |
| `car evaluation_with.csv` | Dataset used |

## How to run
```
pip install numpy pandas scikit-learn matplotlib
python car_evaluation.py --data "car evaluation_with.csv"
```
It prints the results for Tables 3-6 of the paper and saves `fig1_class_distribution.png`, `fig2_performance.png`, `fig3_recall_per_class.png`, `fig4_confusion_matrices.png` and `fig5_learning_curve.png`. Random seeds are fixed, so results are reproducible.

## Main results (10-fold stratified CV x 3 repeats)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority | 0.700 | 0.206 |
| OneR | 0.700 | 0.206 |
| A: Expert system | 0.889 | 0.791 |
| B: Sequential covering | 0.754 | 0.416 |
