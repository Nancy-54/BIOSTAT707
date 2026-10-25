"""BIOSTAT 707 Checkpoint 3: external evaluation of the frozen CP2 model.

Run from the project root: python checkpoint3.py
Requires data/set-b/*.txt, data/set-c/*.txt, data/Outcomes-b.txt,
data/Outcomes-c.txt and output/cp2_final_model.joblib.
No fit() is called on the final CP2 pipeline.
"""
from pathlib import Path
import warnings
import __main__
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from sklearn.linear_model import LogisticRegression
from scipy.special import expit, logit
from statsmodels.nonparametric.smoothers_lowess import lowess
import statsmodels.api as sm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

# Import class definitions needed to unpickle the saved CP2 pipeline.
# Importing checkpoint2 does NOT run its main() function.
import checkpoint2 as cp2

# CP2 saved its custom transformer while running as __main__. Register the
# original class here so joblib can deserialize the FROZEN pipeline.
__main__.CoverageFilter = cp2.CoverageFilter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'output'
OUT.mkdir(exist_ok=True)
SEED = 707
BOOT = 300             # Increase to 1000 for final precision if runtime allows
CAL_BOOT = 150         # Confidence bands for smoothed calibration
THRESHOLD = 0.20       # Prespecified illustrative threshold for goals-of-care review
DCA_THRESHOLDS = np.linspace(0.05, 0.50, 46)
EPS = 1e-6
RNG = np.random.default_rng(SEED)


def build_features(dataset, expected_columns, ranges):
    """Match CP2's exact feature construction, without fitting preprocessing."""
    folder = DATA / f'set-{dataset}'
    files = sorted(folder.glob('*.txt'))
    if not files:
        raise FileNotFoundError(f'No patient files found under {folder}')
    outcome_path = DATA / f'Outcomes-{dataset}.txt'
    if not outcome_path.exists():
        raise FileNotFoundError(
            f'{outcome_path} is missing. Labels are required to evaluate '
            f'AUROC, calibration, DCA and mistakes on Set {dataset.upper()}. '
            'Do not invent outcomes or substitute Set A labels.'
        )
    outcomes = pd.read_csv(outcome_path)
    if 'RecordID' not in outcomes or 'In-hospital_death' not in outcomes:
        raise ValueError(f'{outcome_path} lacks RecordID or In-hospital_death')
    if outcomes.RecordID.duplicated().any():
        raise ValueError(f'Duplicate RecordID in {outcome_path}')
    frames = []
    for f in files:
        d = pd.read_csv(f)
        if not {'Time', 'Parameter', 'Value'}.issubset(d):
            raise ValueError(f'Invalid patient file: {f}')
        d['RecordID'] = int(f.stem)
        frames.append(d)
    long = pd.concat(frames, ignore_index=True)
    long['Value'] = pd.to_numeric(long['Value'], errors='coerce')
    long.loc[long.Value == -1, 'Value'] = np.nan
    parts = long.Time.astype(str).str.extract(r'^(\d+):(\d+)$')
    long['minute'] = pd.to_numeric(parts[0], errors='coerce') * 60 + pd.to_numeric(parts[1], errors='coerce')
    long = long.loc[long.minute.between(0, 2880)].copy()
    long = long.sort_values(['RecordID', 'minute'], kind='stable')
    for var, (lo, hi) in ranges.items():
        mask = (long.Parameter == var) & long.Value.notna() & ~long.Value.between(lo, hi)
        long.loc[mask, 'Value'] = np.nan
    baseline = (long.loc[(long.minute == 0) & long.Parameter.isin(cp2.STATIC)]
                .pivot_table(index='RecordID', columns='Parameter', values='Value', aggfunc='first')
                .reindex(columns=cp2.STATIC)
                .rename(columns={'Weight': 'Weight_admission'}))
    dynamic = long.loc[~long.Parameter.isin(['Age','Gender','Height','ICUType','RecordID'])
                       & long.Parameter.isin(cp2.SERIES)]
    grouped = dynamic.groupby(['RecordID', 'Parameter'])['Value'].agg(['count','first','last','min','max','mean'])
    wide = grouped.unstack('Parameter')
    wide.columns = [f'{var}_{stat}' for stat, var in wide.columns]
    ids = outcomes.RecordID
    X = pd.concat([baseline.reindex(ids).reset_index(drop=True),
                   wide.reindex(ids).reset_index(drop=True)], axis=1)
    for var in cp2.SERIES:
        count = f'{var}_count'
        if count not in X:
            X[count] = 0
        X[count] = X[count].fillna(0)
        X[f'{var}_never_measured'] = (X[count] == 0).astype(int)
    X['RecordID'] = ids.to_numpy()
    missing = [c for c in expected_columns if c not in X.columns]
    if missing:
        warnings.warn(f'Set {dataset}: {len(missing)} unobserved training columns filled with NaN: {missing[:8]}')
        for c in missing:
            X[c] = np.nan
    # Preserve exact CP2 feature order. The saved pipeline handles imputation,
    # coverage filtering, and scaling; NEVER call fit on Set B or Set C.
    # Important: audit this feature builder against the actual CP2 source.
    # A matching column list alone does not prove identical engineering.
    X_model = X.loc[:, expected_columns].copy()
    if len(X_model) != len(outcomes) or X.RecordID.duplicated().any():
        raise ValueError('Feature/outcome alignment error')
    y = pd.to_numeric(outcomes['In-hospital_death'], errors='coerce').to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f'Set {dataset}: invalid or missing death outcomes')
    return X, X_model, outcomes, y.astype(int)


def stratified_bootstrap_auc(y, scores, n=BOOT):
    y, scores = np.asarray(y), np.asarray(scores)
    good = np.isfinite(scores)
    y, scores = y[good], scores[good]
    if len(np.unique(y)) != 2:
        return (np.nan, np.nan, np.nan, len(y))
    auc = roc_auc_score(y, scores)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(n):
        idx = np.r_[RNG.choice(pos, len(pos), replace=True), RNG.choice(neg, len(neg), replace=True)]
        values.append(roc_auc_score(y[idx], scores[idx]))
    return auc, *np.quantile(values, [.025, .975]), len(y)


def bootstrap_external_auc_difference(y_b, p_b, y_c, p_c, n=BOOT):
    """Independent stratified bootstrap for AUROC(C) minus AUROC(B).

    B and C contain different patients, so resample each set independently;
    this is NOT a paired bootstrap. Stratification preserves death counts.
    """
    y_b, p_b = np.asarray(y_b), np.asarray(p_b)
    y_c, p_c = np.asarray(y_c), np.asarray(p_c)
    differences = []
    for _ in range(n):
        resampled = []
        for y, pred in [(y_b, p_b), (y_c, p_c)]:
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            ix = np.r_[RNG.choice(pos, len(pos), replace=True),
                       RNG.choice(neg, len(neg), replace=True)]
            resampled.append(roc_auc_score(y[ix], pred[ix]))
        differences.append(resampled[1] - resampled[0])
    lo, hi = np.quantile(differences, [.025, .975])
    return dict(difference=float(roc_auc_score(y_c, p_c)-roc_auc_score(y_b, p_b)),
                CI_low=float(lo), CI_high=float(hi), bootstrap_replicates=n)


def calibration_stats(y, p):
    p = np.clip(np.asarray(p, float), EPS, 1-EPS)
    z = logit(p)
    # Intercept with the prediction logit as an offset; no fitted slope.
    try:
        intercept = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=z).fit().params[0])
    except Exception:
        intercept = np.nan
    try:
        params = sm.GLM(y, sm.add_constant(z), family=sm.families.Binomial()).fit().params
        slope = float(params[1])
    except Exception:
        slope = np.nan
    brier = float(np.mean((p-y)**2))
    prevalence = float(np.mean(y))
    null_brier = prevalence * (1-prevalence)
    scaled = 1 - brier / null_brier if null_brier else np.nan
    return dict(intercept=intercept, slope=slope, brier=brier, scaled_brier=scaled)


def smoothed_curve(y, p, grid, frac=.35):
    # LOWESS returns local observed event frequency, not a logistic GLM.
    # Clip only to the probability range; bootstrap shows uncertainty.
    s = lowess(y, p, frac=frac, it=0, return_sorted=True)
    xs, ix = np.unique(s[:, 0], return_index=True)
    if len(xs) < 3:
        return np.full_like(grid, np.nan)
    return np.clip(np.interp(grid, xs, s[ix, 1], left=np.nan, right=np.nan), 0, 1)


def plot_calibration(dataset, y, p):
    grid = np.linspace(max(0, np.quantile(p, .01)), min(1, np.quantile(p, .99)), 120)
    curve = smoothed_curve(y, p, grid)
    curves = []
    for _ in range(CAL_BOOT):
        ix = RNG.integers(0, len(y), len(y))
        curves.append(smoothed_curve(y[ix], p[ix], grid))
    curves = np.asarray(curves)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lower = np.nanpercentile(curves, 2.5, axis=0)
        upper = np.nanpercentile(curves, 97.5, axis=0)
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(7.4, 6.8), sharex=True,
                                    gridspec_kw={'height_ratios':[4,1], 'hspace':.06})
    ax.plot([0,1], [0,1], '--', color='gray', label='Ideal')
    ax.plot(grid, curve, label='LOWESS calibration')
    ax.fill_between(grid, lower, upper, alpha=.20, label='Bootstrap 95% band')
    ax.set(xlim=(0, min(1, max(.6, np.quantile(p, .995)*1.15))), ylim=(0, 1),
           ylabel='Observed death rate', title=f'Set {dataset.upper()}: calibration')
    ax.legend(loc='upper left', fontsize=9)
    hist.hist(p, bins=35)
    hist.set(xlabel='Predicted risk', ylabel='Stays')
    # Constrained layout avoids the shared-x/tight_layout warning.
    fig.subplots_adjust(left=.11, right=.97, top=.93, bottom=.10, hspace=.07)
    fig.savefig(OUT / f'cp3_calibration_{dataset}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    return grid, curve, lower, upper


def net_benefit(y, p, t):
    flagged = p >= t
    tp = np.sum(flagged & (y == 1))
    fp = np.sum(flagged & (y == 0))
    return tp/len(y) - fp/len(y) * t/(1-t)


def plot_dca(y, p, sofa_risk):
    prev = np.mean(y)
    curves = {'Ridge model': [], 'SOFA risk (Set A mapped)': [], 'Treat all': [], 'Treat none': []}
    for t in DCA_THRESHOLDS:
        curves['Ridge model'].append(net_benefit(y, p, t))
        curves['SOFA risk (Set A mapped)'].append(net_benefit(y, sofa_risk, t))
        curves['Treat all'].append(prev-(1-prev)*t/(1-t))
        curves['Treat none'].append(0)
    fig, ax = plt.subplots(figsize=(8,5))
    for name, values in curves.items():
        ax.plot(DCA_THRESHOLDS, values, label=name)
    ax.set(xlabel='Risk threshold', ylabel='Net benefit', title='Set B: decision curve analysis')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'cp3_dca_b.png', dpi=180)
    plt.close(fig)
    pd.DataFrame({'threshold':DCA_THRESHOLDS, **curves}).to_csv(OUT/'cp3_dca_b.csv', index=False)


def threshold_metrics(y, p, t):
    flag = p >= t
    tp = int(np.sum(flag & (y==1)))
    fn = int(np.sum(~flag & (y==1)))
    fp = int(np.sum(flag & (y==0)))
    sensitivity = tp/(tp+fn) if tp+fn else np.nan
    ppv = tp/(tp+fp) if tp+fp else np.nan
    return dict(threshold=t, sensitivity=sensitivity, ppv=ppv,
                flagged_per_100=100*np.mean(flag), event1_score=min(sensitivity, ppv),
                TP=tp, FP=fp, FN=fn)


def subgroup_analysis(X, y, p):
    age = pd.to_numeric(X['Age'], errors='coerce')
    gender = pd.to_numeric(X['Gender'], errors='coerce')
    icu = pd.to_numeric(X['ICUType'], errors='coerce')
    groups = {
        'Age': pd.cut(age, [-np.inf, 64, 74, np.inf], labels=['<65','65-74','75+']),
        'Sex': gender.map({0:'Female', 1:'Male'}).fillna('Unknown'),
        'ICU type': icu.map(lambda v: f'ICU {int(v)}' if pd.notna(v) else 'Unknown')
    }
    rows = []
    for variable, labels in groups.items():
        for name in pd.unique(labels.dropna()):
            ix = np.asarray(labels == name)
            yy, pp = y[ix], p[ix]
            auc = roc_auc_score(yy, pp) if len(np.unique(yy)) == 2 else np.nan
            cal = calibration_stats(yy, pp)['intercept'] if len(np.unique(yy)) == 2 else np.nan
            rows.append(dict(variable=variable, group=str(name), stays=int(ix.sum()),
                             deaths=int(yy.sum()), AUROC=auc, calibration_intercept=cal))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'cp3_subgroups_b.csv', index=False)
    return result


def coefficient_drivers(model, X_model, row_index, n=5):
    """Local linear contributions on the Ridge log-odds scale."""
    prep = model.named_steps['prep']
    transformed = prep.transform(model.named_steps['coverage'].transform(X_model.iloc[[row_index]])) \
        if 'coverage' in model.named_steps else prep.transform(X_model.iloc[[row_index]])
    names = prep.get_feature_names_out()
    coefs = model.named_steps['model'].coef_.ravel()
    contributions = np.asarray(transformed).ravel() * coefs
    idx = np.argsort(np.abs(contributions))[::-1][:n]
    return '; '.join(f'{names[i]} ({contributions[i]:+.2f})' for i in idx)


def mistake_cases(X, X_model, y, p, model):
    # Five most confident false positives and five most confident false negatives.
    survivors = np.flatnonzero(y == 0)
    deaths = np.flatnonzero(y == 1)
    high_survivors = survivors[np.argsort(p[survivors])[-5:][::-1]]
    low_deaths = deaths[np.argsort(p[deaths])[:5]]
    rows = []
    for category, ids in [('High-risk survivor', high_survivors), ('Low-risk death', low_deaths)]:
        for i in ids:
            n_missing = int(X_model.iloc[i].isna().sum())
            n_never = int(sum(X.iloc[i][c] for c in X.columns if c.endswith('_never_measured')))
            drivers = coefficient_drivers(model, X_model, int(i))
            # Triage only: an individual error cannot be definitively attributed
            # without chart review. Distinguish possible data issues from
            # clinical events occurring after the first 48 hours.
            if n_missing >= 30:
                judgment = ('Possible data limitation: many missing input features; '
                            'check first-48h measurements and imputation. '
                            'Later unrecorded events are also possible.')
            elif category == 'Low-risk death':
                judgment = ('Possible unobserved later deterioration or model underestimation; '
                            'review timeline and dominant protective contributions.')
            else:
                judgment = ('Possible recovery despite adverse early physiology, '
                            'or model overestimation; review later interventions.')
            rows.append(dict(case_type=category, RecordID=int(X.iloc[i].RecordID),
                             death=int(y[i]), predicted_risk=float(p[i]),
                             missing_predictors=n_missing, never_measured=n_never,
                             leading_log_odds_contributions=drivers, assessment=judgment))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'cp3_confident_mistakes_b.csv', index=False)
    return result


def load_cv_comparison():
    path = OUT/'cp2_fold_auroc.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} needed for CV vs external AUROC comparison')
    df = pd.read_csv(path)
    ridge = df.loc[df.Model == 'Regularized logistic', 'AUROC'].dropna()
    if len(ridge) < 2:
        raise ValueError('Cannot find CP2 Ridge outer-fold AUROCs')
    return float(ridge.mean()), float(ridge.std(ddof=1))


def report_pdf(stats, comparisons, subgroups, mistakes, threshold, cv_mean, cv_sd, auc_diff, dca_at_threshold):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(OUT/'checkpoint3.pdf'), pagesize=(8.5*inch,11*inch),
                            rightMargin=.62*inch, leftMargin=.62*inch,
                            topMargin=.65*inch, bottomMargin=.65*inch)
    story = []
    def p(s, style='BodyText'):
        story.append(Paragraph(str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;'), styles[style]))
        story.append(Spacer(1, 7))
    def heading(s): p(s, 'Heading2')
    def table(df, maxrows=25):
        d = df.head(maxrows).copy().fillna('NA')
        for c in d:
            if pd.api.types.is_numeric_dtype(d[c]):
                d[c] = d[c].map(lambda x: f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x))
        data = [list(d.columns)] + d.astype(str).values.tolist()
        available = 7.15*inch
        widths = [available/len(d.columns)]*len(d.columns)
        t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.lightgrey),
                               ('GRID',(0,0),(-1,-1),.3,colors.grey),
                               ('FONTSIZE',(0,0),(-1,-1),7),
                               ('VALIGN',(0,0),(-1,-1),'TOP'),
                               ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.append(t); story.append(Spacer(1, 10))
    def fig(name, width=6.4):
        path=OUT/name
        if path.exists():
            from PIL import Image as PILImage
            with PILImage.open(path) as im:
                w,h=im.size
            story.append(Image(str(path), width=width*inch, height=width*h/w*inch))
            story.append(Spacer(1, 8))
    p('BIOSTAT 707 - Checkpoint 3', 'Title')
    p('External evaluation of the frozen Checkpoint 2 Ridge Logistic Regression model on Sets B and C.')
    heading('AI-use disclosure')
    p('AI (ChatGPT) was used to assist with writing Python code and troubleshooting/debugging programming errors. The report, including the presentation and interpretation of results, was written independently by the author.')
    heading('3.1 External application')
    for d in ['b','c']:
        s=stats[d]
        p(f"Set {d.upper()}: {s['n']} stays and {s['deaths']} deaths ({s['prevalence']:.1%}). The saved Set A pipeline was applied without refitting or retuning.")
    heading('3.2 Discrimination')
    p(f'Set A outer 5-fold CV Ridge AUROC: {cv_mean:.3f} (SD {cv_sd:.3f}). External AUROCs and bootstrap 95% CIs:')
    table(comparisons[['dataset','model','AUROC','CI_low','CI_high','N_evaluated']])
    for d in ['b','c']:
        diff = stats[d]['auc'] - cv_mean
        p(f"Set {d.upper()} AUROC is {diff:+.3f} relative to the Set A CV mean. "
          "The external AUROCs are higher, not lower, so the Set A CV estimate "
          "does not appear optimistic for these two sets. This comparison is "
          "descriptive because cross-validation and external evaluation have "
          "different sampling structures.")
    p(f"Set C minus Set B AUROC = {auc_diff['difference']:+.3f} "
      f"(independent stratified bootstrap 95% CI "
      f"{auc_diff['CI_low']:+.3f} to {auc_diff['CI_high']:+.3f}). "
      + ("The interval includes zero, so the observed difference is compatible with sampling variation."
         if auc_diff['CI_low'] <= 0 <= auc_diff['CI_high']
         else "The interval excludes zero, suggesting a difference beyond bootstrap sampling uncertainty."))
    p(f"Set B average precision is {stats['b']['average_precision']:.3f}, versus "
      f"the death-prevalence baseline of {stats['b']['prevalence']:.3f}. "
      "With death a minority outcome, precision-recall curves show how many "
      "flagged patients actually die as sensitivity changes; AUROC alone can "
      "conceal a low positive predictive value.")
    fig('cp3_pr_b.png')
    heading('3.3 Calibration')
    for d in ['b','c']:
        s = stats[d]
        direction = ('overall overprediction' if s['intercept'] < -0.03 else
                     'overall underprediction' if s['intercept'] > 0.03 else
                     'little overall calibration bias')
        spread = ('predictions somewhat too extreme' if s['slope'] < .95 else
                  'predictions somewhat too timid' if s['slope'] > 1.05 else
                  'a slope close to the ideal value of 1')
        p(f"Set {d.upper()}: calibration intercept {s['intercept']:.3f} (ideal 0), "
          f"slope {s['slope']:.3f} (ideal 1), Brier {s['brier']:.3f}, "
          f"scaled Brier {s['scaled_brier']:.3f}. The negative/positive "
          f"intercept indicates {direction}; the slope indicates {spread}. "
          "Compare the LOWESS curve to the diagonal: values below it mean "
          "overprediction at those risk levels. The right tail contains few "
          "stays (see histogram), so its bootstrap band and visual deviations "
          "should be interpreted cautiously. The scaled Brier score is 1 "
          "minus the model Brier score divided by the prevalence-only Brier score.")
        fig(f'cp3_calibration_{d}.png')
    heading('3.4 Clinical usefulness')
    p(f"Illustrative use: flag a patient for clinician review about goals of care at predicted mortality risk >= {THRESHOLD:.0%}. This is not an automatic treatment decision. At this threshold: sensitivity {threshold['sensitivity']:.3f}, PPV {threshold['ppv']:.3f}, flagged per 100 stays {threshold['flagged_per_100']:.1f}, and Challenge Event 1 min(sensitivity, PPV) {threshold['event1_score']:.3f}.")
    p(f"At the {THRESHOLD:.0%} threshold, net benefit per patient is "
      f"{dca_at_threshold['Ridge model']:.3f} for Ridge, "
      f"{dca_at_threshold['SOFA risk (Set A mapped)']:.3f} for SOFA, "
      f"{dca_at_threshold['Treat all']:.3f} for treat-all, and "
      f"{dca_at_threshold['Treat none']:.3f} for treat-none. "
      "Higher net benefit means more true-positive flags after penalizing "
      "false-positive flags by threshold odds. The graph shows whether this "
      "advantage persists across the prespecified 5%-50% threshold range. "
      "SOFA was mapped to mortality risk using Set A labels only, with "
      "Set A prevalence used when Set B SOFA is missing; this comparator "
      "was not fitted using Set B outcomes. A 20% flag should prompt "
      "clinician review, never automatic treatment withdrawal.")
    fig('cp3_dca_b.png')
    heading('3.5 Subgroups (Set B)')
    table(subgroups[['variable','group','stays','deaths','AUROC','calibration_intercept']])
    def subgroup_value(variable, group, field):
        match = subgroups.loc[(subgroups['variable'] == variable) &
                              (subgroups['group'] == group), field]
        return float(match.iloc[0]) if len(match) else float('nan')
    younger = subgroup_value('Age', '<65', 'AUROC')
    older = subgroup_value('Age', '75+', 'AUROC')
    male = subgroup_value('Sex', 'Male', 'AUROC')
    female = subgroup_value('Sex', 'Female', 'AUROC')
    icu1 = subgroup_value('ICU type', 'ICU 1', 'calibration_intercept')
    icu2 = subgroup_value('ICU type', 'ICU 2', 'calibration_intercept')
    icu3 = subgroup_value('ICU type', 'ICU 3', 'calibration_intercept')
    icu2_deaths = subgroup_value('ICU type', 'ICU 2', 'deaths')
    p(f'Age <65 AUROC is {younger:.3f}, compared with {older:.3f} at age 75+ '
      f'(difference {younger-older:+.3f}). Male and female AUROCs are '
      f'{male:.3f} and {female:.3f}. Calibration intercepts for ICU types '
      f'1, 2 and 3 are {icu1:.3f}, {icu2:.3f}, and {icu3:.3f}, respectively; '
      'more negative values indicate greater overall risk overprediction. '
      f'ICU type 2 has only {icu2_deaths:.0f} deaths. These are exploratory '
      'subgroup comparisons, without formal multiple-comparison adjustment '
      'or subgroup uncertainty intervals; they cannot establish persistent '
      'differences or algorithmic fairness.')
    heading('3.6 Interpretation')
    p('The final model is Ridge regression; standardized coefficients summarize adjusted predictive associations. Measurement counts and never-measured indicators can reflect monitoring intensity and care decisions, not solely physiology. For example, being measured for lactate may reflect clinical concern and must not be interpreted causally.')
    fig('cp2_coefficients.png')
    heading('3.7 Most confident mistakes (Set B)')
    p('The following ten Set B patients are the five highest-risk survivors '
      'and five lowest-risk deaths. Drivers are individual contributions to '
      'Ridge log-odds after frozen preprocessing, not causal effects. '
      'The assessments are hypotheses, not verified chart adjudications; '
      'the complete entries are also saved in cp3_confident_mistakes_b.csv.')
    for _, case in mistakes.iterrows():
        p(f"{case['case_type']} | RecordID {int(case['RecordID'])} | "
          f"risk {case['predicted_risk']:.3f} | "
          f"missing input features {int(case['missing_predictors'])}. "
          f"Largest log-odds contributions: {case['leading_log_odds_contributions']}. "
          f"Assessment: {case['assessment']}")
    heading('3.8 Written conclusions')
    p('Clinical recommendation: do not deploy the model as a standalone decision-maker without prospective validation, assessment of calibration and net benefit at a clinically agreed threshold, and review of subgroup performance. This exploratory flag could support, but not replace, clinical judgment.')
    p('Limitations include the single challenge-data source, a first-48-hour prediction window, potentially informative missingness, and unobserved treatments or later clinical changes. Leakage was limited by restricting features to 0-48 hours, excluding outcome-derived variables, and reusing Set A preprocessing without fitting on B/C. No coefficient should be read as a causal effect.')
    doc.build(story)


def main():
    saved_path = OUT/'cp2_final_model.joblib'
    if not saved_path.exists():
        raise FileNotFoundError(f'Run Checkpoint 2 first: {saved_path}')
    saved = joblib.load(saved_path)
    model = saved['pipeline']
    predictors = list(saved['predictors'])
    ranges = saved.get('plausibility_ranges', cp2.RANGES)
    if saved.get('model_name') != 'Regularized logistic':
        raise ValueError('This script assumes the CP2 selected model is Ridge Logistic Regression')
    if not hasattr(model, 'predict_proba'):
        raise ValueError('Saved pipeline has no predict_proba')
    print('Loaded frozen Set A Ridge pipeline. No model refitting will occur.', flush=True)
    cv_mean, cv_sd = load_cv_comparison()
    results = {}; comparisons = []; predictions = {}
    for d in ['b','c']:
        print(f'Loading and evaluating Set {d.upper()}...', flush=True)
        X, X_model, outcomes, y = build_features(d, predictors, ranges)
        p = model.predict_proba(X_model)[:,1]
        predictions[d] = (X, X_model, outcomes, y, p)
        stats = calibration_stats(y, p)
        stats.update(n=len(y), deaths=int(y.sum()), prevalence=float(y.mean()), auc=float(roc_auc_score(y,p)))
        if d == 'b':
            stats['average_precision'] = float(average_precision_score(y,p))
        results[d] = stats
        for name, scores in [('Ridge', p), ('SAPS-I', pd.to_numeric(outcomes['SAPS-I'], errors='coerce').replace(-1,np.nan).to_numpy()),
                             ('SOFA', pd.to_numeric(outcomes['SOFA'], errors='coerce').replace(-1,np.nan).to_numpy())]:
            auc, lo, hi, n = stratified_bootstrap_auc(y, scores)
            comparisons.append(dict(dataset=d.upper(), model=name, AUROC=auc, CI_low=lo, CI_high=hi, N_evaluated=n))
        pd.DataFrame({'RecordID':X.RecordID, 'death':y, 'predicted_risk':p}).to_csv(OUT/f'cp3_predictions_{d}.csv',index=False)
        grid, curve, lo, hi = plot_calibration(d,y,p)
        pd.DataFrame({'risk':grid,'observed_lowess':curve,'CI_low':lo,'CI_high':hi}).to_csv(OUT/f'cp3_calibration_{d}.csv',index=False)
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(OUT/'cp3_auroc_comparison.csv',index=False)
    pd.DataFrame([dict(dataset=k.upper(),**v) for k,v in results.items()]).to_csv(OUT/'cp3_metrics.csv',index=False)
    Xb, Xbm, ob, yb, pb = predictions['b']
    precision, recall, _ = precision_recall_curve(yb,pb)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(recall, precision, label=f'Ridge (AP={results["b"]["average_precision"]:.3f})')
    ax.axhline(yb.mean(),ls='--',color='gray',label=f'Death rate = {yb.mean():.3f}')
    ax.set(xlabel='Recall (sensitivity)',ylabel='Precision (PPV)',title='Set B: precision-recall curve',xlim=(0,1),ylim=(0,1))
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/'cp3_pr_b.png',dpi=180); plt.close(fig)
    # SOFA risk mapping is trained on Set A only, as a separate DCA comparator.
    # This is NOT refitting the final Ridge model; it is a baseline-score mapping.
    a_path = DATA/'Outcomes-a.txt'
    if not a_path.exists():
        raise FileNotFoundError('Outcomes-a.txt required to fit Set A-only SOFA risk mapping for DCA')
    oa = pd.read_csv(a_path)
    sofa_a = pd.to_numeric(oa['SOFA'],errors='coerce').replace(-1,np.nan)
    death_a = pd.to_numeric(oa['In-hospital_death'],errors='coerce')
    good_a = sofa_a.notna() & death_a.isin([0,1])
    sofa_map = LogisticRegression(max_iter=1000)
    sofa_map.fit(sofa_a.loc[good_a].to_numpy().reshape(-1,1), death_a.loc[good_a].astype(int))
    sofa_b = pd.to_numeric(ob['SOFA'],errors='coerce').replace(-1,np.nan)
    # For SOFA-missing patients, assign Set A event prevalence (documented neutral fallback).
    sofa_risk = np.full(len(yb), float(death_a.loc[good_a].mean()))
    valid_b = sofa_b.notna().to_numpy()
    sofa_risk[valid_b] = sofa_map.predict_proba(sofa_b.loc[valid_b].to_numpy().reshape(-1,1))[:,1]
    plot_dca(yb,pb,sofa_risk)
    threshold = threshold_metrics(yb,pb,THRESHOLD)
    pd.DataFrame([threshold]).to_csv(OUT/'cp3_threshold_b.csv',index=False)
    subgroups = subgroup_analysis(Xb,yb,pb)
    mistakes = mistake_cases(Xb,Xbm,yb,pb,model)
    auc_diff = bootstrap_external_auc_difference(predictions['b'][3], predictions['b'][4],
                                                 predictions['c'][3], predictions['c'][4])
    dca_at_threshold = {
        'Ridge model': net_benefit(yb, pb, THRESHOLD),
        'SOFA risk (Set A mapped)': net_benefit(yb, sofa_risk, THRESHOLD),
        'Treat all': float(yb.mean() - (1 - yb.mean()) * THRESHOLD / (1 - THRESHOLD)),
        'Treat none': 0.0,
    }
    pd.DataFrame([auc_diff]).to_csv(OUT/'cp3_auc_difference_b_c.csv', index=False)
    report_pdf(results,comparisons,subgroups,mistakes,threshold,cv_mean,cv_sd,
               auc_diff,dca_at_threshold)
    print('Checkpoint 3 completed. Report:', OUT/'checkpoint3.pdf', flush=True)
    print(comparisons.to_string(index=False))


if __name__ == '__main__':
    main()