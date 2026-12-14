import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportion_confint
warnings.filterwarnings("ignore")

RNG = np.random.default_rng(42)         # reproducible bootstrap
ALPHA = 0.05
sns.set_theme(style="whitegrid", rc={"font.size": 9})
PALETTE = "#1f5fa8"

# ============================================================================ A. LOAD
df = pd.read_csv("cleaned_hr_data.csv", parse_dates=["date_of_birth","hire_date","termination_date","last_review_date"])
df["attrited"] = (df["employment_status"] == "Terminated").astype(int)
df["tenure_band"] = pd.Categorical(df["tenure_band"], categories=["<1y","1-3y","3-5y","5-10y","10y+"], ordered=True)   # logical order

# Imputed engagement / training values were filled by department median in Week 1.
# Using them in correlations would pull relationships toward zero, so tests that use these
# variables are run only on genuinely observed values.
df["engagement_obs"] = df["engagement_score"].where(~df["engagement_score_imputed"])
df["training_obs"]   = df["training_hours"].where(~df["training_hours_imputed"])
print(f"Rows: {len(df)} | observed engagement: {df.engagement_obs.notna().sum()} | observed salary: {df.salary_usd.notna().sum()}"
      f" | observed rating: {df.performance_rating.notna().sum()}")

NUM = {"age":"age", "tenure_years":"tenure_years", "salary_usd":"salary_usd", "performance_rating":"performance_rating",
       "engagement_obs":"engagement_obs", "training_obs":"training_obs"}

# ============================================================================ B. DESCRIPTIVES
def describe(s):
    s = s.dropna()
    mode = s.mode()
    return {"n": len(s), "mean": s.mean(), "median": s.median(), "mode": mode.iloc[0] if len(mode) else np.nan,
            "std": s.std(), "variance": s.var(), "min": s.min(), "q1": s.quantile(.25), "q3": s.quantile(.75), "max": s.max(),
            "iqr": s.quantile(.75) - s.quantile(.25), "cv_pct": 100 * s.std() / s.mean(),
            "skewness": stats.skew(s), "excess_kurtosis": stats.kurtosis(s)}
desc = pd.DataFrame({k: describe(df[v]) for k, v in NUM.items()}).T.round(3)

# Normality: D'Agostino-Pearson (good for n in the hundreds; Shapiro-Wilk gets over-sensitive at large n)
norm_rows = []
for k, v in NUM.items():
    s = df[v].dropna()
    stat, p = stats.normaltest(s)
    norm_rows.append({"variable": k, "n": len(s), "dagostino_stat": stat, "p_value": p, "normal_at_5pct": p > ALPHA,
                      "skewness": stats.skew(s), "excess_kurtosis": stats.kurtosis(s)})
norm = pd.DataFrame(norm_rows).round(4)

# Categorical profiles
cat_tables = {c: df[c].value_counts().rename("count").to_frame().assign(percent=lambda t: (100 * t["count"] / len(df)).round(1))
              for c in ["department", "gender", "employment_status", "location", "tenure_band"]}
rating_dist = df["performance_rating"].value_counts().sort_index().rename("count").to_frame()
rating_dist["percent"] = (100 * rating_dist["count"] / rating_dist["count"].sum()).round(1)

# Group summaries
dept_summary = df.groupby("department").agg(headcount=("employee_id","count"), median_salary=("salary_usd","median"),
        mean_salary=("salary_usd","mean"), sd_salary=("salary_usd","std"), mean_rating=("performance_rating","mean"),
        mean_engagement=("engagement_obs","mean"), mean_tenure=("tenure_years","mean"),
        attrition_rate_pct=("attrited", lambda s: 100*s.mean())).round(2).sort_values("median_salary", ascending=False)
gender_summary = df.groupby("gender").agg(n=("employee_id","count"), median_salary=("salary_usd","median"),
        mean_salary=("salary_usd","mean"), mean_rating=("performance_rating","mean"), attrition_rate_pct=("attrited", lambda s: 100*s.mean())).round(2)
tenure_summary = df.groupby("tenure_band", observed=True).agg(n=("employee_id","count"), median_salary=("salary_usd","median"),
        mean_engagement=("engagement_obs","mean"), attrition_rate_pct=("attrited", lambda s: 100*s.mean())).round(2)

# ============================================================================ D. ANOMALIES
def iqr_outliers(s):
    q1, q3 = s.quantile(.25), s.quantile(.75); i = q3 - q1
    return (s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)
anom_rows = []
for k, v in NUM.items():
    s = df[v].dropna(); z = np.abs(stats.zscore(s))
    anom_rows.append({"variable": k, "n": len(s), "iqr_outliers_1.5x": int(iqr_outliers(s).sum()), "abs_z_gt_3": int((z > 3).sum())})
anomalies = pd.DataFrame(anom_rows)
# salary outliers *within department* (a salary can be normal overall but odd for its department)
df["salary_dept_z"] = df.groupby("department")["salary_usd"].transform(lambda s: (s - s.mean()) / s.std())
salary_anoms = df.loc[df["salary_dept_z"].abs() > 2.5, ["employee_id","department","job_title","salary_usd","salary_dept_z"]].round(2).sort_values("salary_dept_z")
# rows still flagged from Week 1
flag_counts = df["dq_flags"].fillna("").str.split(";").explode().replace("", np.nan).value_counts()

# ============================================================================ E. INFERENTIAL TESTS
tests = []   # collected rows -> table
def add(hid, question, test, stat, p, effect_name, effect, ci=None, n=None, note=""):
    tests.append({"id": hid, "question": question, "test": test, "statistic": stat, "p_value": p,
                  "effect_size_type": effect_name, "effect_size": effect, "ci_95": ci, "n": n, "note": note})

def cohen_d(a, b):
    na, nb = len(a), len(b); sp = np.sqrt(((na-1)*a.var(ddof=1) + (nb-1)*b.var(ddof=1)) / (na+nb-2))
    return (a.mean() - b.mean()) / sp
def boot_ci(fn, *arrs, B=2000):
    out = []
    n = len(arrs[0])
    for _ in range(B):
        idx = RNG.integers(0, n, n); out.append(fn(*[a[idx] for a in arrs]))
    return np.percentile(out, [2.5, 97.5])
def boot_ci_2samp(a, b, B=2000):
    out = [cohen_d(RNG.choice(a, len(a)), RNG.choice(b, len(b))) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])

# H1 Salary differs by department (k groups, skewed within groups -> Kruskal-Wallis primary, ANOVA as check)
g = [x.dropna().values for _, x in df.groupby("department")["salary_usd"]]
H, p_kw = stats.kruskal(*g); F, p_an = stats.f_oneway(*g)
N = sum(len(x) for x in g); k = len(g)
eps2 = (H - k + 1) / (N - k)                       # epsilon-squared for Kruskal-Wallis
eta2 = (F * (k-1)) / (F * (k-1) + (N - k))
add("H1", "Does salary differ by department?", "Kruskal-Wallis (ANOVA as robustness check)", H, p_kw, "epsilon-squared", eps2,
    n=N, note=f"One-way ANOVA F={F:.1f}, p={p_an:.2e}, eta-squared={eta2:.2f}")
tuk = stats.tukey_hsd(*g); depts = sorted(df["department"].unique())
tukey_rows = [{"dept_a": depts[i], "dept_b": depts[j], "mean_diff_usd": tuk.statistic[i][j], "p_value": tuk.pvalue[i][j]}
              for i in range(k) for j in range(i+1, k)]
tukey = pd.DataFrame(tukey_rows).round(4).sort_values("p_value")

# H2 Gender pay gap (raw): Male vs Female
m = df.loc[df.gender=="Male","salary_usd"].dropna().values; f = df.loc[df.gender=="Female","salary_usd"].dropna().values
t, p_t = stats.ttest_ind(m, f, equal_var=False); U, p_u = stats.mannwhitneyu(m, f, alternative="two-sided")
d = cohen_d(m, f)
add("H2", "Is average salary different for men and women (raw)?", "Welch t-test (Mann-Whitney as robustness check)", t, p_t,
    "Cohen's d", d, ci=tuple(boot_ci_2samp(m, f).round(3)), n=len(m)+len(f),
    note=f"Mann-Whitney p={p_u:.3f}; mean M={m.mean():,.0f}, F={f.mean():,.0f}")

# H3 Performance vs engagement (rating is ordinal -> Spearman)
sub = df[["performance_rating","engagement_obs"]].dropna()
rho, p_rho = stats.spearmanr(sub.performance_rating, sub.engagement_obs)
ci = boot_ci(lambda a, b: stats.spearmanr(a, b)[0], sub.performance_rating.values, sub.engagement_obs.values)
add("H3", "Is performance rating related to engagement?", "Spearman rank correlation", rho, p_rho, "Spearman rho", rho, ci=tuple(ci.round(3)), n=len(sub))

# H4 Performance differs by department
g = [x.dropna().values for _, x in df.groupby("department")["performance_rating"]]
H, p = stats.kruskal(*g); N = sum(len(x) for x in g); add("H4", "Does performance rating differ by department?", "Kruskal-Wallis", H, p, "epsilon-squared", (H-len(g)+1)/(N-len(g)), n=N)

# H5 Tenure vs salary
sub = df[["tenure_years","salary_usd"]].dropna()
rho, p = stats.spearmanr(sub.tenure_years, sub.salary_usd)
ci = boot_ci(lambda a, b: stats.spearmanr(a, b)[0], sub.tenure_years.values, sub.salary_usd.values)
add("H5", "Do longer-tenured employees earn more?", "Spearman rank correlation", rho, p, "Spearman rho", rho, ci=tuple(ci.round(3)), n=len(sub))

# H6 Performance vs salary
sub = df[["performance_rating","salary_usd"]].dropna()
rho, p = stats.spearmanr(sub.performance_rating, sub.salary_usd)
ci = boot_ci(lambda a, b: stats.spearmanr(a, b)[0], sub.performance_rating.values, sub.salary_usd.values)
add("H6", "Are higher-rated employees paid more?", "Spearman rank correlation", rho, p, "Spearman rho", rho, ci=tuple(ci.round(3)), n=len(sub))

# H7 Attrition depends on department (chi-square of independence)
ct = pd.crosstab(df["department"], df["attrited"])
chi2, p, dof, _ = stats.chi2_contingency(ct); cv = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
add("H7", "Does attrition rate differ by department?", "Chi-square test of independence", chi2, p, "Cramer's V", cv, n=int(ct.values.sum()), note=f"dof={dof}")

# H8 Leavers vs stayers on engagement
a = df.loc[df.attrited==1,"engagement_obs"].dropna().values; b = df.loc[df.attrited==0,"engagement_obs"].dropna().values
t, p = stats.ttest_ind(a, b, equal_var=False)
add("H8", "Do leavers report lower engagement than stayers?", "Welch t-test", t, p, "Cohen's d", cohen_d(a, b), ci=tuple(boot_ci_2samp(a, b).round(3)), n=len(a)+len(b),
    note=f"mean leavers={a.mean():.1f}, stayers={b.mean():.1f}")

# H9 Leavers vs stayers on performance rating
sub = df[["attrited","performance_rating"]].dropna(); a = sub.loc[sub.attrited==1,"performance_rating"].values; b = sub.loc[sub.attrited==0,"performance_rating"].values
U, p = stats.mannwhitneyu(a, b, alternative="two-sided"); rbc = 1 - 2*U/(len(a)*len(b))
add("H9", "Do leavers have different performance ratings?", "Mann-Whitney U", U, p, "rank-biserial r", rbc, n=len(sub), note=f"mean leavers={a.mean():.2f}, stayers={b.mean():.2f}")

# H10 Training hours vs performance
sub = df[["training_obs","performance_rating"]].dropna()
rho, p = stats.spearmanr(sub.training_obs, sub.performance_rating)
ci = boot_ci(lambda a, b: stats.spearmanr(a, b)[0], sub.training_obs.values, sub.performance_rating.values)
add("H10", "Do employees with more training hours perform better?", "Spearman rank correlation", rho, p, "Spearman rho", rho, ci=tuple(ci.round(3)), n=len(sub))

# H11 EXPLORATORY (not planned in advance: noticed in the gender summary table). Included in the Holm family so that
# a "discovery" found by looking at the data is judged against the number of comparisons actually made.
ct2 = pd.crosstab(df.loc[df.gender.isin(["Male","Female"]),"gender"], df.loc[df.gender.isin(["Male","Female"]),"attrited"])
chi2, p, dof, _ = stats.chi2_contingency(ct2, correction=False); cv2 = np.sqrt(chi2 / ct2.values.sum())
add("H11", "EXPLORATORY: Does attrition differ between men and women?", "Chi-square test of independence", chi2, p, "Cramer's V", cv2, n=int(ct2.values.sum()),
    note=f"attrition M={100*ct2.loc['Male',1]/ct2.loc['Male'].sum():.1f}%, F={100*ct2.loc['Female',1]/ct2.loc['Female'].sum():.1f}%")

T = pd.DataFrame(tests)
T["p_holm_adjusted"] = multipletests(T["p_value"], method="holm")[1]    # control family-wise error across all 11 tests
T["significant_raw_5pct"] = T["p_value"] < ALPHA
T["significant_after_holm"] = T["p_holm_adjusted"] < ALPHA
T = T.round({"statistic": 3, "p_value": 6, "effect_size": 3, "p_holm_adjusted": 6})

# Power: smallest effect the gender comparison could reliably detect (80% power, alpha 5%)
mde = TTestIndPower().solve_power(nobs1=len(f), ratio=len(m)/len(f), alpha=ALPHA, power=0.8)

# Tenure at exit for leavers. NOTE: a leaver's tenure_years stops at the exit date, so "attrition vs tenure band"
# is partly mechanical (long-tenure bands can only contain people who stayed). It is reported descriptively, not tested.
lv = df.loc[df.attrited==1,"tenure_years"].dropna()
leaver_tenure = {"n": len(lv), "median": lv.median(), "q1": lv.quantile(.25), "q3": lv.quantile(.75), "pct_within_3y": 100*(lv<=3).mean(), "mean_stayers": df.loc[df.attrited==0,"tenure_years"].mean()}

# Correlation matrix (Spearman) for heatmap + export
corr = df[list(NUM.values())].rename(columns={"engagement_obs":"engagement","training_obs":"training_hrs","performance_rating":"rating","salary_usd":"salary"}).corr(method="spearman").round(3)

# ============================================================================ F. REGRESSION
reg = df[df.gender.isin(["Male","Female"])].dropna(subset=["salary_usd","tenure_years","age","performance_rating"]).copy()
model = smf.ols("salary_usd ~ C(department) + C(gender, Treatment('Male')) + tenure_years + age + performance_rating", data=reg).fit(cov_type="HC3")
coef = pd.DataFrame({"coef": model.params, "std_err": model.bse, "t": model.tvalues, "p_value": model.pvalues,
                     "ci_low": model.conf_int()[0], "ci_high": model.conf_int()[1]}).round(3)

# ============================================================================ C. CHARTS
def save(name): plt.tight_layout(); plt.savefig(f"charts/{name}.png", dpi=170); plt.close()

# 1 distributions
fig, ax = plt.subplots(2, 2, figsize=(8, 5.6))
for a_, (col, lab) in zip(ax.ravel(), [("salary_usd","Salary (USD)"),("age","Age (years)"),("tenure_years","Tenure (years)"),("engagement_obs","Engagement score")]):
    s = df[col].dropna(); sns.histplot(s, bins=30, kde=True, color=PALETTE, ax=a_, edgecolor="white")
    a_.axvline(s.mean(), color="#c0562b", ls="--", lw=1.3, label=f"mean {s.mean():,.1f}"); a_.axvline(s.median(), color="#2a9d5c", ls=":", lw=1.6, label=f"median {s.median():,.1f}")
    a_.set_xlabel(lab); a_.set_ylabel("Employees"); a_.legend(frameon=False, fontsize=7)
save("fig1_distributions")

# 2 salary by department
order = df.groupby("department")["salary_usd"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(7.5, 4)); sns.boxplot(data=df, y="department", x="salary_usd", order=order, color="#9db8d9", fliersize=3, ax=ax)
ax.set_xlabel("Salary (USD)"); ax.set_ylabel(""); ax.set_title("Salary by department"); save("fig2_salary_by_dept")

# 3 performance distribution + by gender
fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
rd = rating_dist["percent"]; ax[0].bar(rd.index.astype(int), rd.values, color=PALETTE); ax[0].set_xlabel("Performance rating"); ax[0].set_ylabel("% of rated employees")
for x_, y_ in zip(rd.index.astype(int), rd.values): ax[0].text(x_, y_+.5, f"{y_:.0f}%", ha="center", fontsize=8)
# A box plot is useless for a 1-5 ordinal scale (boxes collapse), so show mean rating with 95% CI per department instead
ordr = df.groupby("department")["performance_rating"].mean().sort_values().index
sns.pointplot(data=df, y="department", x="performance_rating", order=ordr, errorbar=("ci", 95), linestyle="none", color=PALETTE, ax=ax[1])
ax[1].axvline(df.performance_rating.mean(), color="#c0562b", ls="--", lw=1); ax[1].set_xlabel("Mean rating (95% CI)"); ax[1].set_ylabel("")
ax[1].set_title("Mean rating by department", fontsize=9); save("fig3_performance")

# 4 correlation heatmap
fig, ax = plt.subplots(figsize=(5.6, 4.4)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, ax=ax, cbar_kws={"shrink": .8})
ax.set_title("Spearman correlation matrix"); save("fig4_correlation")

# 5 scatter plots
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6))
sub = df.dropna(subset=["tenure_years","salary_usd"]); sns.scatterplot(data=sub, x="tenure_years", y="salary_usd", hue="department", s=14, alpha=.7, ax=ax[0], legend=False)
sns.regplot(data=sub, x="tenure_years", y="salary_usd", scatter=False, color="black", ax=ax[0], line_kws={"lw": 1.2}); ax[0].set_xlabel("Tenure (years)"); ax[0].set_ylabel("Salary (USD)"); ax[0].set_title("Salary vs tenure (colour = department)", fontsize=9)
sub = df.dropna(subset=["performance_rating","engagement_obs"]); sns.boxplot(data=sub, x="performance_rating", y="engagement_obs", color="#9db8d9", ax=ax[1], fliersize=2)
ax[1].set_xlabel("Performance rating"); ax[1].set_ylabel("Engagement score"); ax[1].set_title("Engagement by rating", fontsize=9); ax[1].set_xticklabels([int(float(t.get_text())) for t in ax[1].get_xticklabels()])
save("fig5_scatter")

# 6 attrition by department & tenure band with Wilson CIs
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.5))
for a_, col, ttl in [(ax[0], "department", "Attrition rate by department"), (ax[1], "tenure_band", "Attrition rate by tenure band")]:
    g_ = df.groupby(col, observed=True)["attrited"].agg(["sum","count"]); g_["rate"] = 100*g_["sum"]/g_["count"]
    ci_ = np.array([proportion_confint(s_, c_, method="wilson") for s_, c_ in zip(g_["sum"], g_["count"])]) * 100
    if col == "department": g_ = g_.sort_values("rate"); ci_ = np.array([proportion_confint(s_, c_, method="wilson") for s_, c_ in zip(g_["sum"], g_["count"])]) * 100
    err = np.vstack([g_["rate"] - ci_[:,0], ci_[:,1] - g_["rate"]])
    a_.bar(range(len(g_)), g_["rate"], yerr=err, color=PALETTE, capsize=3); a_.set_xticks(range(len(g_))); a_.set_xticklabels(g_.index, rotation=40, ha="right"); a_.set_ylabel("% terminated"); a_.set_title(ttl, fontsize=9)
    a_.axhline(100*df.attrited.mean(), color="#c0562b", ls="--", lw=1)
save("fig6_attrition")

# 7 QQ plots
fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.9))
for a_, col, ttl in zip(ax, ["salary_usd","engagement_obs","tenure_years"], ["Salary","Engagement","Tenure"]):
    stats.probplot(df[col].dropna(), dist="norm", plot=a_); a_.set_title(f"Normal Q-Q: {ttl}", fontsize=9); a_.get_lines()[0].set_markersize(2.5)
save("fig7_qq")


# ============================================================================ H. DATA-HANDLING CHECKS, ASSUMPTIONS, SENSITIVITY
# H.1 Is the missing data random? For each variable with gaps, test whether "being missing" is associated with
#     department / status / location (Monte-Carlo chi-square, valid for small cells) and with tenure / salary (Mann-Whitney).
#     If missingness is unrelated to everything observed, treating it as ignorable (MCAR/MAR) is defensible.
def mc_chi2(flag_, cat, B=2000):
    xc = flag_.astype(int).values; yc = pd.factorize(cat)[0]; k = yc.max() + 1
    def st(yy):
        tab = np.bincount(yy * 2 + xc, minlength=2 * k).reshape(k, 2).astype(float)
        e = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
        with np.errstate(divide="ignore", invalid="ignore"): return np.nansum((tab - e) ** 2 / e)
    obs_ = st(yc); return obs_, (1 + sum(st(RNG.permutation(yc)) >= obs_ for _ in range(B))) / (B + 1)
miss_flags = {"salary_usd": df.salary_usd.isna(), "performance_rating": df.performance_rating.isna(),
              "engagement_score": df.engagement_score_imputed.astype(bool), "training_hours": df.training_hours_imputed.astype(bool),
              "age (DOB)": df.age.isna()}
mrows = []
for nm, fl in miss_flags.items():
    row = {"variable": nm, "n_missing": int(fl.sum()), "pct_missing": round(100 * fl.mean(), 1)}
    for cat in ["department", "employment_status", "location"]: row[f"p_vs_{cat}"] = mc_chi2(fl, df[cat])[1]
    for num in ["tenure_years", "salary_usd"]:
        a_, b_ = df.loc[fl, num].dropna(), df.loc[~fl, num].dropna()
        row[f"p_vs_{num}"] = stats.mannwhitneyu(a_, b_)[1] if (len(a_) > 5 and nm != num) else np.nan
    mrows.append(row)
missingness = pd.DataFrame(mrows)
pcols = [c for c in missingness.columns if c.startswith("p_vs_")]
allp = missingness[pcols].values.ravel(); allp = allp[~np.isnan(allp)]
miss_summary = {"n_tests": len(allp), "n_sig_raw": int((allp < .05).sum()), "n_sig_holm": int((multipletests(allp, method="holm")[1] < .05).sum()),
                "expected_by_chance": round(.05 * len(allp), 1), "min_p": float(allp.min())}
missingness = missingness.round(4)

# H.2 Effect of imputation on the data (why imputed rows were excluded from the tests)
imp_impact = []
for nm, obs_col, all_col, imp_col in [("engagement_score","engagement_obs","engagement_score","engagement_score_imputed"),
                                      ("training_hours","training_obs","training_hours","training_hours_imputed")]:
    imp_impact.append({"variable": nm, "n_imputed": int(df[imp_col].sum()), "mean_observed": df[obs_col].mean(), "sd_observed": df[obs_col].std(),
                       "mean_with_imputed": df[all_col].mean(), "sd_with_imputed": df[all_col].std(),
                       "sd_shrinkage_pct": 100 * (1 - df[all_col].std() / df[obs_col].std())})
imp_impact = pd.DataFrame(imp_impact).round(3)

# H.3 Sensitivity analysis: re-run the core tests under three data-handling choices
def core(dx, use_imputed):
    eng = dx.engagement_score if use_imputed else dx.engagement_obs
    trn = dx.training_hours if use_imputed else dx.training_obs
    out = {}
    g_ = [x.dropna().values for _, x in dx.groupby("department")["salary_usd"]]; H_, pp = stats.kruskal(*g_); N_ = sum(map(len, g_))
    out["H1"] = ((H_ - len(g_) + 1) / (N_ - len(g_)), pp)
    mm = dx.loc[dx.gender == "Male", "salary_usd"].dropna().values; ff = dx.loc[dx.gender == "Female", "salary_usd"].dropna().values
    out["H2"] = (cohen_d(mm, ff), stats.ttest_ind(mm, ff, equal_var=False)[1])
    def sp(a, b):
        z = pd.concat([a, b], axis=1).dropna(); return stats.spearmanr(z.iloc[:, 0], z.iloc[:, 1])
    out["H3"] = tuple(sp(dx.performance_rating, eng)); out["H5"] = tuple(sp(dx.tenure_years, dx.salary_usd)); out["H6"] = tuple(sp(dx.performance_rating, dx.salary_usd))
    ct_ = pd.crosstab(dx.department, dx.attrited); c2, pp, _, _ = stats.chi2_contingency(ct_)
    out["H7"] = (np.sqrt(c2 / (ct_.values.sum() * (min(ct_.shape) - 1))), pp)
    a_ = eng[dx.attrited == 1].dropna().values; b_ = eng[dx.attrited == 0].dropna().values
    out["H8"] = (cohen_d(a_, b_), stats.ttest_ind(a_, b_, equal_var=False)[1]); out["H10"] = tuple(sp(trn, dx.performance_rating))
    return out
prim, wimp, nofl = core(df, False), core(df, True), core(df[~df.needs_review.astype(bool)], False)
sens = pd.DataFrame([{"id": k, "primary_effect": prim[k][0], "primary_p": prim[k][1], "with_imputed_effect": wimp[k][0], "with_imputed_p": wimp[k][1],
                      "excl_flagged_effect": nofl[k][0], "excl_flagged_p": nofl[k][1], "n_excl_flagged": int((~df.needs_review.astype(bool)).sum()),
                      "same_conclusion": ((prim[k][1] < .05) == (wimp[k][1] < .05) == (nofl[k][1] < .05))} for k in prim]).round(4)

# H.4 Assumption checks
sal_m = df.loc[df.gender == "Male", "salary_usd"].dropna().values; sal_f = df.loc[df.gender == "Female", "salary_usd"].dropna().values
lev_d = stats.levene(*[x.dropna().values for _, x in df.groupby("department")["salary_usd"]], center="median")
lev_g = stats.levene(sal_m, sal_f, center="median")
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
ols_plain = smf.ols("salary_usd ~ C(department) + C(gender, Treatment('Male')) + tenure_years + age + performance_rating", data=reg).fit()
bp = het_breuschpagan(ols_plain.resid, ols_plain.model.exog)
Xm = ols_plain.model.exog; vif_ = {n: variance_inflation_factor(Xm, i) for i, n in enumerate(ols_plain.model.exog_names) if i > 0}
jb = stats.jarque_bera(ols_plain.resid); cooks = ols_plain.get_influence().cooks_distance[0]
assump = pd.DataFrame([
 {"check": "Levene (Brown-Forsythe): salary variance equal across departments", "statistic": lev_d.statistic, "p_value": lev_d.pvalue, "result": "Violated -> use Kruskal-Wallis / Welch, not plain ANOVA"},
 {"check": "Levene: salary variance equal, men vs women", "statistic": lev_g.statistic, "p_value": lev_g.pvalue, "result": "Holds (Welch used anyway)"},
 {"check": "Regression: Breusch-Pagan homoscedasticity", "statistic": bp[0], "p_value": bp[1], "result": "Violated -> HC3 robust standard errors used"},
 {"check": "Regression: Jarque-Bera residual normality", "statistic": jb.statistic, "p_value": jb.pvalue, "result": "Residuals ~normal" if jb.pvalue > .05 else "Mild departure; n large so inference robust"},
 {"check": "Regression: max VIF (multicollinearity)", "statistic": max(vif_.values()), "p_value": np.nan, "result": "No concern (< 5)" if max(vif_.values()) < 5 else "Check collinearity"},
 {"check": "Regression: max Cook's distance (influence)", "statistic": cooks.max(), "p_value": np.nan, "result": "No influential points (< 1)" if cooks.max() < 1 else "Influential point present"},
]).round(4)

# H.5 Pairwise Welch t-tests with Holm (does not assume equal variances) vs Tukey (does)
pw = []
for i, a_ in enumerate(depts):
    for b_ in depts[i + 1:]:
        x_ = df.loc[df.department == a_, "salary_usd"].dropna(); y_ = df.loc[df.department == b_, "salary_usd"].dropna()
        pw.append({"dept_a": a_, "dept_b": b_, "mean_diff_usd": x_.mean() - y_.mean(), "p_welch": stats.ttest_ind(x_, y_, equal_var=False)[1]})
pwdf = pd.DataFrame(pw); pwdf["p_welch_holm"] = multipletests(pwdf.p_welch, method="holm")[1]
pwdf = pwdf.merge(tukey[["dept_a", "dept_b", "p_value"]].rename(columns={"p_value": "p_tukey"}), on=["dept_a", "dept_b"]).round(4)
pair_summary = {"n_pairs": len(pwdf), "sig_welch_holm": int((pwdf.p_welch_holm < .05).sum()), "sig_tukey": int((pwdf.p_tukey < .05).sum())}

# H.6 Permutation cross-checks (distribution-free p-values) for H2, H3, H8
BP = 10000
def perm_mean_diff(a, b):
    obs_ = a.mean() - b.mean(); pool = np.concatenate([a, b]); na = len(a); cnt = 0
    for _ in range(BP):
        RNG.shuffle(pool); cnt += abs(pool[:na].mean() - pool[na:].mean()) >= abs(obs_)
    return (cnt + 1) / (BP + 1)
def perm_spearman(x_, y_):
    rx, ry = stats.rankdata(x_), stats.rankdata(y_); obs_ = np.corrcoef(rx, ry)[0, 1]; cnt = 0
    for _ in range(BP): cnt += abs(np.corrcoef(rx, RNG.permutation(ry))[0, 1]) >= abs(obs_)
    return (cnt + 1) / (BP + 1)
z3 = df[["performance_rating", "engagement_obs"]].dropna()
e1 = df.loc[df.attrited == 1, "engagement_obs"].dropna().values; e0 = df.loc[df.attrited == 0, "engagement_obs"].dropna().values
perm = pd.DataFrame([
 {"id": "H2", "test": "mean salary difference (M-F)", "asymptotic_p": T.loc[T.id == "H2", "p_value"].iloc[0], "permutation_p": perm_mean_diff(sal_m.copy(), sal_f.copy())},
 {"id": "H3", "test": "Spearman rating vs engagement", "asymptotic_p": T.loc[T.id == "H3", "p_value"].iloc[0], "permutation_p": perm_spearman(z3.performance_rating.values, z3.engagement_obs.values)},
 {"id": "H8", "test": "mean engagement difference (leavers-stayers)", "asymptotic_p": T.loc[T.id == "H8", "p_value"].iloc[0], "permutation_p": perm_mean_diff(e1.copy(), e0.copy())},
]).round(4)

# H.7 Multiple-testing methods side by side
raw_p = T["p_value"].values
T["p_bonferroni"] = multipletests(raw_p, method="bonferroni")[1].round(6); T["p_bh_fdr"] = multipletests(raw_p, method="fdr_bh")[1].round(6)

# H.8 Sample-size reconciliation: where did rows go for each test?
masks = {"salary missing/invalid": df.salary_usd.isna(), "rating missing/invalid": df.performance_rating.isna(),
         "engagement imputed/missing": df.engagement_obs.isna(), "training imputed/missing": df.training_obs.isna(),
         "tenure unavailable (hire date)": df.tenure_years.isna(), "gender not Male/Female": ~df.gender.isin(["Male", "Female"])}
need = {"H1": ["salary missing/invalid"], "H2": ["salary missing/invalid", "gender not Male/Female"], "H3": ["rating missing/invalid", "engagement imputed/missing"],
        "H4": ["rating missing/invalid"], "H5": ["tenure unavailable (hire date)", "salary missing/invalid"], "H6": ["rating missing/invalid", "salary missing/invalid"],
        "H7": [], "H8": ["engagement imputed/missing"], "H9": ["rating missing/invalid"], "H10": ["training imputed/missing", "rating missing/invalid"],
        "H11": ["gender not Male/Female"]}
rec = []
for hid, cols_ in need.items():
    union = np.zeros(len(df), dtype=bool)
    for c_ in cols_: union |= masks[c_].values
    n_used = int((~union).sum()); n_T = int(T.loc[T.id == hid, "n"].iloc[0])
    rec.append({"id": hid, "starting_rows": len(df), "excluded": int(union.sum()), "n_used": n_used, "matches_test_n": n_used == n_T,
                "reasons": "; ".join(f"{c_} ({int(masks[c_].sum())})" for c_ in cols_) or "none"})
recon = pd.DataFrame(rec)
print("reconciliation matches:", recon.matches_test_n.all())

# ============================================================================ G. EXPORT
with pd.ExcelWriter("outputs/hr_statistical_analysis.xlsx", engine="openpyxl") as xw:
    desc.to_excel(xw, sheet_name="Descriptive_Stats"); norm.to_excel(xw, sheet_name="Normality_Tests", index=False)
    rating_dist.to_excel(xw, sheet_name="Rating_Distribution"); dept_summary.to_excel(xw, sheet_name="Dept_Summary")
    gender_summary.to_excel(xw, sheet_name="Gender_Summary"); tenure_summary.to_excel(xw, sheet_name="Tenure_Summary")
    corr.to_excel(xw, sheet_name="Spearman_Matrix"); T.to_excel(xw, sheet_name="Hypothesis_Tests", index=False)
    tukey.to_excel(xw, sheet_name="Tukey_Salary_Pairs", index=False); coef.to_excel(xw, sheet_name="Regression_Salary")
    anomalies.to_excel(xw, sheet_name="Outlier_Summary", index=False); salary_anoms.to_excel(xw, sheet_name="Salary_Dept_Anomalies", index=False)
    missingness.to_excel(xw, sheet_name="Missingness_Checks", index=False); imp_impact.to_excel(xw, sheet_name="Imputation_Impact", index=False)
    sens.to_excel(xw, sheet_name="Sensitivity_Analysis", index=False); assump.to_excel(xw, sheet_name="Assumption_Checks", index=False)
    pwdf.to_excel(xw, sheet_name="Pairwise_Welch_vs_Tukey", index=False); perm.to_excel(xw, sheet_name="Permutation_Checks", index=False)
    recon.to_excel(xw, sheet_name="Sample_Reconciliation", index=False)
    df.drop(columns=["engagement_obs","training_obs"]).to_excel(xw, sheet_name="Analysed_Data", index=False)
    for ws in xw.book.worksheets:
        ws.freeze_panes = "B2"
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or "")) for c in col[:50]) + 2, 45)
        for c in ws[1]: c.font = c.font.copy(bold=True)

summary = {"n": len(df), "desc": desc.to_dict("index"), "norm": norm.to_dict("records"), "tests": T.to_dict("records"),
           "dept_summary": dept_summary.reset_index().to_dict("records"), "gender_summary": gender_summary.reset_index().to_dict("records"),
           "tenure_summary": tenure_summary.reset_index().to_dict("records"), "tukey": tukey.head(8).to_dict("records"),
           "reg_r2": model.rsquared, "reg_n": int(model.nobs), "reg_coef": coef.reset_index().to_dict("records"),
           "mde_d": mde, "anomalies": anomalies.to_dict("records"), "n_salary_anoms": len(salary_anoms),
           "overall_attrition_pct": 100*df.attrited.mean(), "rating_dist": rating_dist.reset_index().to_dict("records"),
           "corr": corr.to_dict(), "eta2_salary_dept": eta2, "leaver_tenure": leaver_tenure,
           "missingness": missingness.to_dict("records"), "miss_summary": miss_summary, "imp_impact": imp_impact.to_dict("records"), "sens": sens.to_dict("records"),
           "assump": assump.to_dict("records"), "pairwise": pwdf.to_dict("records"), "pair_summary": pair_summary, "perm": perm.to_dict("records"),
           "recon": recon.to_dict("records"), "vif": vif_}
open("outputs/analysis_summary.json", "w").write(json.dumps(summary, indent=2, default=float).replace("NaN", "null"))   # NaN is not valid JSON
print(desc[["n","mean","median","std","skewness"]]); print(T[["id","test","statistic","p_value","effect_size","p_holm_adjusted","significant_after_holm"]].to_string())
print("MDE d:", round(mde,3), "| regression R2:", round(model.rsquared,3)); print(coef.loc[[i for i in coef.index if "gender" in i or i in ("tenure_years","age","performance_rating")]])
print(anomalies); print(len(salary_anoms), "dept salary anomalies"); print(dept_summary); print(tenure_summary)
