def bootstrap_cindex(times, events, risks, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n   = len(times)
    cis = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        try:
            ci = concordance_index(
                times[idx], -risks[idx], events[idx]
            )
            cis.append(ci)
        except:
            continue
    return np.percentile(cis, [2.5, 97.5])

cohorts_list = ['BRCA', 'LUAD', 'KIRC', 'UCEC', 'LGG', 'Pan-Cancer']
ci_rows = []

for model_name in ['Early Fusion', 'Late Fusion', 'Attention Fusion']:
    df_m = df_pred[df_pred['model'] == model_name]
    for cohort in cohorts_list:
        sub = df_m if cohort == 'Pan-Cancer' else df_m[df_m['cohort'] == cohort]
        if len(sub) < 10:
            continue
        point = concordance_index(
            sub['survival_time'].values,
            -sub['predicted_risk'].values,
            sub['event'].values
        )
        lo, hi = bootstrap_cindex(
            sub['survival_time'].values,
            sub['event'].values,
            sub['predicted_risk'].values
        )
        ci_rows.append({
            'Model':     model_name,
            'Cohort':    cohort,
            'C-index':   round(point, 4),
            'CI_95':     f"({lo:.4f}–{hi:.4f})",
            'Formatted': f"{point:.4f} ({lo:.4f}–{hi:.4f})"
        })
        print(f"{model_name} | {cohort}: {point:.4f} (95% CI: {lo:.4f}–{hi:.4f})")

df_ci = pd.DataFrame(ci_rows)
df_ci.to_csv(f'{RES_DIR}/ci_results.csv', index=False)
print("\nCI results saved.")
print(df_ci.pivot(index='Model', columns='Cohort', values='Formatted').to_string())

# Kaplan–Meier Survival Analysis
df_attn = df_pred[df_pred['model'] == 'Attention Fusion']
cohorts_plot = ['BRCA', 'LUAD', 'KIRC', 'UCEC', 'LGG']

fig, axes = plt.subplots(1, 5, figsize=(22, 5))

for ax, cohort in zip(axes, cohorts_plot):
    sub = df_attn[df_attn['cohort'] == cohort].copy()
    med = sub['predicted_risk'].median()
    high = sub[sub['predicted_risk'] >= med]
    low  = sub[sub['predicted_risk'] <  med]

    result = logrank_test(
        high['survival_time'], low['survival_time'],
        event_observed_A=high['event'],
        event_observed_B=low['event']
    )
    p = result.p_value

    KaplanMeierFitter().fit(
        high['survival_time'], high['event'], label='High Risk'
    ).plot_survival_function(ax=ax, color='#C0392B', ci_show=False)

    KaplanMeierFitter().fit(
        low['survival_time'], low['event'], label='Low Risk'
    ).plot_survival_function(ax=ax, color='#2980B9', ci_show=False)

    p_str = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
    ax.set_title(f'{cohort}\n{p_str}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Survival Time (days)', fontsize=9)
    ax.set_ylabel('Survival Probability', fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle(
    'Kaplan–Meier Survival Curves — Attention Fusion Model\n(High vs Low Risk by Median Split)',
    fontsize=13, fontweight='bold', y=1.02
)
plt.tight_layout()

km_path = f'{RES_DIR}/kaplan_meier_curves.png'
plt.savefig(km_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"KM figure saved: {km_path}")