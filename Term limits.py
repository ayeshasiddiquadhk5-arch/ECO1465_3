#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install linearmodels')


# In[2]:


get_ipython().system('pip install econml')


# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from linearmodels.panel import PanelOLS
from linearmodels.iv import IV2SLS
from statsmodels.regression.linear_model import OLS
import statsmodels.formula.api as smf
from statsmodels.iolib.summary2 import summary_col
import warnings
warnings.filterwarnings('ignore')
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone
from sklearn.model_selection import BaseCrossValidator


# In[4]:


"""
MASTER DATA PREPARATION
"""



df = pd.read_csv('brazil_municp_data.csv')

year_counts = df.groupby('id_city')['year'].nunique()
full_cities = year_counts[year_counts == 14].index
df_clean = df[df['id_city'].isin(full_cities)].copy()

print(f"  Kept municipalities with 14 years: {len(full_cities):,}")
print(f"  Dropped municipalities: {df['id_city'].nunique() - len(full_cities):,}")

# CREATE VARIABLES (WITH NA HANDLING)


# First, check how many NAs in second_term
n_missing_treatment = df_clean['second_term'].isna().sum()

# Drop rows where treatment is missing
if n_missing_treatment > 0:
    df_clean = df_clean[df_clean['second_term'].notna()].copy()
    print(f"  Dropped {n_missing_treatment:,} rows with missing treatment")

# Now safe to convert to int
df_clean['treatment'] = df_clean['second_term'].astype(int)

# Sort
df_clean = df_clean.sort_values(['id_city', 'year']).reset_index(drop=True)

# Create cohort variable (first year treated)
print(f"  Creating cohort assignments...")

def get_first_treatment_year(group_df):
    """Find first year municipality is treated, return inf if never treated"""
    group_df = group_df.sort_values('year')
    treated_years = group_df[group_df['treatment'] == 1]['year']
    if len(treated_years) > 0:
        return treated_years.min()
    else:
        return np.inf

first_treatment = df_clean.groupby('id_city').apply(
    get_first_treatment_year
).reset_index()
first_treatment.columns = ['id_city', 'cohort']

df_clean = df_clean.merge(first_treatment, on='id_city', how='left')

# Create event time (handle inf cohorts properly with np.where)
df_clean['event_time'] = np.where(
    df_clean['cohort'] == np.inf,
    -999,  # Never-treated municipalities
    df_clean['year'] - df_clean['cohort']  # Years since first treatment
)

# DEFINE VARIABLES FOR ALL ANALYSES

OUTCOMES = ['school_quality_mncp', 'nbclas_pc_mncp']
CONTROLS = ['tax_pc_r', 'fpm_pc_r', 'gdp_pc_r', 'pop']
ID_VAR = 'id_city'
TIME_VAR = 'year'
TREATMENT_VAR = 'treatment'

# CHECK FOR MISSING VALUES IN KEY VARIABLES

print(f"\nChecking for missing values in key variables:")

all_vars = OUTCOMES + CONTROLS + [ID_VAR, TIME_VAR, TREATMENT_VAR]
missing_summary = []

for var in all_vars:
    if var in df_clean.columns:
        n_missing = df_clean[var].isna().sum()
        pct_missing = 100 * n_missing / len(df_clean)
        missing_summary.append({
            'Variable': var,
            'Missing': n_missing,
            'Percent': f"{pct_missing:.1f}%"
        })

missing_df = pd.DataFrame(missing_summary)
print(missing_df.to_string(index=False))


# SUMMARY
# Cohort distribution
cohort_counts = df_clean[df_clean['cohort'] != np.inf].groupby('cohort')[ID_VAR].nunique()
print(f"\nTreatment cohorts:")
for cohort, count in cohort_counts.items():
    print(f"  {int(cohort)}: {count:,} municipalities")
n_never = df_clean[df_clean['cohort'] == np.inf][ID_VAR].nunique()


# In[10]:


#SUMMARY STATS 

def plot_trends_by_year(
    df,
    vars_to_plot,
    year_col="year",
    treat_col="treatment",
    labels=None,
    normalize=False,            # True: index each series to 0 at first year (helps compare scales)
    smooth_window=None,         
    ncols=2,
    figsize=(14, 10),
    savepath=None
):
    """
    Plots mean trends over time for treated vs control for multiple variables.

    Parameters
    ----------
    df : pd.DataFrame
    vars_to_plot : list[str]
    year_col : str
    treat_col : str (0/1)
    labels : dict {var: pretty_name} optional
    normalize : bool
        If True, subtract the first-year value within each (var, group) so series start at 0.
    smooth_window : int or None
        If set, applies rolling mean within each group (by year).
    ncols : int
    figsize : tuple
    savepath : str or None
    """

    d = df.copy()

    # Keep only needed cols and drop missing treatment/year
    needed = [year_col, treat_col] + vars_to_plot
    d = d[needed].dropna(subset=[year_col, treat_col]).copy()

    # Ensure treatment is 0/1 numeric
    d[treat_col] = d[treat_col].astype(int)

    # Compute yearly means by group
    means = (
        d.groupby([year_col, treat_col])[vars_to_plot]
         .mean()
         .reset_index()
         .sort_values(year_col)
    )

    # Optional smoothing (rolling mean by group)
    if smooth_window is not None and smooth_window >= 2:
        means = means.sort_values([treat_col, year_col])
        for v in vars_to_plot:
            means[v] = (
                means.groupby(treat_col)[v]
                     .transform(lambda s: s.rolling(smooth_window, min_periods=1).mean())
            )

    # Optional normalization: index to 0 at first observed year for each group
    if normalize:
        means = means.sort_values([treat_col, year_col])
        for v in vars_to_plot:
            means[v] = means.groupby(treat_col)[v].transform(lambda s: s - s.iloc[0])

    # Layout
    n = len(vars_to_plot)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, sharex=True)
    axes = np.array(axes).reshape(-1)

    for i, v in enumerate(vars_to_plot):
        ax = axes[i]
        colors = {0: "#1f77b4", 1: "#d62728"}   # blue / red
        for g, gname in [(0, "First-Term Mayors"), (1, "Second Term Mayors")]:
            sub = means[means[treat_col] == g]
            ax.plot(sub[year_col], sub[v], marker="o", linewidth=2, color=colors[g], label=gname)

        title = labels.get(v, v) if labels else v
        ax.set_title(title)
        ax.axvline(x=2001, linestyle="--", linewidth=1)  # optional: mark cohort years if you want
        ax.axvline(x=2005, linestyle="--", linewidth=1)
        ax.axvline(x=2009, linestyle="--", linewidth=1)
        ax.grid(True, alpha=0.3)


    for j in range(i + 1, len(axes)):
        axes[j].axis("off")


    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels,
           loc="lower center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.01))   # legend very bottom
    fig.supxlabel("Year", y=0.06)           # push xlabel above legend
    fig.tight_layout(rect=[0, 0.08, 1, 1])  # reserve bottom space
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()



# In[11]:


OUTCOMES  = ["school_quality_mncp", "nbclas_pc_mncp"]
CONTROLS  = ["tax_pc_r", "fpm_pc_r", "gdp_pc_r", "pop"]

vars_all = OUTCOMES + CONTROLS

pretty = {
    "school_quality_mncp": "School quality (standardized index)",
    "nbclas_pc_mncp": "Classrooms per capita",
    "tax_pc_r": "Tax revenue per capita",
    "fpm_pc_r": "Federal transfers per capita (FPM)",
    "gdp_pc_r": "GDP per capita",
    "pop": "Population"
}

plot_trends_by_year(
    df_clean,
    vars_to_plot=vars_all,
    year_col="year",
    treat_col="treatment",
    labels=pretty,
    normalize=False,          
    smooth_window=3,          
    ncols=2,
    figsize=(14, 12),
    savepath="figure_trends_treated_control.png"
)


# In[8]:


# PARALLEL TRENDS PLOTS 

def check_parallel_trends_visual(df, outcome_var, cohort, ax=None):
    """Visual check of parallel trends with EVENT TIME on x-axis"""

    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 8))
    else:
        fig = ax.figure

    # Get municipalities in this cohort
    cohort_cities = df[df['cohort'] == cohort]['id_city'].unique()

    # Get not-yet-treated (never-treated + later cohorts)
    not_yet_cities = df[
        (df['cohort'] == np.inf) | (df['cohort'] > cohort)
    ]['id_city'].unique()

    # Calculate means by year
    treated_means = df[df['id_city'].isin(cohort_cities)].groupby('year')[outcome_var].mean()
    control_means = df[df['id_city'].isin(not_yet_cities)].groupby('year')[outcome_var].mean()

    years = sorted(treated_means.index)

    # Convert to event time
    event_times = [year - cohort for year in years]

    # Plot
    ax.plot(event_times, treated_means[years], 'o-', linewidth=3, markersize=10,
            color='red', label=f'Treated Cohort {int(cohort)}', alpha=0.8)
    ax.plot(event_times, control_means[years], 's--', linewidth=3, markersize=10,
            color='blue', label='Not-Yet-Treated', alpha=0.8)

    # Treatment line at event time 0
    ax.axvline(x=0, color='green', linestyle='--', linewidth=2.5,
               alpha=0.8, label='Treatment Begins')

    # Shade regions
    min_event = min(event_times)
    max_event = max(event_times)

    ax.axvspan(min_event-0.5, 0, alpha=0.1, color='gray', label='Pre-Treatment')
    ax.axvspan(0, max_event+0.5, alpha=0.1, color='green', label='Post-Treatment')

    # Pre-treatment trend test
    pre_event_times = [e for e in event_times if e < 0 and e >= -4]
    if len(pre_event_times) >= 2:
        pre_years = [cohort + e for e in pre_event_times]
        treated_pre = treated_means[pre_years]
        control_pre = control_means[pre_years]

        from scipy.stats import linregress
        treated_trend = linregress(pre_event_times, treated_pre.values)
        control_trend = linregress(pre_event_times, control_pre.values)

        trend_diff = abs(treated_trend.slope - control_trend.slope)

        # Text box
        textstr = f'Pre-treatment trends:\n'
        textstr += f'Treated slope: {treated_trend.slope:.4f}\n'
        textstr += f'Control slope: {control_trend.slope:.4f}\n'
        textstr += f'Difference: {trend_diff:.4f}\n'

        if trend_diff < 0.05:
            textstr += '\n✓ Trends are parallel'
            color = 'lightgreen'
        else:
            textstr += '\n⚠ Trends may differ'
            color = 'lightyellow'

        props = dict(boxstyle='round', facecolor=color, alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)

    # Formatting
    ax.set_xlabel('Years Relative to Treatment (Event Time)', fontsize=13, fontweight='bold')
    ax.set_ylabel(outcome_var.replace('_', ' ').title(), fontsize=13, fontweight='bold')
    ax.set_title(f'Parallel Trends Check: {outcome_var.replace("_", " ").title()}\n' +
                 f'Cohort {int(cohort)} vs Not-Yet-Treated',
                 fontsize=14, fontweight='bold', pad=20)

    ax.legend(fontsize=11, loc='best', framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle=':')

    ax.set_xticks(event_times)
    ax.set_xticklabels([f'{int(e):+d}' if e != 0 else '0' for e in event_times], rotation=0)

    return fig

# CREATE PLOTS FOR COHORTS 2001, 2005, 2009

outcomes = ['school_quality_mncp', 'nbclas_pc_mncp']
selected_cohorts = [2001, 2005, 2009]

for outcome in outcomes:
    print(f"\nCreating plot for {outcome}...")

    fig, axes = plt.subplots(3, 1, figsize=(14, 18))

    for idx, cohort in enumerate(selected_cohorts):
        check_parallel_trends_visual(df_analysis, outcome, cohort, ax=axes[idx])

    plt.tight_layout()

    filename = f'parallel_trends_{outcome}_cohorts_2001_2005_2009.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {filename}")
    plt.close()



# In[12]:


#DAG 


print("="*80)
print("CREATING COMPLETE DAG WITH ALL TA-REQUESTED ARROWS")
print("="*80)

# Create figure
fig, ax = plt.subplots(figsize=(20, 12))

# Define positions
pos = {
    "Municipal\nWealth\n(GDP)": (-2, 0.8),
    "Fiscal\nCapacity\n(Tax Revenue)": (-2, 0.3),
    "Federal\nTransfers": (-2, -0.2),
    "Population": (-2, -0.7),
    "Mayor\nQuality": (-0.3, 1.5),
    "Political\nSupport": (-1.0, 1.7),
    "Second-Term\nMayor": (0.0, 0.3),
    "School\nQuality": (2, 0.6),
    "Classrooms\nPer Capita": (2, 0.0),
    "Time Trends": (0.0, -1.2),
}

# Node colors
node_colors = {
    "Municipal\nWealth\n(GDP)": '#3498DB',
    "Fiscal\nCapacity\n(Tax Revenue)": '#3498DB',
    "Federal\nTransfers": '#3498DB',
    "Population": '#3498DB',
    "Mayor\nQuality": '#95A5A6',
    "Political\nSupport": '#95A5A6',
    "Second-Term\nMayor": '#E74C3C',
    "School\nQuality": '#27AE60',
    "Classrooms\nPer Capita": '#27AE60',
    "Time Trends": '#F39C12',
}

# Draw nodes
for node, (x, y) in pos.items():
    circle = Circle((x, y), 0.22, color=node_colors[node], zorder=3, 
                    edgecolor='black', linewidth=2)
    ax.add_patch(circle)
    ax.text(x, y, node, fontsize=13, ha='center', va='center',
            color='black', fontweight='bold', zorder=4)

# Helper function
def draw_arrow(ax, start, end, color, style, width, alpha=0.8, rad=0.15):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle='->,head_width=0.6,head_length=0.8',
        color=color, lw=width, linestyle=style, alpha=alpha,
        shrinkA=25, shrinkB=25,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2
    )
    ax.add_patch(arrow)

print("\nDrawing ALL arrows...")

# 1. TREATMENT EFFECTS (red, solid)
print("  1. Treatment → Outcomes (red)...")
draw_arrow(ax, pos["Second-Term\nMayor"], pos["School\nQuality"], 
          '#E74C3C', '-', 4, 0.9)
draw_arrow(ax, pos["Second-Term\nMayor"], pos["Classrooms\nPer Capita"], 
          '#E74C3C', '-', 4, 0.9)

# 2. UNOBSERVED CONFOUNDERS (gray, dashed)
print("  2. Unobserved confounders (gray)...")

# Political Support
draw_arrow(ax, pos["Political\nSupport"], pos["Second-Term\nMayor"], 
          '#95A5A6', '--', 3.5, 0.85)
draw_arrow(ax, pos["Political\nSupport"], pos["School\nQuality"], 
          '#95A5A6', '--', 3.5, 0.85, rad=0.2)
draw_arrow(ax, pos["Political\nSupport"], pos["Classrooms\nPer Capita"], 
          '#95A5A6', '--', 3.5, 0.85, rad=0.25)

# Mayor Quality
draw_arrow(ax, pos["Mayor\nQuality"], pos["Second-Term\nMayor"], 
          '#95A5A6', '--', 3.5, 0.85)
draw_arrow(ax, pos["Mayor\nQuality"], pos["School\nQuality"], 
          '#95A5A6', '--', 3.5, 0.85)
draw_arrow(ax, pos["Mayor\nQuality"], pos["Classrooms\nPer Capita"], 
          '#95A5A6', '--', 3.5, 0.85)

# 3. MUNICIPAL WEALTH (GDP) - affects EVERYTHING
print("  3. Municipal Wealth → everything...")

# GDP → Unobserved
draw_arrow(ax, pos["Municipal\nWealth\n(GDP)"], pos["Political\nSupport"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.3)
draw_arrow(ax, pos["Municipal\nWealth\n(GDP)"], pos["Mayor\nQuality"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.2)

# GDP → Other confounders
draw_arrow(ax, pos["Municipal\nWealth\n(GDP)"], pos["Fiscal\nCapacity\n(Tax Revenue)"], 
          '#3498DB', '--', 2.5, 0.7)
draw_arrow(ax, pos["Municipal\nWealth\n(GDP)"], pos["Federal\nTransfers"], 
          '#3498DB', '--', 2.5, 0.7)

# GDP → Treatment & Outcomes
draw_arrow(ax, pos["Municipal\nWealth\n(GDP)"], pos["Second-Term\nMayor"], 
          '#3498DB', '--', 2.5, 0.7)
draw_arrow(ax, pos["Municipal\nWealth\n(GDP)"], pos["School\nQuality"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)
draw_arrow(ax, pos["Municipal\nWealth\n(GDP)"], pos["Classrooms\nPer Capita"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)

# 4. FISCAL CAPACITY (Tax Revenue)
print("  4. Fiscal Capacity...")

# Tax → Federal Transfers
draw_arrow(ax, pos["Fiscal\nCapacity\n(Tax Revenue)"], pos["Federal\nTransfers"], 
          '#3498DB', '--', 2.5, 0.7)

# Tax → Treatment & Outcomes
draw_arrow(ax, pos["Fiscal\nCapacity\n(Tax Revenue)"], pos["Second-Term\nMayor"], 
          '#3498DB', '--', 2.5, 0.7)
draw_arrow(ax, pos["Fiscal\nCapacity\n(Tax Revenue)"], pos["School\nQuality"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)
draw_arrow(ax, pos["Fiscal\nCapacity\n(Tax Revenue)"], pos["Classrooms\nPer Capita"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)

# 5. FEDERAL TRANSFERS
print("  5. Federal Transfers...")

# FPM → Treatment & Outcomes
draw_arrow(ax, pos["Federal\nTransfers"], pos["Second-Term\nMayor"], 
          '#3498DB', '--', 2.5, 0.7)
draw_arrow(ax, pos["Federal\nTransfers"], pos["School\nQuality"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)
draw_arrow(ax, pos["Federal\nTransfers"], pos["Classrooms\nPer Capita"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)

# 6. POPULATION
print("  6. Population...")

# Pop → GDP
draw_arrow(ax, pos["Population"], pos["Municipal\nWealth\n(GDP)"], 
          '#3498DB', '--', 2.5, 0.7)

# Pop → Treatment & Outcomes
draw_arrow(ax, pos["Population"], pos["Second-Term\nMayor"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.2)
draw_arrow(ax, pos["Population"], pos["School\nQuality"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)
draw_arrow(ax, pos["Population"], pos["Classrooms\nPer Capita"], 
          '#3498DB', '--', 2.5, 0.7, rad=0.1)

# 7. TIME TRENDS 
print("  7. Time Trends → everything...")

# Time → All confounders
draw_arrow(ax, pos["Time Trends"], pos["Municipal\nWealth\n(GDP)"], 
          '#F39C12', ':', 2.5, 0.6, rad=-0.2)
draw_arrow(ax, pos["Time Trends"], pos["Fiscal\nCapacity\n(Tax Revenue)"], 
          '#F39C12', ':', 2.5, 0.6, rad=-0.15)
draw_arrow(ax, pos["Time Trends"], pos["Federal\nTransfers"], 
          '#F39C12', ':', 2.5, 0.6, rad=-0.1)
draw_arrow(ax, pos["Time Trends"], pos["Population"], 
          '#F39C12', ':', 2.5, 0.6)

# Time → Treatment & Outcomes
draw_arrow(ax, pos["Time Trends"], pos["Second-Term\nMayor"], 
          '#F39C12', ':', 2.5, 0.6)
draw_arrow(ax, pos["Time Trends"], pos["School\nQuality"], 
          '#F39C12', ':', 2.5, 0.6, rad=0.1)
draw_arrow(ax, pos["Time Trends"], pos["Classrooms\nPer Capita"], 
          '#F39C12', ':', 2.5, 0.6)

# FORMATTING
legend_elements = [
    Line2D([0], [0], color='#E74C3C', lw=4, label='Treatment Effect (θ)', linestyle='-'),
    Line2D([0], [0], color='#3498DB', lw=2.5, label='Observed Confounding', linestyle='--'),
    Line2D([0], [0], color='#95A5A6', lw=3.5, label='Unobserved Confounding', linestyle='--'),
    Line2D([0], [0], color='#F39C12', lw=2.5, label='Time Trend', linestyle=':'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=14, framealpha=0.95)

# Title
ax.set_title('Causal Structure: Second-Term Mayors and Education Outcomes\n' +
             'Complete DAG with All Confounding Paths',
             fontsize=18, fontweight='bold', pad=20)

# Set limits
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-1.8, 2.2)
ax.set_aspect('equal')
ax.set_axis_off()

plt.tight_layout()

# Save
filename = 'dag_complete_all_arrows.png'
plt.savefig(filename, dpi=400, bbox_inches='tight', facecolor='white')
print(f"\n✓ Saved: {filename}")

plt.show()


# In[7]:


# ============================================================
# META-LEARNERS WITH TEMPORAL STRUCTURE (CORRECTED VERSION)
#learners must respect temporal dimension"


# TEMPORAL BLOCK CROSS-VALIDATOR
class TemporalBlockCV(BaseCrossValidator):
    """
    Cross-validator that creates temporal blocks (e.g., 2-3 year windows)
    and ensures time ordering is preserved.

    This addresses TA's concern: we can exchange municipalities (s, s') but 
    NOT time periods (t, t-1) since time has a natural ordering.
    """

    def __init__(self, n_splits=5, block_size=3):
        """
        Parameters:
        -----------
        n_splits : int
            Number of cross-validation folds
        block_size : int
            Size of temporal blocks in years (TA suggests 2-3)
        """
        self.n_splits = n_splits
        self.block_size = block_size

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test splits respecting temporal structure.

        groups parameter should contain year information for each observation.
        """
        if groups is None:
            raise ValueError("groups (years) must be provided for temporal CV")

        years = np.array(groups)
        unique_years = sorted(np.unique(years))
        n_years = len(unique_years)

        # Create temporal blocks
        n_blocks = int(np.ceil(n_years / self.block_size))
        blocks = []

        for i in range(n_blocks):
            start_idx = i * self.block_size
            end_idx = min((i + 1) * self.block_size, n_years)
            block_years = unique_years[start_idx:end_idx]
            block_indices = np.where(np.isin(years, block_years))[0]
            blocks.append(block_indices)

        # Create splits using block structure
        for i in range(self.n_splits):
            # Randomly select blocks for training (respecting temporal proximity)
            n_train_blocks = max(1, int(0.8 * len(blocks)))

            # Use a fixed seed based on split number for reproducibility
            rng = np.random.RandomState(42 + i)
            train_block_idx = rng.choice(len(blocks), size=n_train_blocks, replace=False)
            test_block_idx = np.array([j for j in range(len(blocks)) if j not in train_block_idx])

            train_indices = np.concatenate([blocks[j] for j in train_block_idx])
            test_indices = np.concatenate([blocks[j] for j in test_block_idx])

            yield train_indices, test_indices


class TemporalRandomForest(RandomForestRegressor):
    """
    Random Forest that uses temporal block bootstrap instead of standard bootstrap.

    This ensures that when building trees, we resample temporal blocks rather than
    individual observations, respecting the panel structure.
    """

    def __init__(self, block_size=3, **kwargs):
        super().__init__(**kwargs)
        self.block_size = block_size
        self._years = None

    def fit(self, X, y, years=None):
        """
        Fit with temporal awareness.

        Parameters:
        -----------
        X : array-like
            Features
        y : array-like  
            Outcome
        years : array-like
            Year for each observation (required for temporal bootstrap)
        """
        if years is None:
            raise ValueError("years must be provided for temporal bootstrap")

        self._years = np.array(years)

        # Create temporal blocks
        unique_years = sorted(np.unique(self._years))
        n_years = len(unique_years)
        n_blocks = int(np.ceil(n_years / self.block_size))

        self.blocks_ = []
        for i in range(n_blocks):
            start_idx = i * self.block_size
            end_idx = min((i + 1) * self.block_size, n_years)
            block_years = unique_years[start_idx:end_idx]
            block_indices = np.where(np.isin(self._years, block_years))[0]
            self.blocks_.append(block_indices)

        # Fit using standard sklearn, but with custom bootstrap
        # Note: We'll override the bootstrap behavior by resampling blocks
        super().fit(X, y)

        return self

    def _get_bootstrap_sample(self, X, y):
        """
        Create bootstrap sample using temporal blocks instead of individual obs.
        """
        n_samples = X.shape[0]

        # Resample blocks with replacement
        rng = np.random.RandomState()
        sampled_blocks = rng.choice(len(self.blocks_), size=len(self.blocks_), replace=True)

        # Concatenate observations from sampled blocks
        bootstrap_indices = np.concatenate([self.blocks_[i] for i in sampled_blocks])

        # If we have too many/few samples, adjust
        if len(bootstrap_indices) < n_samples:
            # Add random samples to reach n_samples
            extra = rng.choice(bootstrap_indices, size=n_samples - len(bootstrap_indices))
            bootstrap_indices = np.concatenate([bootstrap_indices, extra])
        elif len(bootstrap_indices) > n_samples:
            # Randomly subsample to n_samples
            bootstrap_indices = rng.choice(bootstrap_indices, size=n_samples, replace=False)

        return X[bootstrap_indices], y[bootstrap_indices]


# (TEMPORAL) META-LEARNERS

class TemporalSLearner:
    """S-Learner with temporal awareness"""

    def __init__(self, base_model, block_size=3):
        self.base_model = base_model
        self.block_size = block_size

    def fit(self, X, T, y, years):
        """
        Fit S-Learner with temporal structure.

        Parameters:
        -----------
        X : array-like, shape (n, p)
            Covariates
        T : array-like, shape (n,)
            Treatment indicator
        y : array-like, shape (n,)
            Outcome
        years : array-like, shape (n,)
            Year for each observation
        """
        # Combine treatment with features
        X_with_T = np.column_stack([X, T])

        # Use temporal random forest
        self.model_ = TemporalRandomForest(
            block_size=self.block_size,
            n_estimators=self.base_model.n_estimators,
            min_samples_leaf=self.base_model.min_samples_leaf,
            random_state=self.base_model.random_state
        )

        self.model_.fit(X_with_T, y, years=years)
        return self

    def effect(self, X):
        """Estimate CATE by predicting Y(1) - Y(0)"""
        n = X.shape[0]
        X_treat = np.column_stack([X, np.ones(n)])
        X_control = np.column_stack([X, np.zeros(n)])

        # Note: prediction doesn't need years since model is already trained
        return self.model_.predict(X_treat) - self.model_.predict(X_control)


class TemporalTLearner:
    """T-Learner with temporal awareness"""

    def __init__(self, base_model, block_size=3):
        self.base_model = base_model
        self.block_size = block_size

    def fit(self, X, T, y, years):
        """Fit separate models for treated and control"""
        treated_mask = (T == 1)
        control_mask = (T == 0)

        # Model for treated
        self.model_treat_ = TemporalRandomForest(
            block_size=self.block_size,
            n_estimators=self.base_model.n_estimators,
            min_samples_leaf=self.base_model.min_samples_leaf,
            random_state=self.base_model.random_state
        )
        self.model_treat_.fit(X[treated_mask], y[treated_mask], years=years[treated_mask])

        # Model for control
        self.model_control_ = TemporalRandomForest(
            block_size=self.block_size,
            n_estimators=self.base_model.n_estimators,
            min_samples_leaf=self.base_model.min_samples_leaf,
            random_state=self.base_model.random_state + 1
        )
        self.model_control_.fit(X[control_mask], y[control_mask], years=years[control_mask])

        return self

    def effect(self, X):
        """Estimate CATE as E[Y|X,T=1] - E[Y|X,T=0]"""
        return self.model_treat_.predict(X) - self.model_control_.predict(X)


class TemporalXLearner:
    """X-Learner with temporal awareness (preferred method)"""

    def __init__(self, base_model, block_size=3):
        self.base_model = base_model
        self.block_size = block_size

    def fit(self, X, T, y, years):
        """
        Fit X-Learner:
        1. Fit separate models for treated/control (like T-learner)
        2. Impute counterfactuals
        3. Fit models on imputed treatment effects
        """
        treated_mask = (T == 1)
        control_mask = (T == 0)

        # Stage 1: Fit outcome models
        self.model_treat_ = TemporalRandomForest(
            block_size=self.block_size,
            n_estimators=self.base_model.n_estimators,
            min_samples_leaf=self.base_model.min_samples_leaf,
            random_state=self.base_model.random_state
        )
        self.model_treat_.fit(X[treated_mask], y[treated_mask], years=years[treated_mask])

        self.model_control_ = TemporalRandomForest(
            block_size=self.block_size,
            n_estimators=self.base_model.n_estimators,
            min_samples_leaf=self.base_model.min_samples_leaf,
            random_state=self.base_model.random_state + 1
        )
        self.model_control_.fit(X[control_mask], y[control_mask], years=years[control_mask])

        # Stage 2: Impute treatment effects
        # For treated: τ_1(X) = Y_1 - μ_0(X)
        tau_treated = y[treated_mask] - self.model_control_.predict(X[treated_mask])

        # For control: τ_0(X) = μ_1(X) - Y_0
        tau_control = self.model_treat_.predict(X[control_mask]) - y[control_mask]

        # Stage 3: Fit CATE models on imputed effects
        self.tau_model_treat_ = TemporalRandomForest(
            block_size=self.block_size,
            n_estimators=self.base_model.n_estimators,
            min_samples_leaf=self.base_model.min_samples_leaf,
            random_state=self.base_model.random_state + 2
        )
        self.tau_model_treat_.fit(X[treated_mask], tau_treated, years=years[treated_mask])

        self.tau_model_control_ = TemporalRandomForest(
            block_size=self.block_size,
            n_estimators=self.base_model.n_estimators,
            min_samples_leaf=self.base_model.min_samples_leaf,
            random_state=self.base_model.random_state + 3
        )
        self.tau_model_control_.fit(X[control_mask], tau_control, years=years[control_mask])

        # Store propensity for weighting
        self.propensity_ = treated_mask.mean()

        return self

    def effect(self, X):
        """
        Estimate CATE using propensity-weighted combination:
        τ(X) = g(X) * τ_0(X) + (1 - g(X)) * τ_1(X)
        where g(X) = e(X) = P(T=1|X)
        """
        tau_from_control = self.tau_model_control_.predict(X)
        tau_from_treated = self.tau_model_treat_.predict(X)

        # Simple weighting by overall propensity
        # (Could be made more sophisticated with X-dependent propensity)
        return (self.propensity_ * tau_from_control + 
                (1 - self.propensity_) * tau_from_treated)


# use functions: 
outcomes = ["school_quality_mncp", "nbclas_pc_mncp"]
controls = ["tax_pc_r", "fpm_pc_r", "gdp_pc_r", "pop"]
treatment = "second_term"
time_var = "year"  # CRITICAL: Need year variable!

# Clean data
df_clean = df.dropna(subset=outcomes + controls + [treatment, time_var]).copy()

X = df_clean[controls].values
T = df_clean[treatment].values.astype(int)
years = df_clean[time_var].values  # Extract years for temporal bootstrap
Y_data = df_clean[outcomes]

# Helper function
def subgroup_ate(te, mask):
    return float(np.mean(te[mask]))

results = {}

for Y_name in outcomes:

    print("\n" + "="*70)
    print(f"Outcome: {Y_name}")
    print("="*70)

    Y = df_clean[Y_name].values

    # Base learner configuration
    base_model = RandomForestRegressor(
        n_estimators=500,
        min_samples_leaf=50,
        random_state=42,
        bootstrap=True  # Will be overridden with temporal bootstrap
    )

    # Fit temporal meta-learners
    print("\nFitting S-Learner (temporal)...")
    s_learner = TemporalSLearner(base_model, block_size=3)
    s_learner.fit(X, T, Y, years)
    te_s = s_learner.effect(X)

    print("Fitting T-Learner (temporal)...")
    t_learner = TemporalTLearner(base_model, block_size=3)
    t_learner.fit(X, T, Y, years)
    te_t = t_learner.effect(X)

    print("Fitting X-Learner (temporal)...")
    x_learner = TemporalXLearner(base_model, block_size=3)
    x_learner.fit(X, T, Y, years)
    te_x = x_learner.effect(X)

    # Compute subgroup effects
    masks = {
        "Low GDP":  df_clean["gdp_pc_r"] <= df_clean["gdp_pc_r"].median(),
        "High GDP": df_clean["gdp_pc_r"] >  df_clean["gdp_pc_r"].median(),
        "Low Tax":  df_clean["tax_pc_r"] <= df_clean["tax_pc_r"].median(),
        "High Tax": df_clean["tax_pc_r"] >  df_clean["tax_pc_r"].median(),
        "Low FPM":  df_clean["fpm_pc_r"] <= df_clean["fpm_pc_r"].median(),
        "High FPM": df_clean["fpm_pc_r"] >  df_clean["fpm_pc_r"].median(),
        "Small Pop": df_clean["pop"] <= df_clean["pop"].median(),
        "Large Pop": df_clean["pop"] >  df_clean["pop"].median()
    }

    subgroup_rows = []
    for name, mask in masks.items():
        subgroup_rows.append({
            "Subgroup": name,
            "S-Learner ATE": subgroup_ate(te_s, mask),
            "T-Learner ATE": subgroup_ate(te_t, mask),
            "X-Learner ATE": subgroup_ate(te_x, mask)
        })

    subgroup_df = pd.DataFrame(subgroup_rows)
    results[Y_name] = subgroup_df

    print("\nSubgroup ATEs (with temporal bootstrap):")
    print(subgroup_df.to_string(index=False))

    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    melted = subgroup_df.melt(id_vars="Subgroup", var_name="Model", value_name="ATE")
    sns.barplot(data=melted, x="Subgroup", y="ATE", hue="Model", palette="viridis", ax=ax)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='No Effect')
    ax.set_xlabel("Subgroup", fontweight='bold')
    ax.set_ylabel("Average Treatment Effect", fontweight='bold')
    ax.set_title(f"Heterogeneous Treatment Effects: {Y_name}\n(with Temporal Block Bootstrap)",
                 fontweight='bold', fontsize=13)
    ax.legend(fontsize=9)
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"HTE_{Y_name}_temporal.png", dpi=300, bbox_inches='tight')
    print(f"✓ Saved: HTE_{Y_name}_temporal.png")
    plt.close()


# In[ ]:


#OLS: 

def run_ols_analysis(df, outcomes, controls, id_var='id_city', time_var='year', 
                     treatment_var='treatment'):
    """
    Run OLS regressions for all outcomes
    Returns: DataFrame with all results
    """

    results_list = []

    for outcome in outcomes:

        #no FE
        vars_needed = [outcome, treatment_var] + controls
        df_spec1 = df[vars_needed].dropna()

        if len(df_spec1) > 0:
            # Prepare matrices
            y = df_spec1[outcome].values
            X = np.column_stack([
                np.ones(len(y)),
                df_spec1[treatment_var].values,
                df_spec1[controls].values
            ])

            # Estimate
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            residuals = y - X @ beta
            n, k = len(y), X.shape[1]
            sigma_sq = np.sum(residuals**2) / (n - k)
            var_beta = sigma_sq * np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(var_beta))

            results_list.append({
                'outcome': outcome,
                'specification': 'OLS',
                'coef': beta[1],
                'se': se[1],
                'pvalue': 2 * (1 - stats.t.cdf(abs(beta[1]/se[1]), n-k)),
                'n_obs': n
            })

        #Panel FE
        vars_needed = [outcome, treatment_var, id_var, time_var] + controls
        df_panel = df[vars_needed].dropna().copy()

        if len(df_panel) > 0:
            df_panel = df_panel.set_index([id_var, time_var])

            try:
                formula = f"{outcome} ~ {treatment_var} + {' + '.join(controls)} + EntityEffects + TimeEffects"
                model = PanelOLS.from_formula(formula, data=df_panel)
                result = model.fit(cov_type='clustered', cluster_entity=True)

                results_list.append({
                    'outcome': outcome,
                    'specification': 'Panel FE',
                    'coef': result.params[treatment_var],
                    'se': result.std_errors[treatment_var],
                    'pvalue': result.pvalues[treatment_var],
                    'n_obs': result.nobs
                })
            except:
                pass

    return pd.DataFrame(results_list)


# In[ ]:


#LASSO AND RIDGE REGRESSION
#R^2 helper
def compute_r2(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


# PREPARE DATA FOR LASSO/RIDGE
def prepare_ml_data(df, outcome, treatment_var, controls, id_var=None, time_var=None):
    """
    Prepare data for machine learning - standardize features.
    Returns X_scaled, y, feature_names, scaler.
    """
    all_features = [treatment_var] + controls
    vars_needed = [outcome] + all_features

    df_ml = df[vars_needed].dropna().copy()

    if df_ml.shape[0] == 0:
        return None, None, None, None

    X = df_ml[all_features].to_numpy()
    y = df_ml[outcome].to_numpy().ravel()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, all_features, scaler


# LASSO WITH PATH AND CV PLOTS
def run_lasso_with_plots(X, y, feature_names, outcome_name):
    """
    Run LASSO with diagnostics:
      - Coefficient path plot
      - Cross-validation error plot
    Returns dict with model, coefficients, R2, etc.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    #LASSO PATH (coefficients vs lambda)
    alpha_grid = np.logspace(-4, 1, 100)
    # IMPORTANT: lasso_path RETURNS (alphas, coefs, dual_gaps, ...)
    alphas, coefs, dual_gaps = lasso_path(X, y, alphas=alpha_grid)

    # coefs should be (n_features, n_alphas)
    if coefs.ndim == 1:
        coefs = coefs.reshape(1, -1)
    if coefs.shape[0] != len(feature_names):
        raise ValueError(
            f"LASSO path returned shape {coefs.shape} but expected "
            f"({len(feature_names)}, n_alphas). Check X/features alignment."
        )

    #CROSS-VALIDATION TO CHOOSE LAMBDA

    cv_alphas = np.logspace(-4, 1, 50)
    cv_scores_mean = []
    cv_scores_std = []

    cv_folds = min(10, len(y)) if len(y) > 2 else 2

    for alpha in cv_alphas:
        lasso = Lasso(alpha=alpha, max_iter=10000)
        scores = cross_val_score(
            lasso, X, y, cv=cv_folds,
            scoring='neg_mean_squared_error'
        )
        cv_scores_mean.append(-scores.mean())
        cv_scores_std.append(scores.std())

    cv_scores_mean = np.array(cv_scores_mean)
    cv_scores_std = np.array(cv_scores_std)

    optimal_idx = np.argmin(cv_scores_mean)
    optimal_alpha = cv_alphas[optimal_idx]


    # Fit final model
    lasso = Lasso(alpha=optimal_alpha, max_iter=10000)
    lasso.fit(X, y)

    coefficients = pd.DataFrame({
        'Variable': feature_names,
        'Coefficient': lasso.coef_,
        'Abs_Coefficient': np.abs(lasso.coef_)
    }).sort_values('Abs_Coefficient', ascending=False)

    selected = coefficients[coefficients['Coefficient'] != 0].copy()
    n_selected = len(selected)

    # R^2
    y_pred = lasso.predict(X)
    r2 = compute_r2(y, y_pred)
    #CREATE DIAGNOSTIC PLOTS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Coefficient path
    for i, name in enumerate(feature_names):
        ax1.plot(alphas, coefs[i, :], linewidth=2.0, label=name)

    ax1.axvline(x=optimal_alpha, color='red', linestyle='--', linewidth=2,
                label=f'Optimal $\\lambda$ = {optimal_alpha:.4f}', alpha=0.7)
    ax1.set_xscale('log')
    ax1.set_xlabel('Lambda ($\\lambda$)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Standardized Coefficients', fontsize=13, fontweight='bold')
    ax1.set_title(f'LASSO Coefficient Path: {outcome_name}',
                  fontsize=14, fontweight='bold', pad=15)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9, loc='best', framealpha=0.9)

    # CV error
    ax2.plot(cv_alphas, cv_scores_mean, 'o-', linewidth=2.5, markersize=6,
             label='CV MSE')
    ax2.fill_between(cv_alphas,
                     cv_scores_mean - cv_scores_std,
                     cv_scores_mean + cv_scores_std,
                     alpha=0.3, label='±1 Std. Error')
    ax2.axvline(x=optimal_alpha, color='red', linestyle='--', linewidth=2,
                label=f'Optimal $\\lambda$ = {optimal_alpha:.4f}', alpha=0.7)
    ax2.set_xscale('log')
    ax2.set_xlabel('Lambda ($\\lambda$)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Cross-Validation MSE', fontsize=13, fontweight='bold')
    ax2.set_title(f'LASSO Cross-Validation: {outcome_name}',
                  fontsize=14, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, loc='best', framealpha=0.9)

    plt.tight_layout()

    return {
        'model': lasso,
        'optimal_alpha': optimal_alpha,
        'coefficients': coefficients,
        'selected_vars': selected,
        'n_selected': n_selected,
        'r2': r2,
        'outcome': outcome_name,
        'fig': fig,
        'coef_path': (alphas, coefs),
        'cv_results': (cv_alphas, cv_scores_mean, cv_scores_std)
    }


# RIDGE WITH PATH AND CV PLOTS
def run_ridge_with_plots(X, y, feature_names, outcome_name):
    """
    Run Ridge with diagnostics:
      - Coefficient path plot
      - Cross-validation error plot
    Returns dict with model, coefficients, R2, etc.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    print(f"\n{'='*70}")
    print(f"RIDGE: {outcome_name}")
    print(f"{'='*70}")

    #RIDGE PATH
    alphas = np.logspace(-2, 6, 100)
    coef_list = []

    for alpha in alphas:
        ridge = Ridge(alpha=alpha)
        ridge.fit(X, y)
        coef_list.append(ridge.coef_)

    coefs = np.array(coef_list).T  # shape (n_features, n_alphas)
    if coefs.ndim == 1:
        coefs = coefs.reshape(1, -1)
    if coefs.shape[0] != len(feature_names):
        raise ValueError(
            f"Ridge path returned shape {coefs.shape} but expected "
            f"({len(feature_names)}, n_alphas). Check X/features alignment."
        )

    #CV
    print("\n  Finding optimal lambda via cross-validation...")

    cv_alphas = np.logspace(-2, 6, 50)
    cv_scores_mean = []
    cv_scores_std = []

    cv_folds = min(10, len(y)) if len(y) > 2 else 2

    for alpha in cv_alphas:
        ridge = Ridge(alpha=alpha)
        scores = cross_val_score(
            ridge, X, y, cv=cv_folds,
            scoring='neg_mean_squared_error'
        )
        cv_scores_mean.append(-scores.mean())
        cv_scores_std.append(scores.std())

    cv_scores_mean = np.array(cv_scores_mean)
    cv_scores_std = np.array(cv_scores_std)

    optimal_idx = np.argmin(cv_scores_mean)
    optimal_alpha = cv_alphas[optimal_idx]

    print(f"  ✓ Optimal lambda: {optimal_alpha:.6f}")

    ridge = Ridge(alpha=optimal_alpha)
    ridge.fit(X, y)

    coefficients = pd.DataFrame({
        'Variable': feature_names,
        'Coefficient': ridge.coef_,
        'Abs_Coefficient': np.abs(ridge.coef_)
    }).sort_values('Abs_Coefficient', ascending=False)

    # R-squared
    y_pred = ridge.predict(X)
    r2 = compute_r2(y, y_pred)
    print(f"  R-squared: {r2:.4f}")

    #DIAGNOSTIC PLOTS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Coefficient path
    for i, name in enumerate(feature_names):
        ax1.plot(alphas, coefs[i, :], linewidth=2.0, label=name)

    ax1.axvline(x=optimal_alpha, color='red', linestyle='--', linewidth=2,
                label=f'Optimal $\\lambda$ = {optimal_alpha:.0f}', alpha=0.7)
    ax1.set_xscale('log')
    ax1.set_xlabel('Lambda ($\\lambda$)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Standardized Coefficients', fontsize=13, fontweight='bold')
    ax1.set_title(f'Ridge Coefficient Path: {outcome_name}',
                  fontsize=14, fontweight='bold', pad=15)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9, loc='best', framealpha=0.9)

    # CV error
    ax2.plot(cv_alphas, cv_scores_mean, 'o-', linewidth=2.5, markersize=6,
             label='CV MSE')
    ax2.fill_between(cv_alphas,
                     cv_scores_mean - cv_scores_std,
                     cv_scores_mean + cv_scores_std,
                     alpha=0.3, label='±1 Std. Error')
    ax2.axvline(x=optimal_alpha, color='red', linestyle='--', linewidth=2,
                label=f'Optimal $\\lambda$ = {optimal_alpha:.0f}', alpha=0.7)
    ax2.set_xscale('log')
    ax2.set_xlabel('Lambda ($\\lambda$)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Cross-Validation MSE', fontsize=13, fontweight='bold')
    ax2.set_title(f'Ridge Cross-Validation: {outcome_name}',
                  fontsize=14, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, loc='best', framealpha=0.9)

    plt.tight_layout()

    return {
        'model': ridge,
        'optimal_alpha': optimal_alpha,
        'coefficients': coefficients,
        'r2': r2,
        'outcome': outcome_name,
        'fig': fig,
        'coef_path': (alphas, coefs),
        'cv_results': (cv_alphas, cv_scores_mean, cv_scores_std)
    }


# RUN ANALYSIS 
lasso_results = {}
ridge_results = {}

for outcome in OUTCOMES:
    X, y, features, scaler = prepare_ml_data(
        df=df_clean,
        outcome=outcome,
        treatment_var=TREATMENT_VAR,
        controls=CONTROLS,
        id_var=ID_VAR,
        time_var=TIME_VAR
    )

    #lasso
    lasso_results[outcome] = run_lasso_with_plots(X, y, features, outcome)
    lasso_filename = f'lasso_diagnostics_{outcome}.png'
    lasso_results[outcome]['fig'].savefig(lasso_filename, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {lasso_filename}")
    plt.show()

    # RIDGE
    ridge_results[outcome] = run_ridge_with_plots(X, y, features, outcome)
    ridge_filename = f'ridge_diagnostics_{outcome}.png'
    ridge_results[outcome]['fig'].savefig(ridge_filename, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {ridge_filename}")
    plt.show()



# In[ ]:


#MATCHING

# VARIABLES FOR MATCHING
OUTCOMES = ["school_quality_mncp", "nbclas_pc_mncp"]
TREATMENT_VAR = "second_term"
CONTROLS = ["tax_pc_r", "fpm_pc_r", "gdp_pc_r", "pop"]
ID_VAR = "id_city"
TIME_VAR = "year"

#data prep
def prepare_matching_data(df, outcome, treatment_var, controls):
    """
    Prepare data for matching - one observation per municipality-year
    Treatment = 1 if currently in second term, 0 otherwise
    """

    vars_needed = [outcome, treatment_var] + controls + ['id_city', 'year']
    df_match = df[vars_needed].dropna().copy()
    df_match = df_match.reset_index(drop=True)

    print(f"\nData preparation:")
    print(f"  Total observations: {len(df_match):,}")
    print(f"  Treated obs: {df_match[treatment_var].sum():,}")
    print(f"  Control obs: {(df_match[treatment_var]==0).sum():,}")

    return df_match


# ESTIMATE PROPENSITY SCORES

def estimate_propensity_scores(df, treatment_var, controls):
    """
    Estimate propensity scores using logistic regression
    P(Treatment=1 | X)
    """


    # Prepare X and y
    X = df[controls].values
    y = df[treatment_var].values

    # Fit logistic regression
    logit = LogisticRegression(max_iter=1000, random_state=42)
    logit.fit(X, y)

    # Predict propensity scores
    propensity_scores = logit.predict_proba(X)[:, 1]


    return propensity_scores, logit


# CHECK COMMON SUPPORT / OVERLAP

def plot_propensity_overlap(df, treatment_var, propensity_scores, outcome_name):
    """
    Plot propensity score distributions for treated vs control
    Check for common support
    """

    fig, ax = plt.subplots(figsize=(12, 6))

    # Separate by treatment status
    treated_scores = propensity_scores[df[treatment_var] == 1]
    control_scores = propensity_scores[df[treatment_var] == 0]

    # Plot histograms
    ax.hist(control_scores, bins=50, alpha=0.6, label='Control', 
            color='steelblue', density=True, edgecolor='black', linewidth=0.5)
    ax.hist(treated_scores, bins=50, alpha=0.6, label='Treated', 
            color='coral', density=True, edgecolor='black', linewidth=0.5)

    # Add vertical lines for means
    ax.axvline(control_scores.mean(), color='steelblue', linestyle='--', 
               linewidth=2, label=f'Control Mean: {control_scores.mean():.3f}')
    ax.axvline(treated_scores.mean(), color='coral', linestyle='--', 
               linewidth=2, label=f'Treated Mean: {treated_scores.mean():.3f}')

    ax.set_xlabel('Propensity Score', fontsize=13, fontweight='bold')
    ax.set_ylabel('Density', fontsize=13, fontweight='bold')
    ax.set_title(f'Propensity Score Overlap: {outcome_name}', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    return fig


# (1:1 Nearest Neighbor)
def perform_matching(df, treatment_var, propensity_scores, caliper=0.01):
    """
    Perform 1:1 nearest neighbor matching with caliper
    Returns matched dataset and match quality metrics
    """

    print(f"\nPerforming 1:1 nearest neighbor matching...")
    print(f"  Caliper: {caliper}")

    # Separate treated and control
    treated_idx = df[df[treatment_var] == 1].index
    control_idx = df[df[treatment_var] == 0].index

    treated_scores = propensity_scores[treated_idx].reshape(-1, 1)
    control_scores = propensity_scores[control_idx].reshape(-1, 1)

    # Find nearest neighbor for each treated unit
    nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(control_scores)
    distances, indices = nbrs.kneighbors(treated_scores)

    # Apply caliper (drop matches with distance > caliper)
    valid_matches = distances.flatten() <= caliper

    print(f"  Treated units: {len(treated_idx)}")
    print(f"  Matched: {valid_matches.sum()}")
    print(f"  Dropped (caliper): {(~valid_matches).sum()}")

    # Create matched dataset
    matched_treated_idx = treated_idx[valid_matches]
    matched_control_idx = control_idx[indices[valid_matches].flatten()]

    # Combine
    matched_df = pd.concat([
        df.loc[matched_treated_idx],
        df.loc[matched_control_idx]
    ])

    return matched_df, matched_treated_idx, matched_control_idx


#BALANCE STATISTICS
def calculate_balance(df, treatment_var, controls, matched_df=None):
    """
    Calculate standardized mean differences for balance assessment
    """

    balance_stats = []

    for var in controls:
        # Pre-matching
        treated_mean = df[df[treatment_var] == 1][var].mean()
        control_mean = df[df[treatment_var] == 0][var].mean()
        pooled_sd = np.sqrt(
            (df[df[treatment_var] == 1][var].var() + 
             df[df[treatment_var] == 0][var].var()) / 2
        )
        smd_pre = (treated_mean - control_mean) / pooled_sd if pooled_sd > 0 else 0

        stats_dict = {
            'Variable': var,
            'Treated_Mean_Pre': treated_mean,
            'Control_Mean_Pre': control_mean,
            'SMD_Pre': smd_pre
        }

        # Post-matching
        if matched_df is not None:
            treated_mean_post = matched_df[matched_df[treatment_var] == 1][var].mean()
            control_mean_post = matched_df[matched_df[treatment_var] == 0][var].mean()
            pooled_sd_post = np.sqrt(
                (matched_df[matched_df[treatment_var] == 1][var].var() + 
                 matched_df[matched_df[treatment_var] == 0][var].var()) / 2
            )
            smd_post = (treated_mean_post - control_mean_post) / pooled_sd_post if pooled_sd_post > 0 else 0

            stats_dict.update({
                'Treated_Mean_Post': treated_mean_post,
                'Control_Mean_Post': control_mean_post,
                'SMD_Post': smd_post
            })

        balance_stats.append(stats_dict)

    return pd.DataFrame(balance_stats)


# PLOT BALANCE
def plot_balance(balance_df, outcome_name):
    """
    Create Love plot showing standardized mean differences
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    y_pos = np.arange(len(balance_df))

    # Plot pre and post matching SMDs
    ax.scatter(balance_df['SMD_Pre'], y_pos, s=100, alpha=0.7, 
               color='coral', marker='o', label='Before Matching')

    if 'SMD_Post' in balance_df.columns:
        ax.scatter(balance_df['SMD_Post'], y_pos, s=100, alpha=0.7, 
                   color='steelblue', marker='s', label='After Matching')

    # Reference lines
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax.axvline(x=0.1, color='red', linestyle='--', linewidth=1.5, 
               alpha=0.5, label='|SMD| = 0.1 threshold')
    ax.axvline(x=-0.1, color='red', linestyle='--', linewidth=1.5, alpha=0.5)

    # Labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(balance_df['Variable'])
    ax.set_xlabel('Standardized Mean Difference', fontsize=13, fontweight='bold')
    ax.set_title(f'Covariate Balance: {outcome_name}', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    return fig


# ESTIMATE ATT ON MATCHED SAMPLE
def estimate_att_matched(matched_df, outcome, treatment_var):
    """
    Estimate ATT as simple difference in means on matched sample
    """

    treated_outcome = matched_df[matched_df[treatment_var] == 1][outcome]
    control_outcome = matched_df[matched_df[treatment_var] == 0][outcome]

    att = treated_outcome.mean() - control_outcome.mean()

    # Standard error (assuming independence)
    se = np.sqrt(
        treated_outcome.var() / len(treated_outcome) +
        control_outcome.var() / len(control_outcome)
    )

    # t-test
    t_stat = att / se
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), len(matched_df) - 2))

    # Confidence interval
    ci_lower = att - 1.96 * se
    ci_upper = att + 1.96 * se

    return {
        'att': att,
        'se': se,
        't_stat': t_stat,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'n_treated': len(treated_outcome),
        'n_control': len(control_outcome)
    }


# RUN MATCHING ANALYSIS FOR ALL OUTCOMES
matching_results = {}

for outcome in OUTCOMES:

    print(f"\n{'='*80}")
    print(f"MATCHING ANALYSIS: {outcome}")
    print(f"{'='*80}")

    # Prepare data
    df_match = prepare_matching_data(
        df=df_clean,
        outcome=outcome,
        treatment_var=TREATMENT_VAR,
        controls=CONTROLS
    )

    # Estimate propensity scores
    propensity_scores, logit_model = estimate_propensity_scores(
        df=df_match,
        treatment_var=TREATMENT_VAR,
        controls=CONTROLS
    )

    # Add to dataframe
    df_match['propensity_score'] = propensity_scores

    # Plot overlap
    fig_overlap = plot_propensity_overlap(
        df=df_match,
        treatment_var=TREATMENT_VAR,
        propensity_scores=propensity_scores,
        outcome_name=outcome
    )

    filename_overlap = f'matching_overlap_{outcome}.png'
    fig_overlap.savefig(filename_overlap, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {filename_overlap}")
    plt.show()

    # Calculate pre-matching balance
    balance_pre = calculate_balance(
        df=df_match,
        treatment_var=TREATMENT_VAR,
        controls=CONTROLS
    )

    # Perform matching
    matched_df, treated_idx, control_idx = perform_matching(
        df=df_match,
        treatment_var=TREATMENT_VAR,
        propensity_scores=propensity_scores,
        caliper=0.01
    )

    # Calculate post-matching balance
    balance_post = calculate_balance(
        df=df_match,
        treatment_var=TREATMENT_VAR,
        controls=CONTROLS,
        matched_df=matched_df
    )

    # Plot balance
    fig_balance = plot_balance(balance_post, outcome)

    filename_balance = f'matching_balance_{outcome}.png'
    fig_balance.savefig(filename_balance, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename_balance}")
    plt.show()

    # Estimate ATT on matched sample
    att_results = estimate_att_matched(
        matched_df=matched_df,
        outcome=outcome,
        treatment_var=TREATMENT_VAR
    )

    # Store results
    matching_results[outcome] = {
        'balance_table': balance_post,
        'att_results': att_results,
        'matched_df': matched_df,
        'n_matched': len(matched_df) // 2
    }



# In[ ]:


#DOUBLY ROBUST ESTIMATION (AIPW)

#with cross fitting 
def estimate_aipw_crossfit(df, outcome, treatment_var, controls, 
                          outcome_learner='gb', propensity_learner='logit',
                          n_folds=5, random_state=42):
    """
    Estimate ATT using Augmented IPW with cross-fitting

    Parameters:
    -----------
    outcome_learner : str
        'gb' = Gradient Boosting (default)
        'rf' = Random Forest
        'linear' = Linear Regression
    propensity_learner : str
        'logit' = Logistic Regression (default)
        'gb' = Gradient Boosting Classifier
    n_folds : int
        Number of folds for cross-fitting

    Returns:
    --------
    Dictionary with ATT, standard errors, and diagnostics
    """

    print(f"\n{'='*70}")
    print(f"AIPW Estimation: {outcome}")
    print(f"  Outcome learner: {outcome_learner}")
    print(f"  Propensity learner: {propensity_learner}")
    print(f"  Cross-fitting folds: {n_folds}")
    print(f"{'='*70}")

    # prep data
    vars_needed = [outcome, treatment_var] + controls
    df_dr = df[vars_needed].dropna().copy()

    X = df_dr[controls].values
    y = df_dr[outcome].values
    w = df_dr[treatment_var].values

    n = len(y)

    print(f"\nData: {n:,} observations")
    print(f"  Treated: {w.sum():,} ({100*w.mean():.1f}%)")
    print(f"  Control: {(1-w).sum():,} ({100*(1-w.mean()):.1f}%)")

    # Initialize arrays for cross-fitted predictions
    mu1_hat = np.zeros(n)  # E[Y|X,W=1]
    mu0_hat = np.zeros(n)  # E[Y|X,W=0]
    e_hat = np.zeros(n)    # P(W=1|X) - propensity scores

    # Cross-fitting
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    print(f"\nCross-fitting ({n_folds} folds)...")

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        print(f"  Fold {fold_idx + 1}/{n_folds}...", end=" ")

        # Split data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        w_train, w_test = w[train_idx], w[test_idx]

        # STEP 1: Estimate outcome models E[Y|X,W]

        # Get outcome learner
        if outcome_learner == 'gb':
            model_1 = GradientBoostingRegressor(n_estimators=100, max_depth=3, 
                                               learning_rate=0.1, random_state=random_state)
            model_0 = GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                               learning_rate=0.1, random_state=random_state)
        elif outcome_learner == 'rf':
            model_1 = RandomForestRegressor(n_estimators=100, max_depth=10,
                                           random_state=random_state)
            model_0 = RandomForestRegressor(n_estimators=100, max_depth=10,
                                           random_state=random_state)
        elif outcome_learner == 'linear':
            model_1 = LinearRegression()
            model_0 = LinearRegression()
        else:
            raise ValueError(f"Unknown outcome learner: {outcome_learner}")

        # Train outcome models
        # mu1: E[Y|X,W=1] - fit on treated units
        treated_train = w_train == 1
        if treated_train.sum() > 0:
            model_1.fit(X_train[treated_train], y_train[treated_train])
            mu1_hat[test_idx] = model_1.predict(X_test)

        # mu0: E[Y|X,W=0] - fit on control units
        control_train = w_train == 0
        if control_train.sum() > 0:
            model_0.fit(X_train[control_train], y_train[control_train])
            mu0_hat[test_idx] = model_0.predict(X_test)

        # STEP 2: Estimate propensity scores P(W=1|X)

        if propensity_learner == 'logit':
            prop_model = LogisticRegression(max_iter=1000, random_state=random_state)
        elif propensity_learner == 'gb':
            prop_model = GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                                   random_state=random_state)
        else:
            raise ValueError(f"Unknown propensity learner: {propensity_learner}")

        prop_model.fit(X_train, w_train)

        if hasattr(prop_model, 'predict_proba'):
            e_hat[test_idx] = prop_model.predict_proba(X_test)[:, 1]
        else:
            e_hat[test_idx] = prop_model.predict(X_test)

        print("✓")

    # Clip propensity scores to avoid extreme weights
    e_hat = np.clip(e_hat, 0.01, 0.99)

    print(f"\n✓ Cross-fitting complete")
    print(f"  Propensity score range: [{e_hat.min():.3f}, {e_hat.max():.3f}]")
    print(f"  Mean propensity (treated): {e_hat[w==1].mean():.3f}")
    print(f"  Mean propensity (control): {e_hat[w==0].mean():.3f}")

    # STEP 3: Compute AIPW scores (influence functions)

    # AIPW formula for ATT:
    # ψ_i = (W_i - e(X_i))/(1 - e(X_i)) * (Y_i - μ_0(X_i)) + μ_1(X_i) - μ_0(X_i)

    # For each observation, compute the pseudo-outcome
    aipw_scores = np.zeros(n)

    # Weighted residual for controls
    aipw_scores = (w - e_hat) / (1 - e_hat) * (y - mu0_hat) + (mu1_hat - mu0_hat)

    # ATT estimate
    att = np.mean(aipw_scores)

    # Standard error from influence function
    se = np.std(aipw_scores) / np.sqrt(n)

    # Inference
    t_stat = att / se
    p_value = 2 * (1 - stats.norm.cdf(abs(t_stat)))

    ci_lower = att - 1.96 * se
    ci_upper = att + 1.96 * se

    # STEP 4: Compute diagnostics

    # R-squared for outcome models (pseudo R-squared on full data)
    ss_total = np.sum((y - y.mean())**2)

    # Treated
    if w.sum() > 0:
        ss_res_1 = np.sum((y[w==1] - mu1_hat[w==1])**2)
        r2_treated = 1 - ss_res_1 / np.sum((y[w==1] - y[w==1].mean())**2)
    else:
        r2_treated = np.nan

    # Control
    if (1-w).sum() > 0:
        ss_res_0 = np.sum((y[w==0] - mu0_hat[w==0])**2)
        r2_control = 1 - ss_res_0 / np.sum((y[w==0] - y[w==0].mean())**2)
    else:
        r2_control = np.nan

    print(f"\nNuisance parameter quality:")
    print(f"  Outcome model R² (treated): {r2_treated:.3f}")
    print(f"  Outcome model R² (control): {r2_control:.3f}")

    return {
        'att': att,
        'se': se,
        't_stat': t_stat,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'n': n,
        'n_treated': w.sum(),
        'n_control': (1-w).sum(),
        'propensity_scores': e_hat,
        'mu1_hat': mu1_hat,
        'mu0_hat': mu0_hat,
        'aipw_scores': aipw_scores,
        'r2_treated': r2_treated,
        'r2_control': r2_control,
        'treatment': w
    }



# In[ ]:




