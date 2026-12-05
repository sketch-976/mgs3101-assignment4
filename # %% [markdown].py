# %% [markdown]
# # MGS 3101 - Assignment 4: Linear Regression Model Evaluation
# 
# **Name:** ___________________  **Due date:** ______________________  **GitHub repo URL:** ______________________
# 
# ## Goal
# 
# Decide whether weekly advertising spend predicts weekly sales better than a simple baseline (the average sales). You will fit both models, compare them on held-out test data, and explain your recommendation.
# 
# The data are synthetic. All amounts are in **$ thousands**. Do not claim that advertising *causes* sales.
# 
# ## How this assignment works
# 
# Work through the steps in order. After each step, save the notebook and make a Git commit (see Step 0). You will submit the link to your GitHub repository.
# 
# | Step | Task | Commit message |
# |---|---|---|
# | 0 | Set up GitHub repo | `Initial commit` |
# | 1 | Set up and create the data | `Step 1: setup and data` |
# | 2 | Explore the data | `Step 2: explore data` |
# | 3 | Split into training and test sets | `Step 3: train/test split` |
# | 4 | Fit the two models | `Step 4: fit models` |
# | 5 | Compare test performance | `Step 5: compare models` |
# | 6 | Check how stable the results are | `Step 6: stability check` |
# | 7 | Recommendation and limitations | `Step 7: recommendation` |
# | 8 | Final push and submit | `Final submission` |

# %% [markdown]
# ## Step 0: Set up GitHub
# 
# 1. Sign in to [github.com](https://github.com) and create a **new repository** named `mgs3101-assignment4`. Set it to **Public** (or add your instructor as a collaborator if Private) and check **Add a README**.
# 2. Clone it to your computer by running this in a terminal (replace `YOUR-USERNAME`):
# 
# ```
# git clone https://github.com/YOUR-USERNAME/mgs3101-assignment4.git
# cd mgs3101-assignment4
# ```
# 
# 3. Create a working branch:
# 
# ```
# git checkout -b assignment4
# ```
# 
# 4. Copy this notebook into the repository folder and open it from there.
# 5. Install the required packages if needed (run in a notebook cell, then restart the kernel):
# 
# ```
# %pip install numpy pandas matplotlib scikit-learn
# ```
# 
# **How to commit after each step** (run in the terminal, using the message from the table above):
# 
# ```
# git add Assignment4_Linear_Regression_Steps_GitHub.ipynb
# git commit -m "Step 1: setup and data"
# ```
# 
# Save the notebook (Ctrl+S) before every commit so your latest work is included.

# %% [markdown]
# ## Step 1: Set up and create the data
# 
# Run both cells. The fixed random seed makes the data reproducible. Each row is one week.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

plt.style.use('seaborn-v0_8-whitegrid')
rng = np.random.default_rng(42)
print('Setup complete.')

# %%
advertising_spend = np.linspace(1, 10, 80)
noise = rng.normal(loc=0, scale=7, size=80)
weekly_sales = 18 + 5.5 * advertising_spend + noise

data = pd.DataFrame({
    'advertising_spend_thousands': advertising_spend,
    'weekly_sales_thousands': weekly_sales,
})

print(f'Number of observations: {len(data)}')
data.head()

# %% [markdown]
# **Answer 1:** Identify the response variable, the predictor, the units, and what one row represents.
# 
# *Your answer here:*
# response variable: weekly sales thousands
# predictor variable: advertising spend thousands
# units: thousands of dollars
# One row represents a week of avertising spending and its corresponding sales
# 
# **Git checkpoint:** save, then commit with `Step 1: setup and data`.

# %% [markdown]
# ## Step 2: Explore the data
# 
# Run the cell to create a scatterplot of spend versus sales.

# %%
plt.figure(figsize=(8, 5))
plt.scatter(
    data['advertising_spend_thousands'],
    data['weekly_sales_thousands'],
    alpha=0.8,
    color='teal',
)
plt.xlabel('Advertising spend per week ($ thousands)')
plt.ylabel('Sales per week ($ thousands)')
plt.title('Synthetic weekly advertising spend and sales')
plt.show()

# %% [markdown]
# **Answer 2:** What pattern do you see? Does a straight-line model seem reasonable? Why or why not?
# 
# *Your answer here:*
# Yes a straight-line model seems reasonable here because the data points follow a somewhat consistent upward trend. This means a straight-line model would best fit here.
# 
# **Git checkpoint:** save, then commit with `Step 2: explore data`.

# %% [markdown]
# ## Step 3: Split into training and test sets
# 
# Both models will use the same split so their results are comparable. The training data are used to fit the models; the test data are held out for evaluation.
# 
# Keep `test_size=0.25` and `random_state=17` for your main results.

# %%
X = data[['advertising_spend_thousands']]
y = data['weekly_sales_thousands']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=17
)

print(f'Training observations: {len(X_train)}')
print(f'Test observations: {len(X_test)}')

# %% [markdown]
# **Answer 3:** Why should the test data not be used to fit the models? What does the test set represent? Report the number of training and test observations.
# 
# *Your answer here:*
# If we rely on the test data to train the models the evaluations and results would become less reliable. 
# 
# training observations: 60
# test observatioins: 20
# total observations: 80
# 
# **Git checkpoint:** save, then commit with `Step 3: train/test split`.

# %% [markdown]
# ## Step 4: Fit the baseline and regression models
# 
# - **Baseline:** predicts the training-set average sales for every test week.
# - **Linear regression:** uses advertising spend to predict sales.

# %%
baseline_model = DummyRegressor(strategy='mean')
baseline_model.fit(X_train, y_train)
baseline_predictions = baseline_model.predict(X_test)

regression_model = LinearRegression()
regression_model.fit(X_train, y_train)
regression_predictions = regression_model.predict(X_test)

print(f'Baseline predicts the training mean: {y_train.mean():.2f} ($ thousands)')
print(f'Regression intercept: {regression_model.intercept_:.2f} ($ thousands)')
print(f'Regression slope: {regression_model.coef_[0]:.2f} ($ thousands of sales per $1,000 spend)')

# %% [markdown]
# **Answer 4:** Interpret the slope with correct units. Explain what the baseline predicts and why it is a useful comparison.
# 
# *Your answer here:*
# Slope: 5.49
#     - Every additional $1000 spent on advertising is predicted to increase weekly sales by around $5,490
# 
# Baseline predicts average weekly average sales using the training dataset. This prediction is arouind $47,625. Baseline is a useful because it helps determine if spending on advertising actually improve sales predictions.
# 
# **Git checkpoint:** save, then commit with `Step 4: fit models`.

# %% [markdown]
# ## Step 5: Compare test performance
# 
# MAE and RMSE are in $ thousands of sales. Lower is better. RMSE gives more weight to large errors.

# %%
results = pd.DataFrame({
    'model': ['Training-mean baseline', 'Linear regression'],
    'test_MAE_thousands': [
        mean_absolute_error(y_test, baseline_predictions),
        mean_absolute_error(y_test, regression_predictions),
    ],
    'test_RMSE_thousands': [
        np.sqrt(mean_squared_error(y_test, baseline_predictions)),
        np.sqrt(mean_squared_error(y_test, regression_predictions)),
    ],
})

results.round(2)

# %%
comparison = pd.DataFrame({
    'actual_sales_thousands': y_test.to_numpy(),
    'baseline_prediction_thousands': baseline_predictions,
    'regression_prediction_thousands': regression_predictions,
}).sort_values('actual_sales_thousands').reset_index(drop=True)

plt.figure(figsize=(9, 5))
plt.plot(comparison.index, comparison['actual_sales_thousands'], 'o', label='Actual test sales')
plt.plot(comparison.index, comparison['baseline_prediction_thousands'], 'x', label='Baseline prediction')
plt.plot(comparison.index, comparison['regression_prediction_thousands'], '.', label='Regression prediction')
plt.xlabel('Test observations (sorted by actual sales)')
plt.ylabel('Sales ($ thousands)')
plt.title('Actual and predicted sales on the test set')
plt.legend()
plt.show()

# %% [markdown]
# **Answer 5:** Which model has the lower test MAE? Which has the lower test RMSE? What does the difference mean for a manager forecasting weekly sales? Is it large enough to matter?
# 
# *Your answer here:*
# The linear regression model has both lower test MAE and lower test RMSE. The difference allows managers to make decisions more accurately and perform better. The difference is large enough to mnatter becaus it lowers the prediction error by over $8,000 which is an extreme difference. 
# 
# 
# **Git checkpoint:** save, then commit with `Step 5: compare models`.

# %% [markdown]
# ## Step 6: Check how stable the results are
# 
# Test the same comparison with two different splits. **Do not write new code.** Edit the split cell in Step 3 and rerun every cell below it (use **Run All Below**).
# 
# **Run A:** change `test_size=0.25` to `test_size=0.20` (keep `random_state=17`). Record the training/test counts and the test MAE and RMSE for both models.
# 
# **Run B:** set `test_size=0.25` again and change `random_state=17` to `random_state=7`. Record the same values.
# 
# Then **restore `test_size=0.25` and `random_state=17`**, and rerun all cells so the notebook shows your original results.
# 
# Fill in the table (round to 2 decimals):
# 
# | Run | Train / Test counts | Baseline MAE | Baseline RMSE | Regression MAE | Regression RMSE |
# |---|---|---|---|---|---|
# | Original (0.25, seed 17) | | | | | |
# | Run A (0.20, seed 17) | | | | | |
# | Run B (0.25, seed 7) | | | | | |
# 
# **Answer 6:**
# - Did the conclusion about which model performs better change in either run?
# - Did changing the test size or the random split have the larger effect on the metrics?
# - Why can test metrics change when the test observations change?
# - What does this show about relying on a single test score?
# 
# *Your answers here:*
# 1. No, the conclusion stayed the same and performed better than baseline in run A and B.
# 2. Changes in the random split had a larger effect. Run A results were similar to the original and run b a more significant chnage of prediction errors. 
# 3. This can occur when observations have different sales values and predition errors
# 4. This shows that relying on a single test score is unreliable and multipke splits should be tested to enrure accuracy.
# 
# 
# **Git checkpoint:** confirm the split settings are back to the originals, save, then commit with `Step 6: stability check`.

# %% [markdown]
# ## Step 7: Recommendation and limitations
# 
# **Answer 7a:** Write a short recommendation to a manager: should the business use the regression model instead of the baseline? Cite the test metrics, the plot, and your Step 6 results. You may recommend further testing if the evidence is not decisive.
# 
# *Your answer here:*
# The business should use the regression model because it reduced errors by a significant amount. One example is the regression model achieving a test MAE of $3,542 and RMSE of $3,960 while baseline produced a MAE of $12,781 and RMSE of $14,560. USing the scatter plot we can also see a strong positive relationship between the advertising spending and sales. 
# 
# **Answer 7b:** Describe at least one limitation (for example: synthetic data, other variables such as season or pricing, random splits versus forecasting future weeks, or extrapolating beyond the observed spend range).
# 
# *Your answer here:*
# ONe limitation is that this data is artifical. Real markets have a ton more variables and shifting numbers to account for when gather dating and building models. 
# 
# **Answer 7c:** Explain why these observational data do not establish that more advertising causes more sales.
# 
# *Your answer here:*
# The data does not establish that more advertising causes more sales because there are more outside variables to be accounted for. However with the data we do have we can see there is a positive relatrionship. Deeper dives would need to be taken for a true conclusion and establishment of correlation.
# 
# **Git checkpoint:** save, then commit with `Step 7: recommendation`.

# %% [markdown]
# ## Step 8: Final push and submission
# 
# 1. Restart the kernel and choose **Run All** to confirm the notebook runs from top to bottom with no errors.
# 2. Save, then commit and push your branch:
# 
# ```
# git add Assignment4_Linear_Regression_Steps_GitHub.ipynb
# git commit -m "Final submission"
# git push -u origin assignment4
# ```
# 
# 3. On GitHub, open a **Pull Request** from `assignment4` into `main` titled `Assignment 4 submission`. Merge it if your instructor asks you to.
# 4. Confirm on GitHub that the notebook shows your outputs, plots, and written answers.
# 5. Submit the URL of your repository (or pull request) where your instructor directs.
# 
# ## Submission checklist
# 
# - [ ] Notebook runs top to bottom with outputs, the comparison plot, and the metrics table visible
# - [ ] Answers 1-7 are written in plain language with units
# - [ ] Step 6 table is complete and original split settings (`0.25`, `17`) are restored
# - [ ] Repository has at least one commit per step (check the **Commits** page on GitHub)
# - [ ] Branch is pushed and the pull request is opened
# - [ ] Repository URL is filled in at the top of the notebook and submitted


