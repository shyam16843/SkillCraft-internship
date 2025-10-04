
# California Housing Price Prediction using Linear Regression

***

## 1. Project Description

This project develops a robust linear regression model to predict the median house values for California districts based on demographic and housing features. The solution enables data-driven property price estimation for real estate professionals, homeowners, policymakers, and investors. The workflow includes rigorous feature selection, model building, evaluation, and actionable business insights supported by visual analytics.

***

## 2. Project Objectives

- Predict median house prices using interpretable machine learning models
- Identify and analyze key features influencing California housing prices
- Provide insights to support valuation, investment, and policy decisions
- Compare single-feature and multi-feature regression performance
- Demonstrate and document best practices in predictive modeling

***

## 3. Dataset Information

- **Source:** Scikit-learn's California Housing Dataset
- **Records:** 20,640 California district samples
- **Features:** 8 demographic and housing variables
  - Median Income (`MedInc`)
  - House Age (`HouseAge`)
  - Average Rooms (`AveRooms`)
  - Average Bedrooms, Population, Households, Latitude, Longitude
- **Target Variable:** Median House Value (in $100,000s)
- *Note: Data is directly loaded from scikit-learn, requiring no download.*

***

## 4. Methodology

### Data Preparation

- Loads and inspects the dataset; checks for missing values and data types
- Explores feature distributions, relationships, and possible multicollinearity

### Feature Engineering & Selection

- Conducts correlation analysis to identify predictors most strongly associated with house prices
- Selects top 3 features (`MedInc`, `AveRooms`, `HouseAge`) for improved interpretability and performance

### Modeling

- Splits data into training and test sets (80/20)
- Trains single-feature and multi-feature linear regression models
- Evaluates performance using RMSE, MAE, R², and Adjusted R²

### Visualization

- Generates exploratory data visualizations (correlation heatmaps, scatterplots)
- Plots actual vs. predicted values and residuals for model diagnostics

### Model Interpretation

- Assesses model coefficients for feature impact and business interpretation
- Benchmarks model against a baseline and documents improvement

***

## 5. Key Features Implemented

- Systematic exploratory and statistical data analysis
- Feature selection using correlation and regression diagnostics
- Dual-model comparison: single-feature vs multi-feature regression
- Error and model fit analysis via industry-standard metrics
- Readable, modular Python code (scikit-learn, pandas, matplotlib)
- All major plots are generated and described within the workflow

***

## 6. Model Performance & Results

- **Best model:** Multi-feature linear regression using `MedInc`, `AveRooms`, `HouseAge`
- **Root Mean Squared Error (RMSE):** 0.8117 (predictions off by ≈ \$81,170)
- **Mean Absolute Error (MAE):** 0.6033
- **R² Score:** 0.4972 (explains 49.7% of variance)
- **Adjusted R²:** 0.4968
- **Improvement over baseline:** 3.6% lower RMSE compared to a single-feature model

***

## 7. Insights & Business Implications

- **Strongest Driver:** Median income (`MedInc`) is the most impactful variable for housing prices in California
- **Other Feature Relationships:**  
  - More rooms are weakly, negatively correlated (potentially multicollinearity-driven)  
  - Older homes show a slight positive effect on value
- **Use Cases:**  
  - Real estate pricing and quick valuation
  - Policy analysis for housing affordability
  - Investment targeting high-potential areas

***

## 8. Technical Implementation

### Regression Equation

$$
\text{MedHouseVal} = 0.0173 + 0.4448 \times \text{MedInc} - 0.0281 \times \text{AveRooms} + 0.0168 \times \text{HouseAge}
$$

- **MedInc:** +0.4448 (strong positive impact)
- **AveRooms:** -0.0281 (slight negative impact)
- **HouseAge:** +0.0168 (weak positive impact)

***

## 9. Visualizations

- Feature distribution histograms
- Correlation heatmap of variables
- Actual vs. predicted scatter plots
- Residual (error) analysis plots

For detailed descriptions, see the [VISUALIZATION.md](./VISUALIZATION.md) document.

***

## 10. Project Setup & Requirements

### Requirements

- Python 3.x
- pandas
- numpy
- matplotlib
- scikit-learn

### Installation

```bash
pip install -r requirements.txt
```

***

## 11. How to Run

- **Option 1:** Jupyter Notebook  
  `jupyter notebook Linear_Regression_Housing_Prices.ipynb`
- **Option 2:** Python script  
  `python prediction.py`

***

## 12. Future Enhancements

- Incorporate geospatial features (latitude, longitude) for advanced analysis
- Experiment with polynomial regression and regularization (Ridge/Lasso)
- Utilize advanced algorithms: Random Forest, Gradient Boosting
- Build an interactive web app for user-driven real-time price prediction

***

## 13. Contact

For questions, suggestions, or collaboration:

- **Name:** Ghanashyam T V
- **Email:** [ghanashyamtv16@gmail.com](mailto:ghanashyamtv16@gmail.com)
- **LinkedIn:** [linkedin.com/in/ghanashyam-tv](https://www.linkedin.com/in/ghanashyam-tv)

***

Thank you for exploring this California Housing Price Prediction project! Contributions and issues are welcome to enhance functionality and usability.