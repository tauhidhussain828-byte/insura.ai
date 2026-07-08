import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score)
import joblib
warnings.filterwarnings('ignore')
data=pd.read_csv('insurance.csv')
#EDA
data.info()
data.describe()
(data.isnull().sum())
continuous=['age',"bmi","charges"]
continuous_x=['age','bmi']
categorical=['children','sex','region','smoker']
categorical.remove('children')
categorical_x=['children']
fig1,axes1=plt.subplots(3,1,figsize=(12,15))
fig2,axes2=plt.subplots(4,1,figsize=(12,15))
fig3,axes3=plt.subplots(2,1,figsize=(12,15))
fig4,axes4=plt.subplots(3,1,figsize=(12,15))
fig5,axes5=plt.subplots(1,1,figsize=(12,15))
##continous_data
###histogram
for ax, col in zip(axes1.flat, continuous):
    print(col)
    ax.set_title(col)
    sns.histplot(data[col],kde=True,bins=20,ax=ax)
###countplot
for ax,col in zip(axes2.flat,categorical):
  print(col)
  ax.set_title(col)
  sns.countplot(x=col,data=data, ax=ax)
##contnuous_data
###box_plot
for ax,col in zip(axes3.flat,continuous_x):
   print(col)
   ax.set_title(col)
   sns.scatterplot(x=col,data=data, y='charges',ax=ax)
for ax,col in zip(axes4.flat,categorical):
   print(col)
   ax.set_title(col)
   sns.boxplot(y=col,data=data, x='charges',ax=ax)         
axes5.set_title('children')
sns.boxplot(y='charges',data=data, x='children',ax=axes5)
correlation=data.corr(numeric_only=True)
plt.figure(figsize=(12,15))
sns.heatmap(correlation,annot=True,cmap='coolwarm')
plt.tight_layout()
plt.show()
######data_cleaning
data_cleaned=data.copy()

data_cleaned.drop_duplicates(inplace=True)

data_cleaned.isnull().sum()
a=data_cleaned['sex']=data_cleaned['sex'].map({'male':1,'female':0})
print(a)
b=data_cleaned['smoker']=data_cleaned['smoker'].map({'yes':1,'no':0})
print(b)
data_cleaned.rename(columns={'sex': 'is_male','smoker':'is_smoker'}, inplace=True)
data_cleaned=pd.get_dummies(data_cleaned,columns = ['region'],drop_first=True)
data=data_cleaned.astype(int)
##feature_engineering
data_cleaned['bmi_category'] = pd.cut(
   data_cleaned['bmi'],
   bins=[0,18.5,24.9,29.9,float('inf')],
   labels=['Underweight', 'Normal weight', 'Overweight', 'Obese']
)
data_cleaned['age_category'] = pd.cut(
   data_cleaned['age'],
   bins=[0,18,35,50,float('inf')],
   labels=['child','young_adult','adult','senior']
)
data_cleaned=pd.get_dummies(data_cleaned,columns = ['bmi_category','age_category'],drop_first=True)
data_cleaned=data_cleaned.astype(int)
selected_features=['age','bmi','children','is_male','is_smoker',
                   'region_northwest','region_southeast','region_southwest','bmi_category_Normal weight',
                   'bmi_category_Overweight','bmi_category_Obese','age_category_young_adult','age_category_adult',
                   'age_category_senior'
]
correlation={
   feature: pearsonr(data_cleaned[feature], data_cleaned['charges'])[0] 
   for feature in selected_features
}
correlation_df=pd.DataFrame(list(correlation.items()),columns=['Feature','Pearson correlation'])
correlation_df=correlation_df.sort_values(by='Pearson correlation',ascending=False)
cat_features=['is_male','is_smoker','region_northwest','region_southeast','region_southwest','bmi_category_Normal weight',
              'bmi_category_Overweight','bmi_category_Obese','age_category_young_adult','age_category_adult','age_category_senior']
alpha=0.05
data_cleaned['charges_binned']=pd.qcut(data_cleaned['charges'],q=4,labels=False)
chi2_results={}

for col in cat_features:
    contingency_table=pd.crosstab(data_cleaned[col],data_cleaned['charges_binned'])
    ch2_stat, p_value, _, _=chi2_contingency(contingency_table)
    decision='reject null(keep)' if p_value<alpha else 'accept null(Drop Feature)'
    chi2_results[col]={'chi2_statistic':ch2_stat,'p_value':p_value,'decision':decision}
chi2_df=pd.DataFrame.from_dict(chi2_results,orient='index')
chi2_df=chi2_df.sort_values(by='p_value',)
x=data_cleaned[['age','bmi','children','is_smoker','region_northwest','region_southeast','region_southwest']]
y=data_cleaned['charges']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
cols=['age','bmi','children']
scaler=StandardScaler()
x_train[cols]=scaler.fit_transform(x_train[cols])
x_test[cols]=scaler.transform(x_test[cols])
print("X_train:", x_train.shape)
print("X_test :", x_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)

mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=mse**0.5
r2=r2_score(y_test,y_pred)
print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("R2:",r2)

dt_model=DecisionTreeRegressor(random_state=42)
dt_model.fit(x_train,y_train)
dt_pred=dt_model.predict(x_test)
print("Decision Tree Regressor Performance:")
print("MAE:",mean_absolute_error(y_test,dt_pred))
print("MSE:",mean_squared_error(y_test,dt_pred))
print("RMSE:",mean_squared_error(y_test,dt_pred)**0.5)
print("R2:",r2_score(y_test,dt_pred))

rf=RandomForestRegressor(n_estimators=100,random_state=42)
rf.fit(x_train,y_train)
rf_pred=rf.predict(x_test)
print("Random Forest Regressor Performance:")
print("MAE:",mean_absolute_error(y_test,rf_pred))
print("MSE:",mean_squared_error(y_test,rf_pred))
print("RMSE:",mean_squared_error(y_test,rf_pred)**0.5)
print("R2:",r2_score(y_test,rf_pred))

gb=GradientBoostingRegressor(n_estimators=100,random_state=42)
gb.fit(x_train,y_train)
gb_pred=gb.predict(x_test)
print("Gradient Boosting Regressor Performance:")
print("MAE:",mean_absolute_error(y_test,gb_pred))
print("MSE:",mean_squared_error(y_test,gb_pred))
print("RMSE:",mean_squared_error(y_test,gb_pred)**0.5)
print("R2:",r2_score(y_test,gb_pred))

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ],
    "MAE": [
        mean_absolute_error(y_test, y_pred),
        mean_absolute_error(y_test, dt_pred),
        mean_absolute_error(y_test, rf_pred),
        mean_absolute_error(y_test, gb_pred)
    ],
    "RMSE": [
        mean_squared_error(y_test, y_pred)**0.5,
        mean_squared_error(y_test, dt_pred)**0.5,
        mean_squared_error(y_test, rf_pred)**0.5,
        mean_squared_error(y_test, gb_pred)**0.5
    ],
    "R2": [
        r2_score(y_test, y_pred),
        r2_score(y_test, dt_pred),
        r2_score(y_test, rf_pred),
        r2_score(y_test, gb_pred)
    ]
})

print(results.sort_values(by="R2", ascending=False))
joblib.dump(gb, 'insurance_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
plt.figure(figsize=(12, 8))
plt.scatter(y_test,gb_pred,alpha=0.7)
plt.plot([y_test.min(), y_test.max()],
          [y_test.min(), y_test.max()],
           'r--', lw=2
)
plt.xlabel('Actual Charges')
plt.ylabel('Predicted Charges')
plt.title('Actual vs Predicted Charges')
plt.show()
importance=pd.DataFrame({'Feature':x.columns,'Importance':gb.feature_importances_})
importance=importance.sort_values(by='Importance',ascending=False)
plt.figure(figsize=(12,8))
sns.barplot(x='Importance',y='Feature',data=importance)
plt.title('feature importance')
plt.show()
residuals = y_test - gb_pred

plt.figure(figsize=(10,6))
plt.scatter(gb_pred, residuals, alpha=0.7)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Predicted Charges")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()