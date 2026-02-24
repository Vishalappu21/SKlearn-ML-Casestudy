import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,MinMaxScaler,StandardScaler,PolynomialFeatures
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.model_selection import train_test_split
from pandas.core.common import random_state
from sklearn.metrics import accuracy_score,classification_report,r2_score,mean_absolute_error,confusion_matrix,mean_squared_error
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,export_text,plot_tree
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier,GradientBoostingRegressor

def load_csv(file_name):
    try:
        data_df = pd.read_csv(file_name)
        data_frame = pd.DataFrame(data_df)
        return data_frame
    except FileNotFoundError:
        print(f'The file {file_name} is not Found..')
        return None
df = load_csv('World_Airports.csv')

def data_info(df_info):
    df_info.info()
    data_describe = df_info.describe()
    return data_describe
    # data_info = df_info.info()
    # return data_info
print(data_info(df))

def missing_values_identify(data_find):
    null_values = data_find.isna().sum()
    return null_values
print(missing_values_identify(data_find=df))

def filling_values(data):
    for i in data.columns:
        if data[i].dtypes == 'object':
            data[i] = data[i].fillna(data[i].mode()[0])
            # return x
        else:
            data[i] = data[i].fillna(data[i].mean())
            # return y
    return data
clean_df = filling_values(data=df)
print(f'clean_data: {clean_df.isna().sum()}')

def columns(cat_num_col):
    columns_data = cat_num_col.columns
    calt_columns = cat_num_col.select_dtypes(include = 'object').columns.tolist()
    num_columns = cat_num_col.select_dtypes(include = 'number').columns.tolist()
    return {
        'all_columns':columns_data.tolist(),
        'Category columns': calt_columns,
        'numerical columns': num_columns
    } 
result = columns(clean_df)
print(result)


'''Correlation co-eff'''
def correlation_find(x,cor_dict,n):
    numeric_columns = cor_dict['numerical columns']
    numeric_corr = x[numeric_columns].corr().abs()
    lat_and_lon = x['latitude_deg'].corr(x['longitude_deg'])
    mask = np.triu(np.ones(numeric_corr.shape),k=1).astype(bool)
    upper = numeric_corr.where(mask)
    stacked = upper.stack().sort_values(ascending=False)
    sns.heatmap(numeric_corr,annot=True,fmt='.2g',cmap='plasma',linewidths=.10)
    corr_pair = numeric_corr.unstack()
    filter_pairs = corr_pair[corr_pair != 1.0]
    postitive_corr = filter_pairs[filter_pairs>0]
    sorted_pirs = postitive_corr.sort_values(ascending=False)
    return {
    'Corr_matrix':numeric_corr,
    'lat_and_long':lat_and_lon,
    'stronger':stacked,
    'top_numeric_corr':sorted_pirs
    }
'''Normalization'''
def normalize_find(a,y):
    numeric_column = y['numerical columns']
    scaler = MinMaxScaler()
    z_scaler = StandardScaler()
    normalize_data = scaler.fit_transform(a[numeric_column])
    z_std_data = z_scaler.fit_transform(a[numeric_column])
    runway_length_ft_min_max = scaler.fit_transform(a[['runway_length_ft']])
    a['runway_length_ft_Normalize'] = runway_length_ft_min_max
    selected_columns = a[['runway_length_ft','runway_length_ft_Normalize']]
    compare_data = a[['runway_length_ft','runway_length_ft_Normalize']].describe()
    z_dect = np.abs(stats.zscore(a[numeric_column]))
    outlier = a[z_dect>3]
    return{
        'Normalized_Data':normalize_data,
        'Z_Normalized_Data': z_std_data,
        'runaway_Normalize' :selected_columns,
        'before_and_after_normalize':compare_data,
        'outlier_dect':outlier
    }
'''Linear Regression'''
def linear_dectition(b,c):
    # numeric_column = c['numerical_column']
    dependent = b['runway_length_ft']
    independent = b[['elevation_ft']]
    multiple_independent = b[['elevation_ft','latitude_deg','longitude_deg']]
    model = LinearRegression()
    model.fit(independent,dependent)
    slope = model.coef_[0]
    intercept = model.intercept_
    print(f"slope: {slope} and intercepts: {intercept}")
    x_train,x_test,y_train,y_test = train_test_split(independent,dependent,test_size=0.2,random_state=42)
    model.fit(x_train,y_train)
    y_prediction = model.predict(x_test)
    r2_score_pred = r2_score(y_test,y_prediction)
    mean_squared_error_pred = mean_squared_error(y_test,y_prediction)
    final_result = f"r2_pred: {r2_score_pred},mean_pred: {mean_squared_error_pred}"
    model_1 = LinearRegression()
    model_1.fit(multiple_independent,dependent)
    slope_1 = model_1.coef_[0]
    intercept_1 = model_1.intercept_
    print(f"slope: {slope_1} and intercepts: {intercept_1}")
    x_train,x_test,y_train,y_test = train_test_split(multiple_independent,dependent,test_size=0.2,random_state=42)
    model_1.fit(x_train,y_train)
    y_prediction_1 = model_1.predict(x_test)
    r2_score_pred_1 = r2_score(y_test,y_prediction_1)
    mean_squared_error_pred_1 = mean_squared_error(y_test,y_prediction_1)
    final_result_multiple_reg = f"r2_pred: {r2_score_pred_1},mean_pred: {mean_squared_error_pred_1}"
    plt.scatter(x=independent,y=dependent, color = 'lightcoral',label = 'Data Points')
    line = intercept+(slope*independent)
    plt.plot(independent,line,color = 'blue',label = 'Regression Line')
    plt.legend()
    model_2 = LinearRegression()
    model_2.fit(multiple_independent,dependent)
    y_pred = model_2.predict(multiple_independent)
    residuals = dependent - y_pred
    return{
        'Linear_model_output':final_result,
        'Multiple_Linear_Model':final_result_multiple_reg,
        'residuals_for_running':residuals
    }

def logistic_dectition(i,j):
    independent = i[['runway_length_ft']]
    dependent = i['scheduled_service']
    model= LogisticRegression()
    print(model)
    model.fit(independent,dependent)
    slope_1 = model.coef_[0]
    intercept_1 = model.intercept_
    print(f"slope: {slope_1} & intercept: {intercept_1}")
    x_train,x_test,y_train,y_test = train_test_split(independent,dependent,test_size=0.3,random_state=42)
    model.fit(x_train,y_train)
    model_pred = model.predict(x_test)
    accuracy_score_test = accuracy_score(y_test,model_pred)
    confusion_matrix_test = confusion_matrix(y_test,model_pred)
    classification_report_test = classification_report(y_test,model_pred)
    sns.heatmap(confusion_matrix_test,annot=True,fmt='d',cmap='Blues')
    return{
        'accuracy_score_logistic':accuracy_score_test,
        'confusion_score_logistic':confusion_matrix_test,
        'classification_report_logistic':classification_report_test
    }

def decision_find_out(l,m):
    y = l['runway_length_ft']
    x = l[['elevation_ft', 'latitude_deg', 'longitude_deg']]
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)
    # clf = DecisionTreeRegressor(criterion='gini',max_depth=3,random_state=42)
    # clf.fit(x_train,y_train)
    reg = DecisionTreeRegressor(criterion='squared_error',max_depth=3,random_state=42)
    reg.fit(x_train,y_train)
    y_pred = reg.predict(x_test)
    r2 = r2_score(y_test,y_pred)
    mse = mean_squared_error(y_test,y_pred)
    tree_rule = export_text(reg,feature_names=list(x.columns))
    # plt.figure(figsize=(20,10))
    # plot_tree(reg,feature_names=x.columns,filled=True,rounded=True)
    return{
        'decision_tree_rule':tree_rule,
        'R2_score':r2,
        'Mean_s2_error':mse
    }

def random_for(e,f):
    y = e['runway_length_ft']
    x = e[['elevation_ft', 'latitude_deg', 'longitude_deg']]
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)
    rfr = RandomForestRegressor(n_estimators=100, random_state=42)
    rfr.fit(x_train,y_train)
    y_pred = rfr.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return{
        'r2_values':r2,
        'mean_square_value':mse
    }

def gradient_boosting_find(df, col_dict):
    y = df['runway_length_ft']
    X = df[['elevation_ft', 'latitude_deg', 'longitude_deg']]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    gbr = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    gbr.fit(X_train, y_train)
    y_pred = gbr.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    feature_importances = dict(zip(X.columns, gbr.feature_importances_))
    
    return {
        'R2_Score': r2,
        'Mean_Squared_Error': mse,
        'Feature_Importances': feature_importances
    }

x = correlation_find(clean_df,result,3)
print("Correlation Matrix:\n", x["Corr_matrix"])
print("\nLatitude vs Longitude Correlation:", x["lat_and_long"])
print("\nStrongest Correlations:\n", x["stronger"].head())
print("\nTop_Three_positive:\n",x['top_numeric_corr'].head(3))
# plt.show()

z = normalize_find(a=clean_df,y=result)
print("\nNormalized Data (Min-Max Scaling):", z['Normalized_Data'])
print("\nZ_Standred Data(Z-Scaler):",z['Z_Normalized_Data'])
print("\nnormalizes only selected columns:",z['runaway_Normalize'])
print('\n--- Statistical Summary Before and After ---:',z['before_and_after_normalize'])
print("\nOutlier_point:",z['outlier_dect'])
# print(normalize_find(a=clean_df,y=result))

d = linear_dectition(clean_df,result)
print("\nmodel to predict runway_length_ft using elevation_ft as the predictor:",d['Linear_model_output'])
print("\nmodel to predict runway_length_ft using Multiple model as predictor:",d['Multiple_Linear_Model'])
print("\n Check the residuals:",d['residuals_for_running'])
# plt.show()

k = logistic_dectition(clean_df,result)
print("\nthe logistic regression model using accuracy:",k['accuracy_score_logistic'])
print("\nthe logistic regression model using precision:",k['confusion_score_logistic'])
print("\nthe logistic regression model using F1‑score:",k['classification_report_logistic'])
# plt.show()

decision_tree_output = decision_find_out(l=clean_df,m=result)
print("\nDecision Tree Rules:\n", decision_tree_output['decision_tree_rule'])
print("\nR² Score:", decision_tree_output['R2_score'])
print("Mean Squared Error:", decision_tree_output['Mean_s2_error'])
# plt.show()

rand_for_output = random_for(clean_df,result)
print("\nR2_Score_test:",rand_for_output['r2_values'])
print("\nMean_square_test:",rand_for_output['mean_square_value'])

gradient_output = gradient_boosting_find(clean_df, result)
print("\nGradient Boosting R² Score:", gradient_output['R2_Score'])
print("Gradient Boosting MSE:", gradient_output['Mean_Squared_Error'])
print("Feature Importances:", gradient_output['Feature_Importances'])
