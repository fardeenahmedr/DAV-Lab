import pandas as pd 
# Read data 
text_df = pd.read_csv(r'C:\Users\farde\Desktop\DAV Lab\exp2\data.csv') 
 
excel_df = pd.read_excel('data.xlsx', sheet_name='Sheet1') 
web_df = pd.read_csv( 'https://raw.githubusercontent.com/cs109/2014_data/master/countries.csv') # Replace with actual url
# Display data 
print(text_df.head(), "\n", excel_df.head(), "\n", web_df.head()) 
# Handle missing values 
text_df.fillna(method='ffill', inplace=True) 
excel_df.fillna(method='bfill', inplace=True) 
web_df.dropna(inplace=True) 
# Save processed data 
text_df.to_csv('processed_text.csv', index=False) 
excel_df.to_excel('processed_excel.xlsx', index=False) 