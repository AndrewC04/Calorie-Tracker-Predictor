import pandas as pd

#Import datasets and convert to dfs
food_nutrient_data = pd.read_csv('food_nutrient.csv')
food_data = pd.read_csv('food.csv')
nutrient_data = pd.read_csv('nutrient.csv')

#Merge dfs and drop duplicate id columns
df = food_nutrient_data.merge(nutrient_data, left_on='nutrient_id', right_on='id')
df = df.merge(food_data, on='fdc_id')

#Filter necessary nutrients to keep
necessary_nutrients = ["Energy", "Protein", "Total lipid (fat)",
                       "Carbohydrate, by difference", "Fiber, total dietary", 
                       "Sugars, Total", "Sodium, Na"]

df = df[df['name'].isin(necessary_nutrients)]

#Only keep one energy row per food because there's two different rows with different values
df_energy = df[df['name'] == 'Energy']
df_energy = df_energy.sort_values('nutrient_id').drop_duplicates(subset=['fdc_id'], keep='first')
df_non_energy = df[df['name'] != 'Energy']
df = pd.concat([df_energy, df_non_energy])

#Pivot df to wide table for ml model
df_pivot = df.pivot_table(index='fdc_id', columns='name', values='amount', aggfunc='first').reset_index()
df_pivot = df_pivot.merge(food_data[['fdc_id', 'description']], on='fdc_id', how='left')

df_pivot = df_pivot.rename(columns={
    "description": "food_name",
    "Energy": "calories",
    "Protein": "protein",
    "Total lipid (fat)": "fat",
    "Carbohydrate, by difference": "carbs",
    "Fiber, total dietary": "fiber",
    "Sugars, Total": "sugar",
    "Sodium, Na": "sodium"
})

#Calculate calories with Atwater formula for rows where calories is missing
#Atwater: calories = (protein * 4) + (fat * 9) + (carbs * 4)
#Recovers enough data for ml model as several rows have macros but no calories causing them to be dropped
mask = df_pivot['calories'].isnull()
df_pivot.loc[mask, 'calories'] = (
    df_pivot.loc[mask, 'protein'].fillna(0) * 4 +
    df_pivot.loc[mask, 'fat'].fillna(0) * 9 +
    df_pivot.loc[mask, 'carbs'].fillna(0) * 4
)

#Clean data to remove rows with no calories excluding important columns needed
df_pivot[['fiber', 'sugar', 'sodium']] = df_pivot[['fiber', 'sugar', 'sodium']].fillna(0)
df_pivot = df_pivot.dropna(subset=['calories', 'fat', 'carbs', 'protein'])
df_pivot = df_pivot[df_pivot["calories"] > 0]

#Output clean data to csv
df_pivot.to_csv('cleaned_food_nutrient_data.csv', index=False)

print(df_pivot.head())
print(df_pivot.shape)