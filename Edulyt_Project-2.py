# Import libraries we need.
import pandas as pd  # pandas is great for working with data tables, like spreadsheets.
import numpy as np  # numpy is for working with numbers and math stuff.
import matplotlib.pyplot as plt  # This one is for making plots and charts.
import seaborn as sns  # Seaborn makes our plots look prettier.
import io  # This helps us handle data in memory, like an image file.

# --- Step 1: A function to load and prepare our data ---
def load_and_preprocess_data(file_path: str) -> pd.DataFrame:
    """
    Loads the dataset from a CSV file and does some initial cleaning.
    """
    try:
        # Try to read the CSV file. 'parse_dates' tells pandas to treat the 'Date' column as dates.
        data = pd.read_csv(file_path, parse_dates=['Date'])

        # Clean up the column names, just in case there are extra spaces.
        data.columns = data.columns.str.strip()

        # Create new columns from the 'Date' column to make analysis easier.
        data['Day'] = data['Date'].dt.day_name()  # e.g., 'Monday'
        data['Month'] = data['Date'].dt.to_period('M')  # e.g., '2014-01'
        data['YearMonth'] = data['Date'].dt.to_period('M') # Same as above, for another task
        data['Weekday'] = data['Date'].dt.weekday  # Monday is 0 and Sunday is 6
        data['Weekend'] = data['Weekday'] >= 5  # This will be True for Saturday/Sunday, False otherwise.
        
        print("✅ Data loaded and preprocessed successfully.")
        # Return the prepared data table (DataFrame).
        return data
    except Exception as e:
        # If any error happens, we print it and stop.
        print(f"Error loading or preprocessing data: {e}")
        return None

# --- Step 2: Functions for each of our 9 analysis tasks ---

def analyze_top_5_cities_by_spend(df: pd.DataFrame) -> pd.DataFrame:
    """Task 1: Find the top 5 cities with the highest spend."""
    city_spends = df.groupby('City')['Amount'].sum().sort_values(ascending=False)
    top5_spends = city_spends.head(5)
    total_spend = city_spends.sum()
    percentage_contribution = (top5_spends / total_spend) * 100
    
    result_df = pd.DataFrame({
        'Total_Spend': top5_spends,
        'Percentage_Contribution': percentage_contribution.round(2)
    })
    return result_df

def analyze_highest_spend_month_per_card(df: pd.DataFrame) -> pd.DataFrame:
    """Task 2: Identify the month with the highest spend for each card type."""
    monthly_spend = df.groupby(['Card Type', 'Month'])['Amount'].sum().reset_index()
    highest_spend_months = monthly_spend.loc[monthly_spend.groupby('Card Type')['Amount'].idxmax()]
    return highest_spend_months

def analyze_when_card_crosses_1m(df: pd.DataFrame) -> pd.DataFrame:
    """Task 3: Determine when each card type's cumulative spend crosses 1,000,000."""
    df_sorted = df.sort_values(by='Date')
    df_sorted['Cumulative'] = df_sorted.groupby('Card Type')['Amount'].cumsum()
    milestone_reached = df_sorted[df_sorted['Cumulative'] >= 1_000_000].groupby('Card Type').head(1)
    return milestone_reached

def analyze_city_with_lowest_gold_spend_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Task 4: Find the city with the lowest percentage of spend for the 'Gold' card type."""
    gold_df = df[df['Card Type'].str.lower() == 'gold']
    total_gold_spend = gold_df['Amount'].sum()
    gold_spend_by_city_pct = (gold_df.groupby('City')['Amount'].sum() / total_gold_spend) * 100
    lowest_city = gold_spend_by_city_pct.sort_values().head(1).reset_index(name='Gold_Spend_%')
    return lowest_city

def analyze_city_expense_types(df: pd.DataFrame) -> pd.DataFrame:
    """Task 5: For each city, find the highest and lowest expense types."""
    grouped = df.groupby(['City', 'Exp Type'])['Amount'].sum().reset_index()
    highest_expense = grouped.loc[grouped.groupby('City')['Amount'].idxmax()].set_index('City')
    lowest_expense = grouped.loc[grouped.groupby('City')['Amount'].idxmin()].set_index('City')
    
    result_df = pd.DataFrame({
        'Highest_Expense_Type': highest_expense['Exp Type'],
        'Lowest_Expense_Type': lowest_expense['Exp Type']
    })
    return result_df

def analyze_female_spend_percentage_by_expense(df: pd.DataFrame) -> pd.DataFrame:
    """Task 6: Calculate the percentage of female spend for each expense type."""
    female_spend = df[df['Gender'].str.lower() == 'f'].groupby('Exp Type')['Amount'].sum()
    total_spend = df.groupby('Exp Type')['Amount'].sum()
    female_spend_pct = ((female_spend / total_spend) * 100).round(2).reset_index(name='Female_Spend_%')
    return female_spend_pct

def analyze_highest_mom_growth_jan2014(df: pd.DataFrame) -> pd.DataFrame:
    """Task 7: Find the card-expense combination with the highest MoM growth in January 2014."""
    monthly = df.groupby(['Card Type', 'Exp Type', 'YearMonth'])['Amount'].sum().reset_index()
    jan14 = monthly[monthly['YearMonth'] == '2014-01']
    dec13 = monthly[monthly['YearMonth'] == '2013-12']
    
    merged = pd.merge(jan14, dec13, on=['Card Type', 'Exp Type'], suffixes=('_Jan', '_Dec'))
    merged['MoM_Growth_%'] = ((merged['Amount_Jan'] - merged['Amount_Dec']) / merged['Amount_Dec'].replace(0, np.nan)) * 100
    
    highest_growth = merged.sort_values('MoM_Growth_%', ascending=False).head(1)
    return highest_growth

def analyze_weekend_spend_per_transaction_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Task 8: Find the city with the highest spend-to-transaction ratio on weekends."""
    weekend_df = df[df['Weekend']]
    weekend_agg = weekend_df.groupby('City').agg(
        Spend=('Amount', 'sum'),
        Txn=('City', 'count')
    )
    weekend_agg['Spend_per_Txn'] = weekend_agg['Spend'] / weekend_agg['Txn']
    top_city_ratio = weekend_agg.sort_values('Spend_per_Txn', ascending=False).head(1)
    return top_city_ratio

def analyze_fastest_city_to_500_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Task 9: Identify the city that reached 500 transactions the fastest."""
    df_sorted = df.sort_values(by='Date').copy()
    df_sorted['Txn_Count'] = df_sorted.groupby('City').cumcount() + 1
    
    city_first_txn = df_sorted.groupby('City')['Date'].min().reset_index().rename(columns={'Date': 'FirstDate'})
    
    txn500 = df_sorted[df_sorted['Txn_Count'] == 500]
    txn500_merged = txn500.merge(city_first_txn, on='City')
    txn500_merged['Days_Taken'] = (txn500_merged['Date'] - txn500_merged['FirstDate']).dt.days
    
    fastest_city = txn500_merged.sort_values('Days_Taken').head(1)[['City', 'Days_Taken']]
    return fastest_city

# --- Step 3: A function to create the plots and save everything to Excel ---
def create_excel_report(results, filename):
    """
    Saves the data and plots for each task into one Excel file.
    """
    try:
        # 'with' makes sure the Excel file is handled correctly.
        with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
            print("⚙️  Creating Excel report with plots...")
            
            # Go through each task's results.
            for task_name, df in results.items():
                # Save the data table to a sheet named after the task.
                save_index = isinstance(df.index, pd.MultiIndex) or task_name in ['Task1_Top5Cities', 'Task5_Highest_Lowest', 'Task8_Weekend_SpendRatio']
                df.to_excel(writer, sheet_name=task_name, index=save_index)
                
                # Get the worksheet we just created.
                worksheet = writer.sheets[task_name]
                
                # Create a plot for the current task.
                fig, ax = plt.subplots(figsize=(8, 5))
                
                # This part is like a big if/else statement to decide which plot to make.
                if task_name == 'Task1_Top5Cities':
                    df.plot(kind='bar', y='Total_Spend', title='Task 1: Top 5 Cities by Spend', legend=False, ax=ax)
                    ax.set_ylabel('Spend Amount')
                    ax.tick_params(axis='x', rotation=45)
                
                elif task_name == 'Task2_HighestMonth':
                    sns.barplot(data=df, x='Card Type', y='Amount', hue='Month', ax=ax)
                    ax.set_title('Task 2: Highest Spend Month per Card Type')
                
                elif task_name == 'Task3_1M_Reached':
                    sns.barplot(data=df, x='Card Type', y='Cumulative', ax=ax)
                    ax.set_title('Task 3: When Each Card Type Crosses ₹1M')
                
                elif task_name == 'Task4_LowestGoldCity':
                    sns.barplot(data=df, x='City', y='Gold_Spend_%', ax=ax)
                    ax.set_title('Task 4: City with Lowest Gold Card Spend %')
                
                elif task_name == 'Task5_Highest_Lowest':
                    df['Highest_Expense_Type'].value_counts().plot(kind='bar', ax=ax)
                    ax.set_title('Task 5: Most Frequent "Highest Expense Type"')
                    ax.set_ylabel('Number of Cities')
                    ax.tick_params(axis='x', rotation=45)
                
                elif task_name == 'Task6_FemaleSpendPct':
                    sns.barplot(data=df, x='Exp Type', y='Female_Spend_%', ax=ax)
                    ax.set_title('Task 6: Female Spend % per Expense Type')
                    ax.tick_params(axis='x', rotation=45)
                
                elif task_name == 'Task7_Highest_MoM_Growth':
                    sns.barplot(data=df, x='Card Type', y='MoM_Growth_%', hue='Exp Type', ax=ax)
                    ax.set_title('Task 7: Top MoM Growth (Jan 2014)')
                
                elif task_name == 'Task8_Weekend_SpendRatio':
                    df['Spend_per_Txn'].plot(kind='bar', ax=ax)
                    ax.set_title('Task 8: Top Weekend Spend/Transaction Ratio')
                    ax.set_ylabel('Spend per Transaction')
                
                elif task_name == 'Task9_500Txns_Speed':
                    sns.barplot(data=df, x='City', y='Days_Taken', ax=ax)
                    ax.set_title('Task 9: Fastest City to Reach 500 Txns')

                # Save the plot to a temporary place in memory.
                imgdata = io.BytesIO()
                fig.savefig(imgdata, format='png', bbox_inches='tight')
                plt.close(fig) # Close the plot so it doesn't show up on screen.
                imgdata.seek(0) # Go back to the beginning of the memory file.
                
                # Put the plot image into the Excel sheet in cell E2.
                worksheet.insert_image('E2', '', {'image_data': imgdata})

        print(f"✅ Report with embedded plots saved as: '{filename}'")
    except Exception as e:
        print(f"Error saving report to Excel: {e}")


# --- Step 4: The main part of our program that runs everything ---
def main():
    """
    This is the main function that controls the whole script.
    """
    # Define the file names we'll use.
    FILE_PATH = '2Credit card transactions - Project - 2.csv'
    OUTPUT_EXCEL = "Credit_Card_Analysis_Output.xlsx"

    # Load the data using our function.
    main_df = load_and_preprocess_data(FILE_PATH)

    # If data was loaded correctly, proceed.
    if main_df is not None:
        # Create an empty dictionary to hold the results of each task.
        analysis_results = {}
        
        print("⚙️  Running all analysis tasks...")

        # Run each analysis function and store the result in our dictionary.
        analysis_results['Task1_Top5Cities'] = analyze_top_5_cities_by_spend(main_df)
        analysis_results['Task2_HighestMonth'] = analyze_highest_spend_month_per_card(main_df)
        analysis_results['Task3_1M_Reached'] = analyze_when_card_crosses_1m(main_df)
        analysis_results['Task4_LowestGoldCity'] = analyze_city_with_lowest_gold_spend_pct(main_df)
        analysis_results['Task5_Highest_Lowest'] = analyze_city_expense_types(main_df)
        analysis_results['Task6_FemaleSpendPct'] = analyze_female_spend_percentage_by_expense(main_df)
        analysis_results['Task7_Highest_MoM_Growth'] = analyze_highest_mom_growth_jan2014(main_df)
        analysis_results['Task8_Weekend_SpendRatio'] = analyze_weekend_spend_per_transaction_ratio(main_df)
        analysis_results['Task9_500Txns_Speed'] = analyze_fastest_city_to_500_transactions(main_df)
        
        print("✅ All analysis tasks completed.")
        
        # Now, create the final Excel report with all the results and plots.
        create_excel_report(analysis_results, OUTPUT_EXCEL)

# This is a standard Python thing. It means "run the main() function only when this script is run directly".
if __name__ == "__main__":
    main()
