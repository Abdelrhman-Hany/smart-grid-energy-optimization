print("test hamzaaaaaa!!")



from src.data_uploader import load_all_data  
from src.models.baseline import create_baseline_schedule

data = load_all_data()

baseline_df = create_baseline_schedule(data)


print(baseline_df)
print(baseline_df.to_string()) 