from datasets import load_dataset, Dataset, concatenate_datasets

# 1. Download exactly 1,000 rows using streaming (only pulls 1k rows of data)
remote_ds = load_dataset("path/to/dataset", split="train", streaming=True)
remote_subset = remote_ds.take(1000)

# Convert streamed subset into a regular in-memory dataset
remote_subset = Dataset.from_list(list(remote_subset))

# 2. Create your own data (example)
# Make sure your keys match the columns of the Hugging Face dataset!
my_data = [
    {"text": "my custom row 1", "label": 0},
    {"text": "my custom row 2", "label": 1}
]
my_local_ds = Dataset.from_list(my_data)

# 3. Merge the two datasets
# This works if the column names and types match exactly
combined_ds = concatenate_datasets([remote_subset, my_local_ds])

# 4. Manipulate (Example: Shuffle or Filter)
final_ds = combined_ds.shuffle(seed=42)

# 5. Save the new version
final_ds.save_to_disk("my_new_dataset_folder")
print("Saved! You can reload it later using load_from_disk('my_new_dataset_folder')")