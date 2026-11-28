"""Inspect the CAD-Coder dataset: files, splits, columns and one example."""
from datasets import load_dataset
from huggingface_hub import list_repo_files

REPO = "gudo7208/CAD-Coder"

print("Files in the repository:")
for name in list_repo_files(REPO, repo_type="dataset"):
    print("  ", name)

ds = load_dataset(REPO)
print("\nSplits:", {k: len(v) for k, v in ds.items()})
print("Expected: train 233168 | validation 8817 | test 8046")

row = ds["train"][0]
print("\nColumns:", list(row.keys()))
for msg in row["messages"]:
    print(f"\n--- role: {msg['role']} ---\n{msg['content'][:800]}")
print("\nmodel_path:", row["model_path"])