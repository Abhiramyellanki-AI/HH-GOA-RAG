from datasets import load_dataset

ds = load_dataset(
    "ai4bharat/MSMARCO-XI",
    split="train",
    streaming=True
)

print(ds)
print(ds.features)

for i, row in enumerate(ds.take(5)):
    print("\nROW", i)
    print(row)