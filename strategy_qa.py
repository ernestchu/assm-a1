from datasets import load_dataset, DatasetDict

from myutils import set_seed
set_seed()

def get_tokenized_strategy_qa_dataset(tokenizer, splits=['train', 'val']):
    train_data = load_dataset("wics/strategy-qa", revision="refs/convert/parquet")['test']
    train_data, test_data = train_data.train_test_split(test_size=0.2).values()
    val_data, test_data = test_data.train_test_split(test_size=0.5).values()
    dataset = {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }
    dataset = DatasetDict({split: dataset[split] for split in splits})

    def tokenize(examples):
        template = ""
        for i, fact in enumerate(examples['facts']):
            template += f"Fact {i+1}: {fact}\n"
        template += f"\nQuestion: {examples['question']}"
        return (
            tokenizer(template) |
            {'label': int(examples['answer'])}
        )

    dataset = dataset.map(tokenize)
    return dataset
