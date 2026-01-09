import pandas as pd
from lfd_classifier.data.make_dataset import stratified_split

def test_stratified_split_shapes():
    df = pd.DataFrame({
        "text": ["t"] * 100,
        "label": ["a"] * 50 + ["b"] * 50
    })
    train, val, test = stratified_split(df, seed=42)
    assert len(train) + len(val) + len(test) == 100
    # stratification should keep both labels present
    assert set(train["label"]) == {"a", "b"}
