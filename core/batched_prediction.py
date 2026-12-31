"""Bound image-list inputs explicitly; predictor batch flags may not chunk lists."""


def bounded_predictions(predictor, paths, *, batch=4, **kwargs):
    if batch < 1:
        raise ValueError("Batch size must be positive")
    for start in range(0, len(paths), batch):
        subset = paths[start : start + batch]
        results = predictor.predict(subset, batch=batch, stream=False, **kwargs)
        if len(results) != len(subset):
            raise ValueError("Predictor result count differs from bounded input batch")
        yield from results
