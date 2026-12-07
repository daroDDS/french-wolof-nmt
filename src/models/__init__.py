"""Model registry: the training script builds models by name from the config."""


def build_model(name, vocab_size, **kwargs):
    if name == "lstm":
        from src.models.lstm import Seq2SeqLSTM
        return Seq2SeqLSTM(vocab_size, **kwargs)
    if name == "transformer":
        from src.models.transformer import TransformerNMT
        return TransformerNMT(vocab_size, **kwargs)
    raise ValueError(f"Unknown model {name!r}")
