from datasets.vocabulary import Vocabulary

vocab = Vocabulary(mode="alphanumeric")
test_str = "Ab3"
indices = vocab.encode(test_str)
decoded = vocab.decode(indices)

print("Encoded Indices:", indices)
print("Decoded String:", decoded)
assert test_str == decoded, "Vocabulary mapping is corrupted!"