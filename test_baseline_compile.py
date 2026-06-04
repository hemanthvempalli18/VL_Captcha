from models.variable_length_deepcaptcha import VariableLengthDeepCAPTCHA

# vocab_size=62 for alphanumeric, the model adds +1 for the CTC blank internally
model = VariableLengthDeepCAPTCHA(vocab_size=62)
print(model)
print("Baseline model instantiated successfully without execution faults!")