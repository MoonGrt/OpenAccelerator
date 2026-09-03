# Canonical model registry shared by the root build, tests, and CI.
CNN_MODELS := LeNet5 DepthwiseCNN SqueezeNet ResidualCNN MobileNetBlock
TRANSFORMER_MODELS := TinyTransformer HybridTransformer
MODELS := $(CNN_MODELS) $(TRANSFORMER_MODELS)
MODEL_DIRS := $(addprefix cnn/,$(CNN_MODELS)) \
  $(addprefix transformer/,$(TRANSFORMER_MODELS))
