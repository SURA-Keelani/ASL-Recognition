# Model weights

The recovered MobileNet checkpoint is included as [mobilenet.keras](mobilenet.keras). It was rebuilt from the original model architecture with weights=None, then loaded from the original HDF5 weights. The original HDF5 file is preserved separately by the owner. The recovered model has 3,363,805 parameters and was tested against the repository's 28 images. The other four architectures remain available for training, but no weights for them are included.

See the [sample metrics](../results/mobilenet_sample/metrics.json) for the exact SHA-256 and scope.
