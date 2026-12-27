"""Per-model registry of modality encoders (architecture §5.4).

The HIRPA full model owns one `EncoderRegistry`; each concrete `Signal`
struct looks up its own encoder by field name. Adding a new modality =
new field here plus a new `signals/<modality>.mojo` file.
"""

from src.model.signals.text import TextEncoder
from src.model.signals.image import ImageEncoder


struct EncoderRegistry:
    var text: TextEncoder
    var image: ImageEncoder

    def __init__(
        out self,
        var text: TextEncoder,
        var image: ImageEncoder,
    ):
        self.text = text^
        self.image = image^
