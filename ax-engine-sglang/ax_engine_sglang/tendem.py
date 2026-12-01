"""Load the published Tendem mixed BF16/NVFP4 DFlash2 drafter on the AX tree route."""
from functools import wraps
import logging

from .compat import patch_attribute


def enable_tendem_quantization(draft_class):
    """SGLang 0.5.23 needs named draft layers to apply ModelOpt's MLP weights and exclusions."""
    if getattr(draft_class, "supports_quantization", None) is not False:
        return
    original = draft_class.__init__

    @wraps(original)
    def init(self, config, quant_config=None, prefix=""):
        metadata = getattr(config, "quantization_config", None)
        if (isinstance(metadata, dict) and metadata.get("quant_algo") == "NVFP4"
                and metadata.get("producer") == {"name": "ax-tendem nvfp4_drafter.py, axquant.nvfp4 RTN"}):
            if quant_config is None:
                raise ValueError("AX Tendem NVFP4 drafter requires the ModelOpt FP4 quantization config")
            self.supports_quantization = True
            logging.getLogger(__name__).info("Loading the AX Tendem NVFP4 DFlash2 drafter with quantized MLPs")
        original(self, config, quant_config=quant_config, prefix=prefix)

    patch_attribute(draft_class, "__init__", init)
